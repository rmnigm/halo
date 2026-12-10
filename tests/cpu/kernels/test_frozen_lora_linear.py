#!/usr/bin/env python
"""CPU unit tests for frozen row-wise FP8 base linear and packed/standalone LoRA."""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save
from safetensors.torch import save_model as st_save_model
from torch.distributed.fsdp import FSDPModule
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

import halo.env as env_mod
from halo.checkpoint.parallel.writing import saveable_items
from halo.distributed import fsdp as fsdp_mod
from halo.kernels import frozen_lora_linear as fl
from halo.models import packed_lora as pl
from halo.trainers.grpo.rollout.weight_push import _dense_params
from tests.common.numerics import fro_rel_err

BF16, FP32, FP16, FP64 = torch.bfloat16, torch.float32, torch.float16, torch.float64
_A_GU, _A_DN, _A_QK, _A_O = "_halo_packed_gate_up_w", "_halo_packed_down_w", "_halo_packed_qkvg_w", "_halo_packed_o_w"
_close = torch.testing.assert_close


class _FakeCudaParam(torch.nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int = 64, inter: int = 128, attn_out: int = 64, kv: int = 32):
        super().__init__()
        self.mlp, self.self_attn = nn.Module(), nn.Module()
        for name, i, o in (("gate_proj", hidden, inter), ("up_proj", hidden, inter), ("down_proj", inter, hidden)):
            setattr(self.mlp, name, nn.Linear(i, o, bias=False))
        for name, i, o in (
            ("q_proj", hidden, attn_out),
            ("k_proj", hidden, kv),
            ("v_proj", hidden, kv),
            ("gate_proj", hidden, attn_out),
            ("o_proj", attn_out, hidden),
        ):
            setattr(self.self_attn, name, nn.Linear(i, o, bias=False))


def _build_peft(hidden=64, inter=128, dtype=BF16, lora_dropout=0.0, lora_bias=False, seed=17, pattern=None):
    torch.manual_seed(seed)
    base = _TinyBlock(hidden, inter, hidden, hidden // 2).to(dtype)
    for p in base.parameters():
        p.requires_grad_(False)
    pat = pattern or r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    pm = get_peft_model(
        base, LoraConfig(r=8, lora_alpha=16, lora_dropout=lora_dropout, lora_bias=lora_bias, target_modules=pat)
    ).train()
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(std=0.05)
    return pm


def _base_weight_bytes(module: nn.Module) -> int:
    seen = {
        p.untyped_storage().data_ptr(): p.untyped_storage().nbytes()
        for n, p in module.named_parameters()
        if "lora_" not in n
    }
    fp8_b = 0
    for mod in module.modules():
        for attr in getattr(mod, "_halo_packed_cache_attrs", ()):
            c = getattr(mod, attr, None)
            if isinstance(c, pl.FrozenQuantizedPackedBase):
                fp8_b += c.weight.nbytes
            elif isinstance(c, torch.Tensor):
                seen[c.untyped_storage().data_ptr()] = c.untyped_storage().nbytes()
    return sum(seen.values()) + fp8_b


def _res(owner, attr, projs, x, use_fp8=True):
    return pl.resolve_packable_projections(owner, attr, projs, x, require_cuda=False, use_fp8=use_fp8)


def _run(owner, attr, projs, x, use_fp8=True):
    return pl.run_packed_projection(owner, attr, projs, x, require_cuda=False, use_fp8=use_fp8)


def test_fp8_primitives_env_and_sm120_nan_ptx():
    with env_mod.env_pinned("HALO_FROZEN_FP8_BASE", "0"):
        assert not env_mod.frozen_fp8_base_enabled()
    with env_mod.env_pinned("HALO_FROZEN_FP8_BASE", "1"):
        assert env_mod.frozen_fp8_base_enabled()

    torch.manual_seed(3)
    w = torch.randn(48, 64, dtype=BF16) * 1.5
    w[7].zero_()
    w_fp8, w_scale = fl.quantize_rowwise_fp8(w)
    assert float(w_scale[7, 0]) == pytest.approx(fl.FP8_SCALE_EPS) and w_fp8[7].float().abs().max() == 0
    assert fro_rel_err(fl.dequantize_rowwise_fp8(w_fp8, w_scale, BF16), w) < 0.03
    w_col = fl.transpose_fp8_col_major(w_fp8)
    assert (
        w_col.shape == (48, 64)
        and w_col.stride() == (1, 48)
        and torch.equal(w_col.view(torch.uint8), w_fp8.view(torch.uint8))
    )

    w0, w1 = torch.randn(32, 64, dtype=BF16), torch.randn(48, 64, dtype=BF16)
    fs, fc = fl.FrozenFP8Weight.from_slices((w0, w1)), fl.FrozenFP8Weight.from_tensor(torch.cat([w0, w1], dim=0))
    assert torch.equal(fs.w_fp8.view(torch.uint8), fc.w_fp8.view(torch.uint8)) and torch.equal(fs.w_scale, fc.w_scale)
    dy = torch.randn(16, 80, dtype=BF16)
    dq, ds = fl.scale_and_quantize_rowwise_fp8(dy, fs.w_scale_norm)
    rdq, rds = fl.quantize_rowwise_fp8(dy.float() * fs.w_scale_norm.unsqueeze(0))
    assert torch.equal(dq.view(torch.uint8), rdq.view(torch.uint8)) and torch.equal(ds, rds)

    target = GPUTarget("cuda", 120, 32)
    base = {"out_ptr": "*fp8e4nv", "scale_ptr": "*fp32", "n_cols": "i32", "stride_out": "i32"}
    for sp, blk in ((True, 256), (False, 2048)):
        for fn, sig, key in (
            (fl._quantize_rowwise_fp8_kernel, {**base, "x_ptr": "*bf16", "stride_x": "i32"}, "BLOCK_K"),
            (
                fl._scale_and_quantize_rowwise_fp8_kernel,
                {**base, "dy_ptr": "*bf16", "w_scale_ptr": "*fp32", "stride_dy": "i32"},
                "BLOCK_N",
            ),
        ):
            assert (
                "max.NaN"
                in triton_compile(
                    ASTSource(fn=fn, signature=sig, constexprs={key: blk, "SINGLE_PASS": sp}), target=target
                ).asm["ptx"]
            )


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=["bf16", "fp16"])
def test_frozen_linear_autograd_parity_gradcheck_and_edges(dtype):
    torch.manual_seed(9)
    xr = torch.randn(2, 12, 64, dtype=dtype, requires_grad=True)
    xf, w = xr.detach().clone().requires_grad_(True), torch.randn(128, 64, dtype=dtype) * 0.1
    fp8_w = fl.FrozenFP8Weight.from_tensor(w)
    refs = tuple(
        (torch.randn(s, dtype=dtype) * (0.1 if len(s) == 2 else 1.0)).requires_grad_(True)
        for s in ((2, 12, 8), (48, 8), (2, 12, 8), (80, 8))
    )
    fp8s = tuple(t.detach().clone().requires_grad_(True) for t in refs)
    specs, cot = ((0, 48, 2.0), (48, 80, 0.5)), torch.randn(2, 12, 128, dtype=dtype)
    fl.FrozenLinearWithLoRA.apply(xr, w, specs, *refs).backward(cot)
    out_fp8 = fl.FrozenLinearWithLoRA.apply(xf, fp8_w, specs, *fp8s)
    assert out_fp8._base is None
    out_fp8.backward(cot)
    assert fro_rel_err(xf.grad, xr.grad) < 0.05 and all(
        torch.equal(f.grad, r.grad) for f, r in zip(fp8s, refs, strict=True)
    )

    # 3D output of FrozenLinearWithFusedLoRA is also a non-view (safe for downstream in-place mark_dirty ops).
    x3 = torch.randn(2, 4, 64, dtype=dtype, requires_grad=True)
    wab, wbb = (
        torch.randn(8, 64, dtype=dtype, requires_grad=True),
        torch.randn(128, 8, dtype=dtype, requires_grad=True),
    )
    out3 = fl.FrozenLinearWithFusedLoRA.apply(x3, fp8_w, ((0, 128, 1.5),), 0.0, wab, wbb)
    assert out3._base is None and out3.shape == (2, 4, 128)
    # 1D + empty batch edges + dropout error on CPU.
    x1 = torch.randn(64, dtype=dtype, requires_grad=True)
    fl.FrozenLinearWithFusedLoRA.apply(x1, fp8_w, ((0, 128, 1.5),), 0.0, wab, wbb).sum().backward()
    assert x1.grad.shape == (64,) and wab.grad.shape == (8, 64) and wbb.grad.shape == (128, 8)
    wab.grad = wbb.grad = None
    fl.FrozenLinearWithFusedLoRA.apply(
        torch.empty(2, 0, 64, dtype=dtype, requires_grad=True), fp8_w, ((0, 128, 1.5),), 0.0, wab, wbb
    ).sum().backward()
    assert torch.equal(wab.grad, torch.zeros_like(wab)) and torch.equal(wbb.grad, torch.zeros_like(wbb))
    with pytest.raises(ValueError, match="Fused LoRA dropout"):
        fl.FrozenLinearWithFusedLoRA.apply(x1.detach(), fp8_w, ((0, 128, 1.5),), 0.05, wab, wbb)


def test_fused_lora_fp64_gradcheck():
    torch.manual_seed(53)
    x = torch.randn(2, 3, 8, dtype=FP64, requires_grad=True)
    wp = torch.randn(14, 8, dtype=FP64)
    wa0, wb0 = torch.randn(2, 8, dtype=FP64, requires_grad=True), torch.randn(6, 2, dtype=FP64, requires_grad=True)
    wa1, wb1 = torch.randn(3, 8, dtype=FP64, requires_grad=True), torch.randn(8, 3, dtype=FP64, requires_grad=True)
    specs = ((0, 6, 2.0), (6, 8, 0.5))
    ref = torch.nn.functional.linear(x, wp) + torch.cat(
        [2.0 * ((x @ wa0.t()) @ wb0.t()), 0.5 * ((x @ wa1.t()) @ wb1.t())], dim=-1
    )
    _close(fl.FrozenLinearWithFusedLoRA.apply(x, wp, specs, 0.0, wa0, wb0, wa1, wb1), ref, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(
        lambda x_, a0_, b0_, a1_, b1_: fl.FrozenLinearWithFusedLoRA.apply(x_, wp, specs, 0.0, a0_, b0_, a1_, b1_),
        (x, wa0, wb0, wa1, wb1),
    )


@pytest.mark.parametrize("lora_dropout", [0.0, 0.05], ids=["p0", "p0.05"])
def test_packed_fp8_memory_savings_parity_and_four_branch_chunking(lora_dropout):
    pm = _build_peft(hidden=256, inter=512, lora_dropout=lora_dropout, seed=23)
    ref_m, bytes_before = copy.deepcopy(pm), _base_weight_bytes(pm)
    blk, rblk = pm.base_model.model, ref_m.base_model.model
    for owner, rowner, attr, names, in_d in (
        (blk.mlp, rblk.mlp, _A_GU, ("gate_proj", "up_proj"), 256),
        (blk.mlp, rblk.mlp, _A_DN, ("down_proj",), 512),
        (blk.self_attn, rblk.self_attn, _A_QK, ("q_proj", "k_proj", "v_proj", "gate_proj"), 256),
        (blk.self_attn, rblk.self_attn, _A_O, ("o_proj",), 256),
    ):
        projs, rprojs = tuple(getattr(owner, k) for k in names), tuple(getattr(rowner, k) for k in names)
        xr = torch.randn(2, 10, in_d, dtype=BF16, requires_grad=True)
        xf = xr.detach().clone().requires_grad_(True)
        cot = torch.randn(2, 10, sum(p.out_features for p in rprojs), dtype=BF16)
        torch.manual_seed(777)
        ro = torch.cat([p(xr) for p in rprojs], dim=-1)
        ro.backward(cot)
        torch.manual_seed(777)
        pb, dims, flags = _res(owner, attr, projs, xf, True)
        assert isinstance(pb, pl.FrozenQuantizedPackedBase) and all(b.weight.numel() == 0 for b in pb.bases)
        fo = pl.forward_packed_projections(xf, pb, projs, dims, flags)
        fo.backward(cot)
        assert fro_rel_err(fo, ro) < 0.04 and fro_rel_err(xf.grad, xr.grad) < 0.06
    assert _base_weight_bytes(pm) < 0.56 * bytes_before

    # 4-branch LoRA splits into 3 + 1 fused chunks.
    attn = (
        _build_peft(lora_dropout=lora_dropout, seed=86, pattern=r"self_attn\.(q_proj|k_proj|v_proj|gate_proj)")
        .to(BF16)
        .base_model.model.self_attn
    )
    projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
    x = torch.randn(2, 5, 64, dtype=BF16, requires_grad=True)
    overflow, fused_b, orig_fa = [], [], pl.FrozenLinearWithFusedLoRA.apply
    with (
        patch.object(pl, "supports_fused_lora_dropout_linear", return_value=True),
        patch.object(
            pl,
            "fused_dropout_lora_a_group",
            side_effect=lambda x2, ws, **kw: (
                overflow.append(len(ws)),
                tuple(torch.nn.functional.linear(x2, w) for w in ws),
            )[1],
        ),
        patch.object(pl.FrozenLinearWithLoRA, "apply", side_effect=AssertionError("must not fall back")),
        patch.object(
            pl.FrozenLinearWithFusedLoRA,
            "apply",
            side_effect=lambda xi, pw, sp, p, *w: (
                fused_b.append(len(sp)),
                orig_fa(xi, pw, sp, 0.0 if p > 0.0 else p, *w),
            )[1],
        ),
    ):
        _run(attn, _A_QK, projs, x, False).float().square().mean().backward()
    assert fused_b == [3] and overflow == ([1] if lora_dropout > 0.0 else [])


def test_fp8_lifecycle_and_eligibility_guards(tmp_path, monkeypatch):
    pm = _build_peft(seed=31)
    ref_sd, blk = {k: v.clone() for k, v in pm.state_dict().items()}, pm.base_model.model
    x, x_dn = torch.randn(2, 6, 64, dtype=BF16), torch.randn(2, 6, 128, dtype=BF16)
    mlp_p = (blk.mlp.gate_proj, blk.mlp.up_proj)
    assert _run(blk.mlp, _A_GU, mlp_p, x) is not None and _run(blk.mlp, _A_DN, (blk.mlp.down_proj,), x_dn) is not None

    sd = pm.state_dict()
    gk = "base_model.model.mlp.gate_proj.base_layer.weight"
    assert sd[gk].shape == (128, 64) and fro_rel_err(sd[gk], ref_sd[gk]) < 0.03
    st_path = str(tmp_path / "fp8.safetensors")
    st_save(sd, st_path)
    assert torch.equal(st_load(st_path)[gk], sd[gk])

    # merge_and_unload, .to(), load_state_dict(), requires_grad_(True), saveable_items, _dense_params.
    merged = copy.deepcopy(pm).merge_and_unload()
    assert merged.mlp.gate_proj.weight.shape == (128, 64) and blk.mlp.gate_proj.base_layer.weight.numel() == 0
    m2 = copy.deepcopy(pm).to(dtype=FP32).base_model.model.mlp
    assert m2.down_proj.base_layer.weight.shape == (64, 128) and not hasattr(m2, _A_DN)
    c4 = copy.deepcopy(pm)
    c4.load_state_dict(ref_sd)
    assert torch.equal(c4.base_model.model.mlp.gate_proj.base_layer.weight, ref_sd[gk])
    m6 = copy.deepcopy(pm).base_model.model.mlp
    m6.gate_proj.base_layer.weight.requires_grad_(True)
    assert _res(m6, _A_GU, (m6.gate_proj, m6.up_proj), x) is None and m6.gate_proj.base_layer.weight.shape == (128, 64)
    assert (
        all(t.numel() > 0 for t in dict(saveable_items(pm)).values()) and pl.restore_all_packed_base_weights(pm) == 0
    )
    assert _run(blk.mlp, _A_GU, mlp_p, x) is not None
    assert all(p.numel() > 0 for p in dict(_dense_params(pm, {})).values())

    # Inference mode packing -> training backward; FSDP2 MRO & ancestor stamping; DTensor; SM90 vs SM120 scaled_mm.
    for use_fp8 in (False, True):
        b_inf = _build_peft(seed=85).base_model.model
        with torch.inference_mode():
            assert _run(b_inf.mlp, _A_GU, (b_inf.mlp.gate_proj, b_inf.mlp.up_proj), x, use_fp8) is not None
        xt = torch.randn(2, 5, 64, dtype=BF16, requires_grad=True)
        _run(
            b_inf.mlp, _A_GU, (b_inf.mlp.gate_proj, b_inf.mlp.up_proj), xt, use_fp8
        ).float().square().mean().backward()
        assert xt.grad is not None and xt.grad.norm() > 0

    fsdp_o = _build_peft(seed=41).base_model.model.mlp
    fsdp_o.__class__ = type("FSDPMlp", (FSDPModule, type(fsdp_o)), {})
    assert _res(fsdp_o, "_p", (fsdp_o.gate_proj, fsdp_o.up_proj), x) is None

    fm, fl0 = nn.Module(), nn.Module()
    fl0.mlp = nn.Module()
    fl0.mlp.gate_proj = nn.Linear(16, 16, bias=False)
    fm.layers = nn.ModuleList([fl0])
    with (
        patch.object(fsdp_mod, "fully_shard", side_effect=lambda *a, **kw: None),
        patch.object(fsdp_mod, "backbone_with_layers", return_value=fm),
        patch.object(fsdp_mod, "input_embedding_backbone", return_value=fm),
        patch.object(fsdp_mod, "decoder_layers", return_value=fm.layers),
        patch.object(fsdp_mod, "find_mtp_head", return_value=None),
        patch.object(fsdp_mod, "module_calls", return_value={}),
        patch.object(fsdp_mod, "_warn_fp32_pins_cast_by_policy", return_value=None),
    ):
        fsdp_mod.apply_fsdp2_per_layer(
            fm,
            dp_mesh=None,
            mp_policy=None,
            reshard_after_forward=True,
            ignored_params=fsdp_mod.IdentityParamSet(),
            layers_per_unit=1,
        )
    assert getattr(fm.layers[0].mlp.gate_proj, pl.FSDP_WRAPPED_ATTR, False) and pl.is_fsdp_module(fm.layers[0].mlp)

    seen_dt: list[torch.dtype] = []
    monkeypatch.setattr(
        torch,
        "_scaled_mm",
        lambda a, b, *, scale_a, scale_b, out_dtype, use_fast_accum: (
            seen_dt.append(out_dtype),
            torch.zeros((a.shape[0], b.shape[1]), dtype=out_dtype),
        )[1],
    )
    a8, b8, sa, sb = (
        torch.zeros((4, 16), dtype=torch.float8_e4m3fn),
        torch.zeros((16, 8), dtype=torch.float8_e4m3fn),
        torch.ones((4, 1)),
        torch.ones((1, 8)),
    )
    for cap, req_dt, mm_dt in (((9, 0), FP16, FP16), ((12, 0), FP16, BF16), ((9, 0), BF16, BF16)):
        monkeypatch.setattr(fl, "_cap", lambda _d, c=cap: c)
        assert fl.scaled_mm_rowwise(a8, b8, sa, sb, req_dt).dtype == req_dt and seen_dt[-1] == mm_dt

    # Dense cache invalidation unshares siblings for safetensors.
    blk2 = _TinyBlock().to(BF16)
    for p in blk2.parameters():
        p.requires_grad_(False)
    attn = blk2.self_attn
    projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
    assert _run(attn, _A_QK, projs, x, False) is not None
    attn.gate_proj.weight = nn.Parameter(torch.randn(128, 64, dtype=BF16)[64:], requires_grad=False)
    assert _res(attn, _A_QK, projs, x, False) is None
    attn.gate_proj.weight = nn.Parameter(attn.gate_proj.weight.data.clone(), requires_grad=False)
    st_save_model(attn, str(tmp_path / "attn.safetensors"))


def test_warmup_bwd_cache_and_scaled_mm_epilogue(monkeypatch):
    def _mark_cuda(m: nn.Module):
        for mod in m.modules():
            if type(mod) is nn.Linear:
                mod.weight.__class__ = _FakeCudaParam

    b2, wcols = _TinyBlock(64, 128, 128, 64).to(BF16), []
    _mark_cuda(b2)
    monkeypatch.setattr(fl, "supports_frozen_fp8_device", lambda _d: True)
    monkeypatch.setattr(
        fl,
        "quantize_rowwise_fp8",
        lambda x, **_kw: (
            wcols.append(int(x.shape[1])),
            (torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.ones((x.shape[0], 1))),
        )[1],
    )
    monkeypatch.setattr(fl, "scale_and_quantize_rowwise_fp8", lambda dy, _w: (dy, torch.ones((dy.shape[0], 1))))
    monkeypatch.setattr(fl, "dequantize_rowwise_fp8", lambda w, _s, dt: w.to(dt))
    monkeypatch.setattr(fl, "transpose_fp8_col_major", lambda w: w)
    with patch.object(torch.cuda, "is_available", return_value=True), env_mod.env_pinned("HALO_FROZEN_FP8_BASE", "1"):
        fl.warm_frozen_fp8_kernels(b2)
    assert {(256, True), (512, True), (fl._LOOP_BLOCK_COLS, False)} <= {
        fl._row_quant_launch_config(c)[:2] for c in wcols
    }
    monkeypatch.undo()

    w, dy = torch.randn(256, 128, dtype=BF16) * 0.2, torch.randn(16, 256, dtype=BF16)
    fw = fl.FrozenFP8Weight.from_tensor(w)
    b0 = fw.nbytes
    monkeypatch.setattr(fl, "supports_frozen_nvfp4_device", lambda _d: True)
    with env_mod.env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        exp_b = fl.nvfp4_quantized_nbytes(128, 256)
        assert fw.uses_nvfp4_bwd_cache and fw.cache_col_major() == exp_b and fw.nbytes == b0 + exp_b
        with patch.object(fl, "transpose_fp8_col_major", side_effect=AssertionError("must use NVFP4 bwd cache")):
            assert fro_rel_err(fl.fp8_rowwise_backward_dx(dy, fw), dy @ w) < 0.16
        fw.clear_col_major_cache()
        assert fw.w_nvfp4_bwd_cache is None and fw.nbytes == b0
    with env_mod.env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "0"):
        assert not fw.uses_nvfp4_bwd_cache and fw.cache_col_major() == 256 * 128 and fw.w_col_cache is not None
        fw.clear_col_major_cache()

    a, b = torch.randn(16, 12, dtype=BF16), torch.randn(12, 8, dtype=BF16)
    for sc in (0.0, 1.0, 2.5):
        _close(fl.scaled_mm_2d(a, b, sc), (a @ b) * sc, atol=1e-2, rtol=1e-2)
    assert torch.equal(
        fl.scaled_mm_2d(torch.empty(4, 0, dtype=BF16), torch.empty(0, 6, dtype=BF16), 2.0),
        torch.zeros(4, 6, dtype=BF16),
    )

    # _prepare_dha_wb switches to col-major only on CUDA for non-pow2 M > 8192 and K >= 4096.
    wb_big = torch.empty((4096, 8), dtype=BF16)
    assert fl._prepare_dha_wb(torch.empty((10240, 4096), dtype=BF16), wb_big) is wb_big
    with patch.object(torch.Tensor, "is_cuda", True):
        assert fl._prepare_dha_wb(torch.empty((8192, 4096), dtype=BF16), wb_big) is wb_big
        cm = fl._prepare_dha_wb(torch.empty((10240, 4096), dtype=BF16), wb_big)
        assert cm.shape == wb_big.shape and cm.stride() == (1, 4096)


def test_packed_info_passthrough_and_dispatch_plan_invalidation(monkeypatch):
    blk = _build_peft(lora_dropout=0.0).to(BF16)
    mlp = blk.base_model.model.mlp
    projs = (mlp.gate_proj, mlp.up_proj)
    x = torch.randn(2, 4, 64, dtype=BF16)
    info = pl.resolve_packable_projections(mlp, _A_GU, projs, x, require_cuda=False, use_fp8=True)
    assert info is not None and isinstance(info[0], pl.FrozenQuantizedPackedBase)
    with patch.object(pl, "resolve_packable_projections", side_effect=AssertionError("must reuse packed_info")):
        out = pl.run_packed_projection(mlp, _A_GU, projs, x, require_cuda=False, use_fp8=True, packed_info=info)
    assert out is not None and out.shape == (2, 4, 256)

    # Cached dispatch_plan builds on fused path and invalidates on hook or scaling mutation.
    monkeypatch.setattr(pl, "supports_fused_lora_dropout_linear", lambda *_a, **_kw: True)
    y1 = pl.forward_packed_projections(x, info[0], projs, info[1], info[2])
    assert info[0].dispatch_plan is not None
    y2 = pl.forward_packed_projections(x, info[0], projs, info[1], info[2])
    assert torch.equal(y1, y2)
    h = mlp.gate_proj.lora_A["default"].register_forward_hook(lambda *_a: None)
    try:
        assert not pl._cached_dispatch_matches(info[0].dispatch_plan, False, x, x.device, x.dtype, info[0].in_features)
    finally:
        h.remove()
    mlp.gate_proj.scaling["default"] *= 2.0
    assert not pl._cached_dispatch_matches(info[0].dispatch_plan, False, x, x.device, x.dtype, info[0].in_features)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
