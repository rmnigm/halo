#!/usr/bin/env python
"""CPU unit tests for frozen row-wise FP8 base linear and packed/standalone LoRA."""

from __future__ import annotations

import copy
import logging
import os
import subprocess
import sys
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
from halo.kernels import lora_dropout_linear as ldl
from halo.models import packed_lora as pl
from halo.trainers.grpo.rollout.weight_push import _dense_params
from tests.common.numerics import fro_rel_err
from tests.common.repo import REPO_ROOT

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
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=lora_dropout, lora_bias=lora_bias, target_modules=pat)
    pm = get_peft_model(base, cfg).train()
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


def _run_interpret(script: str) -> None:
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPO_ROOT)}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def _res(owner, attr, projs, x, mode="fp8_bwd"):
    return pl.resolve_packable_projections(owner, attr, projs, x, require_cuda=False, fp8_mode=mode)


def _run(owner, attr, projs, x, mode="fp8_bwd"):
    return pl.run_packed_projection(owner, attr, projs, x, require_cuda=False, fp8_mode=mode)


def test_frozen_fp8_base_mode_env_parsing(monkeypatch, caplog):
    monkeypatch.setattr(env_mod, "_warned_flags", set())
    assert env_mod.DEFAULT_FROZEN_FP8_BASE_MODE == "fp8_bwd"
    for raw, exp in (
        ("", "fp8_bwd"),
        ("off", "off"),
        ("bf16_bwd", "bf16_bwd"),
        ("FP8_BWD", "fp8_bwd"),
        (" bf16_bwd ", "bf16_bwd"),
    ):
        with env_mod.env_pinned("HALO_FROZEN_FP8_BASE", raw):
            assert env_mod.frozen_fp8_base_mode() == exp
    with (
        caplog.at_level(logging.WARNING, logger=env_mod.__name__),
        env_mod.env_pinned("HALO_FROZEN_FP8_BASE", "bogus_mode"),
    ):
        assert env_mod.frozen_fp8_base_mode() == "fp8_bwd" and env_mod.frozen_fp8_base_mode() == "fp8_bwd"
    assert len([r for r in caplog.records if "HALO_FROZEN_FP8_BASE" in r.getMessage()]) == 1


def test_fp8_quantize_dequantize_scale_and_transpose_primitives():
    torch.manual_seed(3)
    w = torch.randn(48, 64, dtype=BF16) * 1.5
    w[7].zero_()
    w_fp8, w_scale = fl.quantize_rowwise_fp8(w)
    assert w_fp8.dtype == torch.float8_e4m3fn and w_fp8.shape == (48, 64) and w_scale.shape == (48, 1)
    assert float(w_scale[7, 0]) == pytest.approx(fl.FP8_SCALE_EPS) and w_fp8[7].float().abs().max().item() == 0.0
    assert fro_rel_err(fl.dequantize_rowwise_fp8(w_fp8, w_scale, BF16), w) < 0.03

    strided = torch.randn(48, 128, dtype=BF16)[:, ::2]
    qs, ss = fl.quantize_rowwise_fp8(strided)
    qc, sc = fl.quantize_rowwise_fp8(strided.contiguous())
    assert torch.equal(qs.view(torch.uint8), qc.view(torch.uint8)) and torch.equal(ss, sc)

    w_col = fl.transpose_fp8_col_major(w_fp8)
    assert w_col.shape == (48, 64) and w_col.stride() == (1, 48)
    assert torch.equal(w_col.view(torch.uint8), w_fp8.view(torch.uint8))

    w0, w1 = torch.randn(32, 64, dtype=BF16), torch.randn(48, 64, dtype=BF16)
    fs, fc = fl.FrozenFP8Weight.from_slices((w0, w1)), fl.FrozenFP8Weight.from_tensor(torch.cat([w0, w1], dim=0))
    assert torch.equal(fs.w_fp8.view(torch.uint8), fc.w_fp8.view(torch.uint8)) and torch.equal(fs.w_scale, fc.w_scale)
    assert torch.equal(fs.w_scale_norm, fc.w_scale_norm) and torch.equal(fs.s_median_1xK, fc.s_median_1xK)
    assert fs.s_median_1xK.is_contiguous()

    dy = torch.randn(16, 80, dtype=BF16)
    dq, ds = fl.scale_and_quantize_rowwise_fp8(dy, fs.w_scale_norm)
    rdq, rds = fl.quantize_rowwise_fp8(dy.float() * fs.w_scale_norm.unsqueeze(0))
    assert torch.equal(dq.view(torch.uint8), rdq.view(torch.uint8)) and torch.equal(ds, rds)


def test_triton_fp8_kernels_interpreter_and_nan_propagation_and_sm120_ptx():
    _run_interpret("""
import torch, triton
from halo.kernels import frozen_lora_linear as fl
torch.manual_seed(5); bf = torch.bfloat16
for nc, sp in ((64, True), (96, True), (128, False)):
    x = torch.randn(5, nc, dtype=bf) * 2.0; x[2].zero_(); rq, rs = fl.quantize_rowwise_fp8(x)
    blk = 64 if not sp else triton.next_power_of_2(nc)
    oq, os_ = torch.empty((5, nc), dtype=torch.float8_e4m3fn), torch.empty((5, 1))
    fl._quantize_rowwise_fp8_kernel[(5,)](x, oq, os_, nc, x.stride(0), oq.stride(0), BLOCK_K=blk, SINGLE_PASS=sp)
    torch.testing.assert_close(os_, rs, atol=1e-6, rtol=1e-5); assert oq[2].float().abs().max().item() == 0.0
    ws = torch.rand(nc) * 2.0 + 0.1; rdq, rds = fl.scale_and_quantize_rowwise_fp8(x, ws); odq, ods = torch.empty_like(oq), torch.empty_like(os_)
    fl._scale_and_quantize_rowwise_fp8_kernel[(5,)](x, ws, odq, ods, nc, x.stride(0), odq.stride(0), BLOCK_N=blk, SINGLE_PASS=sp)
    torch.testing.assert_close(ods, rds, atol=1e-6, rtol=1e-5); assert odq[2].float().abs().max().item() == 0.0
    odeq = torch.empty_like(x)
    fl._dequant_rowwise_fp8_kernel[(5, triton.cdiv(nc, 32))](rq, rs.view(-1), odeq, nc, rq.stride(0), odeq.stride(0), BLOCK_K=32)
    torch.testing.assert_close(odeq, fl.dequantize_rowwise_fp8(rq, rs, bf), atol=1e-2, rtol=1e-2)
for rows, cols, blk in ((80, 96, 64), (144, 160, 128)):
    w8, _ = fl.quantize_rowwise_fp8(torch.randn(rows, cols, dtype=bf)); wu8, wt = w8.view(torch.uint8), torch.empty((cols, rows), dtype=torch.uint8)
    fl._transpose_fp8_kernel[(triton.cdiv(rows, blk), triton.cdiv(cols, blk))](wu8, wt, rows, cols, wu8.stride(0), wt.stride(0), BLOCK_M=blk, BLOCK_N=blk)
    wc = wt.view(torch.float8_e4m3fn).t(); assert wc.stride() == (1, rows) and torch.equal(wc.view(torch.uint8), w8.view(torch.uint8))
for nc in (64, 8208):
    blk, sp, nw = fl._row_quant_launch_config(nc); assert sp == (nc <= 8192)
    x = torch.randn(2, nc, dtype=bf); x[1, nc - 3] = float("nan")
    fp8, sc = torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.empty((2, 1))
    fl._quantize_rowwise_fp8_kernel[(2,)](x, fp8, sc, nc, x.stride(0), fp8.stride(0), BLOCK_K=blk, SINGLE_PASS=sp, num_warps=nw)
    deq = fl.dequantize_rowwise_fp8(fp8, sc, bf)
    assert torch.isfinite(sc[0]).all() and torch.isnan(sc[1]).all() and torch.isfinite(deq[0]).all() and torch.isnan(deq[1]).all()
    fp8_b, sc_b = torch.empty_like(fp8), torch.empty_like(sc)
    fl._scale_and_quantize_rowwise_fp8_kernel[(2,)](x, torch.ones(nc), fp8_b, sc_b, nc, x.stride(0), fp8_b.stride(0), BLOCK_N=blk, SINGLE_PASS=sp, num_warps=nw)
    assert torch.isfinite(sc_b[0]).all() and torch.isnan(sc_b[1]).all()
""")
    target = GPUTarget("cuda", 120, 32)
    base = {"out_ptr": "*fp8e4nv", "scale_ptr": "*fp32", "n_cols": "i32", "stride_out": "i32"}
    q_sig = {**base, "x_ptr": "*bf16", "stride_x": "i32"}
    sq_sig = {**base, "dy_ptr": "*bf16", "w_scale_ptr": "*fp32", "stride_dy": "i32"}
    kernels = (
        (fl._quantize_rowwise_fp8_kernel, q_sig, "BLOCK_K"),
        (fl._scale_and_quantize_rowwise_fp8_kernel, sq_sig, "BLOCK_N"),
    )
    for sp, blk in ((True, 256), (False, 2048)):
        for fn, sig, key in kernels:
            src = ASTSource(fn=fn, signature=sig, constexprs={key: blk, "SINGLE_PASS": sp})
            assert "max.NaN" in triton_compile(src, target=target).asm["ptx"]


@pytest.mark.parametrize("bwd_mode", ["bf16_bwd", "fp8_bwd"])
@pytest.mark.parametrize("dtype", [BF16, FP16], ids=["bf16", "fp16"])
def test_frozen_fp8_linear_with_lora_parity_and_edge_shapes(bwd_mode, dtype):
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

    out_ref = fl.PackedLinearWithLoRA.apply(xr, w, specs, *refs)
    out_ref.backward(cot)
    out_fp8 = fl.FrozenFP8LinearWithLoRA.apply(xf, fp8_w, bwd_mode, specs, *fp8s)
    out_fp8.backward(cot)
    assert fro_rel_err(out_fp8, out_ref) < 0.04 and fro_rel_err(xf.grad, xr.grad) < 0.05
    assert all(torch.equal(f.grad, r.grad) for f, r in zip(fp8s, refs, strict=True))

    x1d, a1d = torch.randn(64, dtype=dtype, requires_grad=True), torch.randn(8, dtype=dtype, requires_grad=True)
    o1d = fl.FrozenFP8LinearWithLoRA.apply(x1d, fp8_w, bwd_mode, ((0, 48, 1.5),), a1d, refs[1].detach())
    o1d.sum().backward()
    assert o1d.shape == (128,) and x1d.grad.shape == (64,) and a1d.grad.shape == (8,)

    wb_e = torch.randn(48, 8, dtype=dtype, requires_grad=True)
    ex, ea = (
        torch.empty(2, 0, 64, dtype=dtype, requires_grad=True),
        torch.empty(2, 0, 8, dtype=dtype, requires_grad=True),
    )
    o0 = fl.FrozenFP8LinearWithLoRA.apply(ex, fp8_w, bwd_mode, ((0, 48, 1.5),), ea, wb_e)
    o0.sum().backward()
    assert o0.shape == (2, 0, 128) and torch.equal(wb_e.grad, torch.zeros_like(wb_e))


@pytest.mark.parametrize("mode", ["bf16_bwd", "fp8_bwd"])
@pytest.mark.parametrize("lora_dropout", [0.0, 0.05], ids=["no_dropout", "dropout_0.05"])
def test_standalone_and_packed_fp8_memory_savings_and_parity(mode, lora_dropout):
    pm = _build_peft(hidden=256, inter=512, lora_dropout=lora_dropout, seed=23)
    ref_m, bytes_before = copy.deepcopy(pm), _base_weight_bytes(pm)
    blk, rblk = pm.base_model.model, ref_m.base_model.model
    groups = (
        (blk.mlp, rblk.mlp, _A_GU, ("gate_proj", "up_proj"), 256),
        (blk.mlp, rblk.mlp, _A_DN, ("down_proj",), 512),
        (blk.self_attn, rblk.self_attn, _A_QK, ("q_proj", "k_proj", "v_proj", "gate_proj"), 256),
        (blk.self_attn, rblk.self_attn, _A_O, ("o_proj",), 256),
    )
    for owner, rowner, attr, names, in_d in groups:
        projs, rprojs = tuple(getattr(owner, k) for k in names), tuple(getattr(rowner, k) for k in names)
        torch.manual_seed(91)
        xr = torch.randn(2, 10, in_d, dtype=BF16, requires_grad=True)
        xf = xr.detach().clone().requires_grad_(True)
        cot = torch.randn(2, 10, sum(p.out_features for p in rprojs), dtype=BF16)
        torch.manual_seed(777)
        ro = torch.cat([p(xr) for p in rprojs], dim=-1)
        ro.backward(cot)
        torch.manual_seed(777)
        pb, dims, flags = _res(owner, attr, projs, xf, mode)
        assert (
            isinstance(pb, pl.FrozenQuantizedPackedBase)
            and pb.mode == mode
            and all(b.weight.numel() == 0 for b in pb.bases)
        )
        fo = pl.forward_packed_projections(xf, pb, projs, dims, flags)
        fo.backward(cot)
        assert fro_rel_err(fo, ro) < 0.04 and fro_rel_err(xf.grad, xr.grad) < 0.06
        for pr, rpr in zip(projs, rprojs, strict=True):
            if not isinstance(pr, nn.Linear):
                rdict = dict(rpr.named_parameters())
                for n, p in pr.named_parameters():
                    if "lora_" in n:
                        assert fro_rel_err(p.grad, rdict[n].grad) < 0.02

    assert _base_weight_bytes(pm) < 0.56 * bytes_before
    other, c0 = ("bf16_bwd" if mode == "fp8_bwd" else "fp8_bwd"), blk.mlp._halo_packed_down_w
    assert (
        _res(blk.mlp, _A_DN, (blk.mlp.down_proj,), torch.randn(1, 4, 512, dtype=BF16), other)[0] is c0
        and c0.mode == other
    )


def test_fp8_lifecycle_state_dict_merge_apply_deepcopy_load_unload_and_fallback(tmp_path):
    pm = _build_peft(seed=31)
    ref_sd, blk = {k: v.clone() for k, v in pm.state_dict().items()}, pm.base_model.model
    x, x_dn = torch.randn(2, 6, 64, dtype=BF16), torch.randn(2, 6, 128, dtype=BF16)
    mlp_p = (blk.mlp.gate_proj, blk.mlp.up_proj)
    assert _run(blk.mlp, _A_GU, mlp_p, x) is not None and _run(blk.mlp, _A_DN, (blk.mlp.down_proj,), x_dn) is not None
    assert blk.mlp.gate_proj.base_layer.weight.numel() == 0 and blk.mlp.down_proj.base_layer.weight.numel() == 0

    # 1. state_dict + safetensors roundtrip.
    sd = pm.state_dict()
    gk, dk = "base_model.model.mlp.gate_proj.base_layer.weight", "base_model.model.mlp.down_proj.base_layer.weight"
    assert sd[gk].shape == (128, 64) and sd[dk].shape == (64, 128)
    assert fro_rel_err(sd[gk], ref_sd[gk]) < 0.03 and fro_rel_err(sd[dk], ref_sd[dk]) < 0.03
    assert blk.mlp.gate_proj.state_dict()["base_layer.weight"].shape == (128, 64)
    assert blk.mlp.gate_proj.base_layer.state_dict()["weight"].shape == (128, 64)
    st_path = str(tmp_path / "fp8.safetensors")
    st_save(sd, st_path)
    assert torch.equal(st_load(st_path)[gk], sd[gk])

    # 2. Direct fallback call when adapters disabled.
    blk.mlp.gate_proj.enable_adapters(False)
    try:
        assert _res(blk.mlp, _A_GU, mlp_p, x) is None
        _close(blk.mlp.gate_proj(x), torch.nn.functional.linear(x, sd[gk]), atol=1e-3, rtol=1e-3)
    finally:
        blk.mlp.gate_proj.enable_adapters(True)

    # 3. deepcopy + merge_and_unload; original stays FP8.
    merged = copy.deepcopy(pm).merge_and_unload()
    assert merged.mlp.gate_proj.weight.shape == (128, 64) and blk.mlp.gate_proj.base_layer.weight.numel() == 0
    st_save(merged.state_dict(), str(tmp_path / "merged.safetensors"))

    # 4-7. child .to(), model .to(), load_state_dict(), fp8_mode="off", requires_grad_(True).
    m2 = copy.deepcopy(pm).base_model.model.mlp
    m2.gate_proj.to(dtype=FP32)
    assert (
        m2.gate_proj.base_layer.weight.dtype == FP32
        and m2.up_proj.base_layer.weight.shape == (128, 64)
        and not hasattr(m2, _A_GU)
    )

    m3 = copy.deepcopy(pm).to(dtype=FP32).base_model.model.mlp
    assert m3.down_proj.base_layer.weight.shape == (64, 128) and not hasattr(m3, _A_DN)

    c4 = copy.deepcopy(pm)
    c4.load_state_dict(ref_sd)
    assert torch.equal(c4.base_model.model.mlp.gate_proj.base_layer.weight, ref_sd[gk]) and not hasattr(
        c4.base_model.model.mlp, _A_GU
    )

    m5 = copy.deepcopy(pm).base_model.model.mlp
    assert type(
        _res(m5, _A_GU, (m5.gate_proj, m5.up_proj), x, "off")[0]
    ) is torch.Tensor and m5.gate_proj.base_layer.weight.shape == (128, 64)

    m6 = copy.deepcopy(pm).base_model.model.mlp
    m6.gate_proj.base_layer.weight.requires_grad_(True)
    assert _res(m6, _A_GU, (m6.gate_proj, m6.up_proj), x) is None and m6.gate_proj.base_layer.weight.shape == (128, 64)
    m6.gate_proj(x).sum().backward()
    assert m6.gate_proj.base_layer.weight.grad is not None

    # 8. peft.unload() and single-sibling replacement restore emptied weights cleanly.
    c7 = copy.deepcopy(pm)
    fw7 = c7.base_model.model.mlp._halo_packed_gate_up_w.weight
    exp_g, exp_u = fw7.dequantize(0, 128, out_dtype=BF16), fw7.dequantize(128, 128, out_dtype=BF16)
    unloaded = c7.unload()
    assert unloaded.mlp.gate_proj.weight.shape == (0,)
    out_u = _run(unloaded.mlp, _A_GU, (unloaded.mlp.gate_proj, unloaded.mlp.up_proj), x, "off")
    assert torch.equal(unloaded.mlp.gate_proj.weight.data, exp_g) and torch.equal(
        unloaded.mlp.up_proj.weight.data, exp_u
    )
    _close(out_u, torch.cat([unloaded.mlp.gate_proj(x), unloaded.mlp.up_proj(x)], dim=-1), atol=1e-3, rtol=1e-3)

    m8, rep_g = copy.deepcopy(pm).base_model.model.mlp, torch.randn(128, 64, dtype=BF16)
    m8.gate_proj.base_layer.weight = nn.Parameter(rep_g.clone(), requires_grad=False)
    assert _run(m8, _A_GU, (m8.gate_proj, m8.up_proj), x, "off") is not None
    assert torch.equal(m8.gate_proj.base_layer.weight.data, rep_g) and torch.equal(
        m8.up_proj.base_layer.weight.data, exp_u
    )

    # 9. restore_packed_base_weights + saveable_items + _dense_params.
    pl.restore_packed_base_weights(blk.mlp)
    assert blk.mlp.gate_proj.base_layer.weight.shape == (128, 64) and blk.mlp.down_proj.base_layer.weight.shape == (
        64,
        128,
    )
    assert _run(blk.mlp, _A_GU, mlp_p, x) is not None and blk.mlp.gate_proj.base_layer.weight.numel() == 0
    assert (
        all(t.numel() > 0 for t in dict(saveable_items(pm)).values()) and pl.restore_all_packed_base_weights(pm) == 0
    )
    assert _run(blk.mlp, _A_GU, mlp_p, x) is not None and blk.mlp.gate_proj.base_layer.weight.numel() == 0
    assert all(
        p.numel() > 0 for p in dict(_dense_params(pm, {})).values()
    ) and blk.mlp.gate_proj.base_layer.weight.shape == (128, 64)


def test_fp8_eligibility_fsdp_inference_mode_scaled_mm_and_dense_unshare_guards(tmp_path, monkeypatch):
    torch.manual_seed(41)
    # 1. fp32 & odd dims fall back to dense; SM<9.0 vs SM120.
    m32 = _build_peft(dtype=FP32, seed=41).base_model.model.mlp
    assert type(_res(m32, _A_GU, (m32.gate_proj, m32.up_proj), torch.randn(1, 4, 64))[0]) is torch.Tensor
    modd = _build_peft(hidden=20, inter=36, seed=42).base_model.model.mlp
    assert (
        type(_res(modd, _A_GU, (modd.gate_proj, modd.up_proj), torch.randn(1, 4, 20, dtype=BF16))[0]) is torch.Tensor
    )
    for cap, exp in (((8, 9), False), ((12, 0), True)):
        fl._capability_cache.clear()
        with patch.object(torch.cuda, "get_device_capability", return_value=cap):
            assert fl.supports_frozen_fp8_device(torch.device("cuda:0")) is exp
    fl._capability_cache.clear()

    # 2. Bias, FSDP2 MRO, DTensor subclass, FSDP_WRAPPED_ATTR ancestor stamping refused.
    x = torch.randn(1, 4, 64, dtype=BF16)
    o_b = nn.Module()
    o_b.lin = nn.Linear(64, 64, bias=True, dtype=BF16)
    o_b.lin.weight.requires_grad_(False)
    o_b.lin.bias.requires_grad_(False)
    assert _res(o_b, "_p", (o_b.lin,), x) is None

    fsdp_o = copy.deepcopy(m32).to(BF16)
    fsdp_o.__class__ = type("FSDPMlp", (FSDPModule, type(fsdp_o)), {})
    assert _res(fsdp_o, "_p", (fsdp_o.gate_proj, fsdp_o.up_proj), x) is None

    class _FakeDT(torch.Tensor):
        pass

    sub_o = nn.Module()
    sub_o.lin = nn.Linear(64, 64, bias=False, dtype=BF16)
    sub_o.lin.weight = nn.Parameter(
        torch.Tensor._make_subclass(_FakeDT, torch.randn(64, 64, dtype=BF16)), requires_grad=False
    )
    assert _res(sub_o, "_p", (sub_o.lin,), x) is None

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

    # 3. lora_bias=True + multi-adapter mixed dtype via extra_deltas on FP8 base.
    pb = _build_peft(lora_bias=True, seed=45)
    pb.add_adapter("a32", LoraConfig(r=4, lora_alpha=8, target_modules=r"mlp\.(gate_proj|up_proj|down_proj)"))
    with torch.no_grad():
        for n, p in pb.named_parameters():
            if "a32" in n:
                p.data = p.data.normal_(std=0.05).to(FP32)
    mb = pb.base_model.model.mlp
    for pr in (mb.gate_proj, mb.up_proj):
        pr.set_adapter(["default", "a32"])
    rmb = copy.deepcopy(mb)
    out_b = _run(mb, _A_GU, (mb.gate_proj, mb.up_proj), x)
    assert isinstance(mb._halo_packed_gate_up_w, pl.FrozenQuantizedPackedBase) and pl.packed_storage_ptrs(mb) == set()
    assert fro_rel_err(out_b, torch.cat([rmb.gate_proj(x), rmb.up_proj(x)], dim=-1)) < 0.04

    # 4. _scaled_mm_rowwise: SM90 native fp16 vs SM100/120 bf16 cast.
    seen_dt: list[torch.dtype] = []

    def _fake_smm(a, b, *, scale_a, scale_b, out_dtype, use_fast_accum):
        seen_dt.append(out_dtype)
        return torch.zeros((a.shape[0], b.shape[1]), dtype=out_dtype)

    monkeypatch.setattr(torch, "_scaled_mm", _fake_smm)
    a8, b8 = torch.zeros((4, 16), dtype=torch.float8_e4m3fn), torch.zeros((16, 8), dtype=torch.float8_e4m3fn)
    sa, sb = torch.ones((4, 1)), torch.ones((1, 8))
    for cap, req_dt, mm_dt in (
        ((9, 0), FP16, FP16),
        ((10, 0), FP16, BF16),
        ((12, 0), FP16, BF16),
        ((9, 0), BF16, BF16),
    ):
        monkeypatch.setattr(fl, "_device_capability", lambda _d, c=cap: c)
        assert fl._scaled_mm_rowwise(a8, b8, sa, sb, req_dt).dtype == req_dt and seen_dt[-1] == mm_dt

    # 5. Dense cache invalidation unshares remaining siblings for safetensors.
    blk = _TinyBlock().to(BF16)
    for p in blk.parameters():
        p.requires_grad_(False)
    attn = blk.self_attn
    projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
    assert _run(attn, _A_QK, projs, x, "off") is not None
    stale = attn._halo_packed_qkvg_w.untyped_storage().data_ptr()
    attn.gate_proj.weight = nn.Parameter(torch.randn(128, 64, dtype=BF16)[64:], requires_grad=False)
    assert _res(attn, _A_QK, projs, x, "off") is None and not hasattr(attn, _A_QK)
    rem = [p.weight.untyped_storage().data_ptr() for p in (attn.q_proj, attn.k_proj, attn.v_proj)]
    assert len(set(rem)) == 3 and stale not in rem
    attn.gate_proj.weight = nn.Parameter(attn.gate_proj.weight.data.clone(), requires_grad=False)
    st_save_model(attn, str(tmp_path / "attn.safetensors"))
    assert _run(attn, _A_QK, projs, x, "off") is not None
    fresh = torch.randn(64, 64, dtype=BF16)
    attn.gate_proj.weight = nn.Parameter(fresh.clone(), requires_grad=False)
    assert _res(attn, _A_QK, projs, x, "off") is not None and torch.equal(attn.gate_proj.weight.data, fresh)


@pytest.mark.parametrize("fp8_mode", ["off", "fp8_bwd"], ids=["dense", "fp8_bwd"])
def test_inference_mode_packing_then_training_backward_succeeds(fp8_mode):
    blk = _build_peft(seed=85).base_model.model
    projs = (blk.mlp.gate_proj, blk.mlp.up_proj)
    with torch.inference_mode():
        assert _run(blk.mlp, _A_GU, projs, torch.randn(1, 4, 64, dtype=BF16), fp8_mode) is not None
    assert not blk.mlp.gate_proj.base_layer.weight.is_inference()
    cache = blk.mlp._halo_packed_gate_up_w
    assert not (cache.is_inference() if fp8_mode == "off" else cache.weight.w_fp8.is_inference())
    xt = torch.randn(2, 5, 64, dtype=BF16, requires_grad=True)
    _run(blk.mlp, _A_GU, projs, xt, fp8_mode).float().square().mean().backward()
    assert xt.grad is not None and torch.isfinite(xt.grad).all() and xt.grad.norm() > 0
    assert blk.mlp.gate_proj.lora_A["default"].weight.grad is not None

    with torch.inference_mode():
        inf_lin = nn.Linear(64, 64, bias=False, dtype=BF16)
        inf_lin.weight.requires_grad_(False)
    ow = nn.Module()
    ow.proj = inf_lin
    assert (
        inf_lin.weight.is_inference()
        and _res(ow, "_p", (inf_lin,), torch.randn(1, 4, 64, dtype=BF16), fp8_mode) is None
    )


def test_fused_lora_autograd_p0_gradcheck_layer0_and_edge_shapes():
    torch.manual_seed(53)
    x = torch.empty_strided((2, 3, 8), (48, 16, 1), dtype=FP64)
    x.copy_(torch.randn(2, 6, 8, dtype=FP64)[:, ::2, :])
    x.requires_grad_(True)
    wp = torch.randn(14, 8, dtype=FP64)
    wa0, wb0 = torch.randn(2, 8, dtype=FP64, requires_grad=True), torch.randn(6, 2, dtype=FP64, requires_grad=True)
    wa1, wb1 = torch.randn(3, 8, dtype=FP64, requires_grad=True), torch.randn(8, 3, dtype=FP64, requires_grad=True)
    specs = ((0, 6, 2.0), (6, 8, 0.5))
    ref = torch.nn.functional.linear(x, wp) + torch.cat(
        [2.0 * ((x @ wa0.t()) @ wb0.t()), 0.5 * ((x @ wa1.t()) @ wb1.t())], dim=-1
    )
    _close(fl.PackedLinearWithFusedLoRA.apply(x, wp, specs, 0.0, wa0, wb0, wa1, wb1), ref, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(
        lambda x_, a0_, b0_, a1_, b1_: fl.PackedLinearWithFusedLoRA.apply(x_, wp, specs, 0.0, a0_, b0_, a1_, b1_),
        (x, wa0, wb0, wa1, wb1),
    )

    xf = torch.randn(2, 4, 8, dtype=FP64)
    for flags in ((True, True, True, True), (True, False, False, True), (False, True, False, False)):
        ws = [t.detach().clone().requires_grad_(rg) for t, rg in zip((wa0, wb0, wa1, wb1), flags, strict=True)]
        rws = [t.detach().clone().requires_grad_(rg) for t, rg in zip((wa0, wb0, wa1, wb1), flags, strict=True)]
        cot = torch.randn(2, 4, 14, dtype=FP64)
        fl.PackedLinearWithFusedLoRA.apply(xf, wp, specs, 0.0, *ws).backward(cot)
        yref = torch.nn.functional.linear(xf, wp) + torch.cat(
            [2.0 * ((xf @ rws[0].t()) @ rws[1].t()), 0.5 * ((xf @ rws[2].t()) @ rws[3].t())], dim=-1
        )
        yref.backward(cot)
        assert xf.grad is None
        for g, r in zip(ws, rws, strict=True):
            assert torch.allclose(g.grad, r.grad, atol=1e-12, rtol=1e-12) if r.requires_grad else g.grad is None

    fp8_w = fl.FrozenFP8Weight.from_tensor(torch.randn(64, 32, dtype=BF16) * 0.1)
    wab, wbb = torch.randn(8, 32, dtype=BF16, requires_grad=True), torch.randn(64, 8, dtype=BF16, requires_grad=True)
    x1 = torch.randn(32, dtype=BF16, requires_grad=True)
    fl.FrozenFP8LinearWithFusedLoRA.apply(x1, fp8_w, "fp8_bwd", ((0, 64, 1.5),), 0.0, wab, wbb).sum().backward()
    assert x1.grad.shape == (32,) and wab.grad.shape == (8, 32) and wbb.grad.shape == (64, 8)
    wab.grad = wbb.grad = None
    fl.FrozenFP8LinearWithFusedLoRA.apply(
        torch.empty(2, 0, 32, dtype=BF16, requires_grad=True), fp8_w, "fp8_bwd", ((0, 64, 1.5),), 0.0, wab, wbb
    ).sum().backward()
    assert torch.equal(wab.grad, torch.zeros_like(wab)) and torch.equal(wbb.grad, torch.zeros_like(wbb))
    with pytest.raises(ValueError, match="Fused LoRA dropout"):
        fl.FrozenFP8LinearWithFusedLoRA.apply(x1.detach(), fp8_w, "fp8_bwd", ((0, 64, 1.5),), 0.05, wab, wbb)


def test_fused_philox_lora_and_x_source_under_triton_interpreter():
    _run_interpret("""
import copy, torch, torch.nn as nn
from unittest.mock import patch
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from halo.kernels import frozen_lora_linear as fl
from halo.models import packed_lora as pl

def _mk(p=0.05, bias=False, r=16, dt=torch.float32, seed=7, cast=True):
    torch.manual_seed(seed); b = nn.Module(); b.mlp, b.self_attn = nn.Module(), nn.Module()
    for n, i, o in (("gate_proj", 64, 96), ("up_proj", 64, 96), ("down_proj", 96, 64)): setattr(b.mlp, n, nn.Linear(i, o, bias=False))
    for n, i, o in (("q_proj", 64, 64), ("k_proj", 64, 32), ("v_proj", 64, 32), ("gate_proj", 64, 64)): setattr(b.self_attn, n, nn.Linear(i, o, bias=False))
    b = b.to(dt)
    for par in b.parameters(): par.requires_grad_(False)
    m = get_peft_model(b, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=p, lora_bias=bias, target_modules=r"(self_attn\\.(q_proj|k_proj|v_proj)|mlp\\.(gate_proj|up_proj|down_proj))")).train()
    if cast: m = m.to(dt)
    with torch.no_grad():
        for n, par in m.named_parameters():
            if "lora_B" in n: par.normal_(std=0.05)
    return m

def _r(o, a, ps, x, mode): return pl.run_packed_projection(o, a, ps, x, require_cuda=False, fp8_mode=mode)
def _g(m): return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

for use_fp8, dt, mode in ((False, torch.float32, "off"), (True, torch.bfloat16, "fp8_bwd")):
    tcls, fcls = (fl.FrozenFP8LinearWithFusedLoRA, fl.FrozenFP8LinearWithLoRA) if use_fp8 else (fl.PackedLinearWithFusedLoRA, fl.PackedLinearWithLoRA)
    for pd in (0.0, 0.05):
        attn = _mk(pd, dt=dt, seed=11).base_model.model.self_attn; ps = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
        x, cot = torch.randn(2, 8, 64, dtype=dt, requires_grad=True), torch.randn(2, 8, sum(p.out_features for p in ps), dtype=dt)
        cnts = {k: [] for k in ("fused", "fb", "fwd", "dwa", "dx")}
        of, ofb, otf, otd, otx = tcls.apply, fcls.apply, fl.fused_dropout_lora_a_fwd, fl.fused_dropout_lora_a_dwa, fl.fused_add_dropout_lora_a_dx_
        with (patch.object(tcls, "apply", side_effect=lambda *a, **kw: cnts["fused"].append(1) or of(*a, **kw)),
              patch.object(fcls, "apply", side_effect=lambda *a, **kw: cnts["fb"].append(1) or ofb(*a, **kw)),
              patch.object(fl, "fused_dropout_lora_a_fwd", side_effect=lambda *a, **kw: cnts["fwd"].append(1) or otf(*a, **kw)),
              patch.object(fl, "fused_dropout_lora_a_dwa", side_effect=lambda *a, **kw: cnts["dwa"].append(1) or otd(*a, **kw)),
              patch.object(fl, "fused_add_dropout_lora_a_dx_", side_effect=lambda *a, **kw: cnts["dx"].append(1) or otx(*a, **kw))):
            torch.manual_seed(99); o1 = _r(attn, "_halo_packed_qkvg_w", ps, x, mode); o1.backward(cot); g1, dx1 = _g(attn), x.grad.clone()
            assert len(cnts["fused"]) == 1 and not cnts["fb"] and len(cnts["dx"]) == 1 and ((not cnts["fwd"] and not cnts["dwa"]) if pd == 0.0 else (len(cnts["fwd"]) == 1 and len(cnts["dwa"]) == 1))
            attn.zero_grad(set_to_none=True); x.grad = None; torch.manual_seed(99); o2 = _r(attn, "_halo_packed_qkvg_w", ps, x, mode); o2.backward(cot)
            assert torch.equal(o1, o2) and torch.equal(dx1, x.grad) and all(torch.equal(v, _g(attn)[k]) for k, v in g1.items())
            if not use_fp8 and pd == 0.0:
                ra = copy.deepcopy(attn); ra.zero_grad(set_to_none=True); rx = x.detach().clone().requires_grad_(True)
                ro = torch.cat([ra.q_proj(rx), ra.k_proj(rx), ra.v_proj(rx), ra.gate_proj(rx)], dim=-1); ro.backward(cot)
                torch.testing.assert_close(o1, ro, atol=1e-4, rtol=1e-4); torch.testing.assert_close(dx1, rx.grad, atol=1e-4, rtol=1e-4)
            attn.eval()
            with torch.no_grad():
                torch.manual_seed(1); e1 = _r(attn, "_halo_packed_qkvg_w", ps, x.detach(), mode)
                torch.manual_seed(2); e2 = _r(attn, "_halo_packed_qkvg_w", ps, x.detach(), mode)
            assert torch.equal(e1, e2); attn.train(); attn.zero_grad(set_to_none=True); xfr = x.detach().clone(); torch.manual_seed(99)
            ofr = _r(attn, "_halo_packed_qkvg_w", ps, xfr, mode); ofr.backward(cot)
            assert xfr.grad is None and torch.equal(ofr, o1) and all(torch.equal(_g(attn)[k], v) for k, v in g1.items())
    for reent in (False, True):
        mlp = _mk(0.05, dt=dt, seed=29).base_model.model.mlp; ps, xb, cot = (mlp.gate_proj, mlp.up_proj), torch.randn(2, 8, 64, dtype=dt), torch.randn(2, 8, 192, dtype=dt)
        with torch.no_grad(): pl.resolve_packable_projections(mlp, "_halo_packed_gate_up_w", ps, xb, require_cuda=False, fp8_mode=mode)
        xr = xb.clone().requires_grad_(True); torch.manual_seed(555); yr = _r(mlp, "_halo_packed_gate_up_w", ps, xr, mode); yr.backward(cot)
        rdx, rgs = xr.grad.clone(), _g(mlp); mlp.zero_grad(set_to_none=True); xc = xb.clone().requires_grad_(True); torch.manual_seed(555)
        yc = checkpoint(lambda i: _r(mlp, "_halo_packed_gate_up_w", ps, i, mode), xc, use_reentrant=reent, preserve_rng_state=True); yc.backward(cot)
        assert torch.equal(yc, yr) and torch.equal(xc.grad, rdx) and all(torch.equal(_g(mlp)[k], v) for k, v in rgs.items())

mlp_ac = _mk(0.05, dt=torch.bfloat16, seed=27, cast=False).base_model.model.mlp
xac, cac, ac_hit, orig_ac = torch.randn(2, 8, 64, dtype=torch.bfloat16, requires_grad=True), torch.randn(2, 8, 192, dtype=torch.bfloat16), [], fl.FrozenFP8LinearWithFusedLoRA.apply
with patch.object(fl.FrozenFP8LinearWithFusedLoRA, "apply", side_effect=lambda *a, **kw: ac_hit.append(1) or orig_ac(*a, **kw)), torch.amp.autocast("cpu", dtype=torch.bfloat16):
    oac = _r(mlp_ac, "_halo_packed_gate_up_w", (mlp_ac.gate_proj, mlp_ac.up_proj), xac, "fp8_bwd"); oac.backward(cac)
assert len(ac_hit) == 1 and oac.dtype == xac.grad.dtype == torch.bfloat16 and mlp_ac.gate_proj.lora_A["default"].weight.grad.dtype == torch.float32

p4 = _mk(0.05, seed=31); p4.add_adapter("second", LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=r"mlp\\.(gate_proj|up_proj)"))
m4 = p4.base_model.model.mlp
for pr in (m4.gate_proj, m4.up_proj): pr.set_adapter(["default", "second"])
x4, f4, orig4 = torch.randn(2, 4, 64, requires_grad=True), [], fl.PackedLinearWithFusedLoRA.apply
with patch.object(fl.PackedLinearWithFusedLoRA, "apply", side_effect=lambda *a, **kw: f4.append(len(a[2])) or orig4(*a, **kw)):
    o4 = _r(m4, "_halo_packed_gate_up_w", (m4.gate_proj, m4.up_proj), x4, "off")
o4.sum().backward(); assert f4 == [3] and o4.shape == (2, 4, 192) and torch.isfinite(x4.grad).all()
for make_m in (lambda: (m := _mk(0.05, seed=33).base_model.model.mlp, setattr(m.up_proj.lora_dropout, "default", nn.Dropout(0.1)), m)[2], lambda: _mk(0.0, bias=True, seed=35).base_model.model.mlp, lambda: _mk(0.05, r=132, seed=39).base_model.model.mlp):
    mm, hits = make_m(), []
    with patch.object(fl.PackedLinearWithFusedLoRA, "apply", side_effect=lambda *a, **kw: hits.append(1)):
        assert _r(mm, "_halo_packed_gate_up_w", (mm.gate_proj, mm.up_proj), x4.detach(), "off").shape == (2, 4, 192) and not hits
mhk, hhits = _mk(0.05, seed=37).base_model.model.mlp, []
hd = mhk.gate_proj.lora_dropout["default"].register_forward_hook(lambda *_a: hhits.append(1))
try: _r(mhk, "_halo_packed_gate_up_w", (mhk.gate_proj, mhk.up_proj), x4.detach(), "off")
finally: hd.remove()
assert len(hhits) == 1

torch.manual_seed(17); m_n, k_n, n_out, rk = 19, 64, 64, 16; w_base = torch.randn(n_out, k_n) * 0.1
fp8_w, specs = fl.FrozenFP8Weight.from_tensor(w_base.half()), ((0, 32, 2.0), (32, 32, 0.5))
h32, wn, gu32, a32, qkvg32 = torch.randn(m_n, k_n) * 0.5, torch.randn(k_n) * 0.2, torch.randn(m_n, 2 * k_n) * 0.5, torch.randn(m_n, k_n) * 0.5, torch.randn(m_n, 2 * k_n + 16) * 0.5
for use_fp8, dt, tol in ((False, torch.float32, 1e-4), (True, torch.float16, 2e-2)):
    hd, gud, ad, gd = h32.to(dt), gu32.to(dt), a32.to(dt), qkvg32.to(dt)[:, k_n + 16 :]; rstd = torch.rsqrt(hd.float().pow(2).mean(dim=-1) + 1e-5)
    cases = ((((hd.float() * rstd[:, None]) * (1.0 + wn[None, :])).to(dt), (1, hd, wn, rstd)), ((gud[:, :k_n].float() * torch.sigmoid(gud[:, :k_n].float()) * gud[:, k_n:].float()).to(dt), (2, gud)), ((ad.float() * torch.sigmoid(gd.float())).to(dt), (3, ad, gd)))
    ws_base, cot = tuple(torch.randn(sh, dtype=dt) * 0.1 for sh in ((rk, k_n), (32, rk), (rk, k_n), (32, rk))), torch.randn(m_n, n_out, dtype=dt)
    for xv, xsrc in cases:
        for p in (0.0, 0.05):
            def run1(src):
                xi, ws = xv.clone().requires_grad_(True), [t.clone().requires_grad_(True) for t in ws_base]; torch.manual_seed(321)
                tail = (*ws, src) if src is not None else tuple(ws)
                out = fl.FrozenFP8LinearWithFusedLoRA.apply(xi, fp8_w, "fp8_bwd", specs, p, *tail) if use_fp8 else fl.PackedLinearWithFusedLoRA.apply(xi, w_base, specs, p, *tail)
                ptrs = {t.data_ptr() for t in out.grad_fn.saved_tensors}; out.backward(cot)
                return out, xi.data_ptr() in ptrs, xi.grad, [w.grad for w in ws]
            or_, sr, dxr, gr = run1(None); os_, ss, dxs, gs = run1(xsrc)
            assert sr and not ss and torch.equal(os_, or_) and torch.equal(dxs, dxr)
            for a, b in zip(gs, gr, strict=True): torch.testing.assert_close(a, b, atol=tol, rtol=tol)
rstd32 = torch.rsqrt(h32.pow(2).mean(dim=-1) + 1e-5); xi, wb_t = ((h32 * rstd32[:, None]) * (1.0 + wn[None, :])).requires_grad_(True), torch.randn(64, rk, requires_grad=True)
o_fr = fl.PackedLinearWithFusedLoRA.apply(xi, w_base, ((0, 64, 1.0),), 0.05, torch.randn(rk, k_n), wb_t, (1, h32, wn, rstd32))
assert {xi.data_ptr(), h32.data_ptr()}.isdisjoint({t.data_ptr() for t in o_fr.grad_fn.saved_tensors})
wa_t = torch.randn(rk, k_n, requires_grad=True); o_bad = fl.PackedLinearWithFusedLoRA.apply(xi, w_base, ((0, 64, 1.0),), 0.05, wa_t, wb_t, (2, h32))
assert xi.data_ptr() in {t.data_ptr() for t in o_bad.grad_fn.saved_tensors}; o_bad.sum().backward(); assert wa_t.grad is not None
""")


@pytest.mark.parametrize(("fp8_mode", "nvfp4_mode"), [("fp8_bwd", "off"), ("off", "mlp"), ("off", "all")])
def test_warmup_geometry_and_fp8_col_cache_lifecycle(monkeypatch, fp8_mode, nvfp4_mode):
    def _mark_cuda(m: nn.Module):
        for mod in m.modules():
            if type(mod) is nn.Linear:
                mod.weight.__class__ = _FakeCudaParam

    pm, cap = _build_peft(lora_dropout=0.05, seed=61), []
    ldl.warm_lora_dropout_kernels(pm)
    _mark_cuda(pm)
    monkeypatch.setattr(ldl, "_HAS_TRITON", True)
    monkeypatch.setattr(ldl, "_is_plain_tensor", lambda _t: True)
    monkeypatch.setattr(ldl, "warm_lora_dropout_linear", lambda d, dt, **kw: cap.append({"dtype": dt, **kw}))
    with patch.object(torch.cuda, "is_available", return_value=True):
        ldl.warm_lora_dropout_kernels(pm)
    c0 = cap[0]
    assert c0["dtype"] == BF16 and c0["branch_counts"] == (1, 2, 3) and c0["ranks"] == (8,)
    assert c0["dropout_modes"] == (False, True) and c0["k_values"] == (64,)
    cap.clear()
    base = _TinyBlock().to(BF16)
    _mark_cuda(base)
    with patch.object(torch.cuda, "is_available", return_value=True):
        ldl.warm_lora_dropout_kernels(base)
    assert cap[0]["ranks"] == (8, 16, 32, 64) and cap[0]["dropout_modes"] == (False, True)

    b2, wcols = _TinyBlock(64, 128, 128, 64).to(BF16), []
    _mark_cuda(b2)

    def _fake_q(x, **_kw):
        wcols.append(int(x.shape[1]))
        return torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.ones((x.shape[0], 1))

    monkeypatch.setattr(fl, "_HAS_TRITON", True)
    monkeypatch.setattr(fl, "supports_frozen_fp8_device", lambda _d: True)
    monkeypatch.setattr(fl, "quantize_rowwise_fp8", _fake_q)
    monkeypatch.setattr(fl, "scale_and_quantize_rowwise_fp8", lambda dy, _w: (dy, torch.ones((dy.shape[0], 1))))
    monkeypatch.setattr(fl, "dequantize_rowwise_fp8", lambda w, _s, dt: w.to(dt))
    monkeypatch.setattr(fl, "transpose_fp8_col_major", lambda w: w)
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        env_mod.env_pinned("HALO_FROZEN_FP8_BASE", fp8_mode),
        env_mod.env_pinned("HALO_FROZEN_NVFP4_BASE", nvfp4_mode),
    ):
        fl.warm_frozen_fp8_kernels(b2)
    seen_cfg = {fl._row_quant_launch_config(c)[:2] for c in wcols}
    assert {(256, True), (512, True), (fl._LOOP_BLOCK_COLS, False)} <= seen_cfg
    monkeypatch.undo()

    torch.manual_seed(71)
    fw = fl.FrozenFP8Weight.from_tensor(torch.randn(64, 48, dtype=BF16) * 0.2)
    b0, g2d = fw.nbytes, torch.randn(10, 64, dtype=BF16)
    dx_u = fl.fp8_rowwise_backward_dx(g2d, fw, "fp8_bwd")
    assert fw.cache_col_major() == 64 * 48 and fw.nbytes == b0 + 64 * 48
    assert fw.w_col_cache.stride() == (1, 64) and fw.cache_col_major() == 0
    with patch.object(fl, "transpose_fp8_col_major", side_effect=AssertionError("should use cache")):
        assert torch.equal(fl.fp8_rowwise_backward_dx(g2d, fw, "fp8_bwd"), dx_u)
    fw.clear_col_major_cache()
    assert fw.w_col_cache is None and fw.nbytes == b0

    pm2 = _build_peft(seed=73)
    blk, x, xd = pm2.base_model.model, torch.randn(1, 4, 64, dtype=BF16), torch.randn(1, 4, 128, dtype=BF16)
    _run(blk.mlp, _A_GU, (blk.mlp.gate_proj, blk.mlp.up_proj), x, "fp8_bwd")
    _run(blk.mlp, _A_DN, (blk.mlp.down_proj,), xd, "bf16_bwd")
    _run(blk.self_attn, _A_O, (blk.self_attn.o_proj,), x, "fp8_bwd")
    pfx = "base_model.model."
    exp_all = [f"{pfx}mlp.{_A_DN}", f"{pfx}mlp.{_A_GU}", f"{pfx}self_attn.{_A_O}"]
    assert [k for k, _ in pl.iter_frozen_fp8_weights(pm2)] == exp_all
    fp8_e = list(pl.iter_frozen_fp8_weights(pm2, mode="fp8_bwd"))
    assert [k for k, _ in fp8_e] == [f"{pfx}mlp.{_A_GU}", f"{pfx}self_attn.{_A_O}"]
    assert all(fwi.cache_col_major() > 0 for _, fwi in fp8_e)
    _res(blk.mlp, _A_GU, (blk.mlp.gate_proj, blk.mlp.up_proj), x, "bf16_bwd")
    assert blk.mlp._halo_packed_gate_up_w.weight.w_col_cache is None
    o_fw = blk.self_attn._halo_packed_o_w.weight
    pl.restore_packed_base_weights(blk.self_attn)
    assert o_fw.w_col_cache is None and all(k != f"{pfx}self_attn.{_A_O}" for k, _ in pl.iter_frozen_fp8_weights(pm2))
    blk.mlp._halo_packed_gate_up_w.weight.cache_col_major()
    pm2.to(dtype=FP32)
    assert list(pl.iter_frozen_fp8_weights(pm2)) == []


@pytest.mark.parametrize("lora_dropout", [0.0, 0.05], ids=["p0", "p0.05"])
def test_four_branch_all_linear_lora_chunks_fused_groups(lora_dropout):
    pat = r"self_attn\.(q_proj|k_proj|v_proj|gate_proj)"
    attn = _build_peft(lora_dropout=lora_dropout, seed=86, pattern=pat).to(BF16).base_model.model.self_attn
    projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
    x = torch.randn(2, 5, 64, dtype=BF16, requires_grad=True)
    overflow, fused_b, orig_fa = [], [], pl.PackedLinearWithFusedLoRA.apply

    def _ov(x2, ws, **kw):
        overflow.append(len(ws))
        return tuple(torch.nn.functional.linear(x2, w) for w in ws)

    def _fa(xi, pw, sp, p, *w):
        fused_b.append(len(sp))
        return orig_fa(xi, pw, sp, 0.0 if p > 0.0 else p, *w)

    with (
        patch.object(pl, "supports_fused_lora_dropout_linear", return_value=True),
        patch.object(pl, "fused_dropout_lora_a_group", side_effect=_ov),
        patch.object(pl.PackedLinearWithLoRA, "apply", side_effect=AssertionError("must not fall back")),
        patch.object(pl.PackedLinearWithFusedLoRA, "apply", side_effect=_fa),
    ):
        _run(attn, _A_QK, projs, x, "off").float().square().mean().backward()
    assert fused_b == [3] and overflow == ([1] if lora_dropout > 0.0 else [])
    assert torch.isfinite(x.grad).all() and x.grad.norm() > 0
    assert all(
        pr.lora_A["default"].weight.grad.norm() > 0 and pr.lora_B["default"].weight.grad.norm() > 0 for pr in projs
    )


def test_fp8_nvfp4_bwd_cache_and_scaled_mm_epilogue(monkeypatch):
    torch.manual_seed(97)
    w = torch.randn(256, 128, dtype=BF16) * 0.2
    dy = torch.randn(16, 256, dtype=BF16)
    fw = fl.FrozenFP8Weight.from_tensor(w)
    b0 = fw.nbytes
    monkeypatch.setattr(fl, "supports_frozen_nvfp4_device", lambda _d: True)
    with env_mod.env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        assert fw.uses_nvfp4_bwd_cache
        expected_bytes = fl.nvfp4_quantized_nbytes(128, 256)
        assert fw.col_cache_bytes == expected_bytes
        assert fw.cache_col_major() == expected_bytes
        assert fw.w_nvfp4_bwd_cache is not None and fw.w_col_cache is None and fw.nbytes == b0 + expected_bytes
        assert fw.cache_col_major() == 0 and fw.col_cache_bytes == 0
        with patch.object(fl, "transpose_fp8_col_major", side_effect=AssertionError("must use NVFP4 bwd cache")):
            dx = fl.fp8_rowwise_backward_dx(dy, fw, "fp8_bwd")
        assert fro_rel_err(dx, dy @ w) < 0.16
        fw.clear_col_major_cache()
        assert fw.w_nvfp4_bwd_cache is None and fw.nbytes == b0
    with env_mod.env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "0"):
        assert not fw.uses_nvfp4_bwd_cache
        assert fw.cache_col_major() == 256 * 128 and fw.w_col_cache is not None and fw.w_nvfp4_bwd_cache is None
        fw.clear_col_major_cache()

    a, b = torch.randn(16, 12, dtype=BF16), torch.randn(12, 8, dtype=BF16)
    for sc in (0.0, 1.0, 2.5):
        _close(fl._scaled_mm_2d(a, b, sc), (a @ b) * sc, atol=1e-2, rtol=1e-2)
    assert torch.equal(
        fl._scaled_mm_2d(torch.empty(4, 0, dtype=BF16), torch.empty(0, 6, dtype=BF16), 2.0),
        torch.zeros(4, 6, dtype=BF16),
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
