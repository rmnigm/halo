"""Frozen FP8 quantization, PEFT packing, dispatch guards and weight restoration."""

from copy import deepcopy
from functools import partial
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file, save_model
from torch import nn
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy

from halo.checkpoint.parallel.writing import saveable_items
from halo.distributed import fsdp
from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as fl
from halo.models import packed_lora as pl
from halo.trainers.grpo.rollout.weight_push import _dense_params
from tests.common.muse_glimmer_fixtures import check_packed, gate_up, muse_lora, qkvg
from tests.common.numerics import fro_rel_err
from tests.common.triton_inspection import assert_bytes, compile_ptx

BF16, FP16, FP8 = torch.bfloat16, torch.float16, torch.float8_e4m3fn
_GU, _DN, _QK, _O = "_halo_packed_gate_up_w", "_halo_packed_down_w", "_halo_packed_qkvg_w", "_halo_packed_o_w"
_rand = partial(torch.randn, dtype=BF16)
_res = partial(pl.resolve_packable_projections, require_cuda=False, use_fp8=True)
_run = partial(pl.run_packed_projection, require_cuda=False, use_fp8=True)


def _block(h=64, q=64):
    linear = partial(nn.Linear, bias=False)
    m, a = nn.Module(), nn.Module()
    m.mlp = nn.ModuleDict({"gate_proj": linear(h, 2 * h), "up_proj": linear(h, 2 * h), "down_proj": linear(2 * h, h)})
    a.q_proj, a.k_proj, a.v_proj, a.gate_proj = (linear(h, d) for d in (q, q // 2, q // 2, q))
    a.o_proj, m.self_attn = linear(q, h), a
    return m.to(BF16).requires_grad_(False)


def _peft(seed=17, h=64, p=0.0, targets=r"self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj"):
    torch.manual_seed(seed)
    return muse_lora(_block(h, h), p, alpha=16, rank=8, targets=targets)


def _base_bytes(model):
    weights = (w.untyped_storage() for n, w in model.named_parameters() if "lora_" not in n)
    packed = (getattr(m, k) for m in model.modules() for k in getattr(m, "_halo_packed_cache_attrs", ()))
    return sum({w.data_ptr(): w.nbytes() for w in weights}.values()) + sum(c.weight.nbytes for c in packed)


def test_fp8_quantization_buffers_and_lazy_scales():
    torch.manual_seed(3)
    w = _rand(48, 64) * 1.5
    w[7].zero_()
    q, s = fl.quantize_rowwise_fp8(w)
    assert s[7, 0].item() == pytest.approx(fl.FP8_SCALE_EPS) and not q[7].float().count_nonzero()
    assert fro_rel_err(fl.dequantize_rowwise_fp8(q, s, BF16), w) < 0.03
    col = fl.transpose_fp8_col_major(q)
    assert col.stride() == (1, 48) and torch.equal(col.view(torch.uint8), q.view(torch.uint8))
    parts = _rand(32, 64), _rand(48, 64)
    fw, ref = fl.FrozenFP8Weight.from_slices(parts), fl.FrozenFP8Weight.from_tensor(torch.cat(parts))
    assert_bytes((fw.w_fp8, fw.w_scale), (ref.w_fp8, ref.w_scale))
    assert (before := fw.nbytes) == fw.w_fp8.nbytes + fw.w_scale.nbytes
    norm, median = fw.w_scale_norm, fw.s_median_1xK
    assert fw.nbytes == before + norm.nbytes + median.nbytes and fw.w_scale_norm is norm and fw.s_median_1xK is median
    med, dy = fw.w_scale.median(), _rand(16, 80)
    assert torch.equal(norm, fw.w_scale / med) and torch.equal(median, med.expand(1, 64))
    assert_bytes(fl.scale_and_quantize_rowwise_fp8(dy, norm), fl.quantize_rowwise_fp8(dy.float() * norm))
    x, q, s = _rand(4, 8), torch.empty(4, 8, dtype=FP8), torch.empty(4, 1)
    a, b = fl.quantize_rowwise_fp8(x, out_fp8=q, out_scale=s)
    assert a is q and b is s
    for name, t in (("out_fp8", q), ("out_scale", s)):
        for bad in (t[:-1], t.half(), t.to("meta"), t[:1].expand_as(t), t.clone().requires_grad_()):
            with pytest.raises(ValueError, match=name):
                fl.quantize_rowwise_fp8(x, **{name: bad})
    for buf in (x.view(FP8).flatten()[:32].view_as(q), q):
        with pytest.raises(ValueError, match="separate storage"):
            fl.quantize_rowwise_fp8(x, out_fp8=buf, out_scale=q.view(torch.float32).flatten()[:4, None])
    for single, block in ((True, 256), (False, 2048)):
        for fn, key, ws in (
            (fl._quantize_rowwise_fp8_kernel, "BLOCK_K", ()),
            (fl._scale_and_quantize_rowwise_fp8_kernel, "BLOCK_N", ("*fp32",)),
        ):
            ptrs = ("*bf16", *ws, "*fp8e4nv", "*fp32")
            assert "max.NaN" in compile_ptx(fn, 120, ptrs, {key: block, "SINGLE_PASS": single})


@pytest.mark.parametrize("dtype", [BF16, FP16])
def test_frozen_linear_gradients(dtype):
    torch.manual_seed(9)
    rand = partial(torch.randn, dtype=dtype, requires_grad=True)
    x, w = rand(2, 12, 64), rand(128, 64, requires_grad=False) * 0.1
    fw = fl.FrozenFP8Weight.from_tensor(w)
    pairs = tuple(t for n in (48, 80) for t in (rand(2, 12, 8), rand(n, 8) * 0.1))
    cot, results = rand(2, 12, 128, requires_grad=False), []
    for base in (w, fw):
        out = fl.FrozenLinearWithLoRA.apply(x, base, ((0, 48, 2.0), (48, 80, 0.5)), *pairs)
        assert out._base is None
        results.append(torch.autograd.grad(out, (x, *pairs), cot))
    (rx, *rw), (dx, *dw) = results
    assert fro_rel_err(dx, rx) < 0.05 and all(torch.equal(a, b) for a, b in zip(dw, rw, strict=True))
    a, b, apply = rand(8, 64), rand(128, 8), fl.FrozenLinearWithFusedLoRA.apply
    args = fw, ((0, 128, 1.5),), 0.0, a, b
    assert (out := apply(rand(2, 4, 64), *args))._base is None and out.shape == (2, 4, 128)
    x = rand(64)
    grads = torch.autograd.grad(apply(x, *args).sum(), (x, a, b))
    assert [g.shape for g in grads] == [(64,), (8, 64), (128, 8)]
    apply(rand(2, 0, 64), *args).sum().backward()
    assert not a.grad.count_nonzero() and not b.grad.count_nonzero()
    with pytest.raises(ValueError, match="Fused LoRA dropout"):
        apply(x.detach(), fw, args[1], 0.05, a, b)


def test_fp64_gradcheck():
    torch.manual_seed(53)
    rand = partial(torch.randn, dtype=torch.float64, requires_grad=True)
    x, w = rand(2, 3, 8), rand(14, 8, requires_grad=False)
    a, b, c, d = rand(2, 8), rand(6, 2), rand(3, 8), rand(8, 3)
    fn, args = fl.FrozenLinearWithFusedLoRA.apply, (x, w, ((0, 6, 2.0), (6, 8, 0.5)), 0.0, a, b, c, d)
    ref = x @ w.T + torch.cat((2 * ((x @ a.T) @ b.T), 0.5 * ((x @ c.T) @ d.T)), -1)
    torch.testing.assert_close(fn(*args), ref, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(fn, args)


@pytest.mark.parametrize("p", [0.0, 0.05])
def test_packed_memory_and_chunking(p):
    pm = _peft(23, 256, p)
    before, m, a = _base_bytes(pm), pm.base_model.model.mlp, pm.base_model.model.self_attn
    cases = (m, _GU, gate_up), (m, _DN, lambda t: (t.down_proj,)), (a, _QK, qkvg), (a, _O, lambda t: (t.o_proj,))
    for owner, key, select in cases:
        check_packed(owner, key, select, _rand(2, 10, select(owner)[0].in_features, requires_grad=True), fp8=True)
    assert _base_bytes(pm) < 0.56 * before
    attn = _peft(86, p=p, targets=r"self_attn\.(q|k|v|gate)_proj").to(BF16).base_model.model.self_attn
    cls, apply = fl.FrozenLinearWithFusedLoRA, fl.FrozenLinearWithFusedLoRA.apply
    with (
        patch.object(pl, "supports_fused_lora_dropout_linear", return_value=True),
        patch.object(pl, "fused_dropout_lora_a_group", side_effect=lambda x, ws, **_: (x @ ws[0].T,)) as extra,
        patch.object(fl.FrozenLinearWithLoRA, "apply", side_effect=AssertionError("fallback")),
        patch.object(cls, "apply", side_effect=lambda x, w, s, p, *a: apply(x, w, s, 0.0, *a)) as fused,
    ):
        x = _rand(2, 5, 64, requires_grad=True)
        _run(attn, _QK, qkvg(attn), x, use_fp8=False).float().square().mean().backward()
    assert fused.call_count == 1 and len(fused.call_args.args[2]) == 3
    assert [len(c.args[1]) for c in extra.call_args_list] == ([1] if p else [])


def test_lifecycle(tmp_path):
    pm = _peft(31)
    orig, mlp, x = deepcopy(pm.state_dict()), pm.base_model.model.mlp, _rand(2, 6, 64)
    assert _run(mlp, _GU, gate_up(mlp), x).shape == (2, 6, 256)
    assert _run(mlp, _DN, (mlp.down_proj,), _rand(2, 6, 128)).shape == x.shape
    sd, key = pm.state_dict(), "base_model.model.mlp.gate_proj.base_layer.weight"
    assert sd[key].shape == (128, 64) and fro_rel_err(sd[key], orig[key]) < 0.03
    save_file(sd, tmp_path / "fp8.safetensors")
    assert torch.equal(load_file(tmp_path / "fp8.safetensors")[key], sd[key])
    assert deepcopy(pm).merge_and_unload().mlp.gate_proj.weight.shape == (128, 64)
    assert not mlp.gate_proj.base_layer.weight.numel()
    moved = deepcopy(pm).float().base_model.model.mlp
    assert moved.down_proj.base_layer.weight.shape == (64, 128) and not hasattr(moved, _DN)
    loaded = deepcopy(pm)
    loaded.load_state_dict(orig)
    assert torch.equal(loaded.base_model.model.mlp.gate_proj.base_layer.weight, orig[key])
    train = deepcopy(pm).base_model.model.mlp
    train.gate_proj.base_layer.weight.requires_grad_(True)
    assert _res(train, _GU, gate_up(train), x) is None and train.gate_proj.base_layer.weight.shape == (128, 64)
    assert all(t.numel() for t in dict(saveable_items(pm)).values()) and pl.restore_all_packed_base_weights(pm) == 0
    assert _run(mlp, _GU, gate_up(mlp), x).shape == (2, 6, 256)
    assert all(t.numel() for t in dict(_dense_params(pm, {})).values())


@pytest.mark.parametrize("fp8", [False, True])
def test_inference_to_training_and_custom_forward(fp8):
    m, x = _peft(85).base_model.model.mlp, _rand(2, 6, 64)
    with torch.inference_mode():
        assert _run(m, _GU, gate_up(m), x, use_fp8=fp8).shape == (2, 6, 256)
    xt = _rand(2, 5, 64, requires_grad=True)
    _run(m, _GU, gate_up(m), xt, use_fp8=fp8).float().square().mean().backward()
    base, info = m.gate_proj.base_layer, _res(m, _GU, gate_up(m), x, use_fp8=fp8)
    assert xt.grad.norm() > 0 and (base.weight.numel() == 0) == fp8
    assert torch.equal(base(input=x), nn.functional.linear(x, base.state_dict()["weight"]))
    base.forward = lambda input: input + 1
    with pytest.raises(ValueError, match="custom projection"):
        pl.run_packed_projection(m, _GU, gate_up(m), x, packed_info=info)
    assert _res(m, _GU, gate_up(m), x, use_fp8=fp8) is None and base.weight.shape == (128, 64)
    assert torch.equal(base(input=x), x + 1)


def test_fsdp_and_sibling_invalidation(tmp_path):
    m = _peft(41).base_model.model.mlp
    m.__class__ = type("FSDPMlp", (FSDPModule, type(m)), {})
    x, fm = _rand(2, 6, 64), nn.Module()
    assert _res(m, _GU, gate_up(m), x) is None
    fm.layers = nn.ModuleList([_block()])
    with patch.object(fsdp, "fully_shard"):
        fsdp.apply_fsdp2_per_layer(fm, None, MixedPrecisionPolicy(), True, fsdp.IdentityParamSet(), layers_per_unit=1)
    assert getattr(fm.layers[0].mlp.gate_proj, pl.FSDP_WRAPPED_ATTR) and pl.is_fsdp_module(fm.layers[0].mlp)
    a = _block().self_attn
    assert _run(a, _QK, qkvg(a), x, use_fp8=False).shape == (2, 6, 192)
    a.gate_proj.weight = nn.Parameter(_rand(128, 64)[64:], requires_grad=False)
    assert _res(a, _QK, qkvg(a), x, use_fp8=False) is None
    a.gate_proj.weight = nn.Parameter(a.gate_proj.weight.detach().clone(), requires_grad=False)
    save_model(a, tmp_path / "attn.safetensors")


def test_warmup_and_backward_cache(monkeypatch):
    torch.manual_seed(5)
    block = _block(q=128)
    with (
        patch.object(torch.nn.Parameter, "is_cuda", True),
        patch.object(fl, "supports_frozen_fp8_device", return_value=True),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(fl, "quantize_rowwise_fp8", wraps=fl.quantize_rowwise_fp8) as quant,
        env_pinned("HALO_FROZEN_FP8_BASE", "1"),
    ):
        fl.warm_frozen_fp8_kernels(block)
    configs = [fl._row_quant_launch_config(c.args[0].shape[1])[:2] for c in quant.call_args_list]
    assert {(256, True), (512, True), (fl._LOOP_BLOCK_COLS, False)} <= set(configs)
    assert len(configs) == len(set(configs))
    w, dy = _rand(256, 128) * 0.2, _rand(16, 256)
    fw = fl.FrozenFP8Weight.from_tensor(w)
    before = fw.nbytes
    monkeypatch.setattr(fl, "supports_frozen_nvfp4_device", lambda _: True)
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        delta = fl.nvfp4_quantized_nbytes(128, 256)
        assert fw.uses_nvfp4_bwd_cache and fw.cache_col_major() == delta and fw.nbytes == before + delta
        with patch.object(fl, "transpose_fp8_col_major", side_effect=AssertionError("NVFP4 cache required")):
            assert fro_rel_err(fl.fp8_rowwise_backward_dx(dy, fw), dy @ w) < 0.16
        fw.clear_col_major_cache()
        assert fw.w_nvfp4_bwd_cache is None and fw.nbytes == before
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "0"):
        assert not fw.uses_nvfp4_bwd_cache and fw.cache_col_major() == 256 * 128 and fw.w_col_cache is not None
        fw.clear_col_major_cache()


def test_mm_epilogue_and_layout():
    x, y, z = torch.zeros(4, 16, dtype=FP8), torch.zeros(16, 8, dtype=FP8), _rand(4, 8)
    for cap, dt, expected in ((9, FP16, FP16), (12, FP16, BF16), (9, BF16, BF16)):
        with patch.object(fl, "_cap", return_value=(cap, 0)), patch.object(torch, "_scaled_mm", return_value=z) as mm:
            assert fl.scaled_mm_rowwise(x, y, torch.ones(4, 1), torch.ones(1, 8), dt).dtype == dt
            assert mm.call_args.kwargs["out_dtype"] == expected
    a, b = _rand(16, 12), _rand(12, 8)
    for scale in (0.0, 1.0, 2.5):
        torch.testing.assert_close(fl.scaled_mm_2d(a, b, scale), (a @ b) * scale, atol=0.01, rtol=0.01)
    assert torch.equal(fl.scaled_mm_2d(_rand(4, 0), _rand(0, 6), 2.0), torch.zeros(4, 6, dtype=BF16))
    wb, g = (torch.empty(shape, dtype=BF16) for shape in ((4096, 8), (10240, 4096)))
    assert fl._prepare_dha_wb(g, wb) is wb
    with patch.object(torch.Tensor, "is_cuda", True):
        assert fl._prepare_dha_wb(g[:8192], wb) is wb
        col = fl._prepare_dha_wb(g, wb)
        assert col.shape == wb.shape and col.stride() == (1, 4096)


def test_fp8_only_dispatch_guards(monkeypatch):
    m, x = _peft().to(BF16).base_model.model.mlp, _rand(2, 4, 64)
    info = _res(m, _GU, gate_up(m), x)
    base, edge = info[0], x.new_empty(1).expand_as(x)
    pair = fl.quantize_rowwise_fp8(x.flatten(0, 1))
    assert fl.is_fp8_only_input(edge, pair) and not fl.is_fp8_only_input(edge, None)
    assert not fl.is_fp8_only_input(x.flatten()[:1].expand_as(x), pair)
    monkeypatch.setattr(pl, "supports_fused_lora_dropout_linear", lambda *a, **kw: True)
    _run(m, _GU, gate_up(m), x, packed_info=info)
    accepts = partial(pl.can_consume_fp8_only_input, base)
    assert not accepts(x)
    with patch.object(torch.Tensor, "is_cuda", True):
        assert accepts(x) and accepts(edge)
        assert not any(accepts(t) for t in (x[:0], x[..., :32], x[0, 0], x.float()))
        with m.up_proj.lora_A["default"].register_forward_hook(lambda *_: None):
            assert not accepts(x)
        with patch.object(base.dispatch_plan, "overflow", (object(),)):
            assert not accepts(x)
            with pytest.raises(ValueError, match="without overflow"):
                _run(m, _GU, gate_up(m), edge, packed_info=info, prequant_fp8=pair, x_source=(1, x))


def test_dispatch_invalidation(monkeypatch):
    m, x = _peft().to(BF16).base_model.model.mlp, _rand(2, 4, 64)
    info = _res(m, _GU, gate_up(m), x)
    assert isinstance(base := info[0], pl.FrozenQuantizedPackedBase)
    with patch.object(pl, "resolve_packable_projections", side_effect=AssertionError("must reuse packed_info")):
        assert _run(m, _GU, gate_up(m), x, packed_info=info).shape == (2, 4, 256)
    monkeypatch.setattr(pl, "supports_fused_lora_dropout_linear", lambda *a, **kw: True)
    run = partial(_run, m, _GU, gate_up(m), x)
    y, a = run(), m.gate_proj.lora_A["default"]
    plan, probe = base.dispatch_plan, (False, x, x.device, x.dtype, 64)
    assert plan is not None and torch.equal(y, run())
    with a.register_forward_hook(lambda *_: None):
        assert not pl._cached_dispatch_matches(plan, *probe)
    assert pl._cached_dispatch_matches(plan, *probe)
    a.weight = nn.Parameter(a.weight.detach().clone())
    assert not pl._cached_dispatch_matches(plan, *probe) and torch.equal(y, run())
    m.gate_proj.scaling["default"] *= 2.0
    assert not pl._cached_dispatch_matches(base.dispatch_plan, *probe) and not torch.equal(y, run())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
