"""Glu fallback parity, NVFP4 gradient handoff, shape guards, and SM120 spill/register budgets."""

from unittest.mock import patch

import pytest
import torch

from halo.env import env_pinned, muse_glimmer_kernels_enabled
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import muse_glimmer_glu_nvfp4 as glu
from halo.kernels.frozen_lora_linear import pop_precomputed_grad_nvfp4 as pop
from halo.kernels.frozen_lora_linear import register_precomputed_grad_nvfp4 as register
from halo.kernels.frozen_nvfp4_linear import nvfp4_mm_prequant, quantize_bwd_from_fp8, quantize_nvfp4_swizzled
from halo.kernels.fused_glu import GluCombine
from halo.kernels.muse_glimmer import packed_silu_mul_fused, packed_silu_mul_with_fp8
from halo.models.families import muse_glimmer as mg
from halo.models.packed_lora import FrozenQuantizedPackedBase
from tests.common.triton_inspection import assert_bytes, assert_no_spills, compile_ptx

BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn


@pytest.mark.parametrize("emit", [True, False])
@pytest.mark.parametrize("shape", [(4, 128), (2, 3, 256), (0, 128)])
def test_cpu_fallback(emit, shape):
    torch.manual_seed(101)
    fw = fl.FrozenFP8Weight.from_tensor(torch.randn(shape[-1], 128, dtype=BF16) * 0.1)
    gu = torch.randn(*shape, dtype=BF16, requires_grad=True)
    ref = gu.detach().clone().requires_grad_()
    y, out, saved = packed_silu_mul_fused(gu, emit_fp8=emit, nvfp4_weight=fw)
    if emit:
        expected, x, scale = packed_silu_mul_with_fp8(ref)
        assert_bytes(out, (x, scale))
    else:
        expected = GluCombine.silu().packed(ref)
        assert out is None
    assert saved is None and torch.equal(y, expected)
    cot = torch.randn_like(y)
    torch.autograd.backward((y, expected), (cot, cot))
    assert torch.equal(gu.grad, ref.grad) and fw.dgu_amax_ema is None


def test_malformed_shapes_and_inner_strides():
    gu, dy = torch.empty(4, 256, dtype=BF16), torch.empty(4, 128, dtype=BF16)
    with pytest.raises(ValueError, match="even last dimension"):
        packed_silu_mul_fused(torch.zeros(2, 31, dtype=BF16))
    shapes = [(gu, grad, "grad_2d must have shape") for grad in (dy[:-1], dy[:, :64])]
    strides = [(gu[:, ::2], dy[:, :64], "unit inner"), (gu, gu[:, ::2], "unit inner")]
    for x, g, why in (*shapes, *strides, (gu[:, :0], dy[:, :0], "positive gate width")):
        with pytest.raises(ValueError, match=why):
            glu.packed_silu_mul_bwd_nvfp4(x, g, None)
    for scale in (torch.empty(4, 1), torch.empty(4, 4)[:, ::2]):
        with pytest.raises(ValueError, match="gu_scale requires shape"):
            glu.packed_silu_mul_bwd_nvfp4(gu.to(FP8), dy, None, gu_scale=scale)


def test_precomputed_grad_handoff_and_mlp_dispatch(monkeypatch):
    entries = {}
    monkeypatch.setattr(fl._precomputed_grad_nvfp4, "_entries", entries)

    def put(g):
        payload = quantize_nvfp4_swizzled(g.reshape(-1, 64))
        register(g, *payload)
        return payload

    q, s, gs = put(g := torch.randn(2, 5, 64, dtype=BF16))
    assert_bytes(pop(g), (q, s, gs))
    assert pop(g) is None
    for bad in ((q[:2], s, gs), (q, s[:16], gs), (q, s, gs[None]), (q, s.float(), gs)):
        with pytest.raises(ValueError, match="Precomputed NVFP4"):
            register(g, *bad)
    put(g := torch.randn(2, 4, 64, dtype=BF16))
    assert pop(g.view(8, 64)) is None and pop(g) is not None
    tensors = [torch.randn(4, 64, dtype=BF16) for _ in range(9)]
    put(tensors[0])
    assert pop(tensors[0].add_(1)) is None
    for t in tensors:
        put(t)
    assert len(entries) == 8 and pop(tensors[0]) is None and all(pop(t) is not None for t in tensors[1:])
    with torch.inference_mode():
        inference = torch.randn(4, 64, dtype=BF16)
    for t in (inference, torch.randn(4, 128, dtype=BF16)[:, ::2]):
        put(t)
        assert pop(t) is None and not entries
    torch.manual_seed(109)
    w, dy = torch.randn(256, 128, dtype=BF16) * 0.2, torch.randn(19, 256, dtype=BF16)
    fw = fl.FrozenFP8Weight.from_tensor(w)
    fw.w_nvfp4_bwd_cache = quantize_bwd_from_fp8(fw.w_fp8, fw.w_scale, global_scale=fw.nvfp4_bwd_global_scale)
    pq = quantize_nvfp4_swizzled(dy)
    with patch.object(fl, "nvfp4_mm", side_effect=AssertionError("expected prequant")):
        dx = fl.fp8_rowwise_backward_dx(dy, fw, prequant_nvfp4=pq)
    assert torch.equal(dx, nvfp4_mm_prequant(*pq, *fw.w_nvfp4_bwd_cache, dy.dtype))
    owner, attr, resolve = torch.nn.Module(), mg._PACKED_MLP_ATTR, mg._resolve_glu_nvfp4_weight
    setattr(owner, attr, FrozenQuantizedPackedBase(owner, attr, fw, (), (), (128, 128), 128))
    assert resolve(owner, 128) is fw and resolve(owner, 96) is None
    with env_pinned("HALO_MUSE_GLIMMER_KERNELS", "0"):
        assert not muse_glimmer_kernels_enabled() and resolve(owner, 128) is None
    fw.w_nvfp4_bwd_cache = None
    for uses in (False, True):
        monkeypatch.setattr(fl.FrozenFP8Weight, "uses_nvfp4_bwd_cache", property(lambda _: uses))
        assert resolve(owner, 128) is (fw if uses else None)
    assert glu.GLU_NVFP4_MIN_TOKENS == 2048
    monkeypatch.setattr(glu, "supports_frozen_nvfp4_device", lambda _: True)
    for m in (1024, 2047, 2048, 4096, 8192):
        x = torch.empty(m, 256, dtype=BF16, requires_grad=True)
        assert glu.can_fuse_glu_nvfp4_bwd(x, fw) is (m >= 2048)


def test_fused_glu_capture_and_broadcast_backward(monkeypatch):
    monkeypatch.setattr(fl._precomputed_grad_fused_glu, "_entries", {})
    torch.manual_seed(113)
    fw = fl.FrozenFP8Weight.from_tensor(torch.randn(128, 128, dtype=BF16))
    fw.w_nvfp4_bwd_cache = quantize_bwd_from_fp8(fw.w_fp8, fw.w_scale)
    x = torch.randn(1, 5, 128, dtype=BF16, requires_grad=True)
    a, b, c, d = weights = tuple(
        torch.randn(*shape, dtype=BF16, requires_grad=True) for shape in ((16, 128), (64, 16)) * 2
    )
    specs = ((0, 64, 2.0), (64, 64, 0.5))
    apply = fl.FrozenLinearWithFusedLoRA.apply
    outer, inner = [], []
    with fl.capture_lora_b_handoff(outer):
        with fl.capture_lora_b_handoff(inner):
            apply(x, fw, specs, 0.0, a, b.detach(), c, d)
            apply(x, fw, specs, 0.0, a, b, c[:8], d[:, :8].contiguous())
            apply(x, fw, specs[::-1], 0.0, *weights)
            assert not inner
            apply(x, fw, specs, 0.0, *weights)
        gu = apply(x, fw, specs, 0.0, *weights)
    apply(x, fw, specs, 0.0, *weights)
    assert len(inner) == len(outer) == 1
    hg, hu, wg, wu, sg, su, dtg, dtu = outer[0]
    assert wg is b and wu is d and (sg, su, dtg, dtu) == (2.0, 0.5, BF16, BF16)
    assert_bytes((hg, hu), (x.view(5, 128) @ a.T, x.view(5, 128) @ c.T))
    dy = torch.randn_like(gu)
    expected = torch.autograd.grad(gu, (x, *weights), dy, retain_graph=True)
    payload = quantize_nvfp4_swizzled(dy.view(5, 128))
    grads = tuple(
        (g @ wb, fl.scaled_mm_2d(g.T, ha, scale))
        for g, wb, ha, scale in zip(dy.view(5, 128).chunk(2, 1), (wg, wu), (hg, hu), (sg, su), strict=True)
    )
    dummy = dy.new_empty(1).expand_as(dy)
    register(dummy, *payload)
    assert pop(dummy) is None
    with pytest.raises(ValueError, match="zero-stride"):
        fl.register_precomputed_grad_fused_glu(dy, payload, grads)
    with pytest.raises(ValueError, match="Precomputed NVFP4"):
        fl.register_precomputed_grad_fused_glu(dummy, (payload[0][:-1], *payload[1:]), grads)
    pending = [dy.new_empty(1).expand_as(dy) for _ in range(8)]
    for t in (dummy, *pending):
        fl.register_precomputed_grad_fused_glu(t, payload, grads)
    with patch.object(fl, "as_2d_row_major", side_effect=AssertionError("materialized dGU")):
        actual = torch.autograd.grad(gu, (x, *weights), dummy)
    assert_bytes(actual, expected)
    assert fl.pop_precomputed_grad_fused_glu(dummy) is None
    assert all(fl.pop_precomputed_grad_fused_glu(t)[1] is grads for t in pending)


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("aligned", [False, True])
def test_sm120_fused_glu_lora_spills(tmp_path, fp8, split, aligned):
    ptrs = ("*fp8e4nv" if fp8 else "*bf16", "*fp32", "*bf16", "*fp32", "*u8", "*fp8e4nv", "*i32")
    ptrs += ("*bf16",) * 4 + ("*fp32",) * 2 + ("*fp32" if split else "*bf16",) * 2
    ce = {"BM": 64, "BN": 64, "BLOCK_R": 64, "EVEN_R": True, "HAS_SPLIT_M": split, "FP8_GATE_UP": fp8}
    ptx = compile_ptx(
        glu._packed_silu_mul_bwd_nvfp4_lora_kernel,
        120,
        ptrs,
        ce,
        aligned=aligned,
        num_warps=4,
        num_stages=3 if fp8 else 2,
        enable_fp_fusion=False,
    )
    assert "cvt.rn.satfinite.e2m1x2.f32" in ptx and "mma.sync" in ptx
    assert_no_spills(ptx, tmp_path)


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("emit", [False, True])
def test_sm120_spill_and_register_budget(tmp_path, fp8, emit):
    ptrs = ("*fp8e4nv" if fp8 else "*bf16", "*fp32", "*bf16", "*fp32", "*bf16", "*u8", "*fp8e4nv", "*i32")
    ce = {"BM": glu.GLU_NVFP4_BM, "BN": glu.GLU_NVFP4_BN, "EMIT_NVFP4": emit, "FP8_GATE_UP": fp8}
    opts = {"num_warps": glu.GLU_NVFP4_NUM_WARPS, "num_stages": 2, "enable_fp_fusion": False}
    ptx = compile_ptx(glu._packed_silu_mul_bwd_nvfp4_kernel, 120, ptrs, ce, **opts)
    if emit:
        assert "cvt.rn.satfinite.e2m1x2.f32" in ptx and "div.rn.f32" in ptx
    assert_no_spills(ptx, tmp_path, max_regs=104)


@pytest.mark.parametrize("init", [False, True])
def test_sm120_advance_amax_ema_compiles(init):
    ce = {
        "FLOOR": glu.NVFP4_GLOBAL_SCALE_FLOOR,
        "ZERO_FALLBACK": glu._EMA_ZERO_FALLBACK_SCALE,
        "DIVISOR": glu._EMA_GLOBAL_SCALE_DIVISOR,
        "DECAY": glu._EMA_DECAY,
        "INIT": init,
    }
    compile_ptx(glu._advance_amax_ema_kernel, 120, ("*fp32",) * 2, ce, num_warps=1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
