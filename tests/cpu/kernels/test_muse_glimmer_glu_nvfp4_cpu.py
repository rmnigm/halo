#!/usr/bin/env python
"""CPU fallback parity, NVFP4 gradient handoff guards, MLP wiring guards, and SM120a PTXAS spill/register checks."""

from __future__ import annotations

import re
import subprocess
from unittest.mock import patch

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.env import env_pinned, muse_glimmer_kernels_enabled
from halo.kernels import frozen_lora_linear as _fl
from halo.kernels import muse_glimmer_glu_nvfp4 as _gn
from halo.kernels.frozen_lora_linear import (
    FrozenFP8Weight,
    fp8_rowwise_backward_dx,
    pop_precomputed_grad_nvfp4,
    register_precomputed_grad_nvfp4,
)
from halo.kernels.frozen_nvfp4_linear import nvfp4_mm_prequant, quantize_bwd_from_fp8, quantize_nvfp4_swizzled
from halo.kernels.fused_glu import GluCombine
from halo.kernels.muse_glimmer import packed_silu_mul_fused, packed_silu_mul_with_fp8
from halo.kernels.muse_glimmer_glu_nvfp4 import (
    GLU_NVFP4_BM,
    GLU_NVFP4_BN,
    GLU_NVFP4_MIN_TOKENS,
    can_fuse_glu_nvfp4_bwd,
)
from halo.models import packed_lora as _pl
from halo.models.families import muse_glimmer as _mg


def _payload(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return quantize_nvfp4_swizzled(t.reshape(-1, t.shape[-1]))


@pytest.mark.parametrize("emit_fp8", [True, False], ids=["emit_fp8", "no_fp8"])
@pytest.mark.parametrize("shape", [(4, 128), (2, 3, 256), (0, 128)], ids=["2d", "3d", "empty"])
def test_cpu_fallback_parity_and_validation(emit_fp8, shape):
    torch.manual_seed(101)
    fp8_w = FrozenFP8Weight.from_tensor(torch.randn(shape[-1], 128, dtype=torch.bfloat16) * 0.1)
    gu = torch.randn(*shape, dtype=torch.bfloat16, requires_grad=True)
    gu_ref = gu.detach().clone().requires_grad_(True)
    cot = torch.randn(*shape[:-1], shape[-1] // 2, dtype=torch.bfloat16)
    y, fp8_out, gu_saved = packed_silu_mul_fused(gu, emit_fp8=emit_fp8, nvfp4_weight=fp8_w)
    assert gu_saved is None
    if emit_fp8:
        y_ref, x_fp8_ref, scale_x_ref = packed_silu_mul_with_fp8(gu_ref)
        assert fp8_out is not None and torch.equal(fp8_out[0].view(torch.uint8), x_fp8_ref.view(torch.uint8))
        assert torch.equal(fp8_out[1], scale_x_ref)
    else:
        y_ref = GluCombine.silu().packed(gu_ref)
        assert fp8_out is None
    assert torch.equal(y, y_ref)
    y.backward(cot)
    y_ref.backward(cot)
    assert gu.grad is not None and torch.equal(gu.grad, gu_ref.grad) and fp8_w.dgu_amax_ema is None
    with pytest.raises(ValueError, match="even last dimension"):
        packed_silu_mul_fused(torch.zeros(2, 31, dtype=torch.bfloat16), nvfp4_weight=fp8_w)


def test_precomputed_grad_nvfp4_handoff_guards():
    entries = _fl._precomputed_grad_nvfp4._entries
    entries.clear()
    try:
        g = torch.randn(2, 5, 64, dtype=torch.bfloat16)
        q, s, gs = _payload(g)
        register_precomputed_grad_nvfp4(g, q, s, gs)
        popped = pop_precomputed_grad_nvfp4(g)
        assert popped is not None and pop_precomputed_grad_nvfp4(g) is None
        assert torch.equal(popped[0].view(torch.uint8), q.view(torch.uint8))
        assert torch.equal(popped[1].view(torch.uint8), s.view(torch.uint8)) and torch.equal(popped[2], gs)

        g_mut = torch.randn(4, 64, dtype=torch.bfloat16)
        register_precomputed_grad_nvfp4(g_mut, *_payload(g_mut))
        g_mut.add_(1.0)
        assert pop_precomputed_grad_nvfp4(g_mut) is None

        g_3d = torch.randn(2, 4, 64, dtype=torch.bfloat16)
        register_precomputed_grad_nvfp4(g_3d, *_payload(g_3d))
        assert pop_precomputed_grad_nvfp4(g_3d.view(8, 64)) is None and pop_precomputed_grad_nvfp4(g_3d) is not None

        g_nc = torch.randn(4, 128, dtype=torch.bfloat16)[:, ::2]
        register_precomputed_grad_nvfp4(g_nc, *_payload(g_nc.contiguous()))
        assert pop_precomputed_grad_nvfp4(g_nc) is None

        with torch.inference_mode():
            g_inf = torch.randn(4, 64, dtype=torch.bfloat16)
            register_precomputed_grad_nvfp4(g_inf, *_payload(g_inf))
            assert pop_precomputed_grad_nvfp4(g_inf) is None

        tensors = [torch.randn(4, 64, dtype=torch.bfloat16) for _ in range(9)]
        for t in tensors:
            register_precomputed_grad_nvfp4(t, *_payload(t))
        assert len(entries) == 8 and pop_precomputed_grad_nvfp4(tensors[0]) is None
        assert all(pop_precomputed_grad_nvfp4(t) is not None for t in tensors[1:])

        g_bad = torch.randn(4, 64, dtype=torch.bfloat16)
        q_ok, s_ok, gs_ok = _payload(g_bad)
        bad_cases = (
            (q_ok[:2], s_ok, gs_ok),
            (q_ok, s_ok[:16], gs_ok),
            (q_ok, s_ok, gs_ok.unsqueeze(0)),
            (q_ok, s_ok.float(), gs_ok),
        )
        for bad in bad_cases:
            with pytest.raises(ValueError, match="Precomputed NVFP4"):
                register_precomputed_grad_nvfp4(g_bad, *bad)
    finally:
        entries.clear()


def test_fp8_backward_dx_prequant_and_mlp_glu_nvfp4_guards():
    torch.manual_seed(109)
    fw = FrozenFP8Weight.from_tensor(torch.randn(256, 128, dtype=torch.bfloat16) * 0.2)
    dy = torch.randn(19, 256, dtype=torch.bfloat16)
    qb, sb, gb = quantize_bwd_from_fp8(fw.w_fp8, fw.w_scale, global_scale=fw.nvfp4_bwd_global_scale)
    fw.w_nvfp4_bwd_cache = (qb, sb, gb)
    prequant = quantize_nvfp4_swizzled(dy)
    with patch.object(_fl, "nvfp4_mm", side_effect=AssertionError("should use nvfp4_mm_prequant")):
        dx = fp8_rowwise_backward_dx(dy, fw, prequant_nvfp4=prequant)
    assert torch.equal(dx, nvfp4_mm_prequant(*prequant, qb, sb, gb, dy.dtype))

    owner = torch.nn.Module()
    packed_base = _pl.FrozenQuantizedPackedBase(owner, _mg._PACKED_MLP_ATTR, fw, (), (), (128, 128), 128)
    setattr(owner, _mg._PACKED_MLP_ATTR, packed_base)
    assert _mg._resolve_glu_nvfp4_weight(owner, 128) is fw and _mg._resolve_glu_nvfp4_weight(owner, 96) is None
    with env_pinned("HALO_MUSE_GLIMMER_KERNELS", "0"):
        assert not muse_glimmer_kernels_enabled() and _mg._resolve_glu_nvfp4_weight(owner, 128) is None
    fw.w_nvfp4_bwd_cache = None
    for uses, exp in ((True, fw), (False, None)):
        with patch.object(FrozenFP8Weight, "uses_nvfp4_bwd_cache", new=property(lambda _s, u=uses: u)):
            assert _mg._resolve_glu_nvfp4_weight(owner, 128) is exp

    assert GLU_NVFP4_MIN_TOKENS == 2048
    with (
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(_gn, "supports_frozen_nvfp4_device", return_value=True),
        patch.object(_gn, "fp8_weight_uses_nvfp4_bwd", return_value=True),
    ):
        for m, exp in ((1024, False), (2047, False), (2048, True), (4096, True), (8192, True)):
            assert can_fuse_glu_nvfp4_bwd(torch.empty((m, 256), dtype=torch.bfloat16, requires_grad=True), fw) is exp


@pytest.mark.parametrize("fp8_gate_up", [False, True], ids=["bf16_gu", "fp8_gu"])
@pytest.mark.parametrize("emit_nvfp4", [True, False], ids=["emit_nvfp4", "amax_only"])
def test_sm120_ptxas_zero_spills_and_reg_budget(tmp_path, fp8_gate_up, emit_nvfp4):
    target = GPUTarget("cuda", 120, 32)
    sig = {
        "gu_ptr": "*fp8e4nv" if fp8_gate_up else "*bf16",
        "gu_scale_ptr": "*fp32",
        "dout_ptr": "*bf16",
        "global_scale_ptr": "*fp32",
        "dgu_ptr": "*bf16",
        "q_ptr": "*u8",
        "scale_ptr": "*fp8e4nv",
        "actual_amax_i32_ptr": "*i32",
        **dict.fromkeys(("n_rows", "width", "stride_gu", "stride_gus", "stride_dout", "k_tiles"), "i32"),
    }
    ce = {"BM": GLU_NVFP4_BM, "BN": GLU_NVFP4_BN, "EMIT_NVFP4": emit_nvfp4, "FP8_GATE_UP": fp8_gate_up}
    opts = {"num_warps": _gn.GLU_NVFP4_NUM_WARPS, "num_stages": 2, "enable_fp_fusion": False}
    compiled = triton_compile(
        ASTSource(_gn._packed_silu_mul_bwd_nvfp4_kernel, signature=sig, constexprs=ce), target=target, options=opts
    )
    if emit_nvfp4:
        assert "cvt.rn.satfinite.e2m1x2.f32" in compiled.asm["ptx"] and "div.rn.f32" in compiled.asm["ptx"]
    ptx_path = tmp_path / f"glu_{int(fp8_gate_up)}_{int(emit_nvfp4)}.ptx"
    ptx_path.write_text(compiled.asm["ptx"])
    ptxas = triton.knobs.nvidia.ptxas.path
    cmd = [
        ptxas,
        "-v",
        "--regAllocOptLevel=2",
        "--gpu-name=sm_120a",
        str(ptx_path),
        "-o",
        str(ptx_path.with_suffix(".cubin")),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", res.stderr)
    regs = [int(r) for r in re.findall(r"Used (\d+) registers", res.stderr)]
    assert spills and all(s == ld == "0" for s, ld in spills), res.stderr
    assert regs and all(r <= 104 for r in regs), f"register budget exceeded (<=104): {regs}\n{res.stderr}"
    if not fp8_gate_up and emit_nvfp4:
        ema_sig = {"state_ptr": "*fp32", "out_scalar_ptr": "*fp32"}
        ema_ce = {
            "FLOOR": _gn.NVFP4_GLOBAL_SCALE_FLOOR,
            "ZERO_FALLBACK": _gn._EMA_ZERO_FALLBACK_SCALE,
            "DIVISOR": _gn._EMA_GLOBAL_SCALE_DIVISOR,
            "DECAY": _gn._EMA_DECAY,
        }
        for init in (False, True):
            src = ASTSource(_gn._advance_amax_ema_kernel, signature=ema_sig, constexprs={**ema_ce, "INIT": init})
            triton_compile(src, target=target, options={"num_warps": 1})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
