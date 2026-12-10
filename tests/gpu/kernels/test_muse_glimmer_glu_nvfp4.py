"""Blackwell GPU parity, zero-host-sync, warmup, and register-spill checks for fused GLU-NVFP4 backward."""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import patch

import torch
import torch.nn as nn

from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as _fl
from halo.kernels import muse_glimmer_glu_nvfp4 as _gn
from halo.kernels.frozen_lora_linear import (
    FrozenFP8Weight,
    FrozenLinearWithFusedLoRA,
    quantize_rowwise_fp8,
)
from halo.kernels.frozen_nvfp4_linear import (
    _dequantize_eager,
    supports_frozen_nvfp4_device,
    swizzle_nvfp4_scales,
    unswizzle_nvfp4_scales,
)
from halo.kernels.muse_glimmer import packed_silu_mul_fused, packed_silu_mul_with_fp8, packed_silu_mul_with_fp8_saved
from halo.kernels.muse_glimmer_glu_nvfp4 import (
    GLU_NVFP4_BM,
    GLU_NVFP4_BN,
    packed_silu_mul_bwd_nvfp4,
    warm_muse_glimmer_glu_nvfp4_kernels,
)
from tests.common.harness import cuda_syncs_are_errors, gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_NVFP4_QUANT_REL_TOL = 0.14
_DX_VS_UNFUSED_REL_TOL = 0.09
_KERNEL_FUNCTIONS = (
    _gn._advance_amax_ema_kernel,
    _gn._packed_silu_mul_bwd_nvfp4_kernel,
)


def _eager_silu_bwd(gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    g, u, d = gate.float(), up.float(), dout.float()
    s = torch.sigmoid(g)
    act = g * s
    return torch.cat(((d * u * (s + act * (1.0 - s))).to(out_dtype), (d * act).to(out_dtype)), dim=-1)


def _quantize_gate_up_fp8(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    width = gu.shape[1] // 2
    g_fp8, g_s = quantize_rowwise_fp8(gu[:, :width])
    u_fp8, u_s = quantize_rowwise_fp8(gu[:, width:])
    return torch.cat((g_fp8, u_fp8), dim=1).contiguous(), torch.cat((g_s, u_s), dim=1).contiguous()


def _check_bwd_nvfp4_parity_and_ema_lifecycle() -> None:
    gen = torch.Generator(device="cuda").manual_seed(601)
    cases = (
        (0, 128, torch.bfloat16),
        (17, 128, torch.bfloat16),
        (128, 256, torch.bfloat16),
        (17, 128, torch.float16),
        (4096, 19968, torch.bfloat16),
    )
    for fp8_gate_up in (False, True):
        for n_rows, width, dtype in cases:
            if fp8_gate_up and n_rows == 4096:
                continue
            fp8_w = FrozenFP8Weight.from_tensor(torch.randn(2 * width, 128, device="cuda", generator=gen, dtype=dtype))
            prev_ema: float | None = None
            for step in range(4):
                gu = torch.randn(n_rows, 2 * width, device="cuda", generator=gen, dtype=dtype) * 0.5
                dout_scale = (1.0, 2.5, 0.4, 3.0)[step]
                dout = torch.randn(n_rows, width, device="cuda", generator=gen, dtype=dtype) * dout_scale
                if fp8_gate_up:
                    gu_in, gu_scale = _quantize_gate_up_fp8(gu)
                    gate_ref = gu_in[:, :width].float() * gu_scale[:, 0:1]
                    up_ref = gu_in[:, width:].float() * gu_scale[:, 1:2]
                else:
                    gu_in, gu_scale = gu, None
                    gate_ref, up_ref = gu[:, :width], gu[:, width:]
                ref_dgu = _eager_silu_bwd(gate_ref, up_ref, dout, dtype)

                dgu, prequant, amax = packed_silu_mul_bwd_nvfp4(
                    gu_in, dout, fp8_w, gu_scale=gu_scale, out_dtype=dtype
                )
                assert dgu.shape == (n_rows, 2 * width) and dgu.dtype == dtype
                if n_rows == 0:
                    assert prequant is None and amax is None and fp8_w.dgu_amax_ema is None
                    continue

                torch.testing.assert_close(dgu, ref_dgu, rtol=1e-2, atol=2e-2)
                actual_amax = dgu.abs().amax().float().item()
                if step == 0:
                    assert prequant is None and amax is not None and fp8_w.dgu_amax_ema is not None
                    assert fp8_w.dgu_amax_ema.shape == (3,) and fp8_w.dgu_amax_ema[2].item() == 0.0
                    assert abs(amax.item() - actual_amax) <= 1e-6
                    assert abs(fp8_w.dgu_amax_ema[0].item() - actual_amax) <= 1e-6
                    prev_ema = actual_amax
                else:
                    assert prequant is not None and amax is None and prev_ema is not None
                    assert fp8_w.dgu_amax_ema[2].item() == 0.0
                    q, scales, gs = prequant
                    assert q.dtype == torch.float4_e2m1fn_x2 and q.shape == (n_rows, width)
                    assert scales.dtype == torch.float8_e4m3fn
                    assert gs.ndim == 0 and gs.dtype == torch.float32 and torch.isfinite(gs) and gs.item() > 0
                    logical = unswizzle_nvfp4_scales(scales, n_rows, (2 * width) // 16)
                    assert torch.equal(scales.view(torch.uint8), swizzle_nvfp4_scales(logical).view(torch.uint8))
                    assert fro_rel_err(_dequantize_eager(q, scales, gs), dgu) < _NVFP4_QUANT_REL_TOL
                    expected_ema = max(actual_amax, 0.5 * prev_ema)
                    assert abs(fp8_w.dgu_amax_ema[0].item() - expected_ema) <= 1e-5 * max(1.0, expected_ema)
                    prev_ema = expected_ema

    fp8_edge = FrozenFP8Weight.from_tensor(torch.randn(256, 128, device="cuda", generator=gen, dtype=torch.bfloat16))
    _, pq0, amax0 = packed_silu_mul_bwd_nvfp4(
        torch.zeros(32, 256, device="cuda", dtype=torch.bfloat16),
        torch.zeros(32, 128, device="cuda", dtype=torch.bfloat16),
        fp8_edge,
    )
    assert pq0 is None and amax0 is not None and amax0.item() == 0.0 and fp8_edge.dgu_amax_ema[0].item() == 0.0
    gu_nz = torch.randn(32, 256, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.5
    dout_nz = torch.randn(32, 128, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.5
    dgu1, pq1, _ = packed_silu_mul_bwd_nvfp4(gu_nz, dout_nz, fp8_edge)
    assert pq1 is not None and fro_rel_err(_dequantize_eager(*pq1), dgu1) < _NVFP4_QUANT_REL_TOL
    ema_before_nan = fp8_edge.dgu_amax_ema[0].item()
    dout_nan = dout_nz.clone()
    dout_nan[3, 7] = float("nan")
    _, pq_nan, _ = packed_silu_mul_bwd_nvfp4(gu_nz, dout_nan, fp8_edge)
    assert pq_nan is not None and fp8_edge.dgu_amax_ema[0].item() == ema_before_nan
    dgu_rec, pq_rec, _ = packed_silu_mul_bwd_nvfp4(gu_nz, dout_nz, fp8_edge)
    assert pq_rec is not None and torch.isfinite(_dequantize_eager(*pq_rec)).all()
    assert fro_rel_err(_dequantize_eager(*pq_rec), dgu_rec) < _NVFP4_QUANT_REL_TOL
    fp8_nan0 = FrozenFP8Weight.from_tensor(torch.randn(256, 128, device="cuda", generator=gen, dtype=torch.bfloat16))
    _, _, amax_nan0 = packed_silu_mul_bwd_nvfp4(gu_nz, dout_nan, fp8_nan0)
    assert amax_nan0 is not None and torch.isnan(amax_nan0) and fp8_nan0.dgu_amax_ema[0].item() == 0.0
    _, pq_nan0_rec, _ = packed_silu_mul_bwd_nvfp4(gu_nz, dout_nz, fp8_nan0)
    assert pq_nan0_rec is not None and torch.isfinite(_dequantize_eager(*pq_nan0_rec)).all()


def _check_end_to_end_autograd_cached_and_streaming() -> None:
    gen = torch.Generator(device="cuda").manual_seed(607)
    configs = (
        ("small_cached", 17, 256, 256, True, True, False),
        ("small_saved_fp8_gu", 17, 256, 256, True, True, True),
        ("small_streaming", 128, 256, 256, False, True, False),
        ("small_no_fp8", 64, 256, 256, True, False, False),
        ("muse_4096_cached", 4096, 6656, 19968, True, True, False),
        ("muse_128_streaming", 128, 6656, 19968, False, True, True),
    )
    with env_pinned("HALO_FROZEN_FP8_BASE", "1"), env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        fp8_gate = FrozenFP8Weight.from_tensor(
            torch.randn(512, 256, device="cuda", generator=gen, dtype=torch.bfloat16) * (256**-0.5)
        )
        fp8_gate.cache_col_major()
        gu_short = torch.randn(1024, 512, device="cuda", generator=gen, dtype=torch.bfloat16, requires_grad=True)
        y_short, fp8_short, gu_saved_short = packed_silu_mul_fused(
            gu_short, emit_fp8=True, save_fp8_gu=True, nvfp4_weight=fp8_gate
        )
        assert fp8_short is not None and gu_saved_short is not None
        y_short.backward(torch.randn_like(y_short))
        assert fp8_gate.dgu_amax_ema is None
        gu_2k = torch.randn(2048, 512, device="cuda", generator=gen, dtype=torch.bfloat16, requires_grad=True)
        packed_silu_mul_fused(gu_2k, emit_fp8=True, save_fp8_gu=True, nvfp4_weight=fp8_gate)[0].sum().backward()
        assert fp8_gate.dgu_amax_ema is not None
        del fp8_gate, gu_short, gu_2k, y_short

        for label, m, hidden, width, cache_bwd, emit_fp8, save_gu in configs:
            w = torch.randn(2 * width, hidden, device="cuda", generator=gen, dtype=torch.bfloat16) * (hidden**-0.5)
            fp8_fused, fp8_ref = FrozenFP8Weight.from_tensor(w), FrozenFP8Weight.from_tensor(w)
            if cache_bwd:
                fp8_fused.cache_col_major()
                fp8_ref.cache_col_major()
            rank = 16
            lora_base = tuple(
                torch.randn(sh, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.02
                for sh in ((rank, hidden), (width, rank), (rank, hidden), (width, rank))
            )
            specs = ((0, width, 1.5), (width, width, 1.5))

            min_tok_ctx = (
                patch.object(_gn, "GLU_NVFP4_MIN_TOKENS", 1) if m < _gn.GLU_NVFP4_MIN_TOKENS else nullcontext()
            )
            with min_tok_ctx:
                for step in range(2 if width == 19968 else 4):
                    x_base = torch.randn(m, hidden, device="cuda", generator=gen, dtype=torch.bfloat16)
                    cot_raw = torch.randn(m, width, device="cuda", generator=gen, dtype=torch.bfloat16)
                    cot = cot_raw * (0.5 + 0.3 * step)

                    xf, *loraf = (t.clone().requires_grad_(True) for t in (x_base, *lora_base))
                    gu_f = FrozenLinearWithFusedLoRA.apply(xf, fp8_fused, specs, 0.0, *loraf)
                    y_f, fp8_f, gu_saved = packed_silu_mul_fused(
                        gu_f, emit_fp8=emit_fp8, save_fp8_gu=save_gu, nvfp4_weight=fp8_fused
                    )
                    assert (gu_saved is not None) == save_gu
                    y_f.backward(cot)
                    assert fp8_fused.dgu_amax_ema is not None

                    xr, *lorar = (t.clone().requires_grad_(True) for t in (x_base, *lora_base))
                    gu_r = FrozenLinearWithFusedLoRA.apply(xr, fp8_ref, specs, 0.0, *lorar)
                    if save_gu:
                        y_r, xfp8_r, sxf_r, _, _ = packed_silu_mul_with_fp8_saved(gu_r)
                        assert fp8_f is not None and torch.equal(fp8_f[0].view(torch.uint8), xfp8_r.view(torch.uint8))
                        assert torch.equal(fp8_f[1], sxf_r)
                    elif emit_fp8:
                        y_r, xfp8_r, sxf_r = packed_silu_mul_with_fp8(gu_r)
                        assert fp8_f is not None and torch.equal(fp8_f[0].view(torch.uint8), xfp8_r.view(torch.uint8))
                        assert torch.equal(fp8_f[1], sxf_r)
                    else:
                        y_r = torch.nn.functional.silu(gu_r[:, :width].float()).mul(gu_r[:, width:].float()).to(
                            gu_r.dtype
                        )
                        assert fp8_f is None
                    y_r.backward(cot)

                    assert torch.equal(y_f, y_r), f"{label} step {step}: forward mismatch"
                    for lf, lr in zip(loraf, lorar, strict=True):
                        assert fro_rel_err(lf.grad, lr.grad) < 1e-3, f"{label} step {step}: LoRA grad mismatch"
                    assert fro_rel_err(xf.grad, xr.grad) < _DX_VS_UNFUSED_REL_TOL, (
                        f"{label} step {step}: dX rel err {fro_rel_err(xf.grad, xr.grad):.4f}"
                    )
                    assert not _fl._precomputed_grad_nvfp4._entries, f"{label} step {step}: leaked NVFP4 handoff entry"
            del fp8_fused, fp8_ref, w


def _compiled_variants() -> int:
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in _KERNEL_FUNCTIONS)


def _check_zero_host_sync_warmup_and_live_spills() -> None:
    for kernel in _KERNEL_FUNCTIONS:
        kernel.device_caches.clear()
    model = nn.ModuleList(
        nn.Linear(128, 128, bias=False, device="cuda", dtype=dtype) for dtype in (torch.bfloat16, torch.float16)
    )
    with (
        env_pinned("HALO_FROZEN_FP8_BASE", "1"),
        env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"),
        env_pinned("HALO_MUSE_GLIMMER_KERNELS", "1"),
    ):
        warm_muse_glimmer_glu_nvfp4_kernels(model)
    warmed = _compiled_variants()
    assert warmed > 0

    for dtype in (torch.bfloat16, torch.float16):
        for n_rows, width in ((1, 128), (17, 256), (128, 19968)):
            fp8_w = FrozenFP8Weight.from_tensor(torch.ones(2 * width, 128, device="cuda", dtype=dtype))
            gu = torch.ones(n_rows, 2 * width, device="cuda", dtype=dtype)
            dout = torch.ones(n_rows, width, device="cuda", dtype=dtype)
            with cuda_syncs_are_errors():
                packed_silu_mul_bwd_nvfp4(gu, dout, fp8_w)
                packed_silu_mul_bwd_nvfp4(gu, dout, fp8_w)
    assert _compiled_variants() == warmed, f"unexpected recompile after warmup: {warmed} -> {_compiled_variants()}"

    gu_bf16 = torch.zeros((128, 256), device="cuda", dtype=torch.bfloat16)
    gu_fp8 = torch.zeros((128, 256), device="cuda", dtype=torch.float8_e4m3fn)
    gu_sc = torch.ones((128, 2), device="cuda", dtype=torch.float32)
    dout = torch.zeros((128, 128), device="cuda", dtype=torch.bfloat16)
    gs = torch.ones((), device="cuda", dtype=torch.float32)
    dgu = torch.empty((128, 256), device="cuda", dtype=torch.bfloat16)
    q = torch.empty((128, 128), device="cuda", dtype=torch.uint8)
    sc = torch.empty((2048,), device="cuda", dtype=torch.float8_e4m3fn)
    amax_i32 = torch.zeros((), device="cuda", dtype=torch.int32)
    for fp8_gu in (False, True):
        compiled = _gn._packed_silu_mul_bwd_nvfp4_kernel[(4, 2)](
            gu_fp8 if fp8_gu else gu_bf16,
            gu_sc if fp8_gu else None,
            dout,
            gs,
            dgu,
            q,
            sc,
            amax_i32,
            128,
            128,
            256,
            2 if fp8_gu else 0,
            128,
            4,
            BM=GLU_NVFP4_BM,
            BN=GLU_NVFP4_BN,
            EMIT_NVFP4=True,
            FP8_GATE_UP=fp8_gu,
            num_warps=_gn.GLU_NVFP4_NUM_WARPS,
            num_stages=2,
            enable_fp_fusion=False,
        )
        assert compiled.n_spills == 0, f"fp8_gu={fp8_gu} spills={compiled.n_spills}"
        if hasattr(compiled, "n_regs"):
            assert compiled.n_regs <= 64, f"fp8_gu={fp8_gu} n_regs={compiled.n_regs}"


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_glu_nvfp4", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    checks: dict[str, bool] = {}
    record_check(checks, "bwd_nvfp4_parity_and_ema", _check_bwd_nvfp4_parity_and_ema_lifecycle)
    record_check(checks, "e2e_autograd_cached_and_streaming", _check_end_to_end_autograd_cached_and_streaming)
    record_check(checks, "zero_sync_warmup_and_spills", _check_zero_host_sync_warmup_and_live_spills)
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    if not torch.cuda.is_available() or not supports_frozen_nvfp4_device(torch.device("cuda")):
        print("SKIP: Muse Glimmer GLU-NVFP4 requires Blackwell SM100+ and float4_e2m1fn_x2 support")
    else:
        run()
