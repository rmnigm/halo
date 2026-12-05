"""Blackwell GPU parity, zero-host-sync, warmup, and microbenchmark for Muse Glimmer fused GLU-NVFP4 backward."""

from __future__ import annotations

import torch
import torch.nn as nn
import triton

from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as _fl
from halo.kernels import muse_glimmer as _mk
from halo.kernels import muse_glimmer_glu_nvfp4 as _gn
from halo.kernels.frozen_lora_linear import (
    FrozenFP8LinearWithFusedLoRA,
    FrozenFP8Weight,
    quantize_rowwise_fp8,
)
from halo.kernels.frozen_nvfp4_linear import (
    dequantize_nvfp4,
    quantize_nvfp4_swizzled,
    supports_frozen_nvfp4_device,
    swizzle_nvfp4_scales,
    unswizzle_nvfp4_scales,
)
from halo.kernels.muse_glimmer import packed_silu_mul_with_fp8
from halo.kernels.muse_glimmer_glu_nvfp4 import (
    GLU_NVFP4_BM,
    GLU_NVFP4_BN,
    packed_silu_mul_bwd_nvfp4,
    packed_silu_mul_with_fp8_and_nvfp4_bwd,
    warm_muse_glimmer_glu_nvfp4_kernels,
)
from tests.common.harness import cuda_syncs_are_errors, gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_NVFP4_QUANT_REL_TOL = 0.14
_DX_VS_UNFUSED_REL_TOL = 0.09
_KERNEL_FUNCTIONS = (
    _gn._global_scale_from_ema_kernel,
    _gn._update_amax_ema_kernel,
    _gn._packed_silu_mul_bwd_nvfp4_kernel,
)


def _eager_silu_bwd(gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    g, u, d = gate.float(), up.float(), dout.float()
    s = torch.sigmoid(g)
    act = g * s
    dgate = (d * u * (s + act * (1.0 - s))).to(out_dtype)
    dup = (d * act).to(out_dtype)
    return torch.cat((dgate, dup), dim=-1)


def _quantize_gate_up_fp8(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    width = gu.shape[1] // 2
    g_fp8, g_s = quantize_rowwise_fp8(gu[:, :width])
    u_fp8, u_s = quantize_rowwise_fp8(gu[:, width:])
    return torch.cat((g_fp8, u_fp8), dim=1).contiguous(), torch.cat((g_s, u_s), dim=1).contiguous()


def test_bwd_nvfp4_parity_and_ema_lifecycle():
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
                scale = (1.0, 2.5, 0.4, 3.0)[step]
                gu = torch.randn(n_rows, 2 * width, device="cuda", generator=gen, dtype=dtype) * 0.5
                dout = torch.randn(n_rows, width, device="cuda", generator=gen, dtype=dtype) * scale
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
                    assert prequant is None and amax is not None
                    assert abs(amax.item() - actual_amax) <= 1e-6
                    assert fp8_w.dgu_amax_ema is not None
                    assert abs(fp8_w.dgu_amax_ema.item() - actual_amax) <= 1e-6
                    prev_ema = actual_amax
                else:
                    assert prequant is not None and amax is None
                    q, scales, gs = prequant
                    assert q.dtype == torch.float4_e2m1fn_x2 and q.shape == (n_rows, width)
                    assert scales.dtype == torch.float8_e4m3fn
                    assert gs.ndim == 0 and gs.dtype == torch.float32 and torch.isfinite(gs) and gs.item() > 0
                    # Padded rows in SWIZZLE_32_4_4 must be zeroed identically to swizzle_nvfp4_scales.
                    logical = unswizzle_nvfp4_scales(scales, n_rows, (2 * width) // 16)
                    assert torch.equal(scales.view(torch.uint8), swizzle_nvfp4_scales(logical).view(torch.uint8))
                    decoded = dequantize_nvfp4(q, scales, gs, out_dtype=torch.float32)
                    assert fro_rel_err(decoded, dgu) < _NVFP4_QUANT_REL_TOL
                    assert prev_ema is not None
                    expected_ema = max(actual_amax, 0.5 * prev_ema)
                    assert abs(fp8_w.dgu_amax_ema.item() - expected_ema) <= 1e-5 * max(1.0, expected_ema)
                    prev_ema = expected_ema

    # Non-finite gradient must not poison EMA; zero call 1 transitions cleanly to nonzero call 2.
    fp8_edge = FrozenFP8Weight.from_tensor(torch.randn(256, 128, device="cuda", generator=gen, dtype=torch.bfloat16))
    gu_z = torch.zeros(32, 256, device="cuda", dtype=torch.bfloat16)
    dout_z = torch.zeros(32, 128, device="cuda", dtype=torch.bfloat16)
    dgu0, pq0, amax0 = packed_silu_mul_bwd_nvfp4(gu_z, dout_z, fp8_edge)
    assert pq0 is None and amax0 is not None and amax0.item() == 0.0 and fp8_edge.dgu_amax_ema.item() == 0.0
    gu_nz = torch.randn(32, 256, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.5
    dout_nz = torch.randn(32, 128, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.5
    dgu1, pq1, _ = packed_silu_mul_bwd_nvfp4(gu_nz, dout_nz, fp8_edge)
    assert pq1 is not None and fro_rel_err(dequantize_nvfp4(*pq1), dgu1) < _NVFP4_QUANT_REL_TOL
    ema_before_nan = fp8_edge.dgu_amax_ema.item()
    assert ema_before_nan > 0.0
    dout_nan = dout_nz.clone()
    dout_nan[3, 7] = float("nan")
    _, pq_nan, _ = packed_silu_mul_bwd_nvfp4(gu_nz, dout_nan, fp8_edge)
    assert pq_nan is not None
    assert fp8_edge.dgu_amax_ema.item() == ema_before_nan
    dgu_rec, pq_rec, _ = packed_silu_mul_bwd_nvfp4(gu_nz, dout_nz, fp8_edge)
    assert pq_rec is not None and torch.isfinite(dequantize_nvfp4(*pq_rec)).all()
    assert fro_rel_err(dequantize_nvfp4(*pq_rec), dgu_rec) < _NVFP4_QUANT_REL_TOL


def test_end_to_end_autograd_cached_and_streaming():
    gen = torch.Generator(device="cuda").manual_seed(607)
    configs = (
        ("small_cached", 17, 256, 256, True, True),
        ("small_streaming", 128, 256, 256, False, True),
        ("small_no_fp8", 64, 256, 256, True, False),
        ("muse_4096_cached", 4096, 6656, 19968, True, True),
        ("muse_128_streaming", 128, 6656, 19968, False, True),
    )
    with (
        env_pinned("HALO_FROZEN_FP8_BASE", "fp8_bwd"),
        env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"),
        env_pinned("HALO_FROZEN_FP8_BWD_NVFP4_STREAMING", "1"),
        env_pinned("HALO_FROZEN_NVFP4_HADAMARD", "0"),
    ):
        for label, m, hidden, width, cache_bwd, emit_fp8 in configs:
            w = torch.randn(2 * width, hidden, device="cuda", generator=gen, dtype=torch.bfloat16) * (hidden**-0.5)
            fp8_fused = FrozenFP8Weight.from_tensor(w)
            fp8_ref = FrozenFP8Weight.from_tensor(w)
            if cache_bwd:
                fp8_fused.cache_col_major()
                fp8_ref.cache_col_major()
            rank = 16
            wa0_b = torch.randn(rank, hidden, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.02
            wb0_b = torch.randn(width, rank, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.02
            wa1_b = torch.randn(rank, hidden, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.02
            wb1_b = torch.randn(width, rank, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.02
            specs = ((0, width, 1.5), (width, width, 1.5))

            steps = 2 if width == 19968 else 4
            for step in range(steps):
                x_base = torch.randn(m, hidden, device="cuda", generator=gen, dtype=torch.bfloat16)
                cot = torch.randn(m, width, device="cuda", generator=gen, dtype=torch.bfloat16) * (0.5 + 0.3 * step)

                xf, wa0f, wb0f, wa1f, wb1f = (
                    t.clone().requires_grad_(True) for t in (x_base, wa0_b, wb0_b, wa1_b, wb1_b)
                )
                gu_f = FrozenFP8LinearWithFusedLoRA.apply(xf, fp8_fused, "fp8_bwd", specs, 0.0, wa0f, wb0f, wa1f, wb1f)
                y_f, xfp8_f, sxf_f = packed_silu_mul_with_fp8_and_nvfp4_bwd(gu_f, fp8_fused, emit_fp8=emit_fp8)
                y_f.backward(cot)

                xr, wa0r, wb0r, wa1r, wb1r = (
                    t.clone().requires_grad_(True) for t in (x_base, wa0_b, wb0_b, wa1_b, wb1_b)
                )
                gu_r = FrozenFP8LinearWithFusedLoRA.apply(xr, fp8_ref, "fp8_bwd", specs, 0.0, wa0r, wb0r, wa1r, wb1r)
                if emit_fp8:
                    y_r, xfp8_r, sxf_r = packed_silu_mul_with_fp8(gu_r)
                    assert xfp8_f is not None and sxf_f is not None
                    assert torch.equal(xfp8_f.view(torch.uint8), xfp8_r.view(torch.uint8))
                    assert torch.equal(sxf_f, sxf_r)
                else:
                    y_r = torch.nn.functional.silu(gu_r[:, :width].float()).mul(gu_r[:, width:].float()).to(gu_r.dtype)
                    assert xfp8_f is None and sxf_f is None
                y_r.backward(cot)

                assert torch.equal(y_f, y_r), f"{label} step {step}: forward mismatch"
                assert fro_rel_err(wa0f.grad, wa0r.grad) < 1e-3, f"{label} step {step}: dWA0 mismatch"
                assert fro_rel_err(wb0f.grad, wb0r.grad) < 1e-3, f"{label} step {step}: dWB0 mismatch"
                assert fro_rel_err(wa1f.grad, wa1r.grad) < 1e-3, f"{label} step {step}: dWA1 mismatch"
                assert fro_rel_err(wb1f.grad, wb1r.grad) < 1e-3, f"{label} step {step}: dWB1 mismatch"
                assert fro_rel_err(xf.grad, xr.grad) < _DX_VS_UNFUSED_REL_TOL, (
                    f"{label} step {step}: dX rel err {fro_rel_err(xf.grad, xr.grad):.4f}"
                )
                assert not _fl._precomputed_grad_nvfp4, f"{label} step {step}: leaked NVFP4 handoff entry"
            del fp8_fused, fp8_ref, w


def _compiled_variants() -> int:
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in _KERNEL_FUNCTIONS)


def test_zero_host_sync_warmup_and_live_spills():
    for kernel in _KERNEL_FUNCTIONS:
        kernel.device_caches.clear()
    model = nn.ModuleList(
        nn.Linear(128, 128, bias=False, device="cuda", dtype=dtype) for dtype in (torch.bfloat16, torch.float16)
    )
    with (
        env_pinned("HALO_FROZEN_FP8_BASE", "fp8_bwd"),
        env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"),
        env_pinned("HALO_FROZEN_NVFP4_HADAMARD", "0"),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_GLU_NVFP4", "1"),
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

    # Verify 0 register spills on live GPU for both BF16 and FP8 gate_up variants.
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


def _time_ms(fn, *, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def test_microbenchmark_4096x19968():
    gen = torch.Generator(device="cuda").manual_seed(613)
    m, width = 4096, 19968
    gu = torch.randn(m, 2 * width, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.5
    dout = torch.randn(m, width, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.5
    gu_fp8, gu_scale = _quantize_gate_up_fp8(gu)
    fp8_bf16 = FrozenFP8Weight.from_tensor(torch.ones(2 * width, 128, device="cuda", dtype=torch.bfloat16))
    fp8_q = FrozenFP8Weight.from_tensor(torch.ones(2 * width, 128, device="cuda", dtype=torch.bfloat16))
    # Prime call 1 so benchmark times steady-state fused calls 2+.
    packed_silu_mul_bwd_nvfp4(gu, dout, fp8_bf16)
    packed_silu_mul_bwd_nvfp4(gu_fp8, dout, fp8_q, gu_scale=gu_scale, out_dtype=torch.bfloat16)

    block, rows = (1024, 4) if width <= 1024 else (512, 8)
    unfused_grid = (triton.cdiv(m, rows), triton.cdiv(width, block))

    def _unfused_bwd_only():
        dgu = torch.empty_like(gu)
        _mk._packed_silu_mul_bwd_kernel[unfused_grid](
            gu, dout, dgu, m, width, gu.stride(0), dout.stride(0), BLOCK_N=block, ROWS=rows
        )
        quantize_nvfp4_swizzled(dgu)

    def _fused_bf16():
        packed_silu_mul_bwd_nvfp4(gu, dout, fp8_bf16)

    def _fused_fp8():
        packed_silu_mul_bwd_nvfp4(gu_fp8, dout, fp8_q, gu_scale=gu_scale, out_dtype=torch.bfloat16)

    unfused_ms = _time_ms(_unfused_bwd_only)
    fused_bf16_ms = _time_ms(_fused_bf16)
    fused_fp8_ms = _time_ms(_fused_fp8)
    print(
        f"[bench] M={m} width={width}: unfused={unfused_ms:.3f} ms/layer, "
        f"fused_bf16={fused_bf16_ms:.3f} ms/layer ({unfused_ms / fused_bf16_ms:.2f}x, "
        f"52-layer savings={(unfused_ms - fused_bf16_ms) * 52:.1f} ms), "
        f"fused_fp8_gu={fused_fp8_ms:.3f} ms/layer ({unfused_ms / fused_fp8_ms:.2f}x, "
        f"52-layer savings={(unfused_ms - fused_fp8_ms) * 52:.1f} ms)"
    )
    assert fused_bf16_ms < unfused_ms, (
        f"fused_bf16 ({fused_bf16_ms:.3f} ms) not faster than unfused ({unfused_ms:.3f} ms)"
    )
    assert fused_fp8_ms < unfused_ms, (
        f"fused_fp8 ({fused_fp8_ms:.3f} ms) not faster than unfused ({unfused_ms:.3f} ms)"
    )


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_glu_nvfp4", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    checks = {}
    record_check(checks, "bwd_nvfp4_parity_and_ema", test_bwd_nvfp4_parity_and_ema_lifecycle)
    record_check(checks, "e2e_autograd_cached_and_streaming", test_end_to_end_autograd_cached_and_streaming)
    record_check(checks, "zero_sync_warmup_and_spills", test_zero_host_sync_warmup_and_live_spills)
    record_check(checks, "microbenchmark_4096x19968", test_microbenchmark_4096x19968)
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    if not torch.cuda.is_available() or not supports_frozen_nvfp4_device(torch.device("cuda")):
        print("SKIP: Muse Glimmer GLU-NVFP4 requires Blackwell SM100+ and float4_e2m1fn_x2 support")
    else:
        run()
