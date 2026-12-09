"""Blackwell NVFP4 backward quantization, streaming/cached F.scaled_mm parity, warmup, and zero-spill GPU checks."""

from __future__ import annotations

import torch
import torch.nn as nn

from halo.env import env_pinned
from halo.kernels import frozen_nvfp4_linear as nvfp4
from halo.kernels.frozen_lora_linear import FrozenFP8Weight, fp8_rowwise_backward_dx
from halo.kernels.frozen_nvfp4_linear import (
    nvfp4_abs_amax,
    nvfp4_bwd_global_scale_from_fp8_scale,
    nvfp4_mm,
    nvfp4_mm_prequant,
    nvfp4_quantized_nbytes,
    quantize_bwd_from_fp8,
    quantize_nvfp4_swizzled,
    supports_frozen_nvfp4_device,
    warm_frozen_nvfp4_kernels,
)
from tests.common.harness import cuda_syncs_are_errors, gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_BF16_GEMM_REL_TOL = 0.16
_KERNEL_FUNCTIONS = (
    nvfp4._global_scale_kernel,
    nvfp4._quantize_nvfp4_kernel,
    nvfp4._quantize_bwd_from_fp8_kernel,
)


def test_quantization_matches_cpu_bytes_and_midpoints():
    gen = torch.Generator().manual_seed(211)
    for dtype in (torch.bfloat16, torch.float16):
        for rows, cols in ((1, 16), (127, 80), (257, 6656)):
            x = torch.randn(rows, 2 * cols, generator=gen, dtype=dtype)[:, ::2]
            x[0, :16] = 0
            for a, e in zip(
                quantize_nvfp4_swizzled(x.to("cuda", memory_format=torch.preserve_format)),
                quantize_nvfp4_swizzled(x),
                strict=True,
            ):
                assert torch.equal(a.cpu().view(torch.uint8), e.view(torch.uint8)) if a.ndim else torch.equal(a.cpu(), e)
    m = torch.zeros((1, 32), dtype=torch.bfloat16, device="cuda")
    m[0, :16] = torch.tensor(
        (0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, 6.0), device="cuda"
    )
    m[0, 16] = 2688.0
    q, _, gs = quantize_nvfp4_swizzled(m)
    assert torch.equal(q.view(torch.uint8)[0, :8], torch.tensor((0x80, 0x80, 0xA2, 0xA2, 0xC4, 0xC4, 0xE6, 0x76), dtype=torch.uint8, device="cuda"))
    assert gs == 1


def test_abs_amax_streaming_cached_and_zero_spills():
    gen = torch.Generator(device="cuda").manual_seed(241)
    for dtype in (torch.bfloat16, torch.float16):
        x = torch.randn(131, 512, device="cuda", generator=gen, dtype=dtype)
        for view in (x, x[:, ::2]):
            expected = view.abs().amax().float()
            nvfp4_abs_amax(view)
            with cuda_syncs_are_errors():
                actual = nvfp4_abs_amax(view)
            assert torch.equal(actual, expected)
            for a, b in zip(quantize_nvfp4_swizzled(view), quantize_nvfp4_swizzled(view, amax=expected), strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)) if a.ndim else torch.equal(a, b)
    for special in (0.0, float("inf"), -float("inf"), float("nan")):
        t = torch.zeros((4, 32), device="cuda", dtype=torch.bfloat16) if special == 0.0 else torch.ones((4, 32), device="cuda", dtype=torch.bfloat16)
        if special != 0.0:
            t[2, 7] = special
        got = nvfp4_abs_amax(t)
        assert torch.isnan(got) if special != special else got.item() == abs(special)

    for n, k in ((48, 17), (128, 128), (192, 128), (1280, 128), (8704, 6656), (6656, 19968), (39936, 6656)):
        w = torch.randn(n, k, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.1
        if n >= 128:
            w[0].zero_()
        fp8 = FrozenFP8Weight.from_tensor(w)
        gs = nvfp4_bwd_global_scale_from_fp8_scale(fp8.w_scale)
        qb, sb, gb = quantize_bwd_from_fp8(fp8.w_fp8, fp8.w_scale, global_scale=gs)
        assert torch.equal(gb, gs)
        if n <= 1280:
            rq, rs, rg = quantize_bwd_from_fp8(fp8.w_fp8.cpu(), fp8.w_scale.cpu(), global_scale=gs.cpu())
            assert torch.equal(qb.cpu().view(torch.uint8), rq.view(torch.uint8))
            assert torch.equal(sb.cpu().view(torch.uint8), rs.view(torch.uint8))

    w_s = torch.randn(512, 256, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.15
    dy_s = torch.randn(129, 512, device="cuda", generator=gen, dtype=torch.bfloat16)
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        fp8_s = FrozenFP8Weight.from_tensor(w_s)
        dx_stream = fp8_rowwise_backward_dx(dy_s, fp8_s)
        with cuda_syncs_are_errors():
            dx_stream_nosync = fp8_rowwise_backward_dx(dy_s, fp8_s)
        assert torch.equal(dx_stream, dx_stream_nosync) and fp8_s.w_nvfp4_bwd_cache is None
        added = fp8_s.cache_col_major()
        assert added == nvfp4_quantized_nbytes(256, 512) and fp8_s.w_nvfp4_bwd_cache is not None
        with cuda_syncs_are_errors():
            dx_cached = fp8_rowwise_backward_dx(dy_s, fp8_s)
        assert torch.equal(dx_stream, dx_cached) and fro_rel_err(dx_stream, dy_s @ w_s) < _BF16_GEMM_REL_TOL
        w_bwd, scale_bwd, gs_bwd = fp8_s.w_nvfp4_bwd_cache
        q_dy, s_dy, g_dy = quantize_nvfp4_swizzled(dy_s)
        assert torch.equal(nvfp4_mm_prequant(q_dy, s_dy, g_dy, w_bwd, scale_bwd, gs_bwd, dy_s.dtype), dx_cached)
        assert torch.equal(nvfp4_mm(dy_s, w_bwd, scale_bwd, gs_bwd, amax=nvfp4_abs_amax(dy_s)), dx_cached)
        fp8_s.clear_col_major_cache()
        assert fp8_s.w_nvfp4_bwd_cache is None

    compiled = nvfp4._quantize_bwd_from_fp8_kernel[(128 // nvfp4._BWD_FP8_BK, 2)](
        torch.zeros((128, 128), device="cuda", dtype=torch.float8_e4m3fn),
        torch.ones((128,), device="cuda", dtype=torch.float32),
        torch.ones((), device="cuda", dtype=torch.float32),
        torch.empty((128, 64), device="cuda", dtype=torch.uint8),
        torch.empty((1024,), device="cuda", dtype=torch.float8_e4m3fn),
        128,
        128,
        128,
        64,
        2,
        BK=nvfp4._BWD_FP8_BK,
        BN=nvfp4._BWD_FP8_BN,
        num_warps=nvfp4._BWD_FP8_NUM_WARPS,
        enable_fp_fusion=False,
    )
    assert compiled.n_spills == 0, f"quantize_bwd_from_fp8 spills={compiled.n_spills}"


def _compiled_variants() -> int:
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in _KERNEL_FUNCTIONS)


def test_warmup_covers_runtime_shape_variants():
    for kernel in _KERNEL_FUNCTIONS:
        kernel.device_caches.clear()
    model = nn.ModuleList(
        nn.Linear(128, 128, bias=False, device="cuda", dtype=dtype) for dtype in (torch.bfloat16, torch.float16)
    )
    with env_pinned("HALO_FROZEN_FP8_BASE", "1"), env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        warm_frozen_nvfp4_kernels(model)
    warmed = _compiled_variants()
    assert warmed > 0
    for dtype in (torch.bfloat16, torch.float16):
        for m, k, n in ((1, 128, 256), (17, 256, 128), (129, 384, 512)):
            w_bwd, s_bwd, gs_bwd = quantize_bwd_from_fp8(
                torch.zeros((n, k), device="cuda", dtype=torch.float8_e4m3fn),
                torch.ones((n,), device="cuda", dtype=torch.float32),
                out_dtype=dtype,
            )
            nvfp4_mm(torch.ones(m, n, device="cuda", dtype=dtype), w_bwd, s_bwd, gs_bwd)
    assert _compiled_variants() == warmed


@gpu_test_main(exact_world_size=1, prefix="frozen_nvfp4_linear", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    checks = {}
    record_check(checks, "quantization_bytes_and_midpoints", test_quantization_matches_cpu_bytes_and_midpoints)
    record_check(checks, "abs_amax_streaming_cached_spills", test_abs_amax_streaming_cached_and_zero_spills)
    record_check(checks, "warmup_runtime_shapes", test_warmup_covers_runtime_shape_variants)
    return {"checks": checks}


if __name__ == "__main__":
    if not torch.cuda.is_available() or not supports_frozen_nvfp4_device(torch.device("cuda")):
        print("SKIP: frozen NVFP4 requires Blackwell SM100+ and float4_e2m1fn_x2 support")
    else:
        run()
