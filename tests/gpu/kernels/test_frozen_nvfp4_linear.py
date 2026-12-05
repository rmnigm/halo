"""Blackwell NVFP4 parity, LoRA activation pruning and optional CUDA-event microbenchmarks."""

from __future__ import annotations

import argparse
import functools

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_pinned
from halo.kernels import frozen_nvfp4_linear as nvfp4
from halo.kernels.frozen_lora_linear import (
    FrozenFP8Weight,
    FrozenNVFP4LinearWithFusedLoRA,
    fp8_rowwise_backward_dx,
    fp8_rowwise_forward,
)
from halo.kernels.frozen_nvfp4_linear import (
    FrozenNVFP4Weight,
    dequantize_nvfp4,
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
from halo.kernels.lora_dropout_linear import X_SRC_CENTERED_RMSNORM, X_SRC_PACKED_SILU_MUL, X_SRC_SIGMOID_MUL
from tests.common.harness import cuda_syncs_are_errors, gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_DECODED_GEMM_REL_TOL = 0.01
_BF16_GEMM_REL_TOL = 0.16
_RECONSTRUCTED_GRAD_REL_TOL = 0.025
_KERNEL_FUNCTIONS = (
    nvfp4._global_scale_kernel,
    nvfp4._abs_amax_kernel,
    nvfp4._quantize_nvfp4_kernel,
    nvfp4._quantize_bwd_from_fp8_kernel,
    nvfp4._dequantize_nvfp4_kernel,
)
_BENCH_SHAPES = (
    ("scaled_mm_1k", 1024, 5120, 12288),
    ("scaled_mm_4k", 4096, 5120, 12288),
    ("muse_gate_up", 1024, 6656, 39936),
    ("muse_down", 1024, 19968, 6656),
)


def test_quantization_matches_cpu_bytes():
    gen = torch.Generator().manual_seed(211)
    for dtype in (torch.bfloat16, torch.float16):
        for rows, cols in ((1, 16), (3, 48), (127, 80), (129, 128), (257, 6656)):
            x = torch.randn(rows, 2 * cols, generator=gen, dtype=dtype)[:, ::2]
            x[0, :16] = 0
            expected = quantize_nvfp4_swizzled(x)
            actual = quantize_nvfp4_swizzled(x.to("cuda", memory_format=torch.preserve_format))
            for a, e in zip(actual, expected, strict=True):
                if a.ndim:
                    assert torch.equal(a.cpu().view(torch.uint8), e.view(torch.uint8))
                else:
                    assert torch.equal(a.cpu(), e)
    for magnitude in (0.0, 1e-30, 1e30):
        x = torch.linspace(-1, 1, 129 * 128).reshape(129, 128).mul(magnitude).to(torch.bfloat16)
        actual, expected = quantize_nvfp4_swizzled(x.cuda()), quantize_nvfp4_swizzled(x)
        for a, e in zip(actual, expected, strict=True):
            assert torch.equal(a.cpu().view(torch.uint8), e.view(torch.uint8)) if a.ndim else torch.equal(a.cpu(), e)


def test_scaled_mm_decoding_and_global_scale_direction():
    gen = torch.Generator(device="cuda").manual_seed(223)
    for rows in (1, 17, 129, 256):
        for amplitude in (0.001, 1.0, 1000.0):
            x = torch.randn(rows, 256, device="cuda", generator=gen, dtype=torch.bfloat16) * amplitude
            weight = torch.randn(384, 256, device="cuda", generator=gen, dtype=torch.bfloat16) / amplitude
            grad = torch.randn(rows, 384, device="cuda", generator=gen, dtype=torch.bfloat16) * amplitude
            frozen = FrozenNVFP4Weight.from_tensor(weight)
            xq, xs, xg = quantize_nvfp4_swizzled(x)
            gq, gs, gg = quantize_nvfp4_swizzled(grad)
            decoded_x = dequantize_nvfp4(xq, xs, xg, out_dtype=torch.float32)
            decoded_grad = dequantize_nvfp4(gq, gs, gg, out_dtype=torch.float32)
            decoded_fwd = frozen.dequantize(out_dtype=torch.float32)
            decoded_bwd = dequantize_nvfp4(
                frozen.w_bwd, frozen.scale_bwd, frozen.global_scale_bwd, out_dtype=torch.float32
            )
            output, dx = frozen.forward(x), frozen.backward_dx(grad)
            assert fro_rel_err(output, decoded_x @ decoded_fwd.t()) < _DECODED_GEMM_REL_TOL
            assert fro_rel_err(dx, decoded_grad @ decoded_bwd.t()) < _DECODED_GEMM_REL_TOL
            assert fro_rel_err(output, F.linear(x, weight)) < _BF16_GEMM_REL_TOL
            assert fro_rel_err(dx, grad @ weight) < _BF16_GEMM_REL_TOL


def test_zero_tensor_and_no_host_sync():
    x = torch.zeros((129, 256), device="cuda", dtype=torch.bfloat16)
    frozen = FrozenNVFP4Weight.from_tensor(torch.ones((384, 256), device="cuda", dtype=torch.bfloat16))
    frozen.forward(x)
    with cuda_syncs_are_errors():
        q, scales, global_scale = quantize_nvfp4_swizzled(x)
        output = frozen.forward(x)
        dx = frozen.backward_dx(torch.zeros((129, 384), device="cuda", dtype=torch.bfloat16))
    assert torch.count_nonzero(q.view(torch.uint8)) == 0
    assert torch.isfinite(scales.float()).all() and torch.isfinite(global_scale) and global_scale > 0
    assert torch.count_nonzero(output) == torch.count_nonzero(dx) == 0


def test_midpoint_codes_and_signed_zero():
    x = torch.zeros((1, 32), dtype=torch.bfloat16, device="cuda")
    x[0, :16] = torch.tensor(
        (0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, 6.0),
        device="cuda",
    )
    x[0, 16] = 2688.0
    q, _, global_scale = quantize_nvfp4_swizzled(x)
    expected = torch.tensor((0x80, 0x80, 0xA2, 0xA2, 0xC4, 0xC4, 0xE6, 0x76), dtype=torch.uint8, device="cuda")
    assert torch.equal(q.view(torch.uint8)[0, :8], expected)
    assert global_scale == 1


def test_output_rescaling_preserves_complementary_and_tiny_scales():
    for x_value, weight_value in ((1e35, 1e-35), (1e-35, 1e35), (1e-15, 1e-15)):
        x = torch.full((3, 128), x_value, dtype=torch.bfloat16, device="cuda")
        source = torch.full((128, 128), weight_value, dtype=torch.bfloat16, device="cuda")
        weight = FrozenNVFP4Weight.from_tensor(source)
        output = weight.forward(x)
        reference = (x.cpu().double() @ source.cpu().double().t()).to(torch.bfloat16)
        assert torch.isfinite(output).all()
        assert torch.count_nonzero(output) == output.numel()
        assert fro_rel_err(output.cpu(), reference) < 0.04


def test_hadamard_and_fp8_bwd_nvfp4_parity():
    gen = torch.Generator(device="cuda").manual_seed(239)
    x = torch.randn(129, 256, device="cuda", generator=gen, dtype=torch.bfloat16)
    w = torch.randn(384, 256, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.1
    dy = torch.randn(129, 384, device="cuda", generator=gen, dtype=torch.bfloat16)

    q_gpu, s_gpu, g_gpu = quantize_nvfp4_swizzled(x, hadamard=True)
    q_cpu, s_cpu, g_cpu = quantize_nvfp4_swizzled(x.cpu(), hadamard=True)
    assert torch.equal(q_gpu.cpu().view(torch.uint8), q_cpu.view(torch.uint8))
    assert torch.equal(s_gpu.cpu().view(torch.uint8), s_cpu.view(torch.uint8))
    assert torch.equal(g_gpu.cpu(), g_cpu)
    torch.testing.assert_close(
        dequantize_nvfp4(q_gpu, s_gpu, g_gpu, hadamard=True).cpu(),
        dequantize_nvfp4(q_cpu, s_cpu, g_cpu, hadamard=True),
        rtol=1e-5,
        atol=1e-5,
    )

    frozen_h = FrozenNVFP4Weight.from_tensor(w, hadamard=True)
    assert fro_rel_err(frozen_h.forward(x), F.linear(x, w)) < _BF16_GEMM_REL_TOL
    assert fro_rel_err(frozen_h.backward_dx(dy), dy @ w) < _BF16_GEMM_REL_TOL

    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        fp8 = FrozenFP8Weight.from_tensor(w)
        assert fp8.uses_nvfp4_bwd_cache
        added = fp8.cache_col_major()
        assert added == nvfp4_quantized_nbytes(256, 384)
        assert fp8.w_nvfp4_bwd_cache is not None and fp8.w_col_cache is None
        dx = fp8_rowwise_backward_dx(dy, fp8, "fp8_bwd")
        with cuda_syncs_are_errors():
            dx_nosync = fp8_rowwise_backward_dx(dy, fp8, "fp8_bwd")
        assert torch.equal(dx, dx_nosync)
        assert fro_rel_err(dx, dy @ w) < _BF16_GEMM_REL_TOL
        fp8.clear_col_major_cache()
        assert fp8.w_nvfp4_bwd_cache is None


def _compiled_variants() -> int:
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in _KERNEL_FUNCTIONS)


def test_warmup_covers_runtime_shape_variants():
    for kernel in _KERNEL_FUNCTIONS:
        kernel.device_caches.clear()
    model = nn.ModuleList(
        nn.Linear(128, 128, bias=False, device="cuda", dtype=dtype) for dtype in (torch.bfloat16, torch.float16)
    )
    with env_pinned("HALO_FROZEN_NVFP4_BASE", "all"):
        warm_frozen_nvfp4_kernels(model)
    warmed = _compiled_variants()
    assert warmed > 0
    for dtype in (torch.bfloat16, torch.float16):
        for m, k, n in ((1, 128, 256), (17, 256, 128), (129, 384, 512)):
            source = torch.ones(n, k, device="cuda", dtype=dtype)
            weight = (
                FrozenNVFP4Weight.from_slices((source[:128], source[128:]))
                if n > 128
                else FrozenNVFP4Weight.from_tensor(source)
            )
            weight.forward(torch.ones(m, k, device="cuda", dtype=dtype))
            weight.backward_dx(torch.ones(m, n, device="cuda", dtype=dtype))
            weight.dequantize(1, n - 2)
            quantize_bwd_from_fp8(
                torch.zeros((n, k), device="cuda", dtype=torch.float8_e4m3fn),
                torch.ones((n,), device="cuda", dtype=torch.float32),
                out_dtype=dtype,
            )
    assert _compiled_variants() == warmed


def test_single_pass_quantize_bwd_from_fp8_streaming_and_abs_amax():
    gen = torch.Generator(device="cuda").manual_seed(241)
    # Single-pass abs-amax: contiguous, strided, zeros, extremes, inf, NaN, zero host sync.
    for dtype in (torch.bfloat16, torch.float16):
        x = torch.randn(131, 512, device="cuda", generator=gen, dtype=dtype)
        for view in (x, x[:, ::2]):
            expected = view.abs().amax().float()
            nvfp4_abs_amax(view)
            with cuda_syncs_are_errors():
                actual = nvfp4_abs_amax(view)
            assert torch.equal(actual, expected)
            q_a, s_a, g_a = quantize_nvfp4_swizzled(view)
            q_b, s_b, g_b = quantize_nvfp4_swizzled(view, amax=expected)
            assert torch.equal(q_a.view(torch.uint8), q_b.view(torch.uint8))
            assert torch.equal(s_a.view(torch.uint8), s_b.view(torch.uint8))
            assert torch.equal(g_a, g_b)
    for special in (0.0, float("inf"), -float("inf"), float("nan")):
        t = torch.ones((4, 32), device="cuda", dtype=torch.bfloat16)
        t[2, 7] = special
        if special == 0.0:
            t.zero_()
        got = nvfp4_abs_amax(t)
        if special != special:
            assert torch.isnan(got)
        else:
            assert got.item() == abs(special)

    # Single-pass FP8 -> NVFP4 backward across Muse Glimmer & edge shapes, zero rows, and both Hadamard modes.
    for n, k in ((48, 17), (128, 128), (1280, 128), (8704, 6656), (6656, 19968), (39936, 6656)):
        w = torch.randn(n, k, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.1
        if n >= 128:
            w[0].zero_()
        fp8 = FrozenFP8Weight.from_tensor(w)
        for hadamard in (False, True) if n <= 1280 else (False,):
            gs = nvfp4_bwd_global_scale_from_fp8_scale(fp8.w_scale, hadamard=hadamard)
            qb, sb, gb = quantize_bwd_from_fp8(fp8.w_fp8, fp8.w_scale, hadamard=hadamard, global_scale=gs)
            assert torch.equal(gb, gs)
            if n <= 1280:
                deq_t = (fp8.w_fp8.float() * fp8.w_scale.reshape(-1, 1)).t()
                rq, rs, rg = quantize_bwd_from_fp8(
                    fp8.w_fp8.cpu(), fp8.w_scale.cpu(), hadamard=hadamard, global_scale=gs.cpu()
                )
                assert torch.equal(qb.cpu().view(torch.uint8), rq.view(torch.uint8))
                assert torch.equal(sb.cpu().view(torch.uint8), rs.view(torch.uint8))
                assert torch.equal(gb.cpu(), rg)
                assert fro_rel_err(dequantize_nvfp4(qb, sb, gb, hadamard=hadamard), deq_t) < 0.12

    # Streaming uncached NVFP4 backward matches cached NVFP4 backward bit-for-bit with zero host sync.
    w_s = torch.randn(512, 256, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.15
    dy_s = torch.randn(129, 512, device="cuda", generator=gen, dtype=torch.bfloat16)
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"), env_pinned("HALO_FROZEN_FP8_BWD_NVFP4_STREAMING", "1"):
        fp8_s = FrozenFP8Weight.from_tensor(w_s)
        assert fp8_s.w_nvfp4_bwd_cache is None and fp8_s.w_col_cache is None
        dx_stream = fp8_rowwise_backward_dx(dy_s, fp8_s, "fp8_bwd")
        with cuda_syncs_are_errors():
            dx_stream_nosync = fp8_rowwise_backward_dx(dy_s, fp8_s, "fp8_bwd")
        assert torch.equal(dx_stream, dx_stream_nosync)
        assert fp8_s.w_nvfp4_bwd_cache is None and fp8_s.w_col_cache is None
        fp8_s.cache_col_major()
        dx_cached = fp8_rowwise_backward_dx(dy_s, fp8_s, "fp8_bwd")
        assert torch.equal(dx_stream, dx_cached)
        assert fro_rel_err(dx_stream, dy_s @ w_s) < _BF16_GEMM_REL_TOL
        # Verify nvfp4_mm_prequant matches nvfp4_mm directly.
        w_bwd, scale_bwd, gs_bwd, _ = fp8_s.w_nvfp4_bwd_cache
        q_dy, s_dy, g_dy = quantize_nvfp4_swizzled(dy_s)
        assert torch.equal(nvfp4_mm_prequant(q_dy, s_dy, g_dy, w_bwd, scale_bwd, gs_bwd, dy_s.dtype), dx_cached)
        assert torch.equal(nvfp4_mm(dy_s, w_bwd, scale_bwd, gs_bwd, amax=nvfp4_abs_amax(dy_s)), dx_cached)

    # Verify 0 register spills on live GPU for both new Triton kernels.
    w_probe = torch.zeros((128, 128), device="cuda", dtype=torch.float8_e4m3fn)
    s_probe = torch.ones((128,), device="cuda", dtype=torch.float32)
    g_probe = torch.ones((), device="cuda", dtype=torch.float32)
    q_probe = torch.empty((128, 64), device="cuda", dtype=torch.uint8)
    sc_probe = torch.empty((1024,), device="cuda", dtype=torch.float8_e4m3fn)
    for hadamard in (False, True):
        compiled = nvfp4._quantize_bwd_from_fp8_kernel[(4, 2)](
            w_probe,
            s_probe,
            g_probe,
            q_probe,
            sc_probe,
            128,
            128,
            128,
            64,
            2,
            BK=nvfp4._BWD_FP8_BK,
            BN=nvfp4._BWD_FP8_BN,
            USE_HADAMARD=hadamard,
            num_warps=4,
            enable_fp_fusion=False,
        )
        assert compiled.n_spills == 0, f"quantize_bwd_from_fp8 (hadamard={hadamard}) spills={compiled.n_spills}"
    x_probe = torch.zeros((128, 128), device="cuda", dtype=torch.bfloat16)
    bits_probe = torch.zeros((), device="cuda", dtype=torch.int32)
    compiled_amax = nvfp4._abs_amax_kernel[(2,)](
        x_probe, bits_probe, 128, 128, 128, 1, 128 * 128, BLOCK=nvfp4._AMAX_BLOCK, IS_CONTIGUOUS=True, num_warps=8
    )
    assert compiled_amax.n_spills == 0, f"abs_amax spills={compiled_amax.n_spills}"


def _fused_lora_result(x, frozen, wa, wb, cot, dropout_p, source):
    xi, ai, bi = (t.detach().clone().requires_grad_() for t in (x, wa, wb))
    torch.manual_seed(229)
    tail = (ai, bi, source) if source is not None else (ai, bi)
    output = FrozenNVFP4LinearWithFusedLoRA.apply(xi, frozen, ((0, wb.shape[0], 2.0),), dropout_p, *tail)
    saves_x = xi.data_ptr() in {t.data_ptr() for t in output.grad_fn.saved_tensors}
    output.backward(cot)
    return output.detach(), xi.grad, ai.grad, bi.grad, saves_x


def test_fused_dropout_and_activation_pruning():
    gen = torch.Generator(device="cuda").manual_seed(227)
    m, k, n, rank = 257, 512, 256, 16
    h = torch.randn(m, k, generator=gen, device="cuda", dtype=torch.bfloat16)
    norm = torch.randn(k, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1
    rstd = torch.rsqrt(h.float().square().mean(dim=1) + 1e-5)
    gu = torch.randn(m, 2 * k, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    gate = torch.randn(m, k, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    frozen = FrozenNVFP4Weight.from_tensor(
        torch.randn(n, k, generator=gen, device="cuda", dtype=torch.bfloat16) * k**-0.5
    )
    wa = torch.randn(rank, k, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02
    wb = torch.randn(n, rank, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02
    cot = torch.randn(m, n, generator=gen, device="cuda", dtype=torch.bfloat16)
    cases = (
        (((h.float() * rstd[:, None]) * (1.0 + norm.float())).to(h.dtype), (X_SRC_CENTERED_RMSNORM, h, norm, rstd)),
        ((F.silu(gu[:, :k].float()) * gu[:, k:].float()).to(h.dtype), (X_SRC_PACKED_SILU_MUL, gu)),
        ((h.float() * torch.sigmoid(gate.float())).to(h.dtype), (X_SRC_SIGMOID_MUL, h, gate)),
    )
    for x, source in cases:
        for dropout_p in (0.0, 0.05):
            reference = _fused_lora_result(x, frozen, wa, wb, cot, dropout_p, None)
            actual = _fused_lora_result(x, frozen, wa, wb, cot, dropout_p, source)
            assert reference[4] and not actual[4]
            assert torch.equal(actual[0], reference[0]) and torch.equal(actual[1], reference[1])
            assert torch.equal(actual[3], reference[3])
            assert fro_rel_err(actual[2], reference[2]) < _RECONSTRUCTED_GRAD_REL_TOL
            assert torch.isfinite(actual[1]).all() and torch.isfinite(actual[2]).all()


def _time_ms(function) -> list[float]:
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(3):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 20)
    return samples


def _bf16_backward(grad, weight):
    return grad @ weight


def _microbenchmarks() -> dict[str, list[float]]:
    results = {}
    gen = torch.Generator(device="cuda").manual_seed(233)
    for label, m, k, n in _BENCH_SHAPES:
        x = torch.randn(m, k, device="cuda", generator=gen, dtype=torch.bfloat16)
        weight = torch.randn(n, k, device="cuda", generator=gen, dtype=torch.bfloat16) * k**-0.5
        grad = torch.randn(m, n, device="cuda", generator=gen, dtype=torch.bfloat16)
        nvfp4, fp8 = FrozenNVFP4Weight.from_tensor(weight), FrozenFP8Weight.from_tensor(weight)
        fp8.cache_col_major()
        assert fro_rel_err(nvfp4.forward(x), F.linear(x, weight)) < _BF16_GEMM_REL_TOL
        assert fro_rel_err(nvfp4.backward_dx(grad), grad @ weight) < _BF16_GEMM_REL_TOL
        operations = (
            ("quantize", functools.partial(quantize_nvfp4_swizzled, x)),
            ("nvfp4_fwd", functools.partial(nvfp4.forward, x)),
            ("nvfp4_dx", functools.partial(nvfp4.backward_dx, grad)),
            ("fp8_fwd", functools.partial(fp8_rowwise_forward, x, fp8)),
            ("fp8_dx_cached", functools.partial(fp8_rowwise_backward_dx, grad, fp8, "fp8_bwd")),
            ("bf16_fwd", functools.partial(F.linear, x, weight)),
            ("bf16_dx", functools.partial(_bf16_backward, grad, weight)),
        )
        for name, operation in operations:
            times = _time_ms(operation)
            results[f"{label}.{name}_ms"] = times
            print(f"[bench] {label} M={m} K={k} N={n} {name}: {times} ms")
        del nvfp4, fp8, weight, x, grad, operations
    return results


@gpu_test_main(exact_world_size=1, prefix="frozen_nvfp4_linear", partial_state=False)
def run(ctx) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", action="store_true", help="Time quantization and forward/backward after parity."
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    checks = {}
    record_check(checks, "quantization_bytes", test_quantization_matches_cpu_bytes)
    record_check(checks, "scaled_mm_decoding", test_scaled_mm_decoding_and_global_scale_direction)
    record_check(checks, "zeros_and_no_host_sync", test_zero_tensor_and_no_host_sync)
    record_check(checks, "midpoints_and_signed_zero", test_midpoint_codes_and_signed_zero)
    record_check(checks, "rescale_extremes", test_output_rescaling_preserves_complementary_and_tiny_scales)
    record_check(checks, "hadamard_and_fp8_bwd_nvfp4", test_hadamard_and_fp8_bwd_nvfp4_parity)
    record_check(checks, "warmup_runtime_shapes", test_warmup_covers_runtime_shape_variants)
    record_check(
        checks, "bwd_from_fp8_streaming_and_abs_amax", test_single_pass_quantize_bwd_from_fp8_streaming_and_abs_amax
    )
    record_check(checks, "fused_dropout_and_x_source", test_fused_dropout_and_activation_pruning)
    metrics = {"diagnostics": _microbenchmarks()} if args.benchmark and all(checks.values()) else {}
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    if not torch.cuda.is_available() or not supports_frozen_nvfp4_device(torch.device("cuda")):
        print("SKIP: frozen NVFP4 requires Blackwell SM100+ and float4_e2m1fn_x2 support")
    else:
        run()
