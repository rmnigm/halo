#!/usr/bin/env python
"""CUDA Triton parity, Philox mask consistency, distribution, 64-bit overflow, warmup, and microbenchmark checks for
``halo/kernels/lora_dropout_linear.py`` across release LoRA shapes (M up to 32768, K in {2304, 4096, 6656, 19968},
R in {16, 32, 64}, 1..3 branches, bf16/fp16/fp32)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels import lora_dropout_linear as kernels
from halo.kernels.lora_dropout_linear import (
    X_SRC_CENTERED_RMSNORM,
    X_SRC_PACKED_SILU_MUL,
    X_SRC_SIGMOID_MUL,
    fused_add_dropout_lora_a_dx_,
    fused_dropout_lora_a_dwa,
    fused_dropout_lora_a_fwd,
    fused_dropout_lora_a_group,
    sample_lora_dropout_seeds,
    supports_fused_lora_dropout_linear,
    warm_lora_dropout_linear,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DTYPE_TOLS = (
    (torch.float32, 1e-5),
    (torch.float16, 2e-2),
    (torch.bfloat16, 2.5e-2),
)

_KERNEL_FUNCTIONS = (
    kernels._lora_dropout_fwd_kernel,
    kernels._lora_dropout_dwa_kernel,
    kernels._lora_dropout_dx_kernel,
    kernels._grouped_split_reduce_cast_kernel,
)


@triton.jit
def _ref_philox_mask_kernel(
    out_ptr,
    M: tl.int32,
    K: tl.int32,
    seed: tl.int64,
    row_offset: tl.int64,
    thresh_u16: tl.int32,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rk = tl.program_id(1) * BK + tl.arange(0, BK)
    mask = (rm[:, None] < M) & (rk[None, :] < K)
    oct_stride = (K + 7) // 8
    o = rk // 8
    lane = rk % 8
    offs = (rm[:, None].to(tl.int64) + row_offset) * oct_stride + o[None, :].to(tl.int64)
    r0, r1, r2, r3 = tl.randint4x(seed, offs, n_rounds=7)
    r_pair = lane // 2
    r = tl.where(r_pair[None, :] == 0, r0, tl.where(r_pair[None, :] == 1, r1, tl.where(r_pair[None, :] == 2, r2, r3)))
    u = r.to(tl.uint32, bitcast=True)
    u16 = tl.where((lane[None, :] & 1) == 0, u & 0xFFFF, u >> 16).to(tl.int32)
    keep = (u16 >= thresh_u16).to(tl.float32)
    tl.store(out_ptr + rm[:, None].to(tl.int64) * K + rk[None, :], keep, mask=mask)


def _materialize_ref_mask(m: int, k: int, p: float, seed: int, *, row_offset: int = 0) -> torch.Tensor:
    if p == 0.0:
        return torch.ones((m, k), device="cuda", dtype=torch.float32)
    out = torch.empty((m, k), device="cuda", dtype=torch.float32)
    norm_seed = kernels._normalize_seed(seed)
    thresh_u16 = kernels._dropout_thresh_u16(p)
    grid = (triton.cdiv(m, 64), triton.cdiv(k, 64))
    _ref_philox_mask_kernel[grid](out, m, k, norm_seed, row_offset, thresh_u16, BM=64, BK=64)
    return out


def _assert_close_rel(actual: torch.Tensor, reference: torch.Tensor, tol: float, label: str) -> None:
    err = fro_rel_err(actual, reference)
    assert err < tol, f"{label}: fro_rel_err={err:.3e} >= {tol:.3e}"


def test_p0_exact_parity(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(11)
    # Cover every (num_branches, R, K) requested, including odd M and split/non-split regimes.
    cases = (
        (1, 16, 2304, 1024),
        (2, 32, 4096, 1025),
        (3, 64, 6656, 2048),
        (1, 64, 19968, 2048),
        (2, 64, 6656, 4096),
        (3, 32, 2304, 513),
    )
    for num_branches, rank, k, m in cases:
        base_x = torch.randn(m, k, generator=gen, device="cuda", dtype=dtype) * 0.5
        base_ws = [torch.randn(rank, k, generator=gen, device="cuda", dtype=dtype) * 0.2 for _ in range(num_branches)]
        cots = [torch.randn(m, rank, generator=gen, device="cuda", dtype=dtype) * 0.5 for _ in range(num_branches)]
        dx_base_init = torch.randn(m, k, generator=gen, device="cuda", dtype=dtype) * 0.5

        assert supports_fused_lora_dropout_linear(base_x, base_ws, p=0.0)

        # Autograd group path
        x = base_x.clone().requires_grad_(True)
        ws = [w.clone().requires_grad_(True) for w in base_ws]
        outs = fused_dropout_lora_a_group(x, ws, p=0.0, training=True)
        torch.autograd.backward(outs, cots)

        # Explicit in-place dx_base += path
        dx_base = dx_base_init.clone()
        fused_add_dropout_lora_a_dx_(dx_base, cots, base_ws, 0.0, (0,) * num_branches)

        # Reference fp32 PyTorch F.linear
        rx = base_x.float().requires_grad_(True)
        rws = [w.float().requires_grad_(True) for w in base_ws]
        routs = [F.linear(rx, rw) for rw in rws]
        torch.autograd.backward(routs, [c.float() for c in cots])

        tag = f"p0[{dtype}, B={num_branches}, R={rank}, M={m}, K={k}]"
        for i in range(num_branches):
            _assert_close_rel(outs[i], routs[i], tol, f"{tag} fwd[{i}]")
            _assert_close_rel(ws[i].grad, rws[i].grad, tol, f"{tag} dwa[{i}]")
        _assert_close_rel(x.grad, rx.grad, tol, f"{tag} dx")
        _assert_close_rel(dx_base, dx_base_init.float() + rx.grad, tol, f"{tag} dx_inplace")


def test_dropout_mask_autograd_consistency(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(23)
    p = 0.05
    inv_keep = 1.0 / (1.0 - p)
    m, k, rank = 1029, 2304, 64

    for num_branches in (1, 2, 3):
        base_x = torch.randn(m, k, generator=gen, device="cuda", dtype=dtype) * 0.5
        base_ws = [torch.randn(rank, k, generator=gen, device="cuda", dtype=dtype) * 0.2 for _ in range(num_branches)]
        cots = [torch.randn(m, rank, generator=gen, device="cuda", dtype=dtype) * 0.5 for _ in range(num_branches)]
        dx_base_init = torch.randn(m, k, generator=gen, device="cuda", dtype=dtype) * 0.5
        seeds = sample_lora_dropout_seeds(
            num_branches, generator=torch.Generator(device="cpu").manual_seed(100 + num_branches)
        )

        # Fused autograd forward + backward
        x = base_x.clone().requires_grad_(True)
        ws = [w.clone().requires_grad_(True) for w in base_ws]
        outs = fused_dropout_lora_a_group(x, ws, p=p, training=True, seeds=seeds)
        torch.autograd.backward(outs, cots)

        # Explicit low-level APIs
        hs_exp = fused_dropout_lora_a_fwd(base_x, base_ws, p, seeds)
        dwas_exp = fused_dropout_lora_a_dwa(base_x, cots, p, seeds)
        dx_base = dx_base_init.clone()
        fused_add_dropout_lora_a_dx_(dx_base, cots, base_ws, p, seeds)

        # Independent exact Philox mask reference in fp32
        masks = [_materialize_ref_mask(m, k, p, s) for s in seeds]
        rx = base_x.float().requires_grad_(True)
        rws = [w.float().requires_grad_(True) for w in base_ws]
        routs = [F.linear(rx * masks[i] * inv_keep, rws[i]) for i in range(num_branches)]
        torch.autograd.backward(routs, [c.float() for c in cots])

        tag = f"p005[{dtype}, B={num_branches}]"
        for i in range(num_branches):
            assert torch.equal(outs[i], hs_exp[i]), f"{tag} group vs explicit fwd mismatch"
            assert torch.equal(ws[i].grad, dwas_exp[i]), f"{tag} group vs explicit dwa mismatch"
            _assert_close_rel(outs[i], routs[i], tol, f"{tag} fwd[{i}]")
            _assert_close_rel(ws[i].grad, rws[i].grad, tol, f"{tag} dwa[{i}]")
        _assert_close_rel(x.grad, rx.grad, tol, f"{tag} dx")
        _assert_close_rel(dx_base, dx_base_init.float() + rx.grad, tol, f"{tag} dx_inplace")

        # Adjoint linearity check on fp32: <cots, f(dx_dir, W)> == <dx, dx_dir>
        if dtype == torch.float32:
            dx_dir = torch.randn_like(base_x)
            with torch.no_grad():
                o_dx = fused_dropout_lora_a_fwd(dx_dir, base_ws, p, seeds)
                lhs = sum((o * c).sum() for o, c in zip(o_dx, cots, strict=True))
                rhs = (x.grad * dx_dir).sum()
                rel = (lhs - rhs).abs().item() / max(rhs.abs().item(), 1.0)
                assert rel < 1e-4, f"{tag} dx adjoint rel={rel:.3e}"


def test_bitwise_determinism() -> None:
    gen = torch.Generator(device="cuda").manual_seed(31)
    m, k, r = 4096, 6656, 64
    x = torch.randn(m, k, generator=gen, device="cuda", dtype=torch.bfloat16)
    ws = [torch.randn(r, k, generator=gen, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    cots = [torch.randn(m, r, generator=gen, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    dx_init = torch.randn(m, k, generator=gen, device="cuda", dtype=torch.bfloat16)
    seeds = (123456789012345, 987654321098765, (1 << 62) + 77)

    def run_once():
        hs = fused_dropout_lora_a_fwd(x, ws, 0.05, seeds)
        dwas = fused_dropout_lora_a_dwa(x, cots, 0.05, seeds)
        dx = dx_init.clone()
        fused_add_dropout_lora_a_dx_(dx, cots, ws, 0.05, seeds)
        return (*hs, *dwas, dx)

    first, second = run_once(), run_once()
    for idx, (a, b) in enumerate(zip(first, second, strict=True)):
        assert torch.equal(a, b), f"non-deterministic output at index {idx}"


def test_statistical_distribution() -> None:
    gen = torch.Generator(device="cuda").manual_seed(41)
    m, k, r = 2048, 4096, 64
    x = torch.randn(m, k, generator=gen, device="cuda", dtype=torch.float32) * 0.25
    w = torch.randn(r, k, generator=gen, device="cuda", dtype=torch.float32) * 0.25
    expected_mean = F.linear(x, w)
    # Exact analytical conditional variance of (dropout(x, p) @ W.T): (p / (1 - p)) * (x^2 @ W^2.T)
    base_var_factor = F.linear(x.pow(2), w.pow(2))

    for p in (0.05, 0.3):
        # 1. Mask keep rate and cross-branch independence.
        m0 = _materialize_ref_mask(m, k, p, 10001)
        m1 = _materialize_ref_mask(m, k, p, 20002)
        m2 = _materialize_ref_mask(m, k, p, 30003)
        q = 1.0 - p
        for bi, mask in enumerate((m0, m1, m2)):
            keep_rate = mask.mean().item()
            assert abs(keep_rate - q) < 2e-3, f"p={p} branch {bi} keep_rate={keep_rate:.5f} vs {q:.5f}"
        pair_rate = (m0 * m1).mean().item()
        assert abs(pair_rate - q * q) < 3e-3, f"p={p} branches correlated: P(both)={pair_rate:.5f} vs {q * q:.5f}"

        # 2. Output empirical mean & variance across independent draws vs analytical and F.dropout.
        trials = 16
        fused_sq_err = 0.0
        eager_sq_err = 0.0
        fused_sum = torch.zeros_like(expected_mean)
        for t in range(trials):
            (h_fused,) = fused_dropout_lora_a_fwd(x, [w], p, [10_000_000 + t * 997])
            h_eager = F.linear(F.dropout(x, p=p, training=True), w)
            fused_sum += h_fused
            fused_sq_err += (h_fused - expected_mean).pow(2).mean().item()
            eager_sq_err += (h_eager - expected_mean).pow(2).mean().item()

        emp_mean = fused_sum / trials
        expected_var = (p / (1.0 - p)) * base_var_factor.mean().item()
        fused_var = fused_sq_err / trials
        eager_var = eager_sq_err / trials
        # Sample mean std is sqrt(expected_var / trials); check global mean bias and variance match.
        mean_bias = (emp_mean - expected_mean).mean().abs().item()
        assert mean_bias < 0.05 * (expected_var**0.5), f"p={p} biased mean: {mean_bias:.5f}"
        assert abs(fused_var - expected_var) / expected_var < 0.03, (
            f"p={p} fused_var={fused_var:.5f} vs expected_var={expected_var:.5f} (eager={eager_var:.5f})"
        )
        assert abs(fused_var - eager_var) / eager_var < 0.03, (
            f"p={p} fused_var={fused_var:.5f} vs eager_var={eager_var:.5f}"
        )


def test_large_index_and_offset_overflow() -> None:
    # 1. Real large tensor M=32768, K=19968 (M*K = 654,311,424, bf16 = 1.31 GB, fp32 bytes > 2.6 GB).
    m_big, k_big, r = 32768, 19968, 64
    p = 0.05
    seed = (1 << 62) + 987654321
    gen = torch.Generator(device="cuda").manual_seed(53)
    x = torch.randn(m_big, k_big, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn(r, k_big, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1
    d_ha = torch.randn(m_big, r, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1

    (h,) = fused_dropout_lora_a_fwd(x, [w], p, [seed])
    (dwa,) = fused_dropout_lora_a_dwa(x, [d_ha], p, [seed])
    dx = torch.zeros_like(x)
    fused_add_dropout_lora_a_dx_(dx, [d_ha], [w], p, [seed])

    assert torch.isfinite(h).all() and torch.isfinite(dwa).all() and torch.isfinite(dx).all()
    # Adjoint identity <d_ha, h> == <dwa, w> == <dx, x> holds across all 654M elements!
    s_fwd = (d_ha.float() * h.float()).sum().item()
    s_dwa = (dwa.float() * w.float()).sum().item()
    s_dx = (dx.float() * x.float()).sum().item()
    scale = max(abs(s_fwd), 1.0)
    assert abs(s_fwd - s_dwa) / scale < 2e-2, f"large M*K fwd vs dwa adjoint mismatch: {s_fwd} vs {s_dwa}"
    assert abs(s_fwd - s_dx) / scale < 2e-2, f"large M*K fwd vs dx adjoint mismatch: {s_fwd} vs {s_dx}"
    del x, w, d_ha, h, dwa, dx

    # 2. Synthetic row_offset pushing Philox octet offset > 2^32 (2_000_000 * 2496 = 4.99e9 > 2^32).
    m_s, k_s = 128, 19968
    oct_stride_s = (k_s + 7) // 8
    row_offset = 2_000_000
    wrapped_offset = row_offset - ((1 << 32) // oct_stride_s)
    m_hi = _materialize_ref_mask(m_s, k_s, 0.3, seed, row_offset=row_offset)
    m_lo = _materialize_ref_mask(m_s, k_s, 0.3, seed, row_offset=wrapped_offset)
    assert not torch.equal(m_hi, m_lo), "Philox offset > 2^32 wrapped modulo 2^32!"

    xs = torch.randn(m_s, k_s, generator=gen, device="cuda", dtype=torch.float32) * 0.2
    ws = torch.randn(r, k_s, generator=gen, device="cuda", dtype=torch.float32) * 0.2
    dhas = torch.randn(m_s, r, generator=gen, device="cuda", dtype=torch.float32) * 0.2
    (hs,) = fused_dropout_lora_a_fwd(xs, [ws], 0.3, [seed], row_offset=row_offset)
    (dwas,) = fused_dropout_lora_a_dwa(xs, [dhas], 0.3, [seed], row_offset=row_offset)
    dxs = torch.zeros_like(xs)
    fused_add_dropout_lora_a_dx_(dxs, [dhas], [ws], 0.3, [seed], row_offset=row_offset)

    inv_keep = 1.0 / 0.7
    x_eff = xs * m_hi * inv_keep
    _assert_close_rel(hs, F.linear(x_eff, ws), 1e-4, "offset>2^32 fwd")
    _assert_close_rel(dwas, dhas.T @ x_eff, 1e-4, "offset>2^32 dwa")
    _assert_close_rel(dxs, (dhas @ ws) * m_hi * inv_keep, 1e-4, "offset>2^32 dx")


def test_grouped_split_reduce_cast_parity() -> None:
    gen = torch.Generator(device="cuda").manual_seed(61)
    for out_dtype, tol in DTYPE_TOLS:
        for nb in (1, 2, 3):
            shapes = ((4, 64, 6656), (4, 32, 6656), (4, 48, 6656))[:nb]
            bufs = tuple(torch.randn(s, generator=gen, device="cuda", dtype=torch.float32) for s in shapes)
            got = kernels._reduce_split_buffers(bufs, out_dtype)
            for i, (g, b) in enumerate(zip(got, bufs, strict=True)):
                ref = b.sum(dim=0).to(out_dtype)
                _assert_close_rel(g, ref, tol, f"split_reduce[{out_dtype}, B={nb}, i={i}]")


def test_x_transform_dwa_parity(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(67)
    m, k, rank = 1029, 4096, 64
    for p in (0.0, 0.05):
        for nb in (1, 2, 3):
            d_has = [torch.randn(m, rank, generator=gen, device="cuda", dtype=dtype) * 0.3 for _ in range(nb)]
            seeds = tuple(700001 + i for i in range(nb)) if p > 0.0 else (0,) * nb
            scalings = (2.0, 0.5, 1.5)[:nb]

            # 1. centered_rms_norm
            h = torch.randn(m, k, generator=gen, device="cuda", dtype=dtype) * 0.5
            w_norm = torch.randn(k, generator=gen, device="cuda", dtype=dtype) * 0.2
            rstd = torch.rsqrt(h.float().pow(2).mean(dim=-1) + 1e-5)
            x_rms = ((h.float() * rstd[:, None]) * (1.0 + w_norm.float()[None, :])).to(dtype)

            # 2. packed_silu_mul
            gate_up = torch.randn(m, 2 * k, generator=gen, device="cuda", dtype=dtype) * 0.5
            g_h, u_h = gate_up[:, :k].float(), gate_up[:, k:].float()
            x_glu = (g_h * torch.sigmoid(g_h) * u_h).to(dtype)

            # 3. sigmoid_mul (strided gate slice)
            attn_out = torch.randn(m, k, generator=gen, device="cuda", dtype=dtype) * 0.5
            qkvg = torch.randn(m, 2 * k + 512, generator=gen, device="cuda", dtype=dtype) * 0.5
            gate = qkvg[:, k + 512 :]
            x_sig = (attn_out.float() * torch.sigmoid(gate.float())).to(dtype)

            for name, x_src, x_ref in (
                ("centered_rms", (X_SRC_CENTERED_RMSNORM, h, w_norm, rstd), x_rms),
                ("packed_silu", (X_SRC_PACKED_SILU_MUL, gate_up), x_glu),
                ("sigmoid_mul", (X_SRC_SIGMOID_MUL, attn_out, gate), x_sig),
            ):
                got = fused_dropout_lora_a_dwa(None, d_has, p, seeds, scalings=scalings, x_source=x_src)
                ref = fused_dropout_lora_a_dwa(x_ref, d_has, p, seeds, scalings=scalings)
                for i in range(nb):
                    _assert_close_rel(got[i], ref[i], tol, f"x_transform[{name},{dtype},p={p},B={nb},i={i}]")


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def test_warmup_prevents_mid_step_recompilation() -> None:
    _clear_kernel_caches()
    assert _compiled_binaries() == 0
    warm_lora_dropout_linear(
        torch.device("cuda"),
        torch.bfloat16,
        branch_counts=(1, 2, 3),
        ranks=(64,),
        dropout_modes=(False, True),
        k_values=(64,),
    )
    warm_count = _compiled_binaries()
    assert warm_count > 0, "warm_lora_dropout_linear compiled nothing"

    for m, k, nb in (
        (1, 2304, 1),
        (37, 4096, 2),
        (512, 6656, 3),
        (4097, 6656, 3),
        (8192, 19968, 1),
        (16384, 6656, 2),
    ):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        ws = [torch.randn(64, k, device="cuda", dtype=torch.bfloat16) for _ in range(nb)]
        d_has = [torch.randn(m, 64, device="cuda", dtype=torch.bfloat16) for _ in range(nb)]
        dx = torch.zeros_like(x)
        for p in (0.0, 0.05):
            # Vary seeds across aligned (0, 16) and unaligned 64-bit values to ensure zero seed specialization.
            seeds = tuple((1 << 50) + 17 * i + (m % 13) for i in range(nb)) if p > 0 else (0,) * nb
            fused_dropout_lora_a_fwd(x, ws, p, seeds)
            fused_dropout_lora_a_dwa(x, d_has, p, seeds)
            fused_dropout_lora_a_dwa(
                None,
                d_has,
                p,
                seeds,
                x_source=(
                    X_SRC_CENTERED_RMSNORM,
                    x,
                    torch.zeros(k, device="cuda", dtype=torch.bfloat16),
                    torch.ones(m, device="cuda", dtype=torch.float32),
                ),
            )
            if nb == 1:
                fused_dropout_lora_a_dwa(
                    None,
                    d_has,
                    p,
                    seeds,
                    x_source=(X_SRC_PACKED_SILU_MUL, torch.zeros(m, 2 * k, device="cuda", dtype=torch.bfloat16)),
                )
                fused_dropout_lora_a_dwa(None, d_has, p, seeds, x_source=(X_SRC_SIGMOID_MUL, x, x))
            fused_add_dropout_lora_a_dx_(dx, d_has, ws, p, seeds)

    after_count = _compiled_binaries()
    assert after_count == warm_count, f"recompiled {after_count - warm_count} binaries after warmup"


def _bench_ms(fn, *, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def run_microbenchmarks() -> dict[str, float]:
    metrics: dict[str, float] = {}
    cases = (
        ("4096x6656_3b", 4096, 6656, 3),
        ("4096x6656_2b", 4096, 6656, 2),
        ("4096x19968_1b", 4096, 19968, 1),
    )
    rank = 64
    p = 0.05
    for label, m, k, nb in cases:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        ws = [torch.randn(rank, k, device="cuda", dtype=torch.bfloat16) for _ in range(nb)]
        d_has = [torch.randn(m, rank, device="cuda", dtype=torch.bfloat16) for _ in range(nb)]
        dx_base = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        seeds = sample_lora_dropout_seeds(nb)

        def fused_step():
            fused_dropout_lora_a_fwd(x, ws, p, seeds)
            fused_dropout_lora_a_dwa(x, d_has, p, seeds)
            fused_add_dropout_lora_a_dx_(dx_base, d_has, ws, p, seeds)

        def unfused_step():
            x_req = x.detach().requires_grad_(True)
            ws_req = [w.detach().requires_grad_(True) for w in ws]
            outs = [F.linear(F.dropout(x_req, p=p, training=True), w) for w in ws_req]
            torch.autograd.backward(outs, d_has)
            dx_base.add_(x_req.grad)

        fused_ms = _bench_ms(fused_step)
        unfused_ms = _bench_ms(unfused_step)
        speedup = unfused_ms / fused_ms
        metrics[f"bench_{label}_fused_ms"] = round(fused_ms, 4)
        metrics[f"bench_{label}_unfused_ms"] = round(unfused_ms, 4)
        metrics[f"bench_{label}_speedup"] = round(speedup, 3)
        log(f"[bench {label}] fused={fused_ms:.3f} ms vs unfused={unfused_ms:.3f} ms ({speedup:.2f}x speedup)")
    return metrics


@gpu_test_main(exact_world_size=1, prefix="lora_dropout_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        record_check(checks, f"p0_parity[{dtype}]", lambda d=dtype, t=tol: test_p0_exact_parity(d, t))
        record_check(
            checks,
            f"dropout_autograd[{dtype}]",
            lambda d=dtype, t=tol: test_dropout_mask_autograd_consistency(d, t),
        )
        record_check(checks, f"x_transform_dwa[{dtype}]", lambda d=dtype, t=tol: test_x_transform_dwa_parity(d, t))
    record_check(checks, "grouped_split_reduce_cast", test_grouped_split_reduce_cast_parity)
    record_check(checks, "bitwise_determinism", test_bitwise_determinism)
    record_check(checks, "statistical_distribution", test_statistical_distribution)
    record_check(checks, "large_index_overflow", test_large_index_and_offset_overflow)
    record_check(checks, "warmup_no_recompile", test_warmup_prevents_mid_step_recompilation)
    metrics = run_microbenchmarks()
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
