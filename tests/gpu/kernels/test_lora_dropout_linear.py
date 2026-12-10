#!/usr/bin/env python
"""CUDA Triton parity, Philox mask consistency, distribution, 64-bit overflow, zero-spill, and warmup checks for
``halo/kernels/lora_dropout_linear.py`` across release LoRA shapes."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels import lora_dropout_linear as kernels
from halo.kernels.frozen_lora_linear import FrozenLinearWithFusedLoRA
from halo.kernels.lora_dropout_linear import (
    X_SRC_CENTERED_RMSNORM,
    X_SRC_PACKED_SILU_MUL,
    X_SRC_PACKED_SILU_MUL_FP8,
    X_SRC_SIGMOID_MUL,
    fused_add_dropout_lora_a_dx_,
    fused_dropout_lora_a_dwa,
    fused_dropout_lora_a_dx,
    fused_dropout_lora_a_fwd,
    fused_dropout_lora_a_group,
    sample_lora_dropout_seeds,
    supports_fused_lora_dropout_linear,
    warm_lora_dropout_linear,
)
from halo.kernels.muse_glimmer import packed_silu_mul_with_fp8_saved
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32
DTYPE_TOLS = ((FP32, 1e-5), (FP16, 2e-2), (BF16, 2.5e-2))
_KERNEL_FUNCTIONS = (
    kernels._lora_dropout_fwd_kernel,
    kernels._lora_dropout_dwa_kernel,
    kernels._lora_dropout_dx_kernel,
    kernels._grouped_split_reduce_cast_kernel,
)


def _cr(*shape: int, gen=None, dtype: torch.dtype = BF16, scale: float = 1.0) -> torch.Tensor:
    t = torch.randn(*shape, generator=gen, device="cuda", dtype=dtype)
    return t * scale if scale != 1.0 else t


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
    rm, rk = tl.program_id(0) * BM + tl.arange(0, BM), tl.program_id(1) * BK + tl.arange(0, BK)
    oct_stride, o, lane = (K + 7) // 8, rk // 8, rk % 8
    r0, r1, r2, r3 = tl.randint4x(
        seed, (rm[:, None].to(tl.int64) + row_offset) * oct_stride + o[None, :].to(tl.int64), n_rounds=7
    )
    rp = (lane // 2)[None, :]
    r = tl.where(rp == 0, r0, tl.where(rp == 1, r1, tl.where(rp == 2, r2, r3)))
    u = r.to(tl.uint32, bitcast=True)
    u16 = tl.where((lane[None, :] & 1) == 0, u & 0xFFFF, u >> 16).to(tl.int32)
    tl.store(
        out_ptr + rm[:, None].to(tl.int64) * K + rk[None, :],
        (u16 >= thresh_u16).to(tl.float32),
        mask=(rm[:, None] < M) & (rk[None, :] < K),
    )


def _ref_mask(m: int, k: int, p: float, seed: int, *, row_offset: int = 0) -> torch.Tensor:
    if p == 0.0:
        return torch.ones((m, k), device="cuda", dtype=FP32)
    out = torch.empty((m, k), device="cuda", dtype=FP32)
    _ref_philox_mask_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 64))](
        out, m, k, kernels._normalize_seed(seed), row_offset, kernels._dropout_thresh_u16(p), BM=64, BK=64
    )
    return out


@triton.jit
def _dropout_tile_probe_kernel(
    x_ptr,
    out_ptr,
    M: tl.int32,
    K: tl.int32,
    seed: tl.int64,
    row_offset: tl.int64,
    thresh_u16: tl.int32,
    USE_I64: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    rm, rk = tl.program_id(0) * BM + tl.arange(0, BM), tl.program_id(1) * BK + tl.arange(0, BK)
    offsets, valid = rm[:, None].to(tl.int64) * K + rk[None, :], (rm[:, None] < M) & (rk[None, :] < K)
    dropped = kernels._philox_drop_8x(
        tl.load(x_ptr + offsets, mask=valid, other=0.0),
        0.0,
        seed,
        rm,
        tl.program_id(1),
        tl.cdiv(K, 8),
        row_offset,
        thresh_u16,
        True,
        USE_I64,
        BM,
        BK,
    )
    tl.store(out_ptr + offsets, dropped, mask=valid)


def _assert_close_rel(actual: torch.Tensor, ref: torch.Tensor, tol: float, label: str) -> None:
    err = fro_rel_err(actual, ref)
    assert err < tol, f"{label}: fro_rel_err={err:.3e} >= {tol:.3e}"


def test_philox_tile_invariance_nonfinite_and_empty() -> None:
    m, k = 67, 137
    x = torch.arange(1, m * k + 1, device="cuda", dtype=FP32).reshape(m, k)
    x[:, 1::8], x[:, 2::8], x[:, 3::8] = float("nan"), float("inf"), -float("inf")
    for seed, ro in ((0, 0), (-1, -7), ((1 << 63) + 17, 600_000_000)):
        expected = torch.where(_ref_mask(m, k, 0.3, seed, row_offset=ro).bool(), x, 0.0)
        for bm, bk in ((32, 32), (32, 64), (64, 64), (64, 128)):
            actual = torch.empty_like(x)
            _dropout_tile_probe_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
                x,
                actual,
                m,
                k,
                kernels._normalize_seed(seed),
                ro,
                kernels._dropout_thresh_u16(0.3),
                USE_I64=kernels._use_i64_philox_offset(m, k, bm, bk, ro),
                BM=bm,
                BK=bk,
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    # Empty shapes.
    for m0, k0 in ((0, 65), (33, 0)):
        xe = torch.empty((m0, k0), device="cuda", dtype=BF16)
        ws = tuple(torch.empty((64, k0), device="cuda", dtype=BF16) for _ in range(3))
        dhas = tuple(torch.empty((m0, 64), device="cuda", dtype=BF16) for _ in range(3))
        assert all(
            o.shape == (m0, 64) and torch.count_nonzero(o) == 0
            for o in fused_dropout_lora_a_fwd(xe, ws, 0.05, (1, 2, 3))
        )
        assert all(
            o.shape == (64, k0) and torch.count_nonzero(o) == 0
            for o in fused_dropout_lora_a_dwa(xe, dhas, 0.05, (1, 2, 3))
        )
        assert fused_add_dropout_lora_a_dx_(xe, dhas, ws, 0.05, (1, 2, 3)) is xe


@pytest.mark.parametrize(("dtype", "tol"), DTYPE_TOLS)
def test_p0_and_dropout_autograd_parity(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(23)
    for nb, rank, k, m, p in (
        (1, 64, 19968, 2048, 0.0),
        (2, 64, 6656, 4096, 0.0),
        (3, 64, 6656, 2048, 0.0),
        (1, 64, 2304, 1029, 0.05),
        (2, 64, 2304, 1029, 0.05),
        (3, 64, 2304, 1029, 0.05),
    ):
        inv_keep = 1.0 / (1.0 - p)
        bx, dx0 = _cr(m, k, gen=gen, dtype=dtype, scale=0.5), _cr(m, k, gen=gen, dtype=dtype, scale=0.5)
        bws = [_cr(rank, k, gen=gen, dtype=dtype, scale=0.2) for _ in range(nb)]
        cots = [_cr(m, rank, gen=gen, dtype=dtype, scale=0.5) for _ in range(nb)]
        seeds = (
            sample_lora_dropout_seeds(nb, generator=torch.Generator(device="cpu").manual_seed(100 + nb))
            if p > 0
            else (0,) * nb
        )
        assert supports_fused_lora_dropout_linear(bx, bws, p=p)
        x, ws = bx.clone().requires_grad_(True), [w.clone().requires_grad_(True) for w in bws]
        outs = fused_dropout_lora_a_group(x, ws, p=p, training=True, seeds=seeds)
        torch.autograd.backward(outs, cots)
        dx_b = dx0.clone()
        fused_add_dropout_lora_a_dx_(dx_b, cots, bws, p, seeds)
        masks = [_ref_mask(m, k, p, s) for s in seeds]
        rx, rws = bx.float().requires_grad_(True), [w.float().requires_grad_(True) for w in bws]
        routs = [F.linear(rx * masks[i] * inv_keep, rws[i]) for i in range(nb)]
        torch.autograd.backward(routs, [c.float() for c in cots])
        tag = f"[{dtype},B={nb},p={p}]"
        for i in range(nb):
            _assert_close_rel(outs[i], routs[i], tol, f"{tag} fwd[{i}]")
            _assert_close_rel(ws[i].grad, rws[i].grad, tol, f"{tag} dwa[{i}]")
        _assert_close_rel(x.grad, rx.grad, tol, f"{tag} dx")
        _assert_close_rel(dx_b, dx0.float() + rx.grad, tol, f"{tag} dx_ip")
        if dtype == BF16 and nb >= 2 and p > 0:
            dx_lm = dx0.clone()
            kernels._launch_dx(
                dx_lm, tuple(cots), tuple(bws), p, tuple(seeds), 0, accumulate=True, large_m_override=True
            )
            _assert_close_rel(dx_lm, dx0.float() + rx.grad, tol, f"{tag} dx_large_m")


def test_determinism_distribution_and_64bit_overflow() -> None:
    gen = torch.Generator(device="cuda").manual_seed(31)
    x = _cr(4096, 6656, gen=gen)
    ws, cots = [_cr(64, 6656, gen=gen) for _ in range(3)], [_cr(4096, 64, gen=gen) for _ in range(3)]
    dx0, seeds = torch.randn_like(x), (123456789012345, 987654321098765, (1 << 62) + 77)

    def run_once():
        dx = dx0.clone()
        fused_add_dropout_lora_a_dx_(dx, cots, ws, 0.05, seeds)
        return (*fused_dropout_lora_a_fwd(x, ws, 0.05, seeds), *fused_dropout_lora_a_dwa(x, cots, 0.05, seeds), dx)

    assert all(torch.equal(a, b) for a, b in zip(run_once(), run_once(), strict=True))

    # Distribution mean & variance match eager dropout.
    x32, w32 = _cr(2048, 4096, gen=gen, dtype=FP32, scale=0.25), _cr(64, 4096, gen=gen, dtype=FP32, scale=0.25)
    exp_mean, var_f = F.linear(x32, w32), F.linear(x32.pow(2), w32.pow(2)).mean().item()
    for p in (0.05, 0.3):
        q = 1.0 - p
        m0, m1 = _ref_mask(2048, 4096, p, 10001), _ref_mask(2048, 4096, p, 20002)
        assert abs(m0.mean().item() - q) < 2e-3 and abs((m0 * m1).mean().item() - q * q) < 3e-3
        f_sq = (
            sum(
                (fused_dropout_lora_a_fwd(x32, [w32], p, [10_000_000 + t * 997])[0] - exp_mean).pow(2).mean().item()
                for t in range(16)
            )
            / 16
        )
        assert abs(f_sq - (p / q) * var_f) / ((p / q) * var_f) < 0.03

    # 64-bit Philox offset + 32k×19968 adjoint consistency.
    seed, ro = (1 << 62) + 987654321, 2_000_000
    m_hi = _ref_mask(128, 19968, 0.3, seed, row_offset=ro)
    assert not torch.equal(m_hi, _ref_mask(128, 19968, 0.3, seed, row_offset=ro - ((1 << 32) // 2496)))
    xs, w32b, dhas = (
        _cr(128, 19968, gen=gen, dtype=FP32, scale=0.2),
        _cr(64, 19968, gen=gen, dtype=FP32, scale=0.2),
        _cr(128, 64, gen=gen, dtype=FP32, scale=0.2),
    )
    xe = xs * m_hi / 0.7
    _assert_close_rel(
        fused_dropout_lora_a_fwd(xs, [w32b], 0.3, [seed], row_offset=ro)[0], F.linear(xe, w32b), 1e-4, "i64 fwd"
    )
    _assert_close_rel(
        fused_dropout_lora_a_dwa(xs, [dhas], 0.3, [seed], row_offset=ro)[0], dhas.T @ xe, 1e-4, "i64 dwa"
    )
    _assert_close_rel(
        fused_dropout_lora_a_dx([dhas], [w32b], 0.3, [seed], row_offset=ro), (dhas @ w32b) * m_hi / 0.7, 1e-4, "i64 dx"
    )


def test_x_transform_fp8_gate_up_and_sm120_zero_spills() -> None:
    gen, m, k, rank = torch.Generator(device="cuda").manual_seed(67), 1029, 4096, 64
    for dtype, tol in DTYPE_TOLS:
        dhas = [_cr(m, rank, gen=gen, dtype=dtype, scale=0.3) for _ in range(2)]
        h, wn = _cr(m, k, gen=gen, dtype=dtype, scale=0.5), _cr(k, gen=gen, dtype=dtype, scale=0.2)
        rstd = torch.rsqrt(h.float().pow(2).mean(dim=-1) + 1e-5)
        x_rms = ((h.float() * rstd[:, None]) * (1.0 + wn.float()[None, :])).to(dtype)
        gu = _cr(m, 2 * k, gen=gen, dtype=dtype, scale=0.5)
        x_glu = (gu[:, :k].float() * torch.sigmoid(gu[:, :k].float()) * gu[:, k:].float()).to(dtype)
        ao, gate = (
            _cr(m, k, gen=gen, dtype=dtype, scale=0.5),
            _cr(m, 2 * k + 512, gen=gen, dtype=dtype, scale=0.5)[:, k + 512 :],
        )
        x_sig = (ao.float() * torch.sigmoid(gate.float())).to(dtype)
        for name, x_src, x_ref in (
            ("rms", (X_SRC_CENTERED_RMSNORM, h, wn, rstd), x_rms),
            ("glu", (X_SRC_PACKED_SILU_MUL, gu), x_glu),
            ("sig", (X_SRC_SIGMOID_MUL, ao, gate), x_sig),
        ):
            got = fused_dropout_lora_a_dwa(None, dhas, 0.05, (70001, 70002), scalings=(2.0, 0.5), x_source=x_src)
            ref = fused_dropout_lora_a_dwa(x_ref, dhas, 0.05, (70001, 70002), scalings=(2.0, 0.5))
            for i in range(2):
                _assert_close_rel(got[i], ref[i], tol, f"xt[{name},{dtype},{i}]")

    # FP8-saved gate_up dWA + saved-tensor pruning.
    m2, k2, n2 = 513, 19968, 128
    for dtype in (BF16, FP16):
        gu = _cr(m2, 2 * k2, gen=gen, dtype=dtype, scale=0.5).requires_grad_(True)
        y, _, _, gu_fp8, gu_scale = packed_silu_mul_with_fp8_saved(gu)
        source = (X_SRC_PACKED_SILU_MUL_FP8, gu_fp8, gu_scale)
        base, wa, wb = (
            _cr(n2, k2, gen=gen, dtype=dtype, scale=0.01),
            _cr(64, k2, gen=gen, dtype=dtype, scale=0.01).requires_grad_(True),
            _cr(n2, 64, gen=gen, dtype=dtype, scale=0.01).requires_grad_(True),
        )
        down_out = FrozenLinearWithFusedLoRA.apply(y, base, ((0, n2, 1.0),), 0.05, wa, wb, source)
        saved = {t.untyped_storage().data_ptr() for t in down_out.grad_fn.saved_tensors}
        assert {gu_fp8.untyped_storage().data_ptr(), gu_scale.untyped_storage().data_ptr()} <= saved
        assert {gu.untyped_storage().data_ptr(), y.untyped_storage().data_ptr()}.isdisjoint(saved)
        grad = torch.ones_like(down_out)
        (dwa,) = torch.autograd.grad(down_out, (wa,), grad)
        (expected,) = fused_dropout_lora_a_dwa(
            None, (grad @ wb.detach(),), 0.05, down_out.grad_fn.seeds, x_source=(X_SRC_PACKED_SILU_MUL, gu)
        )
        _assert_close_rel(dwa, expected, 0.05, f"fp8 gate_up dWA[{dtype}]")

    if torch.cuda.get_device_capability() == (12, 0):
        source = (
            X_SRC_PACKED_SILU_MUL_FP8,
            torch.zeros((m2, 2 * k2), device="cuda", dtype=torch.float8_e4m3fn),
            torch.ones((m2, 2), device="cuda", dtype=FP32),
        )
        x_sp, w_sp, dha = (
            torch.ones((m2, 6656), device="cuda", dtype=BF16),
            torch.ones((64, 6656), device="cuda", dtype=BF16),
            torch.ones((m2, 64), device="cuda", dtype=BF16),
        )
        rms_fp8_src = (
            X_SRC_CENTERED_RMSNORM,
            x_sp.to(torch.float8_e4m3fn),
            torch.ones(6656, device="cuda", dtype=BF16),
            torch.ones(m2, device="cuda", dtype=FP32),
        )
        compiled = []
        orig_runs = {
            fn: fn.run
            for fn in (
                kernels._lora_dropout_fwd_kernel,
                kernels._lora_dropout_dwa_kernel,
                kernels._lora_dropout_dx_kernel,
            )
        }
        with (
            patch.object(
                kernels._lora_dropout_fwd_kernel,
                "run",
                side_effect=lambda *a, **kw: (
                    r := orig_runs[kernels._lora_dropout_fwd_kernel](*a, **kw),
                    compiled.append(r),
                    r,
                )[2],
            ),
            patch.object(
                kernels._lora_dropout_dwa_kernel,
                "run",
                side_effect=lambda *a, **kw: (
                    r := orig_runs[kernels._lora_dropout_dwa_kernel](*a, **kw),
                    compiled.append(r),
                    r,
                )[2],
            ),
            patch.object(
                kernels._lora_dropout_dx_kernel,
                "run",
                side_effect=lambda *a, **kw: (
                    r := orig_runs[kernels._lora_dropout_dx_kernel](*a, **kw),
                    compiled.append(r),
                    r,
                )[2],
            ),
        ):
            for p in (0.0, 0.05):
                for split in (1, 2):
                    kernels._launch_dwa(None, (dha,), p, (70001,), 0, x_source=source, split_m_override=split)
            kernels._launch_dwa(
                None, (dha,) * 3, 0.05, (70001, 70002, 70003), 0, x_source=rms_fp8_src, split_m_override=2
            )
            for nb in (1, 2, 3):
                seeds_nb = tuple(70001 + i for i in range(nb))
                for split in (1, 2):
                    kernels._launch_fwd(x_sp, (w_sp,) * nb, 0.05, seeds_nb, 0, split_k_override=split)
                for large_m in (False, True) if nb >= 2 else (False,):
                    kernels._launch_dx(
                        x_sp.clone(),
                        (dha,) * nb,
                        (w_sp,) * nb,
                        0.05,
                        seeds_nb,
                        0,
                        accumulate=True,
                        large_m_override=large_m,
                    )
        assert len(compiled) == 16 and all(c.n_spills == 0 for c in compiled), [
            (c.n_regs, c.n_spills) for c in compiled
        ]


def _compiled_binaries() -> int:
    dev = torch.cuda.current_device()
    return sum(len(fn.device_caches[dev][0]) for fn in _KERNEL_FUNCTIONS)


def test_warmup_prevents_mid_step_recompilation() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    warm_lora_dropout_linear(
        torch.device("cuda"),
        BF16,
        branch_counts=(1, 2, 3),
        ranks=(48, 64),
        dropout_modes=(False, True),
        k_values=(64,),
    )
    wc = _compiled_binaries()
    assert wc > 0
    for m, k, nb in (
        (1, 2304, 1),
        (37, 4096, 2),
        (512, 6656, 3),
        (4097, 6656, 3),
        (8192, 19968, 1),
        (8192, 6656, 2),
        (8192, 6656, 3),
    ):
        x = _cr(m, k)
        ranks = (48, 64, 48)[:nb] if m == 4097 else (64,) * nb
        ws, dhas = [_cr(rank, k) for rank in ranks], [_cr(m, rank) for rank in ranks]
        dx, z_k, o_m = torch.zeros_like(x), torch.zeros(k, device="cuda", dtype=BF16), torch.ones(m, device="cuda")
        x_fp8 = x.to(torch.float8_e4m3fn)
        for p in (0.0, 0.05):
            seeds = tuple((1 << 50) + 17 * i + (m % 13) for i in range(nb)) if p > 0 else (0,) * nb
            fused_dropout_lora_a_fwd(x, ws, p, seeds)
            fused_dropout_lora_a_dwa(x, dhas, p, seeds)
            fused_dropout_lora_a_dwa(None, dhas, p, seeds, x_source=(X_SRC_CENTERED_RMSNORM, x, z_k, o_m))
            fused_dropout_lora_a_dwa(None, dhas, p, seeds, x_source=(X_SRC_CENTERED_RMSNORM, x_fp8, z_k, o_m))
            if nb == 1:
                z_2k = torch.zeros(m, 2 * k, device="cuda", dtype=BF16)
                fused_dropout_lora_a_dwa(None, dhas, p, seeds, x_source=(X_SRC_PACKED_SILU_MUL, z_2k))
                fused_dropout_lora_a_dwa(None, dhas, p, seeds, x_source=(X_SRC_SIGMOID_MUL, x, x))
                fused_dropout_lora_a_dwa(
                    None,
                    dhas,
                    p,
                    seeds,
                    x_source=(
                        X_SRC_PACKED_SILU_MUL_FP8,
                        z_2k.to(torch.float8_e4m3fn),
                        torch.ones(m, 2, device="cuda"),
                    ),
                )
            fused_add_dropout_lora_a_dx_(dx, dhas, ws, p, seeds)
    assert _compiled_binaries() == wc


@gpu_test_main(exact_world_size=1, prefix="lora_dropout_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dt, tol in DTYPE_TOLS:
        record_check(
            checks, f"p0_and_dropout_parity[{dt}]", lambda d=dt, t=tol: test_p0_and_dropout_autograd_parity(d, t)
        )
    record_check(checks, "philox_tile_invariance_and_empty", test_philox_tile_invariance_nonfinite_and_empty)
    record_check(checks, "determinism_distribution_64bit", test_determinism_distribution_and_64bit_overflow)
    record_check(checks, "x_transform_fp8_gate_up_spills", test_x_transform_fp8_gate_up_and_sm120_zero_spills)
    record_check(checks, "warmup_no_recompile", test_warmup_prevents_mid_step_recompilation)
    return {"checks": checks}


if __name__ == "__main__":
    run()
