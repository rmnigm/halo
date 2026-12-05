#!/usr/bin/env python
"""CUDA Triton parity, Philox mask consistency, distribution, 64-bit overflow, warmup, and microbenchmark checks for
``halo/kernels/lora_dropout_linear.py`` across release LoRA shapes."""

from __future__ import annotations

from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.testing import do_bench_cudagraph

from halo.kernels import lora_dropout_linear as kernels
from halo.kernels.frozen_lora_linear import PackedLinearWithFusedLoRA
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
from tests.common.rank_log import log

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
    offs = (rm[:, None].to(tl.int64) + row_offset) * oct_stride + o[None, :].to(tl.int64)
    r0, r1, r2, r3 = tl.randint4x(seed, offs, n_rounds=7)
    rp = (lane // 2)[None, :]
    r = tl.where(rp == 0, r0, tl.where(rp == 1, r1, tl.where(rp == 2, r2, r3)))
    u = r.to(tl.uint32, bitcast=True)
    u16 = tl.where((lane[None, :] & 1) == 0, u & 0xFFFF, u >> 16).to(tl.int32)
    mask = (rm[:, None] < M) & (rk[None, :] < K)
    tl.store(out_ptr + rm[:, None].to(tl.int64) * K + rk[None, :], (u16 >= thresh_u16).to(tl.float32), mask=mask)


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
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rk = tl.program_id(1) * BK + tl.arange(0, BK)
    offsets = rm[:, None].to(tl.int64) * K + rk[None, :]
    valid = (rm[:, None] < M) & (rk[None, :] < K)
    values = tl.load(x_ptr + offsets, mask=valid, other=0.0)
    dropped = kernels._philox_drop_8x(
        values, 0.0, seed, rm, tl.program_id(1), tl.cdiv(K, 8), row_offset, thresh_u16, True, USE_I64, BM, BK
    )
    tl.store(out_ptr + offsets, dropped, mask=valid)


def test_philox_tile_invariance() -> None:
    tiles = {(32, 32), (32, 64), (64, 64), (64, 128), (128, 64)}
    for dtype, _ in DTYPE_TOLS:
        for nb in (1, 2, 3):
            for flags in ({}, {"is_dx": True}, {"is_dwa": True}):
                bm, bk, *_ = kernels._resolve_tile_config(64, nb, dtype, **flags)
                tiles.add((bm, bk))
    m, k = 67, 137
    x = torch.arange(1, m * k + 1, device="cuda", dtype=FP32).reshape(m, k)
    x[:, 1::8], x[:, 2::8], x[:, 3::8] = float("nan"), float("inf"), -float("inf")
    for seed, row_offset in ((0, 0), (-1, -7), ((1 << 63) + 17, 600_000_000)):
        for p in (0.05, 0.3):
            mask = _ref_mask(m, k, p, seed, row_offset=row_offset).bool()
            expected = torch.where(mask, x, 0.0)
            for bm, bk in sorted(tiles):
                actual = torch.empty_like(x)
                _dropout_tile_probe_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
                    x,
                    actual,
                    m,
                    k,
                    kernels._normalize_seed(seed),
                    row_offset,
                    kernels._dropout_thresh_u16(p),
                    USE_I64=kernels._use_i64_philox_offset(m, k, bm, bk, row_offset),
                    BM=bm,
                    BK=bk,
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_nonfinite_dropout_parity(dtype: torch.dtype) -> None:
    m, k, rank, p = 33, 65, 64, 0.5
    seeds = (123456789012345, -1, (1 << 63) + 17)
    masks = [_ref_mask(m, k, p, seed).bool() for seed in seeds]
    x = torch.ones((m, k), device="cuda", dtype=dtype)
    for row, value in enumerate((float("nan"), float("inf"), -float("inf"))):
        x[row, torch.nonzero(~masks[0][row])[0, 0]] = value
        x[row + 3, torch.nonzero(masks[0][row + 3])[0, 0]] = value
    weights = tuple(torch.ones((rank, k), device="cuda", dtype=dtype) for _ in seeds)
    dhas = tuple(torch.ones((m, rank), device="cuda", dtype=dtype) for _ in seeds)
    inv_keep = 1.0 / (1.0 - p)
    for nb in (1, 2, 3):
        for split in (1, 2):
            outputs = kernels._launch_fwd(x, weights[:nb], p, seeds[:nb], 0, split_k_override=split)
            for actual, mask, weight in zip(outputs, masks[:nb], weights[:nb], strict=True):
                expected = ((torch.where(mask, x.float(), 0.0) @ weight.float().T) * inv_keep).to(dtype)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        sources = (
            (None, x),
            (
                (
                    X_SRC_CENTERED_RMSNORM,
                    x,
                    torch.zeros(k, device="cuda", dtype=FP32),
                    torch.ones(m, device="cuda", dtype=FP32),
                ),
                x,
            ),
            ((X_SRC_PACKED_SILU_MUL, torch.cat((torch.zeros_like(x), x), dim=1)), (0.0 * x).to(dtype)),
            ((X_SRC_SIGMOID_MUL, x, torch.zeros_like(x)), (0.5 * x).to(dtype)),
        )
        for source, materialized in sources:
            for split in (1, 2):
                outputs = kernels._launch_dwa(
                    x if source is None else None,
                    dhas[:nb],
                    p,
                    seeds[:nb],
                    0,
                    x_source=source,
                    split_m_override=split,
                )
                for actual, mask, dha in zip(outputs, masks[:nb], dhas[:nb], strict=True):
                    expected = ((dha.float().T @ torch.where(mask, materialized.float(), 0.0)) * inv_keep).to(dtype)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    for weight in weights:
        weight[0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")], device="cuda", dtype=dtype)
    for nb in (1, 2, 3):
        expected = torch.zeros_like(x, dtype=FP32)
        for mask, dha, weight in zip(masks[:nb], dhas[:nb], weights[:nb], strict=True):
            expected += torch.where(mask, dha.float() @ weight.float(), 0.0) * inv_keep
        actual = fused_dropout_lora_a_dx(dhas[:nb], weights[:nb], p, seeds[:nb])
        torch.testing.assert_close(actual, expected.to(dtype), rtol=0, atol=0, equal_nan=True)
        actual = torch.ones_like(x)
        returned = fused_add_dropout_lora_a_dx_(actual, dhas[:nb], weights[:nb], p, seeds[:nb])
        assert returned.data_ptr() == actual.data_ptr()
        torch.testing.assert_close(actual, (1.0 + expected).to(dtype), rtol=0, atol=0, equal_nan=True)


def test_empty_tensors() -> None:
    for dtype, _ in DTYPE_TOLS:
        for m, k in ((0, 65), (33, 0), (0, 0)):
            x = torch.empty((m, k), device="cuda", dtype=dtype)
            weights = tuple(torch.empty((64, k), device="cuda", dtype=dtype) for _ in range(3))
            dhas = tuple(torch.empty((m, 64), device="cuda", dtype=dtype) for _ in range(3))
            seeds = (1, 2, 3)
            for output in fused_dropout_lora_a_fwd(x, weights, 0.05, seeds):
                assert output.shape == (m, 64) and torch.equal(output, torch.zeros_like(output))
            sources = (
                None,
                (
                    X_SRC_CENTERED_RMSNORM,
                    x,
                    torch.empty(k, device="cuda", dtype=FP32),
                    torch.empty(m, device="cuda", dtype=FP32),
                ),
                (X_SRC_PACKED_SILU_MUL, torch.empty((m, 2 * k), device="cuda", dtype=dtype)),
                (X_SRC_SIGMOID_MUL, x, x),
            )
            for source in sources:
                outputs = fused_dropout_lora_a_dwa(x if source is None else None, dhas, 0.05, seeds, x_source=source)
                for output in outputs:
                    assert output.shape == (64, k) and torch.equal(output, torch.zeros_like(output))
            output = fused_dropout_lora_a_dx(dhas, weights, 0.05, seeds)
            assert output.shape == x.shape and output.numel() == 0
            assert fused_add_dropout_lora_a_dx_(x, dhas, weights, 0.05, seeds) is x


def _assert_close_rel(actual: torch.Tensor, ref: torch.Tensor, tol: float, label: str) -> None:
    err = fro_rel_err(actual, ref)
    assert err < tol, f"{label}: fro_rel_err={err:.3e} >= {tol:.3e}"


def test_p0_exact_parity(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(11)
    shapes = (
        (1, 16, 2304, 1024),
        (2, 32, 4096, 1025),
        (3, 64, 6656, 2048),
        (1, 64, 19968, 2048),
        (2, 64, 6656, 4096),
        (3, 32, 2304, 513),
    )
    for nb, rank, k, m in shapes:
        bx, dx0 = _cr(m, k, gen=gen, dtype=dtype, scale=0.5), _cr(m, k, gen=gen, dtype=dtype, scale=0.5)
        bws = [_cr(rank, k, gen=gen, dtype=dtype, scale=0.2) for _ in range(nb)]
        cots = [_cr(m, rank, gen=gen, dtype=dtype, scale=0.5) for _ in range(nb)]
        assert supports_fused_lora_dropout_linear(bx, bws, p=0.0)
        x, ws = bx.clone().requires_grad_(True), [w.clone().requires_grad_(True) for w in bws]
        outs = fused_dropout_lora_a_group(x, ws, p=0.0, training=True)
        torch.autograd.backward(outs, cots)
        dx_b = dx0.clone()
        fused_add_dropout_lora_a_dx_(dx_b, cots, bws, 0.0, (0,) * nb)
        rx, rws = bx.float().requires_grad_(True), [w.float().requires_grad_(True) for w in bws]
        routs = [F.linear(rx, rw) for rw in rws]
        torch.autograd.backward(routs, [c.float() for c in cots])
        tag = f"p0[{dtype},B={nb},R={rank},M={m},K={k}]"
        for i in range(nb):
            _assert_close_rel(outs[i], routs[i], tol, f"{tag} fwd[{i}]")
            _assert_close_rel(ws[i].grad, rws[i].grad, tol, f"{tag} dwa[{i}]")
        _assert_close_rel(x.grad, rx.grad, tol, f"{tag} dx")
        _assert_close_rel(dx_b, dx0.float() + rx.grad, tol, f"{tag} dx_ip")


def test_dropout_mask_autograd_consistency(dtype: torch.dtype, tol: float) -> None:
    gen, p, m, k, rank = torch.Generator(device="cuda").manual_seed(23), 0.05, 1029, 2304, 64
    inv_keep = 1.0 / (1.0 - p)
    for nb in (1, 2, 3):
        bx, dx0 = _cr(m, k, gen=gen, dtype=dtype, scale=0.5), _cr(m, k, gen=gen, dtype=dtype, scale=0.5)
        bws = [_cr(rank, k, gen=gen, dtype=dtype, scale=0.2) for _ in range(nb)]
        cots = [_cr(m, rank, gen=gen, dtype=dtype, scale=0.5) for _ in range(nb)]
        seeds = sample_lora_dropout_seeds(nb, generator=torch.Generator(device="cpu").manual_seed(100 + nb))
        x, ws = bx.clone().requires_grad_(True), [w.clone().requires_grad_(True) for w in bws]
        outs = fused_dropout_lora_a_group(x, ws, p=p, training=True, seeds=seeds)
        torch.autograd.backward(outs, cots)
        hs_e, dwas_e = fused_dropout_lora_a_fwd(bx, bws, p, seeds), fused_dropout_lora_a_dwa(bx, cots, p, seeds)
        dx_b = dx0.clone()
        fused_add_dropout_lora_a_dx_(dx_b, cots, bws, p, seeds)
        masks = [_ref_mask(m, k, p, s) for s in seeds]
        rx, rws = bx.float().requires_grad_(True), [w.float().requires_grad_(True) for w in bws]
        routs = [F.linear(rx * masks[i] * inv_keep, rws[i]) for i in range(nb)]
        torch.autograd.backward(routs, [c.float() for c in cots])
        tag = f"p005[{dtype},B={nb}]"
        for i in range(nb):
            assert torch.equal(outs[i], hs_e[i]) and torch.equal(ws[i].grad, dwas_e[i])
            _assert_close_rel(outs[i], routs[i], tol, f"{tag} fwd[{i}]")
            _assert_close_rel(ws[i].grad, rws[i].grad, tol, f"{tag} dwa[{i}]")
        _assert_close_rel(x.grad, rx.grad, tol, f"{tag} dx")
        _assert_close_rel(dx_b, dx0.float() + rx.grad, tol, f"{tag} dx_ip")
        if dtype == FP32:
            d = torch.randn_like(bx)
            with torch.no_grad():
                lhs = sum((o * c).sum() for o, c in zip(fused_dropout_lora_a_fwd(d, bws, p, seeds), cots, strict=True))
                rhs = (x.grad * d).sum()
                assert (lhs - rhs).abs().item() / max(rhs.abs().item(), 1.0) < 1e-4


def test_bitwise_determinism() -> None:
    gen = torch.Generator(device="cuda").manual_seed(31)
    x = _cr(4096, 6656, gen=gen)
    ws, cots = [_cr(64, 6656, gen=gen) for _ in range(3)], [_cr(4096, 64, gen=gen) for _ in range(3)]
    dx0, seeds = torch.randn_like(x), (123456789012345, 987654321098765, (1 << 62) + 77)

    def run_once():
        dx = dx0.clone()
        fused_add_dropout_lora_a_dx_(dx, cots, ws, 0.05, seeds)
        return (*fused_dropout_lora_a_fwd(x, ws, 0.05, seeds), *fused_dropout_lora_a_dwa(x, cots, 0.05, seeds), dx)

    assert all(torch.equal(a, b) for a, b in zip(run_once(), run_once(), strict=True))


def test_statistical_distribution() -> None:
    gen = torch.Generator(device="cuda").manual_seed(41)
    x, w = _cr(2048, 4096, gen=gen, dtype=FP32, scale=0.25), _cr(64, 4096, gen=gen, dtype=FP32, scale=0.25)
    exp_mean, var_f = F.linear(x, w), F.linear(x.pow(2), w.pow(2)).mean().item()
    for p in (0.05, 0.3):
        m0, m1, m2 = (_ref_mask(2048, 4096, p, s) for s in (10001, 20002, 30003))
        q = 1.0 - p
        assert (
            all(abs(mk.mean().item() - q) < 2e-3 for mk in (m0, m1, m2))
            and abs((m0 * m1).mean().item() - q * q) < 3e-3
        )
        trials, f_sq, e_sq, f_sum = 16, 0.0, 0.0, torch.zeros_like(exp_mean)
        for t in range(trials):
            (hf,) = fused_dropout_lora_a_fwd(x, [w], p, [10_000_000 + t * 997])
            he = F.linear(F.dropout(x, p=p, training=True), w)
            f_sum += hf
            f_sq += (hf - exp_mean).pow(2).mean().item()
            e_sq += (he - exp_mean).pow(2).mean().item()
        ev, fv, eagv = (p / q) * var_f, f_sq / trials, e_sq / trials
        assert (f_sum / trials - exp_mean).mean().abs().item() < 0.05 * (ev**0.5)
        assert abs(fv - ev) / ev < 0.03 and abs(fv - eagv) / eagv < 0.03


def test_large_index_and_offset_overflow() -> None:
    seed, gen = (1 << 62) + 987654321, torch.Generator(device="cuda").manual_seed(53)
    x, w = _cr(32768, 19968, gen=gen, scale=0.1), _cr(64, 19968, gen=gen, scale=0.1)
    dha = _cr(32768, 64, gen=gen, scale=0.1)
    (h,), (dwa,), dx = (
        fused_dropout_lora_a_fwd(x, [w], 0.05, [seed]),
        fused_dropout_lora_a_dwa(x, [dha], 0.05, [seed]),
        torch.zeros_like(x),
    )
    fused_add_dropout_lora_a_dx_(dx, [dha], [w], 0.05, [seed])
    assert torch.isfinite(h).all() and torch.isfinite(dwa).all() and torch.isfinite(dx).all()
    sf, sw, sx = (
        (dha.float() * h.float()).sum().item(),
        (dwa.float() * w.float()).sum().item(),
        (dx.float() * x.float()).sum().item(),
    )
    assert abs(sf - sw) / max(abs(sf), 1.0) < 2e-2 and abs(sf - sx) / max(abs(sf), 1.0) < 2e-2
    del x, w, dha, h, dwa, dx

    ro = 2_000_000
    m_hi = _ref_mask(128, 19968, 0.3, seed, row_offset=ro)
    assert not torch.equal(m_hi, _ref_mask(128, 19968, 0.3, seed, row_offset=ro - ((1 << 32) // 2496)))
    xs, ws = _cr(128, 19968, gen=gen, dtype=FP32, scale=0.2), _cr(64, 19968, gen=gen, dtype=FP32, scale=0.2)
    dhas = _cr(128, 64, gen=gen, dtype=FP32, scale=0.2)
    dxs = torch.zeros_like(xs)
    fused_add_dropout_lora_a_dx_(dxs, [dhas], [ws], 0.3, [seed], row_offset=ro)
    xe = xs * m_hi / 0.7
    _assert_close_rel(
        fused_dropout_lora_a_fwd(xs, [ws], 0.3, [seed], row_offset=ro)[0], F.linear(xe, ws), 1e-4, "i64 fwd"
    )
    _assert_close_rel(
        fused_dropout_lora_a_dwa(xs, [dhas], 0.3, [seed], row_offset=ro)[0], dhas.T @ xe, 1e-4, "i64 dwa"
    )
    _assert_close_rel(dxs, (dhas @ ws) * m_hi / 0.7, 1e-4, "i64 dx")


def test_grouped_split_reduce_cast_parity() -> None:
    gen = torch.Generator(device="cuda").manual_seed(61)
    for dt, tol in DTYPE_TOLS:
        for nb in (1, 2, 3):
            bufs = tuple(_cr(*s, gen=gen, dtype=FP32) for s in ((4, 64, 6656), (4, 32, 6656), (4, 48, 6656))[:nb])
            for g, b in zip(kernels._reduce_split_buffers(bufs, dt), bufs, strict=True):
                _assert_close_rel(g, b.sum(dim=0).to(dt), tol, f"reduce[{dt},B={nb}]")


def test_x_transform_dwa_parity(dtype: torch.dtype, tol: float) -> None:
    gen, m, k, rank = torch.Generator(device="cuda").manual_seed(67), 1029, 4096, 64
    for p in (0.0, 0.05):
        for nb in (1, 2, 3):
            dhas = [_cr(m, rank, gen=gen, dtype=dtype, scale=0.3) for _ in range(nb)]
            seeds = tuple(700001 + i for i in range(nb)) if p > 0.0 else (0,) * nb
            scalings = (2.0, 0.5, 1.5)[:nb]
            h, wn = _cr(m, k, gen=gen, dtype=dtype, scale=0.5), _cr(k, gen=gen, dtype=dtype, scale=0.2)
            rstd = torch.rsqrt(h.float().pow(2).mean(dim=-1) + 1e-5)
            x_rms = ((h.float() * rstd[:, None]) * (1.0 + wn.float()[None, :])).to(dtype)
            gu = _cr(m, 2 * k, gen=gen, dtype=dtype, scale=0.5)
            x_glu = (gu[:, :k].float() * torch.sigmoid(gu[:, :k].float()) * gu[:, k:].float()).to(dtype)
            ao = _cr(m, k, gen=gen, dtype=dtype, scale=0.5)
            gate = _cr(m, 2 * k + 512, gen=gen, dtype=dtype, scale=0.5)[:, k + 512 :]
            x_sig = (ao.float() * torch.sigmoid(gate.float())).to(dtype)
            cases = (
                ("rms", (X_SRC_CENTERED_RMSNORM, h, wn, rstd), x_rms),
                ("glu", (X_SRC_PACKED_SILU_MUL, gu), x_glu),
                ("sig", (X_SRC_SIGMOID_MUL, ao, gate), x_sig),
            )
            for name, x_src, x_ref in cases:
                got = fused_dropout_lora_a_dwa(None, dhas, p, seeds, scalings=scalings, x_source=x_src)
                ref = fused_dropout_lora_a_dwa(x_ref, dhas, p, seeds, scalings=scalings)
                for i in range(nb):
                    _assert_close_rel(got[i], ref[i], tol, f"xt[{name},{dtype},p={p},B={nb}]")


def test_fp8_gate_up_dwa_and_saved_tensors() -> None:
    gen, m, k, rank, n = torch.Generator(device="cuda").manual_seed(71), 513, 19968, 64, 128
    for dtype in (BF16, FP16):
        gu = _cr(m, 2 * k, gen=gen, dtype=dtype, scale=0.5).requires_grad_(True)
        y, _, _, gu_fp8, gu_scale = packed_silu_mul_with_fp8_saved(gu)
        source = (X_SRC_PACKED_SILU_MUL_FP8, gu_fp8, gu_scale)
        dha = _cr(m, rank, gen=gen, dtype=dtype, scale=0.3)
        base = _cr(n, k, gen=gen, dtype=dtype, scale=0.01)
        wa = _cr(rank, k, gen=gen, dtype=dtype, scale=0.01).requires_grad_(True)
        wb = _cr(n, rank, gen=gen, dtype=dtype, scale=0.01).requires_grad_(True)
        for p in (0.0, 0.05):
            (got,) = fused_dropout_lora_a_dwa(None, (dha,), p, (70001,), x_source=source)
            (ref,) = fused_dropout_lora_a_dwa(None, (dha,), p, (70001,), x_source=(X_SRC_PACKED_SILU_MUL, gu))
            _assert_close_rel(got, ref, 0.04, f"fp8 gate_up dWA[{dtype},p={p}]")
            down_out = PackedLinearWithFusedLoRA.apply(y, base, ((0, n, 1.0),), p, wa, wb, source)
            saved = {t.untyped_storage().data_ptr() for t in down_out.grad_fn.saved_tensors}
            assert {gu_fp8.untyped_storage().data_ptr(), gu_scale.untyped_storage().data_ptr()} <= saved
            assert {gu.untyped_storage().data_ptr(), y.untyped_storage().data_ptr()}.isdisjoint(saved)
            grad = torch.ones_like(down_out)
            (dwa,) = torch.autograd.grad(down_out, (wa,), grad, retain_graph=True)
            (expected,) = fused_dropout_lora_a_dwa(
                None,
                (grad @ wb.detach(),),
                p,
                down_out.grad_fn.seeds,
                x_source=(X_SRC_PACKED_SILU_MUL, gu),
            )
            _assert_close_rel(dwa, expected, 0.04, f"fp8 gate_up down_proj dWA[{dtype},p={p}]")


def test_sm120_fp8_gate_up_dwa_has_no_spills() -> None:
    if torch.cuda.get_device_capability() != (12, 0):
        return
    m, k, rank = 513, 19968, 64
    source = (
        X_SRC_PACKED_SILU_MUL_FP8,
        torch.zeros((m, 2 * k), device="cuda", dtype=torch.float8_e4m3fn),
        torch.ones((m, 2), device="cuda", dtype=FP32),
    )
    dha = torch.ones((m, rank), device="cuda", dtype=BF16)
    compiled = []
    original_run = kernels._lora_dropout_dwa_kernel.run

    def record_run(*args, **kwargs):
        result = original_run(*args, **kwargs)
        compiled.append(result)
        return result

    with patch.object(kernels._lora_dropout_dwa_kernel, "run", side_effect=record_run):
        for p in (0.0, 0.05):
            for split in (1, 2):
                kernels._launch_dwa(None, (dha,), p, (70001,), 0, x_source=source, split_m_override=split)
    assert len(compiled) == 4
    assert all(kernel.n_spills == 0 for kernel in compiled), [
        (kernel.n_regs, kernel.n_spills) for kernel in compiled
    ]


def _compiled_binaries() -> int:
    dev = torch.cuda.current_device()
    return sum(len(fn.device_caches[dev][0]) for fn in _KERNEL_FUNCTIONS)


def test_warmup_prevents_mid_step_recompilation() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    assert _compiled_binaries() == 0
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
    for m, k, nb in ((1, 2304, 1), (37, 4096, 2), (512, 6656, 3), (4097, 6656, 3), (8192, 19968, 1), (16384, 6656, 2)):
        x = _cr(m, k)
        ranks = (48, 64, 48)[:nb] if m == 4097 else (64,) * nb
        ws, dhas = [_cr(rank, k) for rank in ranks], [_cr(m, rank) for rank in ranks]
        dx, z_k, o_m = torch.zeros_like(x), torch.zeros(k, device="cuda", dtype=BF16), torch.ones(m, device="cuda")
        for p in (0.0, 0.05):
            seeds = tuple((1 << 50) + 17 * i + (m % 13) for i in range(nb)) if p > 0 else (0,) * nb
            fused_dropout_lora_a_fwd(x, ws, p, seeds)
            fused_dropout_lora_a_dwa(x, dhas, p, seeds)
            fused_dropout_lora_a_dwa(None, dhas, p, seeds, x_source=(X_SRC_CENTERED_RMSNORM, x, z_k, o_m))
            if nb == 1:
                z_2k = torch.zeros(m, 2 * k, device="cuda", dtype=BF16)
                fused_dropout_lora_a_dwa(None, dhas, p, seeds, x_source=(X_SRC_PACKED_SILU_MUL, z_2k))
                fused_dropout_lora_a_dwa(None, dhas, p, seeds, x_source=(X_SRC_SIGMOID_MUL, x, x))
                fused_dropout_lora_a_dwa(
                    None,
                    dhas,
                    p,
                    seeds,
                    x_source=(X_SRC_PACKED_SILU_MUL_FP8, z_2k.to(torch.float8_e4m3fn), torch.ones(m, 2, device="cuda")),
                )
            fused_add_dropout_lora_a_dx_(dx, dhas, ws, p, seeds)
    assert _compiled_binaries() == wc


def run_microbenchmarks() -> dict[str, float]:
    metrics: dict[str, float] = {}
    gen = torch.Generator(device="cuda").manual_seed(79)
    for m in (4096, 8192):
        for label, k, nb, kind in (
            ("qkv", 6656, 3, X_SRC_CENTERED_RMSNORM),
            ("o", 4096, 1, X_SRC_SIGMOID_MUL),
            ("gate_up", 6656, 2, X_SRC_CENTERED_RMSNORM),
            ("down", 19968, 1, X_SRC_PACKED_SILU_MUL),
        ):
            if kind == X_SRC_CENTERED_RMSNORM:
                h, weight = _cr(m, k, gen=gen, scale=0.1), _cr(k, gen=gen, scale=0.1)
                rstd = torch.rsqrt(h.float().square().mean(dim=-1) + 1e-5)
                x = ((h.float() * rstd[:, None]) * (1.0 + weight.float()[None, :])).to(BF16)
                source = (kind, h, weight, rstd)
            elif kind == X_SRC_SIGMOID_MUL:
                attention = _cr(m, k, gen=gen, scale=0.1)
                gate = _cr(m, 2 * k + 512, gen=gen, scale=0.1)[:, k + 512 :]
                x = (attention.float() * torch.sigmoid(gate.float())).to(BF16)
                source = (kind, attention, gate)
            else:
                packed = _cr(m, 2 * k, gen=gen, scale=0.1)
                gate, up = packed[:, :k].float(), packed[:, k:].float()
                x = (gate * torch.sigmoid(gate) * up).to(BF16)
                source = (kind, packed)
            ws = tuple(_cr(64, k, gen=gen, scale=0.01) for _ in range(nb))
            dhas = tuple(_cr(m, 64, gen=gen, scale=0.01) for _ in range(nb))
            dx, seeds = torch.zeros_like(x), tuple(10001 + i for i in range(nb))
            operations = (
                ("fwd", partial(fused_dropout_lora_a_fwd, x, ws, 0.05, seeds)),
                ("dwa", partial(fused_dropout_lora_a_dwa, None, dhas, 0.05, seeds, x_source=source)),
                ("dx", partial(fused_add_dropout_lora_a_dx_, dx, dhas, ws, 0.05, seeds)),
            )
            for operation, fn in operations:
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
                samples = [float(do_bench_cudagraph(fn, rep=20)) for _ in range(3)]
                ordered = sorted(samples)
                key = f"bench_{label}_{m}_{operation}"
                for statistic, value in zip(("min", "median", "max"), ordered, strict=True):
                    metrics[f"{key}_ms_{statistic}"] = value
                log(f"[{key}] median={ordered[1]:.6f} ms, samples_ms={samples}")
    return metrics


@gpu_test_main(exact_world_size=1, prefix="lora_dropout_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dt, tol in DTYPE_TOLS:
        record_check(checks, f"p0_parity[{dt}]", lambda d=dt, t=tol: test_p0_exact_parity(d, t))
        record_check(
            checks, f"dropout_autograd[{dt}]", lambda d=dt, t=tol: test_dropout_mask_autograd_consistency(d, t)
        )
        record_check(checks, f"x_transform_dwa[{dt}]", lambda d=dt, t=tol: test_x_transform_dwa_parity(d, t))
        record_check(checks, f"nonfinite_dropout[{dt}]", lambda d=dt: test_nonfinite_dropout_parity(d))
    record_check(checks, "philox_tile_invariance", test_philox_tile_invariance)
    record_check(checks, "empty_tensors", test_empty_tensors)
    record_check(checks, "grouped_split_reduce_cast", test_grouped_split_reduce_cast_parity)
    record_check(checks, "bitwise_determinism", test_bitwise_determinism)
    record_check(checks, "statistical_distribution", test_statistical_distribution)
    record_check(checks, "large_index_overflow", test_large_index_and_offset_overflow)
    record_check(checks, "fp8_gate_up_dwa_saved_tensors", test_fp8_gate_up_dwa_and_saved_tensors)
    record_check(checks, "sm120_fp8_gate_up_dwa_spills", test_sm120_fp8_gate_up_dwa_has_no_spills)
    record_check(checks, "warmup_no_recompile", test_warmup_prevents_mid_step_recompilation)
    return {"checks": checks, "metrics": run_microbenchmarks()}


if __name__ == "__main__":
    run()
