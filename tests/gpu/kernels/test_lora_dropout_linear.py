#!/usr/bin/env python
"""CUDA Triton parity, Philox mask consistency, distribution, 64-bit overflow, warmup, and microbenchmark checks for
``halo/kernels/lora_dropout_linear.py`` across release LoRA shapes."""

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


def _compiled_binaries() -> int:
    dev = torch.cuda.current_device()
    return sum(len(fn.device_caches[dev][0]) for fn in _KERNEL_FUNCTIONS)


def test_warmup_prevents_mid_step_recompilation() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    assert _compiled_binaries() == 0
    warm_lora_dropout_linear(
        torch.device("cuda"), BF16, branch_counts=(1, 2, 3), ranks=(64,), dropout_modes=(False, True), k_values=(64,)
    )
    wc = _compiled_binaries()
    assert wc > 0
    for m, k, nb in ((1, 2304, 1), (37, 4096, 2), (512, 6656, 3), (4097, 6656, 3), (8192, 19968, 1), (16384, 6656, 2)):
        x = _cr(m, k)
        ws, dhas = [_cr(64, k) for _ in range(nb)], [_cr(m, 64) for _ in range(nb)]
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
            fused_add_dropout_lora_a_dx_(dx, dhas, ws, p, seeds)
    assert _compiled_binaries() == wc


def _bench_ms(fn, *, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


def run_microbenchmarks() -> dict[str, float]:
    metrics: dict[str, float] = {}
    for label, m, k, nb in (
        ("4096x6656_3b", 4096, 6656, 3),
        ("4096x6656_2b", 4096, 6656, 2),
        ("4096x19968_1b", 4096, 19968, 1),
    ):
        x, ws, dhas = _cr(m, k), [_cr(64, k) for _ in range(nb)], [_cr(m, 64) for _ in range(nb)]
        dx_b, seeds = torch.randn_like(x), sample_lora_dropout_seeds(nb)

        def fused_step(x=x, ws=ws, dhas=dhas, dx_b=dx_b, seeds=seeds):
            fused_dropout_lora_a_fwd(x, ws, 0.05, seeds)
            fused_dropout_lora_a_dwa(x, dhas, 0.05, seeds)
            fused_add_dropout_lora_a_dx_(dx_b, dhas, ws, 0.05, seeds)

        def unfused_step(x=x, ws=ws, dhas=dhas, dx_b=dx_b):
            xr, wsr = x.detach().requires_grad_(True), [w.detach().requires_grad_(True) for w in ws]
            torch.autograd.backward([F.linear(F.dropout(xr, p=0.05, training=True), w) for w in wsr], dhas)
            dx_b.add_(xr.grad)

        f_ms, u_ms = _bench_ms(fused_step), _bench_ms(unfused_step)
        metrics[f"bench_{label}_fused_ms"] = round(f_ms, 4)
        metrics[f"bench_{label}_unfused_ms"] = round(u_ms, 4)
        metrics[f"bench_{label}_speedup"] = round(u_ms / f_ms, 3)
        log(f"[bench {label}] fused={f_ms:.3f} ms vs unfused={u_ms:.3f} ms ({u_ms / f_ms:.2f}x speedup)")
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
    record_check(checks, "grouped_split_reduce_cast", test_grouped_split_reduce_cast_parity)
    record_check(checks, "bitwise_determinism", test_bitwise_determinism)
    record_check(checks, "statistical_distribution", test_statistical_distribution)
    record_check(checks, "large_index_overflow", test_large_index_and_offset_overflow)
    record_check(checks, "warmup_no_recompile", test_warmup_prevents_mid_step_recompilation)
    return {"checks": checks, "metrics": run_microbenchmarks()}


if __name__ == "__main__":
    run()
