#!/usr/bin/env python
"""GPU parity, VRAM savings, zero-spill, warmup compile-stability, and microbenchmark verification for Gemma 4 fused
attention Q/K/V RMSNorm + RoPE + head transpose kernels (sliding D=256 and global k_eq_v D=512)."""

from __future__ import annotations

import gc
import statistics

import torch
import torch.nn.functional as F
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

from halo.kernels import gemma4_attn as kernels
from halo.kernels.gemma4_attn import (
    fused_gemma4_qkv_prep,
    fused_qk_norm_rope_transpose,
    warm_gemma4_attn_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SLIDING = (16, 8, 256, False)
_GLOBAL = (16, 2, 512, True)
_EPS = 1e-6
_SEQ_LENS = (2048, 8192, 16384)
_FP32_REL_TOL = 2e-5
_BF16_REL_TOL = 3e-3
_BF16_HF_DIFF_FRAC_MAX = 0.005
_EAGER_ERROR_RATIO_MAX = 2.0
_BENCH_WARMUP = 5
_BENCH_ITERS = 20


def _ref_rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float = _EPS) -> torch.Tensor:
    wdtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(wdtype)
    rstd = 1.0 / torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rstd
    if w is not None:
        y = y * w.to(wdtype)
    return y.to(x.dtype)


def _ref_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x_rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos.unsqueeze(2)) + (x_rot * sin.unsqueeze(2))


def _ref_qkv_prep(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_out = _ref_rope(_ref_rms_norm(q, wq), cos, sin).transpose(1, 2).contiguous()
    k_out = _ref_rope(_ref_rms_norm(k, wk), cos, sin).transpose(1, 2).contiguous()
    v_src = k if v is None else v
    v_out = _ref_rms_norm(v_src, None).transpose(1, 2).contiguous()
    return q_out, k_out, v_out


def _ref_qk_prep(x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _ref_rope(_ref_rms_norm(x, w), cos, sin).transpose(1, 2).contiguous()


def _iter_compiled_kernels(jit_fn) -> list:
    compiled = []
    device_caches = getattr(jit_fn, "device_caches", None)
    if isinstance(device_caches, dict):
        for entry in device_caches.values():
            sub = entry[0] if isinstance(entry, tuple) else entry
            if isinstance(sub, dict):
                compiled.extend(sub.values())
    if compiled:
        return compiled
    cache = getattr(jit_fn, "cache", None)
    if not isinstance(cache, dict):
        return []
    for entry in cache.values():
        if isinstance(entry, dict):
            compiled.extend(entry.values())
        else:
            compiled.append(entry)
    return compiled


def _total_compiled_count() -> int:
    all_kernels = (
        kernels._gemma4_qkv_prep_fwd_kernel,
        kernels._gemma4_qkv_prep_bwd_kernel,
        kernels._qk_norm_rope_transpose_fwd_kernel,
        kernels._qk_norm_rope_transpose_bwd_kernel,
    )
    return sum(len(_iter_compiled_kernels(k)) for k in all_kernels)


def _assert_bounded(got: torch.Tensor, eager: torch.Tensor, exact: torch.Tensor, tol: float, label: str) -> None:
    assert (got.shape, got.dtype) == (eager.shape, eager.dtype), f"{label}: shape/dtype mismatch"
    err_fused = fro_rel_err(got, exact)
    err_eager = fro_rel_err(eager, exact)
    limit = max(tol, _EAGER_ERROR_RATIO_MAX * err_eager)
    assert err_fused <= limit, f"{label}: fused_err={err_fused:.3e} > limit={limit:.3e} (eager_err={err_eager:.3e})"


def _make_cos_sin(gen: torch.Generator, batch: int, seq_len: int, head_dim: int, device: torch.device):
    angles = torch.randn((batch, seq_len, head_dim // 2), generator=gen, device=device, dtype=torch.float32) * 0.5
    ang = torch.cat((angles, angles), dim=-1)
    return torch.cos(ang), torch.sin(ang)


def _check_qkv_parity(
    device: torch.device,
    dtype: torch.dtype,
    batch: int,
    seq_len: int,
    h_q: int,
    h_kv: int,
    head_dim: int,
    k_eq_v: bool,
    trainable_w: bool,
    broadcast_cos: bool = False,
    out_layout: str = "bhsd",
) -> None:
    gen = torch.Generator(device=device).manual_seed(401 + batch * 17 + seq_len + head_dim + int(k_eq_v))
    q0 = torch.randn((batch, seq_len, h_q, head_dim), generator=gen, device=device, dtype=torch.float32)
    k0 = torch.randn((batch, seq_len, h_kv, head_dim), generator=gen, device=device, dtype=torch.float32)
    v0 = (
        None
        if k_eq_v
        else torch.randn((batch, seq_len, h_kv, head_dim), generator=gen, device=device, dtype=torch.float32)
    )
    wq0 = torch.randn((head_dim,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.5
    wk0 = torch.randn((head_dim,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.5
    cos0, sin0 = _make_cos_sin(gen, 1 if broadcast_cos else batch, seq_len, head_dim, device)
    if out_layout == "bshd":
        gq0 = torch.randn((batch, seq_len, h_q, head_dim), generator=gen, device=device, dtype=torch.float32)
        gk0 = torch.randn((batch, seq_len, h_kv, head_dim), generator=gen, device=device, dtype=torch.float32)
        gv0 = torch.randn((batch, seq_len, h_kv, head_dim), generator=gen, device=device, dtype=torch.float32)
    else:
        gq0 = torch.randn((batch, h_q, seq_len, head_dim), generator=gen, device=device, dtype=torch.float32)
        gk0 = torch.randn((batch, h_kv, seq_len, head_dim), generator=gen, device=device, dtype=torch.float32)
        gv0 = torch.randn((batch, h_kv, seq_len, head_dim), generator=gen, device=device, dtype=torch.float32)

    def _run(fn, dt):
        q = q0.to(dt).detach().requires_grad_(True)
        k = k0.to(dt).detach().requires_grad_(True)
        v = None if v0 is None else v0.to(dt).detach().requires_grad_(True)
        wq = wq0.to(dt).detach().requires_grad_(trainable_w)
        wk = wk0.to(dt).detach().requires_grad_(trainable_w)
        cos = cos0.to(dt)
        sin = sin0.to(dt)
        outs = fn(q, k, v, wq, wk, cos, sin)
        targets = (q, k, *((v,) if v is not None else ()), *((wq, wk) if trainable_w else ()))
        if out_layout == "bshd":
            g_outs = (gq0.to(dt).transpose(1, 2), gk0.to(dt).transpose(1, 2), gv0.to(dt).transpose(1, 2))
        else:
            g_outs = (gq0.to(dt), gk0.to(dt), gv0.to(dt))
        grads = torch.autograd.grad(outs, targets, g_outs)
        return outs, grads

    fused_outs, fused_grads = _run(lambda *x: fused_gemma4_qkv_prep(*x, _EPS, out_layout=out_layout), dtype)
    eager_outs, eager_grads = _run(_ref_qkv_prep, dtype)
    exact_outs, exact_grads = _run(_ref_qkv_prep, torch.float64)
    tol = _FP32_REL_TOL if dtype == torch.float32 else _BF16_REL_TOL
    tag = f"qkv[{dtype},B={batch},S={seq_len},D={head_dim},keqv={k_eq_v},bc={broadcast_cos},layout={out_layout}]"

    for name, got, eager, exact in zip(("q", "k", "v"), fused_outs, eager_outs, exact_outs, strict=True):
        if out_layout == "bhsd":
            assert got.is_contiguous(), f"{tag}.{name}: expected contiguous BHSD output"
        else:
            assert got.transpose(1, 2).is_contiguous(), f"{tag}.{name}: expected BSHD-backed output"
            assert got.transpose(1, 2).contiguous().data_ptr() == got.data_ptr(), (
                f"{tag}.{name}: transpose(1, 2).contiguous() was not zero-copy"
            )
        _assert_bounded(got, eager, exact, tol, f"{tag}.{name}")
    grad_names = ("dq", "dk", *(("dv",) if not k_eq_v else ()), *(("dwq", "dwk") if trainable_w else ()))
    for name, got, eager, exact in zip(grad_names, fused_grads, eager_grads, exact_grads, strict=True):
        _assert_bounded(got, eager, exact, tol, f"{tag}.{name}")


def _check_qk_parity(
    device: torch.device, dtype: torch.dtype, batch: int, seq_len: int, n_heads: int, head_dim: int, trainable_w: bool
) -> None:
    gen = torch.Generator(device=device).manual_seed(501 + batch * 13 + seq_len + head_dim)
    x0 = torch.randn((batch, seq_len, n_heads, head_dim), generator=gen, device=device, dtype=torch.float32)
    w0 = torch.randn((head_dim,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.5
    cos0, sin0 = _make_cos_sin(gen, batch, seq_len, head_dim, device)
    go0 = torch.randn((batch, n_heads, seq_len, head_dim), generator=gen, device=device, dtype=torch.float32)

    def _run(fn, dt):
        x = x0.to(dt).detach().requires_grad_(True)
        w = w0.to(dt).detach().requires_grad_(trainable_w)
        out = fn(x, w, cos0.to(dt), sin0.to(dt))
        targets = (x, w) if trainable_w else (x,)
        return out, torch.autograd.grad(out, targets, go0.to(dt))

    fused_out, fused_grads = _run(lambda *a: fused_qk_norm_rope_transpose(*a, _EPS), dtype)
    eager_out, eager_grads = _run(_ref_qk_prep, dtype)
    exact_out, exact_grads = _run(_ref_qk_prep, torch.float64)
    tol = _FP32_REL_TOL if dtype == torch.float32 else _BF16_REL_TOL
    tag = f"qk[{dtype},B={batch},S={seq_len},D={head_dim}]"
    _assert_bounded(fused_out, eager_out, exact_out, tol, f"{tag}.out")
    for name, got, eager, exact in zip(
        ("dx", "dw")[: len(fused_grads)], fused_grads, eager_grads, exact_grads, strict=True
    ):
        _assert_bounded(got, eager, exact, tol, f"{tag}.{name}")


def _measure_fwd_bwd_ms(fn) -> float:
    for _ in range(_BENCH_WARMUP):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(_BENCH_ITERS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms)


def _measure_saved_vram_bytes(fn) -> int:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    delta = torch.cuda.memory_allocated() - base
    del out
    gc.collect()
    torch.cuda.empty_cache()
    return delta


@gpu_test_main(exact_world_size=1)
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}

    def _check_warmup_and_compile_stability():
        warm_gemma4_attn_kernels((256, 512), torch.bfloat16, device, warm_standalone_qk=True, warm_bshd=True)
        compiled_after_warmup = _total_compiled_count()
        assert compiled_after_warmup >= 12, (
            f"expected >= 12 compiled kernels after warmup, got {compiled_after_warmup}"
        )
        for batch, seq_len, broadcast_cos in ((1, 1024, False), (1, 4096, False), (2, 1024, False), (2, 1024, True)):
            for h_q, h_kv, head_dim, k_eq_v in (_SLIDING, _GLOBAL):
                for out_layout in ("bhsd", "bshd"):
                    _check_qkv_parity(
                        device,
                        torch.bfloat16,
                        batch,
                        seq_len,
                        h_q,
                        h_kv,
                        head_dim,
                        k_eq_v,
                        True,
                        broadcast_cos,
                        out_layout=out_layout,
                    )
            _check_qk_parity(device, torch.bfloat16, batch, seq_len, 16, 256, True)
            _check_qk_parity(device, torch.bfloat16, batch, seq_len, 16, 512, True)
        assert _total_compiled_count() == compiled_after_warmup, (
            f"mid-run Triton recompile detected: {compiled_after_warmup} -> {_total_compiled_count()}"
        )

    def _check_zero_register_spills():
        spills = {}
        for name, jit_fn in (
            ("qkv_fwd", kernels._gemma4_qkv_prep_fwd_kernel),
            ("qkv_bwd", kernels._gemma4_qkv_prep_bwd_kernel),
            ("qk_fwd", kernels._qk_norm_rope_transpose_fwd_kernel),
            ("qk_bwd", kernels._qk_norm_rope_transpose_bwd_kernel),
        ):
            compiled = _iter_compiled_kernels(jit_fn)
            assert compiled, f"{name}: no compiled kernel found"
            if name == "qkv_fwd":
                assert len(compiled) >= 8, f"expected >= 8 qkv_fwd kernels (bhsd + bshd), got {len(compiled)}"
            spills[name] = max(int(getattr(c, "n_spills", 0)) for c in compiled)
        log(f"  Triton register spills (D=256/512, bhsd+bshd): {spills}")
        assert all(v == 0 for v in spills.values()), f"Triton register spills detected: {spills}"

    def _check_hf_bf16_bit_closeness():
        batch, seq_len = 2, 256
        max_diff_frac = 0.0
        for label, (h_q, h_kv, head_dim, k_eq_v) in (("sliding", _SLIDING), ("global", _GLOBAL)):
            gen = torch.Generator(device=device).manual_seed(701 + head_dim + int(k_eq_v))
            q = torch.randn((batch, seq_len, h_q, head_dim), generator=gen, device=device, dtype=torch.bfloat16)
            k = torch.randn((batch, seq_len, h_kv, head_dim), generator=gen, device=device, dtype=torch.bfloat16)
            v = (
                None
                if k_eq_v
                else torch.randn((batch, seq_len, h_kv, head_dim), generator=gen, device=device, dtype=torch.bfloat16)
            )
            wq = (torch.randn((head_dim,), generator=gen, device=device, dtype=torch.float32) * 0.3 + 0.5).to(
                torch.bfloat16
            )
            wk = (torch.randn((head_dim,), generator=gen, device=device, dtype=torch.float32) * 0.3 - 0.25).to(
                torch.bfloat16
            )
            cos0, sin0 = _make_cos_sin(gen, batch, seq_len, head_dim, device)
            cos, sin = cos0.to(torch.bfloat16), sin0.to(torch.bfloat16)

            ref_q = apply_rotary_pos_emb(F.rms_norm(q, (head_dim,), wq, _EPS), cos, sin, unsqueeze_dim=2).transpose(
                1, 2
            )
            ref_k = apply_rotary_pos_emb(F.rms_norm(k, (head_dim,), wk, _EPS), cos, sin, unsqueeze_dim=2).transpose(
                1, 2
            )
            ref_v = F.rms_norm(k if v is None else v, (head_dim,), None, _EPS).transpose(1, 2)

            for out_layout in ("bhsd", "bshd"):
                got_q, got_k, got_v = fused_gemma4_qkv_prep(q, k, v, wq, wk, cos, sin, _EPS, out_layout=out_layout)
                for name, got, ref in (("q", got_q, ref_q), ("k", got_k, ref_k), ("v", got_v, ref_v)):
                    diff_frac = (got != ref).float().mean().item()
                    max_diff_frac = max(max_diff_frac, diff_frac)
                    assert diff_frac < _BF16_HF_DIFF_FRAC_MAX, (
                        f"hf_bf16_bit_closeness[{label}, layout={out_layout}].{name}: "
                        f"diff_frac={diff_frac:.4%} >= {_BF16_HF_DIFF_FRAC_MAX:.1%}"
                    )

            got_qk = fused_qk_norm_rope_transpose(q, wq, cos, sin, _EPS)
            qk_diff_frac = (got_qk != ref_q).float().mean().item()
            max_diff_frac = max(max_diff_frac, qk_diff_frac)
            assert qk_diff_frac < _BF16_HF_DIFF_FRAC_MAX, (
                f"hf_bf16_bit_closeness[{label}, standalone_qk]: "
                f"diff_frac={qk_diff_frac:.4%} >= {_BF16_HF_DIFF_FRAC_MAX:.1%}"
            )

        metrics["bf16_hf_max_diff_frac"] = round(max_diff_frac, 6)
        log(f"  HF bf16 bit-closeness max diff frac: {max_diff_frac:.4%} (limit < {_BF16_HF_DIFF_FRAC_MAX:.1%})")

    def _check_full_parity_matrix():
        for dtype in (torch.float32, torch.bfloat16):
            for head_dim, k_eq_v in ((128, False), (256, False), (512, True)):
                for trainable_w in (True, False):
                    for out_layout in ("bhsd", "bshd"):
                        _check_qkv_parity(
                            device, dtype, 2, 64, 8, 4, head_dim, k_eq_v, trainable_w, out_layout=out_layout
                        )
                    _check_qk_parity(device, dtype, 2, 64, 8, head_dim, trainable_w)

    def _check_vram_savings():
        seq_len = 8192
        total_saved_30l_mib = 0.0
        for label, (h_q, h_kv, head_dim, k_eq_v), count in (("sliding", _SLIDING, 25), ("global", _GLOBAL, 5)):
            q = torch.randn((1, seq_len, h_q, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn((1, seq_len, h_kv, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
            v = (
                None
                if k_eq_v
                else torch.randn((1, seq_len, h_kv, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
            )
            wq = torch.ones((head_dim,), device=device, dtype=torch.bfloat16, requires_grad=True)
            wk = torch.ones((head_dim,), device=device, dtype=torch.bfloat16, requires_grad=True)
            cos = torch.ones((1, seq_len, head_dim), device=device, dtype=torch.bfloat16)
            sin = torch.zeros((1, seq_len, head_dim), device=device, dtype=torch.bfloat16)
            eager_b = _measure_saved_vram_bytes(lambda: _ref_qkv_prep(q, k, v, wq, wk, cos, sin))
            fused_b = _measure_saved_vram_bytes(lambda: fused_gemma4_qkv_prep(q, k, v, wq, wk, cos, sin, _EPS))
            saved_mib = (eager_b - fused_b) / (1024**2)
            total_saved_30l_mib += saved_mib * count
            metrics[f"{label}_saved_mib_8k"] = round(saved_mib, 2)
            log(
                f"  {label} saved VRAM at S=8192: eager={eager_b / 1024**2:.1f} MiB, "
                f"fused={fused_b / 1024**2:.1f} MiB (saved {saved_mib:.1f} MiB/layer)"
            )
            assert saved_mib > 30.0, f"{label}: expected >30 MiB/layer saved at S=8192, got {saved_mib:.1f} MiB"
        log(f"  Estimated 30L saved VRAM at S=8192: {total_saved_30l_mib / 1024:.2f} GiB")

    def _run_microbench():
        for seq_len in _SEQ_LENS:
            for label, (h_q, h_kv, head_dim, k_eq_v) in (("sliding", _SLIDING), ("global", _GLOBAL)):
                q = torch.randn((1, seq_len, h_q, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
                k = torch.randn((1, seq_len, h_kv, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
                v = (
                    None
                    if k_eq_v
                    else torch.randn(
                        (1, seq_len, h_kv, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True
                    )
                )
                wq = torch.ones((head_dim,), device=device, dtype=torch.bfloat16, requires_grad=True)
                wk = torch.ones((head_dim,), device=device, dtype=torch.bfloat16, requires_grad=True)
                cos = torch.ones((1, seq_len, head_dim), device=device, dtype=torch.bfloat16)
                sin = torch.zeros((1, seq_len, head_dim), device=device, dtype=torch.bfloat16)
                gq = torch.randn((1, h_q, seq_len, head_dim), device=device, dtype=torch.bfloat16)
                gk = torch.randn((1, h_kv, seq_len, head_dim), device=device, dtype=torch.bfloat16)
                gv = torch.randn((1, h_kv, seq_len, head_dim), device=device, dtype=torch.bfloat16)
                targets = (q, k, *((v,) if v is not None else ()), wq, wk)

                def _eager():
                    outs = _ref_qkv_prep(q, k, v, wq, wk, cos, sin)
                    torch.autograd.grad(outs, targets, (gq, gk, gv))

                def _fused():
                    outs = fused_gemma4_qkv_prep(q, k, v, wq, wk, cos, sin, _EPS)
                    torch.autograd.grad(outs, targets, (gq, gk, gv))

                te, tf = _measure_fwd_bwd_ms(_eager), _measure_fwd_bwd_ms(_fused)
                metrics[f"{label}_speedup_{seq_len}"] = round(te / tf, 2)
                log(f"  S={seq_len:5d} {label:7s}: {te:.2f} -> {tf:.2f} ms ({te / tf:.2f}x)")

    record_check(checks, "warmup_and_compile_stability", _check_warmup_and_compile_stability)
    record_check(checks, "zero_register_spills", _check_zero_register_spills)
    record_check(checks, "hf_bf16_bit_closeness", _check_hf_bf16_bit_closeness)
    record_check(checks, "full_parity_matrix", _check_full_parity_matrix)
    record_check(checks, "vram_savings", _check_vram_savings)
    record_check(checks, "microbench", _run_microbench)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
