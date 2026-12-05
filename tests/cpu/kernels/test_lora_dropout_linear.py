#!/usr/bin/env python
"""CPU tests for ``halo/kernels/lora_dropout_linear.py``: support predicates, CPU seeds, validation, eager fallback,
AOT compilation for sm_90/sm_100/sm_103/sm_120, warmup, and Triton interpreter parity + mask stats + X_TRANSFORM."""

from __future__ import annotations

import re
import subprocess

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import frozen_lora_linear as frozen
from halo.kernels import lora_dropout_linear as kernels
from tests.common.repo import probe_findings

BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32
_MARKER = "LORA_DROPOUT_FINDINGS:"
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103, 120))


class _ReportsCuda(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _fc(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_ReportsCuda)


def _fe(*shape: int, dt: torch.dtype = BF16) -> torch.Tensor:
    return _fc(torch.empty(shape, dtype=dt))


def _plain_cuda_mock(monkeypatch) -> None:
    monkeypatch.setattr(kernels, "_is_plain_tensor", lambda t: isinstance(t, (_ReportsCuda, torch.Tensor)))


def test_supports_predicate_valid_and_invalid_inputs(monkeypatch):
    sup = kernels.supports_fused_lora_dropout_linear
    x_cpu, w_cpu = torch.empty((8, 64), dtype=BF16), torch.empty((16, 64), dtype=BF16)
    assert not sup(x_cpu, [w_cpu], p=0.05) and not sup(_fc(x_cpu), [_fc(w_cpu)], p=0.05)

    _plain_cuda_mock(monkeypatch)
    for dt in (BF16, FP16, FP32):
        for nb in (1, 2, 3):
            for r in (1, 16, 32, 64, 128):
                x, ws = _fe(8, 64, dt=dt), [_fe(r, 64, dt=dt) for _ in range(nb)]
                assert sup(x, ws, p=0.0) and sup(x, ws, p=0.05)

    x, w, w_fp32 = _fc(x_cpu), _fc(w_cpu), _fe(16, 64, dt=FP32)
    assert not sup(x, [w_fp32], p=0.0) and sup(x, [w_fp32], p=0.0, allow_fp32_weights=True)

    invalid = (
        (x, [], 0.05),
        (x, [w, w, w, w], 0.05),
        (x, [w], -0.01),
        (x, [w], 1.0),
        (x, [w], 1.5),
        (_fe(8, 64, dt=torch.float64), [_fe(16, 64, dt=torch.float64)], 0.0),
        (x, [_fe(16, 32)], 0.0),
        (x, [_fe(129, 64)], 0.0),
        (x, [_fe(0, 64)], 0.0),
        (_fe(2, 4, 64), [w], 0.0),
        (_fc(torch.empty((64, 8), dtype=BF16).t()), [w], 0.0),
        (x, [_fc(torch.empty((64, 16), dtype=BF16).t())], 0.0),
    )
    assert all(not sup(bx, bws, p=bp) for bx, bws, bp in invalid)


def test_seeds_thresholds_splits_eager_fallback_and_validation():
    g1, g2 = torch.Generator().manual_seed(12345), torch.Generator().manual_seed(12345)
    s1, s2 = kernels.sample_lora_dropout_seeds(3, generator=g1), kernels.sample_lora_dropout_seeds(3, generator=g2)
    assert s1 == s2 and len(set(s1)) == 3 and all(0 <= s < (1 << 63) for s in s1)
    torch.manual_seed(777)
    a = kernels.sample_lora_dropout_seeds(2)
    torch.manual_seed(777)
    assert a == kernels.sample_lora_dropout_seeds(2)
    for bad_n in (0, 4):
        with pytest.raises(ValueError, match="1..3"):
            kernels.sample_lora_dropout_seeds(bad_n)

    for raw, norm in ((0, 0), ((1 << 63) - 1, (1 << 63) - 1), (1 << 63, -(1 << 63)), ((1 << 64) - 1, -1), (-42, -42)):
        assert kernels._normalize_seed(raw) == norm
    for p, th in ((0.0, 0), (-0.1, 0), (1.0, 65536), (1.5, 65536), (0.5, 32768), (0.05, round(0.05 * 65536))):
        assert kernels._dropout_thresh_u16(p) == th

    for k in (2304, 4096, 6656, 19968):
        sk, ktps = kernels._resolve_fwd_split_k(4096, k, 64, 64)
        sm, mtps = kernels._resolve_dwa_split_m(4096, k, 64, 64)
        assert sk >= 2 and (sk - 1) * ktps < triton.cdiv(k, 64) <= sk * ktps and triton.cdiv(4096, 64) * sk >= 256
        assert sm >= 2 and (sm - 1) * mtps < triton.cdiv(4096, 64) <= sm * mtps and triton.cdiv(k, 64) * sm >= 384
    assert kernels._resolve_fwd_split_k(32768, 19968, 64, 64)[0] == 1

    torch.manual_seed(0)
    x, ws = torch.randn(12, 32, requires_grad=True), [torch.randn(r, 32, requires_grad=True) for r in (8, 16)]
    outs = kernels.fused_dropout_lora_a_group(x, ws, p=0.5, training=False)
    for o, w in zip(outs, ws, strict=True):
        torch.testing.assert_close(o, F.linear(x, w), atol=1e-6, rtol=1e-6)
    sum(o.sum() for o in outs).backward()
    assert x.grad is not None and all(w.grad is not None for w in ws)
    assert kernels.fused_dropout_lora_a_group(x, [], p=0.05, training=True) == ()

    for pat, fn in (
        ("dropout probability", lambda: kernels.fused_dropout_lora_a_group(x, ws, p=1.0, training=True)),
        ("CUDA tensor", lambda: kernels.fused_dropout_lora_a_fwd(x.detach(), [w.detach() for w in ws], 0.05, [1, 2])),
        ("CUDA tensor", lambda: kernels.fused_dropout_lora_a_dwa(x.detach(), [torch.randn(12, 8)], 0.05, [1])),
        (
            "CUDA tensor",
            lambda: kernels.fused_add_dropout_lora_a_dx_(
                torch.zeros_like(x), [torch.randn(12, 8)], [ws[0].detach()], 0.05, [1]
            ),
        ),
    ):
        with pytest.raises(ValueError, match=pat):
            fn()


def test_fp8_gate_up_source_contract(monkeypatch):
    _plain_cuda_mock(monkeypatch)
    m, k = 8, 64
    gu, scales = _fe(m, 2 * k, dt=torch.float8_e4m3fn), _fe(m, 2, dt=FP32)
    source = (kernels.X_SRC_PACKED_SILU_MUL_FP8, gu, scales)
    resolved = kernels._resolve_dwa_x_source(None, source, gu.device, BF16, m)
    assert resolved[:2] == (kernels.X_SRC_PACKED_SILU_MUL_FP8, k)
    assert resolved[2] is gu and resolved[3] is scales and resolved[5] == 2 * k
    invalid = (
        (gu.float(), scales),
        (gu[:, :-1], scales),
        (gu[:-1], scales),
        (gu[:, ::2], scales),
        (gu.reshape(2, 4, 2 * k), scales),
        (gu, scales.to(BF16)),
        (gu, scales[:, 0]),
        (gu, _fe(2, m, dt=FP32).t()),
        (torch.empty((m, 2 * k), dtype=torch.float8_e4m3fn), scales),
        (gu, torch.empty((m, 2), dtype=FP32)),
        (None, scales),
    )
    for bad_gu, bad_scales in invalid:
        with pytest.raises(ValueError, match="X_SRC_PACKED_SILU_MUL_FP8"):
            kernels._resolve_dwa_x_source(
                None, (kernels.X_SRC_PACKED_SILU_MUL_FP8, bad_gu, bad_scales), gu.device, BF16, m
            )


def test_prepare_fp8_gate_up_source_for_save(monkeypatch):
    _plain_cuda_mock(monkeypatch)
    monkeypatch.setattr(frozen, "_is_plain_tensor", kernels._is_plain_tensor)
    m, k = 8, 64
    x = _fe(m, k)
    gu, scales = _fe(m, 2 * k, dt=torch.float8_e4m3fn), _fe(m, 2, dt=FP32)
    kind = kernels.X_SRC_PACKED_SILU_MUL_FP8
    source = (kind, gu, scales)
    saved_kind, tensors = frozen.prepare_x_source_for_save(x, source, True)
    assert saved_kind == kind and tensors[0] is gu and tensors[1] is scales
    assert frozen.prepare_x_source_for_save(x, source, False) == (kernels.X_SRC_IDENTITY, ())
    invalid = (
        (kind, gu),
        (kind, gu.to(BF16), scales),
        (kind, gu[:, :-1], scales),
        (kind, gu.reshape(2, 4, 2 * k), scales),
        (kind, _fe(m, 4 * k, dt=gu.dtype)[:, ::2], scales),
        (kind, gu, scales.to(BF16)),
        (kind, gu, scales[:, 0]),
        (kind, gu, _fe(2, m, dt=FP32).t()),
        (kind, torch.empty((m, 2 * k), dtype=gu.dtype), scales),
        (kind, gu, torch.empty((m, 2), dtype=FP32)),
        (kind, None, scales),
    )
    for bad in invalid:
        assert frozen.prepare_x_source_for_save(x, bad, True) == (kernels.X_SRC_IDENTITY, ())


def _compile_kernel(target, kernel, dt, pty, nb, has_drop, flag, *, xt=0, i64=False, aligned=False):
    bm, bk, br, warps, stages = kernels._resolve_tile_config(
        64,
        nb,
        dt,
        is_dx=kernel is kernels._lora_dropout_dx_kernel,
        is_dwa=kernel is kernels._lora_dropout_dwa_kernel,
        x_transform=xt,
    )
    ce = {
        "NUM_BRANCHES": nb,
        "HAS_DROPOUT": has_drop,
        "EVEN_R": True,
        "USE_I64_OFFSET": i64,
        "BM": bm,
        "BK": bk,
        "BLOCK_R": br,
    }
    if kernel is kernels._lora_dropout_fwd_kernel:
        ce["HAS_SPLIT_K"], out_ty = flag, ("*fp32" if flag else pty)
    elif kernel is kernels._lora_dropout_dwa_kernel:
        ce["HAS_SPLIT_M"], ce["X_TRANSFORM"], out_ty = flag, xt, ("*fp32" if flag else pty)
    else:
        ce["ACCUMULATE_DX"], out_ty = flag, None
    sig = {}
    for p in kernel.params:
        if p.name in ce:
            sig[p.name] = "constexpr"
        elif p.name.endswith("_ptr"):
            is_out = out_ty and (p.name.startswith("h") or p.name.startswith("dwa"))
            sig[p.name] = "*fp32" if (p.name == "src2_ptr" and xt == 1) else (out_ty if is_out else pty)
            if xt == kernels.X_SRC_PACKED_SILU_MUL_FP8:
                if p.name in ("x_ptr", "src2_ptr"):
                    sig[p.name] = "*fp8e4nv"
                elif p.name == "src1_ptr":
                    sig[p.name] = "*fp32"
        else:
            sig[p.name] = p.annotation_type or "i32"
    attrs = {
        (kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in sig
        if aligned and (name.endswith("_ptr") or name.startswith("stride_") or name == "K")
    }
    compiled = triton.compile(
        ASTSource(fn=kernel, signature=sig, constexprs=ce, attrs=attrs),
        target=target,
        options={"num_warps": warps, "num_stages": stages},
    )
    assert f'ttg.target = "cuda:{target.arch}"' in compiled.asm["ttgir"] and compiled.metadata.shared <= 98304
    return compiled


@pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm_{t.arch}")
def test_kernels_compile_for_supported_architectures(target):
    specs = (
        (BF16, "*bf16", ((1, False, False), (2, True, True), (3, True, True))),
        (FP16, "*fp16", ((3, True, True),)),
        (FP32, "*fp32", ((3, True, True),)),
    )
    for dt, pty, variants in specs:
        for nb, drop, flag in variants:
            _compile_kernel(target, kernels._lora_dropout_fwd_kernel, dt, pty, nb, drop, flag)
            _compile_kernel(target, kernels._lora_dropout_dwa_kernel, dt, pty, nb, drop, flag)
            _compile_kernel(target, kernels._lora_dropout_dx_kernel, dt, pty, nb, drop, flag)
    for xt in (
        kernels.X_SRC_CENTERED_RMSNORM,
        kernels.X_SRC_PACKED_SILU_MUL,
        kernels.X_SRC_SIGMOID_MUL,
        kernels.X_SRC_PACKED_SILU_MUL_FP8,
    ):
        _compile_kernel(
            target, kernels._lora_dropout_dwa_kernel, BF16, "*bf16", 3 if xt == 1 else 1, True, True, xt=xt
        )
    _compile_kernel(target, kernels._lora_dropout_fwd_kernel, BF16, "*bf16", 1, True, False, i64=True)

    red_ce = {"NUM_BRANCHES": 3, "BLOCK": kernels._SPLIT_REDUCE_BLOCK}
    red_sig = {
        **{f"in{i}_ptr": "*fp32" for i in range(3)},
        **{f"out{i}_ptr": "*bf16" for i in range(3)},
        **{f"n{i}": "i64" for i in range(3)},
        "num_splits": "i32",
        "NUM_BRANCHES": "constexpr",
        "BLOCK": "constexpr",
    }
    red = triton.compile(
        ASTSource(fn=kernels._grouped_split_reduce_cast_kernel, signature=red_sig, constexprs=red_ce),
        target=target,
        options={"num_warps": 4},
    )
    assert f'ttg.target = "cuda:{target.arch}"' in red.asm["ttgir"]


@pytest.mark.parametrize("num_branches", (1, 2, 3))
@pytest.mark.parametrize(
    ("kernel", "x_transform"),
    (
        (kernels._lora_dropout_fwd_kernel, kernels.X_SRC_IDENTITY),
        (kernels._lora_dropout_dx_kernel, kernels.X_SRC_IDENTITY),
        (kernels._lora_dropout_dwa_kernel, kernels.X_SRC_IDENTITY),
        (kernels._lora_dropout_dwa_kernel, kernels.X_SRC_CENTERED_RMSNORM),
        (kernels._lora_dropout_dwa_kernel, kernels.X_SRC_PACKED_SILU_MUL),
        (kernels._lora_dropout_dwa_kernel, kernels.X_SRC_SIGMOID_MUL),
        (kernels._lora_dropout_dwa_kernel, kernels.X_SRC_PACKED_SILU_MUL_FP8),
    ),
    ids=("fwd", "dx", "dwa", "dwa-rmsnorm", "dwa-silu", "dwa-sigmoid", "dwa-silu-fp8"),
)
def test_sm120_aligned_kernels_vectorize_without_spills(tmp_path, kernel, x_transform, num_branches):
    compiled = _compile_kernel(
        GPUTarget("cuda", 120, 32), kernel, BF16, "*bf16", num_branches, True, True, xt=x_transform, aligned=True
    )
    ptx = compiled.asm["ptx"]
    assert re.search(r"ld\.global(?:\.[a-z]+)*\.v4\.", ptx) or re.search(
        r"cp\.async\.(?:ca|cg)\.shared\.global\s+\[[^]]+\],\s*\[[^]]+\],\s*(?:16|0x10)[,;]", ptx
    )
    assert re.search(r"st\.global(?:\.[a-z]+)*\.v4\.", ptx)
    ptx_path = tmp_path / "kernel.ptx"
    ptx_path.write_text(ptx)
    result = subprocess.run(
        [
            triton.knobs.nvidia.ptxas.path,
            "-v",
            "--regAllocOptLevel=2",
            "--gpu-name=sm_120a",
            str(ptx_path),
            "-o",
            str(tmp_path / "kernel.cubin"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", result.stderr)
    assert spills and all(stores == loads == "0" for stores, loads in spills), result.stderr


def test_do_not_specialize_covers_dynamic_m_seeds_and_splits():
    common = {"M", "oct_stride", "r0", "r1", "r2", "seed0", "seed1", "seed2", "row_offset", "thresh_u16"}
    scales = {"scale0", "scale1", "scale2"}
    for kernel, req in (
        (kernels._lora_dropout_fwd_kernel, common | {"inv_keep", "k_tiles_per_split"}),
        (kernels._lora_dropout_dwa_kernel, common | scales | {"m_tiles_per_split"}),
        (kernels._lora_dropout_dx_kernel, common | scales),
    ):
        no_spec = {p.name for p in kernel.params if p.do_not_specialize}
        assert (
            req <= no_spec
            and "K" not in no_spec
            and not any(p.name.endswith("_ptr") for p in kernel.params if p.do_not_specialize_on_alignment)
        )
        assert all(
            next(p for p in kernel.params if p.name == s).annotation_type == "i64"
            for s in ("seed0", "seed1", "seed2", "row_offset")
        )


_INTERPRETER_PROBE = """
import os; os.environ["TRITON_INTERPRET"] = "1"
import torch, triton, triton.language as tl
from halo.kernels import lora_dropout_linear as m

@triton.jit
def _ref_mask_kernel(out_ptr, M, K, seed: tl.int64, row_offset: tl.int64, thresh_u16: tl.int32, BM: tl.constexpr, BK: tl.constexpr):
    rm, rk = tl.program_id(0) * BM + tl.arange(0, BM), tl.program_id(1) * BK + tl.arange(0, BK)
    oct_stride, o, lane = (K + 7) // 8, rk // 8, rk % 8
    r0, r1, r2, r3 = tl.randint4x(seed, (rm[:, None].to(tl.int64) + row_offset) * oct_stride + o[None, :].to(tl.int64), n_rounds=7)
    rp = (lane // 2)[None, :]; r = tl.where(rp == 0, r0, tl.where(rp == 1, r1, tl.where(rp == 2, r2, r3)))
    u = r.to(tl.uint32, bitcast=True); u16 = tl.where((lane[None, :] & 1) == 0, u & 0xFFFF, u >> 16).to(tl.int32)
    tl.store(out_ptr + rm[:, None].to(tl.int64) * K + rk[None, :], (u16 >= thresh_u16).to(tl.float32), mask=(rm[:, None] < M) & (rk[None, :] < K))

def ref_mask(M, K, p, seed, row_offset=0):
    if p == 0.0: return torch.ones((M, K), dtype=torch.float32)
    out = torch.empty((M, K), dtype=torch.float32)
    _ref_mask_kernel[(triton.cdiv(M, 32), triton.cdiv(K, 32))](out, M, K, m._normalize_seed(seed), row_offset, m._dropout_thresh_u16(p), BM=32, BK=32)
    return out

findings = []
def check(cond, msg):
    if not cond: findings.append(msg)

torch.manual_seed(42)
for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 2e-2)):
    for nb in (1, 2, 3):
        for p in (0.0, 0.05, 0.3):
            M, K, ranks, scalings = 37, 77, (16, 24, 33)[:nb], (2.0, 0.5, 1.5)[:nb]
            x, ws, dhas = torch.randn(M, K, dtype=dtype), [torch.randn(r, K, dtype=dtype) for r in ranks], [torch.randn(M, r, dtype=dtype) for r in ranks]
            seeds, inv_keep = tuple(1000000000007 * (i + 1) for i in range(nb)), (1.0 / (1.0 - p) if p > 0.0 else 1.0)
            masks = [ref_mask(M, K, p, s) for s in seeds]
            hs, hs_s = m.fused_dropout_lora_a_fwd(x, ws, p, seeds), m._launch_fwd(x, tuple(ws), p, seeds, 0, split_k_override=2)
            dwas, dwas_s = m.fused_dropout_lora_a_dwa(x, dhas, p, seeds, scalings=scalings), m._launch_dwa(x, tuple(dhas), p, seeds, 0, scalings=scalings, split_m_override=2)
            dx_orig = torch.randn(M, K, dtype=dtype); dx_base = dx_orig.clone()
            check(m.fused_add_dropout_lora_a_dx_(dx_base, dhas, ws, p, seeds, scalings=scalings).data_ptr() == dx_base.data_ptr(), "dx not in-place")
            dx_fresh, ref_dx = m.fused_dropout_lora_a_dx(dhas, ws, p, seeds, scalings=scalings), torch.zeros(M, K, dtype=torch.float32)
            for i in range(nb):
                xe = x.float() * masks[i] * inv_keep
                rh, rdwa = (xe @ ws[i].float().T).to(dtype), (dhas[i].float().T @ xe * scalings[i]).to(dtype)
                ref_dx += (dhas[i].float() @ ws[i].float()) * masks[i] * inv_keep * scalings[i]
                for tag, got, exp in (("fwd", hs[i], rh), ("fwd_s", hs_s[i], rh), ("dwa", dwas[i], rdwa), ("dwa_s", dwas_s[i], rdwa)):
                    check(torch.allclose(got, exp, atol=tol, rtol=tol), f"{tag} {dtype} B={nb} p={p} b={i}")
            check(torch.allclose(dx_base, (dx_orig.float() + ref_dx).to(dtype), atol=tol, rtol=tol), f"dx_ip {dtype} B={nb} p={p}")
            check(torch.allclose(dx_fresh, ref_dx.to(dtype), atol=tol, rtol=tol), f"dx_fr {dtype} B={nb} p={p}")

for out_dt, tol in ((torch.float32, 1e-6), (torch.float16, 1e-3), (torch.bfloat16, 2e-2)):
    for nb in (1, 2, 3):
        bufs = tuple(torch.randn(s, dtype=torch.float32) for s in ((3, 17, 65), (3, 32, 65), (3, 11, 65))[:nb])
        for g, b in zip(m._reduce_split_buffers(bufs, out_dt), bufs, strict=True):
            ref = b.sum(dim=0).to(out_dt); check(g.dtype == out_dt and g.shape == ref.shape and torch.allclose(g, ref, atol=tol, rtol=tol), f"reduce {out_dt} nb={nb}")

for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 2e-2)):
    M, K, ranks, scalings, seeds = 37, 72, (16, 24), (2.0, 0.75), (70001, 70002)
    dhas = tuple(torch.randn(M, r, dtype=dtype) for r in ranks)
    h, wn, gu, a_out, qkvg = torch.randn(M, K, dtype=dtype) * 0.5, torch.randn(K) * 0.2, torch.randn(M, 2 * K, dtype=dtype) * 0.5, torch.randn(M, K, dtype=dtype) * 0.5, torch.randn(M, 2 * K + 16, dtype=dtype) * 0.5
    rstd = torch.rsqrt(h.float().pow(2).mean(dim=-1) + 1e-5); g_str = qkvg[:, K + 16 :]
    assert not g_str.is_contiguous() and g_str.stride(1) == 1
    x_rms, x_glu, x_sig = ((h.float() * rstd[:, None]) * (1.0 + wn[None, :])).to(dtype), (gu[:, :K].float() * torch.sigmoid(gu[:, :K].float()) * gu[:, K:].float()).to(dtype), (a_out.float() * torch.sigmoid(g_str.float())).to(dtype)
    for lbl, x_src, x_ref in (("rms", (1, h, wn, rstd), x_rms), ("glu", (2, gu), x_glu), ("sig", (3, a_out, g_str), x_sig)):
        for p in (0.0, 0.05):
            for sm in (1, 2):
                got, ref = m._launch_dwa(None, dhas, p, seeds, 0, scalings=scalings, x_source=x_src, split_m_override=sm), m._launch_dwa(x_ref, dhas, p, seeds, 0, scalings=scalings, split_m_override=sm)
                for g, r in zip(got, ref, strict=True): check(torch.allclose(g, r, atol=tol, rtol=tol), f"x_src {lbl} {dtype} p={p} sm={sm}")

x, ws = torch.randn(33, 69, requires_grad=True), [torch.randn(r, 69, requires_grad=(i != 1)) for i, r in enumerate((16, 20, 32))]
seeds = ((1 << 63) + 99, -1234567890123, 7); outs = m.fused_dropout_lora_a_group(x, ws, p=0.15, training=True, seeds=seeds)
c0, c2 = torch.randn_like(outs[0]), torch.randn_like(outs[2]); torch.autograd.backward((outs[0], outs[2]), (c0, c2))
masks, rx, rws = [ref_mask(33, 69, 0.15, s) for s in seeds], x.detach().clone().requires_grad_(True), [w.detach().clone().requires_grad_(w.requires_grad) for w in ws]
routs = [(rx * masks[i] / 0.85) @ rws[i].T for i in range(3)]; torch.autograd.backward((routs[0], routs[2]), (c0, c2))
check(torch.allclose(x.grad, rx.grad, atol=1e-4, rtol=1e-4) and ws[1].grad is None and torch.allclose(ws[0].grad, rws[0].grad, atol=1e-4, rtol=1e-4) and torch.allclose(ws[2].grad, rws[2].grad, atol=1e-4, rtol=1e-4), "group mismatch")

for ps in (0.05, 0.3):
    m0, m1, q = ref_mask(128, 128, ps, 11111111111), ref_mask(128, 128, ps, 22222222222), 1.0 - ps
    check(abs(m0.mean().item() - q) < 0.02 and abs((m0 * m1).mean().item() - q * q) < 0.025, f"mask stat p={ps}")
big_ro = 600_000_000; m_big, m_wrap = ref_mask(17, 73, 0.3, 55555, row_offset=big_ro), ref_mask(17, 73, 0.3, 55555, row_offset=big_ro - ((1 << 32) // 10))
check(not torch.equal(m_big, m_wrap), "row_offset wrapped to int32")
xb, wb, dhab = torch.randn(17, 73), torch.randn(16, 73), torch.randn(17, 16); xe = xb * m_big / 0.7
check(torch.allclose(m.fused_dropout_lora_a_fwd(xb, [wb], 0.3, [55555], row_offset=big_ro)[0], xe @ wb.T, atol=1e-4, rtol=1e-4), "i64 fwd")
check(torch.allclose(m.fused_dropout_lora_a_dwa(xb, [dhab], 0.3, [55555], row_offset=big_ro)[0], dhab.T @ xe, atol=1e-4, rtol=1e-4), "i64 dwa")
check(torch.allclose(m.fused_dropout_lora_a_dx([dhab], [wb], 0.3, [55555], row_offset=big_ro), (dhab @ wb) * m_big / 0.7, atol=1e-4, rtol=1e-4), "i64 dx")

w_ok, dha_ok = torch.randn(16, 32), torch.randn(8, 16)
check(m.fused_dropout_lora_a_fwd(torch.empty(0, 32), [w_ok], 0.05, [1])[0].shape == (0, 16) and torch.count_nonzero(m.fused_dropout_lora_a_dwa(torch.empty(0, 32), [torch.empty(0, 16)], 0.05, [1])[0]) == 0 and m.fused_add_dropout_lora_a_dx_(torch.empty(0, 32), [torch.empty(0, 16)], [w_ok], 0.05, [1]).shape == (0, 32), "M=0")
check(torch.count_nonzero(m.fused_dropout_lora_a_fwd(torch.empty(8, 0), [torch.empty(16, 0)], 0.05, [1])[0]) == 0 and m.fused_dropout_lora_a_dwa(torch.empty(8, 0), [dha_ok], 0.05, [1])[0].shape == (16, 0) and m.fused_add_dropout_lora_a_dx_(torch.empty(8, 0), [dha_ok], [torch.empty(16, 0)], 0.05, [1]).shape == (8, 0), "K=0")
try:
    m.fused_add_dropout_lora_a_dx_(torch.zeros(32, 8).t(), [dha_ok], [w_ok], 0.05, [1]); check(False, "expected ValueError")
except ValueError: pass
m.warm_lora_dropout_linear(torch.device("cpu"), torch.float32, branch_counts=(1, 2), ranks=(16,), dropout_modes=(False, True), k_values=(32,))
print(__MARKER__ + "|".join(findings))
"""


def test_triton_interpreter_numerical_parity_masks_and_edge_cases():
    assert probe_findings(_INTERPRETER_PROBE.replace("__MARKER__", repr(_MARKER)), _MARKER) == []


def test_warm_lora_dropout_kernels_warms_distinct_norm_weight_dtype_and_non_unit_odd_reduce(monkeypatch):
    _plain_cuda_mock(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fm = torch.nn.Module()
    fm.input_layernorm = torch.nn.Module()
    fm.input_layernorm.weight = torch.nn.Parameter(_fc(torch.zeros(64, dtype=FP32)))
    fm.proj = torch.nn.Linear(64, 64, bias=False)
    fm.proj.weight = torch.nn.Parameter(_fc(torch.zeros((64, 64), dtype=BF16)))

    rec: list[dict] = []
    monkeypatch.setattr(kernels, "warm_lora_dropout_linear", lambda dev, dt, **kw: rec.append({"dtype": dt, **kw}))
    kernels.warm_lora_dropout_kernels(fm)
    assert len(rec) == 1 and rec[0]["dtype"] == BF16 and rec[0]["norm_weight_dtypes"] == (BF16, FP32)

    dwa_norm_dts, red_shapes = set(), []
    monkeypatch.undo()
    monkeypatch.setattr(kernels, "_is_triton_interpret", lambda: True)
    monkeypatch.setattr(kernels, "_launch_fwd", lambda *a, **kw: None)
    monkeypatch.setattr(kernels, "_launch_dx", lambda *a, **kw: None)

    def _dwa_spy(*a, x_source=None, **_kw):
        if x_source and x_source[0] == kernels.X_SRC_CENTERED_RMSNORM:
            dwa_norm_dts.add(x_source[2].dtype)

    monkeypatch.setattr(kernels, "_launch_dwa", _dwa_spy)
    monkeypatch.setattr(kernels, "_reduce_split_buffers", lambda bufs, _dt: red_shapes.append(tuple(bufs[0].shape)))
    kw = {
        "branch_counts": (1,),
        "ranks": (8,),
        "dropout_modes": (False,),
        "k_values": (64,),
        "x_transforms": (1,),
        "norm_weight_dtypes": (BF16, FP32),
    }
    kernels.warm_lora_dropout_linear(torch.device("cpu"), BF16, **kw)
    assert dwa_norm_dts == {BF16, FP32} and red_shapes == [(2, 3, 8)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
