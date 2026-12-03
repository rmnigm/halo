#!/usr/bin/env python
"""CPU tests for ``halo/kernels/lora_dropout_linear.py``: support predicates, CPU seed drawing, empty/edge-case
validation, eager fallback, AOT compilation for sm_90/sm_100/sm_120, and exact numerical parity + mask statistics
+ grouped split-reduce + ``X_TRANSFORM`` modes under Triton's interpreter in a fresh subprocess."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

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
)
from tests.common.repo import probe_findings

_MARKER = "LORA_DROPOUT_FINDINGS:"
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 120))


class _ReportsCuda(torch.Tensor):
    """Takes the CUDA branch of ``supports_fused_lora_dropout_linear`` without a GPU."""

    @property
    def is_cuda(self) -> bool:
        return True


def _fake_cuda(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.as_subclass(_ReportsCuda)


def _plain_cuda_mock(monkeypatch) -> None:
    """Allow ``_ReportsCuda`` to pass ``_is_plain_tensor`` during predicate unit tests."""
    monkeypatch.setattr(kernels, "_is_plain_tensor", lambda t: isinstance(t, (_ReportsCuda, torch.Tensor)))


def test_supports_predicate_accepts_valid_shapes_and_dtypes(monkeypatch):
    _plain_cuda_mock(monkeypatch)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for n_branches in (1, 2, 3):
            for rank in (1, 16, 32, 64, 128):
                x = _fake_cuda(torch.empty((8, 64), dtype=dtype))
                ws = [_fake_cuda(torch.empty((rank, 64), dtype=dtype)) for _ in range(n_branches)]
                assert supports_fused_lora_dropout_linear(x, ws, p=0.0)
                assert supports_fused_lora_dropout_linear(x, ws, p=0.05)

    # allow_fp32_weights=True accepts fp32 adapter weights on bf16/fp16 activations without allocating probe copies.
    x_bf16 = _fake_cuda(torch.empty((8, 64), dtype=torch.bfloat16))
    w_fp32 = _fake_cuda(torch.empty((16, 64), dtype=torch.float32))
    assert not supports_fused_lora_dropout_linear(x_bf16, [w_fp32], p=0.0)
    assert supports_fused_lora_dropout_linear(x_bf16, [w_fp32], p=0.0, allow_fp32_weights=True)


def test_supports_predicate_rejects_invalid_inputs(monkeypatch):
    # Plain CPU tensors are always rejected.
    x_cpu = torch.empty((8, 64), dtype=torch.bfloat16)
    w_cpu = torch.empty((16, 64), dtype=torch.bfloat16)
    assert not supports_fused_lora_dropout_linear(x_cpu, [w_cpu], p=0.05)

    # Non-plain tensor subclass (e.g. DTensor) is rejected without mock.
    assert not supports_fused_lora_dropout_linear(_fake_cuda(x_cpu), [_fake_cuda(w_cpu)], p=0.05)

    _plain_cuda_mock(monkeypatch)
    x = _fake_cuda(torch.empty((8, 64), dtype=torch.bfloat16))
    w = _fake_cuda(torch.empty((16, 64), dtype=torch.bfloat16))

    assert not supports_fused_lora_dropout_linear(x, [], p=0.05)
    assert not supports_fused_lora_dropout_linear(x, [w, w, w, w], p=0.05)
    assert not supports_fused_lora_dropout_linear(x, [w], p=-0.01)
    assert not supports_fused_lora_dropout_linear(x, [w], p=1.0)
    assert not supports_fused_lora_dropout_linear(x, [w], p=1.5)
    assert not supports_fused_lora_dropout_linear(
        _fake_cuda(torch.empty((8, 64), dtype=torch.float64)),
        [_fake_cuda(torch.empty((16, 64), dtype=torch.float64))],
        p=0.0,
    )
    assert not supports_fused_lora_dropout_linear(x, [_fake_cuda(torch.empty((16, 64), dtype=torch.float32))], p=0.0)
    assert not supports_fused_lora_dropout_linear(x, [_fake_cuda(torch.empty((16, 32), dtype=torch.bfloat16))], p=0.0)
    assert not supports_fused_lora_dropout_linear(x, [_fake_cuda(torch.empty((129, 64), dtype=torch.bfloat16))], p=0.0)
    assert not supports_fused_lora_dropout_linear(x, [_fake_cuda(torch.empty((0, 64), dtype=torch.bfloat16))], p=0.0)
    assert not supports_fused_lora_dropout_linear(
        _fake_cuda(torch.empty((2, 4, 64), dtype=torch.bfloat16)), [w], p=0.0
    )
    assert not supports_fused_lora_dropout_linear(
        _fake_cuda(torch.empty((64, 8), dtype=torch.bfloat16).t()), [w], p=0.0
    )
    assert not supports_fused_lora_dropout_linear(
        x, [_fake_cuda(torch.empty((64, 16), dtype=torch.bfloat16).t())], p=0.0
    )


def test_sample_lora_dropout_seeds_determinism_and_range():
    g1 = torch.Generator(device="cpu").manual_seed(12345)
    g2 = torch.Generator(device="cpu").manual_seed(12345)
    s1 = sample_lora_dropout_seeds(3, generator=g1)
    s2 = sample_lora_dropout_seeds(3, generator=g2)
    assert s1 == s2
    assert len(s1) == 3
    assert len(set(s1)) == 3
    assert all(0 <= s < (1 << 63) for s in s1)

    torch.manual_seed(777)
    a = sample_lora_dropout_seeds(2)
    torch.manual_seed(777)
    b = sample_lora_dropout_seeds(2)
    assert a == b

    with pytest.raises(ValueError, match="1..3"):
        sample_lora_dropout_seeds(0)
    with pytest.raises(ValueError, match="1..3"):
        sample_lora_dropout_seeds(4)


def test_normalize_seed_and_thresh_u16_edges():
    assert kernels._normalize_seed(0) == 0
    assert kernels._normalize_seed((1 << 63) - 1) == (1 << 63) - 1
    assert kernels._normalize_seed(1 << 63) == -(1 << 63)
    assert kernels._normalize_seed((1 << 64) - 1) == -1
    assert kernels._normalize_seed(-42) == -42

    assert kernels._dropout_thresh_u16(0.0) == 0
    assert kernels._dropout_thresh_u16(-0.1) == 0
    assert kernels._dropout_thresh_u16(1.0) == 65536
    assert kernels._dropout_thresh_u16(1.5) == 65536
    assert kernels._dropout_thresh_u16(0.5) == 32768
    assert kernels._dropout_thresh_u16(0.05) == round(0.05 * 65536)


def test_eager_fallback_and_validation_errors():
    torch.manual_seed(0)
    x = torch.randn(12, 32, dtype=torch.float32, requires_grad=True)
    ws = [torch.randn(r, 32, dtype=torch.float32, requires_grad=True) for r in (8, 16)]

    # training=False ignores p > 0.
    outs = fused_dropout_lora_a_group(x, ws, p=0.5, training=False)
    for out, w in zip(outs, ws, strict=True):
        torch.testing.assert_close(out, F.linear(x, w), atol=1e-6, rtol=1e-6)
    sum(o.sum() for o in outs).backward()
    assert x.grad is not None and all(w.grad is not None for w in ws)

    assert fused_dropout_lora_a_group(x, [], p=0.05, training=True) == ()

    with pytest.raises(ValueError, match="dropout probability"):
        fused_dropout_lora_a_group(x, ws, p=1.0, training=True)
    with pytest.raises(ValueError, match="CUDA tensor"):
        fused_dropout_lora_a_fwd(x.detach(), [w.detach() for w in ws], 0.05, [1, 2])
    with pytest.raises(ValueError, match="CUDA tensor"):
        fused_dropout_lora_a_dwa(x.detach(), [torch.randn(12, 8)], 0.05, [1])
    with pytest.raises(ValueError, match="CUDA tensor"):
        fused_add_dropout_lora_a_dx_(torch.zeros_like(x), [torch.randn(12, 8)], [ws[0].detach()], 0.05, [1])


def test_split_heuristics_saturate_sms_and_avoid_empty_splits():
    # Release shapes: M=4096, K in {2304, 4096, 6656, 19968}
    for k in (2304, 4096, 6656, 19968):
        k_tiles = triton.cdiv(k, 64)
        sk, ktps = kernels._resolve_fwd_split_k(4096, k, 64, 64)
        assert sk >= 2 and (sk - 1) * ktps < k_tiles <= sk * ktps
        assert triton.cdiv(4096, 64) * sk >= 256

        m_tiles = triton.cdiv(4096, 64)
        sm, mtps = kernels._resolve_dwa_split_m(4096, k, 64, 64)
        assert sm >= 2 and (sm - 1) * mtps < m_tiles <= sm * mtps
        assert triton.cdiv(k, 64) * sm >= 384

    # Large M uses single-stage forward (zero extra partial buffer).
    sk_large, _ = kernels._resolve_fwd_split_k(32768, 19968, 64, 64)
    assert sk_large == 1


@pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm_{t.arch}")
def test_kernels_compile_for_sm90_sm100_sm120(target):
    def _compile(
        kernel, dtype, ptr_ty, num_branches, has_dropout, flag, *, is_dx=False, is_dwa=False, xt=0, i64=False
    ):
        bm, bk, br, warps, stages = kernels._resolve_tile_config(64, num_branches, dtype, is_dx=is_dx, is_dwa=is_dwa)
        constexprs = {
            "NUM_BRANCHES": num_branches,
            "HAS_DROPOUT": has_dropout,
            "EVEN_R": True,
            "USE_I64_OFFSET": i64,
            "BM": bm,
            "BK": bk,
            "BLOCK_R": br,
        }
        if kernel is kernels._lora_dropout_fwd_kernel:
            constexprs["HAS_SPLIT_K"] = flag
            out_ptr_ty = "*fp32" if flag else ptr_ty
        elif kernel is kernels._lora_dropout_dwa_kernel:
            constexprs["HAS_SPLIT_M"] = flag
            constexprs["X_TRANSFORM"] = xt
            out_ptr_ty = "*fp32" if flag else ptr_ty
        else:
            constexprs["ACCUMULATE_DX"] = flag
            out_ptr_ty = None
        sig = {}
        for param in kernel.params:
            name = param.name
            if name in constexprs:
                sig[name] = "constexpr"
            elif name.endswith("_ptr"):
                if name == "src2_ptr" and xt == X_SRC_CENTERED_RMSNORM:
                    sig[name] = "*fp32"
                elif out_ptr_ty and (name.startswith("h") or name.startswith("dwa")):
                    sig[name] = out_ptr_ty
                else:
                    sig[name] = ptr_ty
            elif param.annotation_type:
                sig[name] = param.annotation_type
            else:
                sig[name] = "i32"
        compiled = triton.compile(
            ASTSource(fn=kernel, signature=sig, constexprs=constexprs),
            target=target,
            options={"num_warps": warps, "num_stages": stages},
        )
        assert f'ttg.target = "cuda:{target.arch}"' in compiled.asm["ttgir"]
        # SM120 hardware shared-memory ceiling is 101,376 bytes.
        assert compiled.metadata.shared <= 98304, (
            f"{kernel.__name__} sm_{target.arch} {ptr_ty} smem={compiled.metadata.shared} > 98304"
        )

    for dtype, ptr_ty, variants in (
        (torch.bfloat16, "*bf16", ((1, False, False), (2, True, True), (3, True, True))),
        (torch.float16, "*fp16", ((3, True, True),)),
        (torch.float32, "*fp32", ((3, True, True),)),
    ):
        for num_branches, has_dropout, flag in variants:
            _compile(kernels._lora_dropout_fwd_kernel, dtype, ptr_ty, num_branches, has_dropout, flag)
            _compile(kernels._lora_dropout_dwa_kernel, dtype, ptr_ty, num_branches, has_dropout, flag, is_dwa=True)
            _compile(kernels._lora_dropout_dx_kernel, dtype, ptr_ty, num_branches, has_dropout, flag, is_dx=True)

    # Compile all X_TRANSFORM modes + i64 Philox offset + grouped split-reduce-and-cast kernel.
    for xt in (X_SRC_CENTERED_RMSNORM, X_SRC_PACKED_SILU_MUL, X_SRC_SIGMOID_MUL):
        _compile(
            kernels._lora_dropout_dwa_kernel,
            torch.bfloat16,
            "*bf16",
            3 if xt == X_SRC_CENTERED_RMSNORM else 1,
            True,
            True,
            is_dwa=True,
            xt=xt,
        )
    _compile(kernels._lora_dropout_fwd_kernel, torch.bfloat16, "*bf16", 1, True, False, i64=True)

    red_ce = {"NUM_BRANCHES": 3, "BLOCK": kernels._SPLIT_REDUCE_BLOCK}
    red_sig = {
        "in0_ptr": "*fp32",
        "in1_ptr": "*fp32",
        "in2_ptr": "*fp32",
        "out0_ptr": "*bf16",
        "out1_ptr": "*bf16",
        "out2_ptr": "*bf16",
        "n0": "i64",
        "n1": "i64",
        "n2": "i64",
        "num_splits": "i32",
        "NUM_BRANCHES": "constexpr",
        "BLOCK": "constexpr",
    }
    red_compiled = triton.compile(
        ASTSource(fn=kernels._grouped_split_reduce_cast_kernel, signature=red_sig, constexprs=red_ce),
        target=target,
        options={"num_warps": 4},
    )
    assert f'ttg.target = "cuda:{target.arch}"' in red_compiled.asm["ttgir"]


def test_do_not_specialize_covers_dynamic_m_seeds_and_splits():
    for kernel, required in (
        (
            kernels._lora_dropout_fwd_kernel,
            {
                "M",
                "oct_stride",
                "r0",
                "r1",
                "r2",
                "seed0",
                "seed1",
                "seed2",
                "row_offset",
                "thresh_u16",
                "inv_keep",
                "k_tiles_per_split",
            },
        ),
        (
            kernels._lora_dropout_dwa_kernel,
            {
                "M",
                "oct_stride",
                "r0",
                "r1",
                "r2",
                "seed0",
                "seed1",
                "seed2",
                "row_offset",
                "thresh_u16",
                "scale0",
                "scale1",
                "scale2",
                "m_tiles_per_split",
            },
        ),
        (
            kernels._lora_dropout_dx_kernel,
            {
                "M",
                "oct_stride",
                "r0",
                "r1",
                "r2",
                "seed0",
                "seed1",
                "seed2",
                "row_offset",
                "thresh_u16",
                "scale0",
                "scale1",
                "scale2",
            },
        ),
    ):
        no_spec = {p.name for p in kernel.params if p.do_not_specialize}
        no_align = {p.name for p in kernel.params if p.do_not_specialize_on_alignment}
        assert required <= no_spec, f"{kernel.__name__} missing do_not_specialize: {required - no_spec}"
        assert "K" not in no_spec, f"{kernel.__name__} must specialize 16-aligned width K"
        assert not any(n.endswith("_ptr") for n in no_align), f"{kernel.__name__} unaligned pointers: {no_align}"
        for seed_name in ("seed0", "seed1", "seed2", "row_offset"):
            param = next(p for p in kernel.params if p.name == seed_name)
            assert param.annotation_type == "i64", f"{kernel.__name__}.{seed_name} must be i64"


_INTERPRETER_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels import lora_dropout_linear as m

@triton.jit
def _ref_mask_kernel(
    out_ptr,
    M,
    K,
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

def ref_mask(M, K, p, seed, row_offset=0):
    if p == 0.0:
        return torch.ones((M, K), dtype=torch.float32)
    out = torch.empty((M, K), dtype=torch.float32)
    s = m._normalize_seed(seed)
    t = m._dropout_thresh_u16(p)
    _ref_mask_kernel[(triton.cdiv(M, 32), triton.cdiv(K, 32))](out, M, K, s, row_offset, t, BM=32, BK=32)
    return out

findings = []
def check(cond, msg):
    if not cond:
        findings.append(msg)

torch.manual_seed(42)

# 1. Exact parity against independent 8-wide 16-bit Philox-4x32-7 mask across 1..3 branches, p in {0.0, 0.05, 0.3},
# fp32 & fp16, non-divisible M & K, heterogeneous ranks, per-branch scalings, and forced split_k / split_m.
for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 2e-2)):
    for num_branches in (1, 2, 3):
        for p in (0.0, 0.05, 0.3):
            M, K = 37, 77
            ranks = (16, 24, 33)[:num_branches]
            scalings = (2.0, 0.5, 1.5)[:num_branches]
            x = torch.randn(M, K, dtype=dtype)
            ws = [torch.randn(r, K, dtype=dtype) for r in ranks]
            d_has = [torch.randn(M, r, dtype=dtype) for r in ranks]
            seeds = tuple(1000000000007 * (i + 1) for i in range(num_branches))
            inv_keep = 1.0 / (1.0 - p) if p > 0.0 else 1.0
            masks = [ref_mask(M, K, p, s) for s in seeds]

            hs = m.fused_dropout_lora_a_fwd(x, ws, p, seeds)
            hs_split = m._launch_fwd(x, tuple(ws), p, seeds, 0, split_k_override=2)
            dwas = m.fused_dropout_lora_a_dwa(x, d_has, p, seeds, scalings=scalings)
            dwas_split = m._launch_dwa(x, tuple(d_has), p, seeds, 0, scalings=scalings, split_m_override=2)

            dx_base_orig = torch.randn(M, K, dtype=dtype)
            dx_base = dx_base_orig.clone()
            ret_dx = m.fused_add_dropout_lora_a_dx_(dx_base, d_has, ws, p, seeds, scalings=scalings)
            check(ret_dx.data_ptr() == dx_base.data_ptr(), "fused_add_dropout_lora_a_dx_ not in-place")
            dx_fresh = m.fused_dropout_lora_a_dx(d_has, ws, p, seeds, scalings=scalings)

            ref_dx_delta = torch.zeros(M, K, dtype=torch.float32)
            for i in range(num_branches):
                x_eff = x.float() * masks[i] * inv_keep
                ref_h = (x_eff @ ws[i].float().T).to(dtype)
                ref_dwa = (d_has[i].float().T @ x_eff * scalings[i]).to(dtype)
                ref_dx_delta += (d_has[i].float() @ ws[i].float()) * masks[i] * inv_keep * scalings[i]

                tag = f"dt={dtype},B={num_branches},p={p},b={i}"
                check(torch.allclose(hs[i], ref_h, atol=tol, rtol=tol), f"fwd {tag}: {(hs[i]-ref_h).abs().max().item()}")
                check(torch.allclose(hs_split[i], ref_h, atol=tol, rtol=tol), f"fwd_split {tag}: {(hs_split[i]-ref_h).abs().max().item()}")
                check(torch.allclose(dwas[i], ref_dwa, atol=tol, rtol=tol), f"dwa {tag}: {(dwas[i]-ref_dwa).abs().max().item()}")
                check(torch.allclose(dwas_split[i], ref_dwa, atol=tol, rtol=tol), f"dwa_split {tag}: {(dwas_split[i]-ref_dwa).abs().max().item()}")

            ref_dx_total = (dx_base_orig.float() + ref_dx_delta).to(dtype)
            ref_dx_fresh = ref_dx_delta.to(dtype)
            tag_dx = f"dt={dtype},B={num_branches},p={p}"
            check(torch.allclose(dx_base, ref_dx_total, atol=tol, rtol=tol), f"dx_inplace {tag_dx}: {(dx_base-ref_dx_total).abs().max().item()}")
            check(torch.allclose(dx_fresh, ref_dx_fresh, atol=tol, rtol=tol), f"dx_fresh {tag_dx}: {(dx_fresh-ref_dx_fresh).abs().max().item()}")

# 2. Grouped split-reduce-and-cast kernel parity across 1..3 branches, heterogeneous shapes, and fp32/fp16/bf16.
for out_dt, rtol_r in ((torch.float32, 1e-6), (torch.float16, 1e-3), (torch.bfloat16, 2e-2)):
    for nb in (1, 2, 3):
        shapes = ((3, 17, 65), (3, 32, 65), (3, 11, 65))[:nb]
        bufs = tuple(torch.randn(s, dtype=torch.float32) for s in shapes)
        got = m._reduce_split_buffers(bufs, out_dt)
        for i, (g, b) in enumerate(zip(got, bufs, strict=True)):
            ref = b.sum(dim=0).to(out_dt)
            check(g.dtype == out_dt and g.shape == ref.shape, f"split_reduce meta dt={out_dt} nb={nb} i={i}")
            check(torch.allclose(g, ref, atol=rtol_r, rtol=rtol_r), f"split_reduce val dt={out_dt} nb={nb} i={i}")

# 3. All 3 X_TRANSFORM modes (1=centered_rms_norm, 2=packed_silu_mul, 3=sigmoid_mul) for p=0.0 and p=0.05!
for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 2e-2)):
    M, K = 37, 72
    ranks = (16, 24)
    scalings = (2.0, 0.75)
    d_has = tuple(torch.randn(M, r, dtype=dtype) for r in ranks)
    seeds = (70001, 70002)

    # Mode 1: centered_rms_norm (also test fp32 norm weight on fp16 activation)
    h = torch.randn(M, K, dtype=dtype) * 0.5
    w_norm = torch.randn(K, dtype=torch.float32) * 0.2
    rstd = torch.rsqrt(h.float().pow(2).mean(dim=-1) + 1e-5)
    x_rms = ((h.float() * rstd[:, None]) * (1.0 + w_norm[None, :])).to(dtype)

    # Mode 2: packed_silu_mul
    gate_up = torch.randn(M, 2 * K, dtype=dtype) * 0.5
    g_half, u_half = gate_up[:, :K].float(), gate_up[:, K:].float()
    x_glu = (g_half * torch.sigmoid(g_half) * u_half).to(dtype)

    # Mode 3: sigmoid_mul with non-contiguous strided gate (as sliced from packed qkvg!)
    attn_out = torch.randn(M, K, dtype=dtype) * 0.5
    qkvg = torch.randn(M, 2 * K + 16, dtype=dtype) * 0.5
    gate_strided = qkvg[:, K + 16 :]
    assert not gate_strided.is_contiguous() and gate_strided.stride(1) == 1
    x_sig = (attn_out.float() * torch.sigmoid(gate_strided.float())).to(dtype)

    for label, x_src, x_ref in (
        ("centered_rms", (m.X_SRC_CENTERED_RMSNORM, h, w_norm, rstd), x_rms),
        ("packed_silu", (m.X_SRC_PACKED_SILU_MUL, gate_up), x_glu),
        ("sigmoid_mul", (m.X_SRC_SIGMOID_MUL, attn_out, gate_strided), x_sig),
    ):
        for p in (0.0, 0.05):
            for split_m in (1, 2):
                got_dwa = m._launch_dwa(None, d_has, p, seeds, 0, scalings=scalings, x_source=x_src, split_m_override=split_m)
                ref_dwa = m._launch_dwa(x_ref, d_has, p, seeds, 0, scalings=scalings, split_m_override=split_m)
                for i in range(len(ranks)):
                    diff = (got_dwa[i].float() - ref_dwa[i].float()).abs().max().item()
                    check(torch.allclose(got_dwa[i], ref_dwa[i], atol=tol, rtol=tol), f"x_src {label} dt={dtype} p={p} sm={split_m} b={i}: diff={diff}")

# 4. Autograd group function: exact gradients, partial requires_grad, and partial None cotangent.
M, K = 33, 69
x = torch.randn(M, K, dtype=torch.float32, requires_grad=True)
ws = [torch.randn(r, K, dtype=torch.float32, requires_grad=(i != 1)) for i, r in enumerate((16, 20, 32))]
seeds = ((1 << 63) + 99, -1234567890123, 7)
outs = m.fused_dropout_lora_a_group(x, ws, p=0.15, training=True, seeds=seeds)
cots = [torch.randn_like(outs[0]), None, torch.randn_like(outs[2])]
torch.autograd.backward((outs[0], outs[2]), (cots[0], cots[2]))

masks = [ref_mask(M, K, 0.15, s) for s in seeds]
inv_keep = 1.0 / 0.85
rx = x.detach().clone().requires_grad_(True)
rws = [w.detach().clone().requires_grad_(w.requires_grad) for w in ws]
routs = [(rx * masks[i] * inv_keep) @ rws[i].T for i in range(3)]
torch.autograd.backward((routs[0], routs[2]), (cots[0], cots[2]))

check(torch.allclose(x.grad, rx.grad, atol=1e-4, rtol=1e-4), f"group dx mismatch: {(x.grad - rx.grad).abs().max().item()}")
check(torch.allclose(ws[0].grad, rws[0].grad, atol=1e-4, rtol=1e-4), "group dw[0] mismatch")
check(ws[1].grad is None, "frozen ws[1] unexpectedly got grad")
check(torch.allclose(ws[2].grad, rws[2].grad, atol=1e-4, rtol=1e-4), "group dw[2] mismatch")

# 5. Mask distribution & branch independence check (p=0.05 and p=0.3).
for p_stat in (0.05, 0.3):
    m0 = ref_mask(128, 128, p_stat, 11111111111)
    m1 = ref_mask(128, 128, p_stat, 22222222222)
    mean0 = m0.mean().item()
    check(abs(mean0 - (1.0 - p_stat)) < 0.02, f"mask mean {mean0} far from {1.0 - p_stat}")
    both = (m0 * m1).mean().item()
    q = 1.0 - p_stat
    check(abs(both - q * q) < 0.025, f"masks correlated: both={both}, q^2={q*q}")

# 6. Large int64 Philox offset (> 2^32) parity & non-wrapping proof.
M_off, K_off = 17, 73
oct_stride_off = (K_off + 7) // 8
big_row_offset = 600_000_000  # 6e8 * 10 = 6e9 > 2^32
wrapped_row_offset = big_row_offset - ((1 << 32) // oct_stride_off)
m_big = ref_mask(M_off, K_off, 0.3, 55555, row_offset=big_row_offset)
m_wrap = ref_mask(M_off, K_off, 0.3, 55555, row_offset=wrapped_row_offset)
check(not torch.equal(m_big, m_wrap), "row_offset > 2^32 wrapped to int32!")
x_big = torch.randn(M_off, K_off, dtype=torch.float32)
w_big = torch.randn(16, K_off, dtype=torch.float32)
dha_big = torch.randn(M_off, 16, dtype=torch.float32)
(h_big,) = m.fused_dropout_lora_a_fwd(x_big, [w_big], 0.3, [55555], row_offset=big_row_offset)
(dwa_big,) = m.fused_dropout_lora_a_dwa(x_big, [dha_big], 0.3, [55555], row_offset=big_row_offset)
dx_big = m.fused_dropout_lora_a_dx([dha_big], [w_big], 0.3, [55555], row_offset=big_row_offset)
x_big_eff = x_big * m_big * (1.0 / 0.7)
check(torch.allclose(h_big, x_big_eff @ w_big.T, atol=1e-4, rtol=1e-4), "large offset fwd mismatch")
check(torch.allclose(dwa_big, dha_big.T @ x_big_eff, atol=1e-4, rtol=1e-4), "large offset dwa mismatch")
check(torch.allclose(dx_big, (dha_big @ w_big) * m_big * (1.0 / 0.7), atol=1e-4, rtol=1e-4), "large offset dx mismatch")

# 7. Empty M=0 and K=0 edge cases & non-contiguous dx_base validation.
x_empty_m = torch.empty((0, 32), dtype=torch.float32)
w_ok = torch.randn((16, 32), dtype=torch.float32)
dha_empty_m = torch.empty((0, 16), dtype=torch.float32)
(h_em,) = m.fused_dropout_lora_a_fwd(x_empty_m, [w_ok], 0.05, [1])
(dwa_em,) = m.fused_dropout_lora_a_dwa(x_empty_m, [dha_empty_m], 0.05, [1])
dx_em = m.fused_add_dropout_lora_a_dx_(torch.empty((0, 32), dtype=torch.float32), [dha_empty_m], [w_ok], 0.05, [1])
check(h_em.shape == (0, 16), f"M=0 fwd shape {h_em.shape}")
check(dwa_em.shape == (16, 32) and torch.count_nonzero(dwa_em) == 0, "M=0 dwa not zeros")
check(dx_em.shape == (0, 32), f"M=0 dx shape {dx_em.shape}")

x_empty_k = torch.empty((8, 0), dtype=torch.float32)
w_empty_k = torch.empty((16, 0), dtype=torch.float32)
dha_ok = torch.randn((8, 16), dtype=torch.float32)
(h_ek,) = m.fused_dropout_lora_a_fwd(x_empty_k, [w_empty_k], 0.05, [1])
(dwa_ek,) = m.fused_dropout_lora_a_dwa(x_empty_k, [dha_ok], 0.05, [1])
dx_ek = m.fused_add_dropout_lora_a_dx_(torch.empty((8, 0), dtype=torch.float32), [dha_ok], [w_empty_k], 0.05, [1])
check(h_ek.shape == (8, 16) and torch.count_nonzero(h_ek) == 0, "K=0 fwd not zeros")
check(dwa_ek.shape == (16, 0), f"K=0 dwa shape {dwa_ek.shape}")
check(dx_ek.shape == (8, 0), f"K=0 dx shape {dx_ek.shape}")

try:
    m.fused_add_dropout_lora_a_dx_(torch.zeros((32, 8), dtype=torch.float32).t(), [dha_ok], [w_ok], 0.05, [1])
    check(False, "expected ValueError for non-contiguous dx_base")
except ValueError:
    pass

# 8. Warmup helper runs cleanly in interpreter mode (including all X_TRANSFORM modes).
m.warm_lora_dropout_linear(torch.device("cpu"), torch.float32, branch_counts=(1, 2), ranks=(16,), dropout_modes=(False, True), k_values=(32,))

print(__MARKER__ + "|".join(findings))
"""


def test_triton_interpreter_numerical_parity_masks_and_edge_cases():
    probe = _INTERPRETER_PROBE.replace("__MARKER__", repr(_MARKER))
    assert probe_findings(probe, _MARKER) == []


def test_warm_lora_dropout_kernels_warms_distinct_norm_weight_dtype_and_non_unit_odd_reduce(monkeypatch):
    """P1 #3: ``warm_lora_dropout_kernels`` forwards distinct RMSNorm weight dtypes (e.g. fp32 norm on bf16 base)
    and ``warm_lora_dropout_linear`` uses ``(2, 3, r)`` rather than ``(2, 1, r)`` for unaligned split-reduce warmup."""
    _plain_cuda_mock(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class _FakeRMSNorm(torch.nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = torch.nn.Parameter(_fake_cuda(torch.zeros(dim, dtype=torch.float32)))

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = _FakeRMSNorm(64)
            self.proj = torch.nn.Linear(64, 64, bias=False)
            self.proj.weight = torch.nn.Parameter(_fake_cuda(torch.zeros((64, 64), dtype=torch.bfloat16)))

    recorded_kwargs: list[dict] = []
    monkeypatch.setattr(
        kernels,
        "warm_lora_dropout_linear",
        lambda device, dtype, **kwargs: recorded_kwargs.append({"device": device, "dtype": dtype, **kwargs}),
    )
    kernels.warm_lora_dropout_kernels(_FakeModel())
    assert len(recorded_kwargs) == 1
    assert recorded_kwargs[0]["dtype"] == torch.bfloat16
    assert recorded_kwargs[0]["norm_weight_dtypes"] == (torch.bfloat16, torch.float32)

    # Verify warm_lora_dropout_linear warms both norm dtypes for X_SRC_CENTERED_RMSNORM and uses (2, 3, r) odd_bufs.
    dwa_norm_dtypes: set[torch.dtype] = set()
    reduce_shapes: list[tuple[int, ...]] = []
    monkeypatch.undo()
    monkeypatch.setattr(kernels, "_is_triton_interpret", lambda: True)
    monkeypatch.setattr(kernels, "_launch_fwd", lambda *a, **kw: None)
    monkeypatch.setattr(kernels, "_launch_dx", lambda *a, **kw: None)

    def _spy_dwa(_x, _dha, _p, _seeds, _ro, *, x_source=None, **_kw):
        if x_source is not None and x_source[0] == X_SRC_CENTERED_RMSNORM:
            dwa_norm_dtypes.add(x_source[2].dtype)

    monkeypatch.setattr(kernels, "_launch_dwa", _spy_dwa)
    monkeypatch.setattr(kernels, "_reduce_split_buffers", lambda bufs, _dt: reduce_shapes.append(tuple(bufs[0].shape)))

    kernels.warm_lora_dropout_linear(
        torch.device("cpu"),
        torch.bfloat16,
        branch_counts=(1,),
        ranks=(8,),
        dropout_modes=(False,),
        k_values=(64,),
        x_transforms=(X_SRC_CENTERED_RMSNORM,),
        norm_weight_dtypes=(torch.bfloat16, torch.float32),
    )
    assert dwa_norm_dtypes == {torch.bfloat16, torch.float32}
    assert reduce_shapes == [(2, 3, 8)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
