#!/usr/bin/env python
"""CPU gating, tile pruning, autograd dispatch, validation, and TRITON_INTERPRET=1 parity checks for
``halo/kernels/triton_grouped_mm.py`` (2D x 3D and 2D^T x 2D) and ``halo/kernels/grouped_mm.py``."""

from __future__ import annotations

import textwrap

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import grouped_mm as grouped_mm_mod
from halo.kernels import triton_grouped_mm as triton_grouped_mm_mod
from halo.kernels.grouped_mm import grouped_mm, grouped_mm_grads
from halo.kernels.triton_grouped_mm import (
    _SM120_2DT2D_CONFIGS,
    _SM120_CONFIGS,
    _is_dim_aligned,
    _prune_2dt2d_configs,
    _prune_configs,
    _resolve_m_bucket,
    grouped_mm_2dt2d_eager,
    is_triton_grouped_mm_device,
    triton_grouped_mm_2d3d,
    triton_grouped_mm_2dt2d,
    use_triton_grouped_mm,
    use_triton_grouped_mm_2dt2d,
    warm_triton_grouped_mm,
    warm_triton_grouped_mm_2dt2d,
)
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings


@pytest.fixture(autouse=True)
def _clear_device_caches(monkeypatch):
    monkeypatch.delenv("HALO_TRITON_GROUPED_MM", raising=False)
    triton_grouped_mm_mod._device_sm_major.cache_clear()
    triton_grouped_mm_mod._device_sm_count.cache_clear()
    yield
    triton_grouped_mm_mod._device_sm_major.cache_clear()
    triton_grouped_mm_mod._device_sm_count.cache_clear()


def _cuda_operands(m_total: int = 8, k: int = 16, n: int = 12, experts: int = 2, dtype=torch.bfloat16):
    return (
        torch.randn(m_total, k, dtype=dtype).as_subclass(CudaLike),
        torch.randn(experts, k, n, dtype=dtype).as_subclass(CudaLike),
        torch.tensor([m_total // 2, m_total], dtype=torch.int32).as_subclass(CudaLike),
    )


def _cuda_2dt2d_operands(m_total: int = 8, d_in: int = 16, d_out: int = 12, dtype=torch.bfloat16):
    return (
        torch.randn(m_total, d_in, dtype=dtype).as_subclass(CudaLike),
        torch.randn(m_total, d_out, dtype=dtype).as_subclass(CudaLike),
        torch.tensor([m_total // 2, m_total], dtype=torch.int32).as_subclass(CudaLike),
    )


def test_use_triton_grouped_mm_gates_env_toggle_and_caches_capability(monkeypatch):
    for cap, exp in (
        ((8, 0), False),
        ((8, 9), False),
        ((9, 0), False),
        ((10, 0), False),
        ((10, 3), False),
        ((12, 0), True),
        ((12, 1), True),
    ):
        triton_grouped_mm_mod._device_sm_major.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, c=cap, **_k: c)
        assert is_triton_grouped_mm_device(torch.device("cuda", 0)) is exp
        assert not is_triton_grouped_mm_device(torch.device("cpu"))
        for dt in (torch.bfloat16, torch.float16):
            assert use_triton_grouped_mm(*_cuda_operands(dtype=dt)) is exp
            assert use_triton_grouped_mm_2dt2d(*_cuda_2dt2d_operands(dtype=dt)) is exp

    # HALO_TRITON_GROUPED_MM=0 disables both 2d3d and 2dt2d dispatch even on SM120.
    triton_grouped_mm_mod._device_sm_major.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (12, 0))
    monkeypatch.setenv("HALO_TRITON_GROUPED_MM", "0")
    assert not is_triton_grouped_mm_device(torch.device("cuda", 0))
    assert not use_triton_grouped_mm(*_cuda_operands())
    assert not use_triton_grouped_mm_2dt2d(*_cuda_2dt2d_operands())
    monkeypatch.setenv("HALO_TRITON_GROUPED_MM", "1")
    assert is_triton_grouped_mm_device(torch.device("cuda", 0))
    assert use_triton_grouped_mm(*_cuda_operands())
    assert use_triton_grouped_mm_2dt2d(*_cuda_2dt2d_operands())

    a, b, o = _cuda_operands()
    a32, b32, o32 = _cuda_operands(dtype=torch.float32)
    for args in (
        (a, b, None),
        (a.as_subclass(torch.Tensor), b.as_subclass(torch.Tensor), o.as_subclass(torch.Tensor)),
        (a, torch.empty_like(b, device="meta"), o),
        (a, b, torch.empty_like(o, device="meta")),
        (a32, b32, o32),
        (a, b32, o),
        (a, a, o),
        (a.unsqueeze(0).as_subclass(CudaLike), b, o),
        (a, b, o.unsqueeze(0)),
    ):
        assert not use_triton_grouped_mm(*args)

    a2, g2, o2 = _cuda_2dt2d_operands()
    a2_32, g2_32, o2_32 = _cuda_2dt2d_operands(dtype=torch.float32)
    for args in (
        (a2, g2, None),
        (a2.as_subclass(torch.Tensor), g2.as_subclass(torch.Tensor), o2.as_subclass(torch.Tensor)),
        (a2, torch.empty_like(g2, device="meta"), o2),
        (a2, g2, torch.empty_like(o2, device="meta")),
        (a2_32, g2_32, o2_32),
        (a2, g2_32, o2),
        (a2, b, o2),
        (a2.unsqueeze(0).as_subclass(CudaLike), g2, o2),
        (a2, g2, o2.unsqueeze(0)),
    ):
        assert not use_triton_grouped_mm_2dt2d(*args)

    triton_grouped_mm_mod._device_sm_major.cache_clear()
    calls: list[int] = []
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda idx: (calls.append(idx), (12, 0) if idx == 1 else (10, 0))[1]
    )
    assert triton_grouped_mm_mod._device_sm_major(0) == 10 and triton_grouped_mm_mod._device_sm_major(0) == 10
    assert triton_grouped_mm_mod._device_sm_major(1) == 12 and triton_grouped_mm_mod._device_sm_major(1) == 12
    assert calls == [0, 1]


def test_grouped_mm_dispatches_fwd_dx_dw_to_triton_on_sm120_and_keeps_torch_elsewhere(monkeypatch):
    t2d3d_calls, t2dt2d_calls, f_calls = [], [], []

    def eager_2d3d(a, b, offs):
        a_cpu, b_cpu = a.as_subclass(torch.Tensor), b.as_subclass(torch.Tensor)
        out = torch.zeros(a.shape[0], b.shape[2], dtype=a.dtype)
        start = 0
        for g, end in enumerate(offs.as_subclass(torch.Tensor).tolist()):
            if end > start:
                out[start:end] = (a_cpu[start:end].float() @ b_cpu[g].float()).to(a.dtype)
            start = end
        return out.as_subclass(CudaLike)

    def fake_triton_2d3d(a, b, offs):
        t2d3d_calls.append((tuple(a.shape), tuple(b.shape), tuple(b.stride())))
        return eager_2d3d(a, b, offs)

    def fake_triton_2dt2d(a, b, offs):
        t2dt2d_calls.append((tuple(a.shape), tuple(b.shape)))
        out = grouped_mm_2dt2d_eager(
            a.as_subclass(torch.Tensor), b.as_subclass(torch.Tensor), offs.as_subclass(torch.Tensor)
        )
        return out.as_subclass(CudaLike)

    def fake_torch(a, b, offs=None):
        f_calls.append((tuple(a.shape), tuple(b.shape)))
        if a.ndim == 2 and b.ndim == 3:
            return eager_2d3d(a, b, offs)
        out = grouped_mm_2dt2d_eager(
            a.as_subclass(torch.Tensor).t(), b.as_subclass(torch.Tensor), offs.as_subclass(torch.Tensor)
        )
        return out.as_subclass(CudaLike)

    monkeypatch.setattr(grouped_mm_mod, "triton_grouped_mm_2d3d", fake_triton_2d3d)
    monkeypatch.setattr(grouped_mm_mod, "triton_grouped_mm_2dt2d", fake_triton_2dt2d)
    monkeypatch.setattr(F, "grouped_mm", fake_torch)

    torch.manual_seed(0)
    mat_a = torch.randn(6, 8, dtype=torch.bfloat16)
    mat_b = torch.randn(3, 8, 4, dtype=torch.bfloat16)
    # Middle expert has 0 rows: verifies dW is exact zero for empty experts through autograd.
    o_cu = torch.tensor([3, 3, 6], dtype=torch.int64).as_subclass(CudaLike)
    cot = torch.randn(6, 4, dtype=torch.bfloat16).as_subclass(CudaLike)

    # SM90 & SM100 stay on native CUTLASS F.grouped_mm for fwd, dX, and dW.
    for cap in ((9, 0), (10, 0)):
        t2d3d_calls.clear()
        t2dt2d_calls.clear()
        f_calls.clear()
        triton_grouped_mm_mod._device_sm_major.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, c=cap, **_k: c)
        a_ref = mat_a.clone().as_subclass(CudaLike).requires_grad_(True)
        b_ref = mat_b.clone().as_subclass(CudaLike).requires_grad_(True)
        out_ref = grouped_mm(a_ref, b_ref, offs=o_cu)
        out_ref.backward(cot)
        assert t2d3d_calls == [] and t2dt2d_calls == []
        assert f_calls == [((6, 8), (3, 8, 4)), ((6, 4), (3, 4, 8)), ((8, 6), (6, 4))]

    # SM120 dispatches fwd, dX, AND dW to Triton with zero F.grouped_mm calls and bit-exact autograd parity.
    t2d3d_calls.clear()
    t2dt2d_calls.clear()
    f_calls.clear()
    triton_grouped_mm_mod._device_sm_major.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (12, 0))
    a_tri = mat_a.clone().as_subclass(CudaLike).requires_grad_(True)
    b_tri = mat_b.clone().as_subclass(CudaLike).requires_grad_(True)
    out_tri = grouped_mm(a_tri, b_tri, offs=o_cu)
    out_tri.backward(cot)
    assert t2d3d_calls == [((6, 8), (3, 8, 4), (32, 4, 1)), ((6, 4), (3, 4, 8), (32, 1, 4))]
    assert t2dt2d_calls == [((6, 8), (6, 4))]
    assert f_calls == []
    assert torch.equal(out_tri.as_subclass(torch.Tensor), out_ref.as_subclass(torch.Tensor))
    assert torch.equal(a_tri.grad.as_subclass(torch.Tensor), a_ref.grad.as_subclass(torch.Tensor))
    assert torch.equal(b_tri.grad.as_subclass(torch.Tensor), b_ref.grad.as_subclass(torch.Tensor))
    assert b_tri.grad.as_subclass(torch.Tensor)[1].abs().max().item() == 0.0

    # HALO_TRITON_GROUPED_MM=0 on SM120 routes all three back to F.grouped_mm.
    t2d3d_calls.clear()
    t2dt2d_calls.clear()
    f_calls.clear()
    monkeypatch.setenv("HALO_TRITON_GROUPED_MM", "0")
    grouped_mm(
        mat_a.clone().as_subclass(CudaLike).requires_grad_(True),
        mat_b.clone().as_subclass(CudaLike).requires_grad_(True),
        offs=o_cu,
    ).backward(cot)
    assert t2d3d_calls == [] and t2dt2d_calls == [] and len(f_calls) == 3
    monkeypatch.setenv("HALO_TRITON_GROUPED_MM", "1")

    # Partial grad flags (needs_a only / needs_b only) never compute the unused gradient.
    t2d3d_calls.clear()
    t2dt2d_calls.clear()
    ga, gb = grouped_mm_grads(None, b_tri.detach(), cot, o_cu.to(torch.int32), needs_a=True, needs_b=False)
    assert ga is not None and gb is None and len(t2d3d_calls) == 1 and t2dt2d_calls == []
    t2d3d_calls.clear()
    ga, gb = grouped_mm_grads(a_tri.detach(), None, cot, o_cu.to(torch.int32), needs_a=False, needs_b=True)
    assert ga is None and gb is not None and t2d3d_calls == [] and len(t2dt2d_calls) == 1


def test_empty_dims_validation_gemma4_n704_pruning_and_warmup_noop(monkeypatch):
    bf = torch.bfloat16
    offs = torch.tensor([0, 0], dtype=torch.int32)
    assert triton_grouped_mm_2d3d(torch.empty(0, 16, dtype=bf), torch.randn(2, 16, 8, dtype=bf), offs).shape == (0, 8)
    assert triton_grouped_mm_2d3d(torch.randn(4, 16, dtype=bf), torch.empty(2, 16, 0, dtype=bf), offs).shape == (4, 0)
    out_k0 = triton_grouped_mm_2d3d(torch.empty(4, 0, dtype=bf), torch.empty(2, 0, 8, dtype=bf), offs)
    assert out_k0.shape == (4, 8) and torch.equal(out_k0, torch.zeros(4, 8, dtype=bf))
    with pytest.raises(ValueError, match="int32"):
        triton_grouped_mm_2d3d(torch.randn(4, 16, dtype=bf), torch.randn(2, 16, 8, dtype=bf), torch.tensor([2, 4]))
    with pytest.raises(ValueError, match="contraction dim mismatch"):
        triton_grouped_mm_2d3d(torch.randn(4, 16, dtype=bf), torch.randn(2, 32, 8, dtype=bf), offs)

    # 2dt2d empty dims and zero-token exact zeros.
    out_m0 = triton_grouped_mm_2dt2d(torch.empty(0, 16, dtype=bf), torch.empty(0, 8, dtype=bf), offs)
    assert out_m0.shape == (2, 16, 8) and torch.equal(out_m0, torch.zeros(2, 16, 8, dtype=bf))
    assert triton_grouped_mm_2dt2d(torch.randn(4, 0, dtype=bf), torch.randn(4, 8, dtype=bf), offs).shape == (2, 0, 8)
    assert triton_grouped_mm_2dt2d(torch.randn(4, 16, dtype=bf), torch.randn(4, 0, dtype=bf), offs).shape == (2, 16, 0)
    assert triton_grouped_mm_2dt2d(
        torch.randn(4, 16, dtype=bf), torch.randn(4, 8, dtype=bf), torch.empty(0, dtype=torch.int32)
    ).shape == (0, 16, 8)
    with pytest.raises(ValueError, match="int32"):
        triton_grouped_mm_2dt2d(torch.randn(4, 16, dtype=bf), torch.randn(4, 8, dtype=bf), torch.tensor([2, 4]))
    with pytest.raises(ValueError, match="contraction dim mismatch"):
        triton_grouped_mm_2dt2d(torch.randn(4, 16, dtype=bf), torch.randn(6, 8, dtype=bf), offs)
    with pytest.raises(ValueError, match="expected 2D"):
        grouped_mm_2dt2d_eager(torch.randn(2, 4, 16, dtype=bf), torch.randn(4, 8, dtype=bf), offs)

    # Gemma 4 N=704 (11 * 64) pins to BLOCK_N=64 with zero padded lanes; N=1408/2816 allow 64 & 128.
    e = 8
    assert [_resolve_m_bucket(m, e) for m in (0, 16 * e, 16 * e + 1, 64 * e, 80 * e, 80 * e + 1)] == [0, 0, 1, 1, 1, 2]
    for n in (16, 32, 48, 64, 128, 192, 704, 1152, 1408, 2304, 2816):
        b0, b1, b2 = (_prune_configs(_SM120_CONFIGS, {"N": n, "m_bucket": b}) for b in (0, 1, 2))
        assert b0 and all(c.kwargs["BLOCK_M"] == 32 for c in b0)
        assert b1 and all(c.kwargs["BLOCK_M"] <= 64 for c in b1)
        assert b2 and all(c.kwargs["BLOCK_M"] >= 64 for c in b2)
        if _is_dim_aligned(n):
            assert all(n % c.kwargs["BLOCK_N"] == 0 for cfgs in (b0, b1, b2) for c in cfgs)
    for b in (0, 1, 2):
        cfgs_704 = _prune_configs(_SM120_CONFIGS, {"N": 704, "m_bucket": b})
        assert cfgs_704 and all(c.kwargs["BLOCK_N"] == 64 for c in cfgs_704)
    assert all(_is_dim_aligned(n) for n in (32, 64, 192, 704, 1152, 1408, 2304, 2816))
    assert not any(_is_dim_aligned(n) for n in (16, 48, 96, 130))

    # 2dt2d pruning at Gemma 4 down_proj dW (704, 2816) and gate_up_proj dW (2816, 1408) + small dims.
    for m, n in ((16, 16), (32, 704), (704, 32), (704, 2816), (2816, 1408), (704, 704), (45, 39)):
        cfgs = _prune_2dt2d_configs(_SM120_2DT2D_CONFIGS, {"M": m, "N": n})
        assert cfgs
        if _is_dim_aligned(m):
            assert all(m % c.kwargs["BLOCK_M"] == 0 for c in cfgs)
        if _is_dim_aligned(n):
            assert all(n % c.kwargs["BLOCK_N"] == 0 for c in cfgs)
    cfgs_down_dw = _prune_2dt2d_configs(_SM120_2DT2D_CONFIGS, {"M": 704, "N": 2816})
    assert all(c.kwargs["BLOCK_M"] == 64 for c in cfgs_down_dw)

    # Warm-up helpers are no-ops off SM120 or when disabled.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (9, 0))
    warm_triton_grouped_mm(2816, 704, device=torch.device("cuda", 0))
    warm_triton_grouped_mm_2dt2d(704, 2816, device=torch.device("cuda", 0))
    triton_grouped_mm_mod._device_sm_major.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (12, 0))
    monkeypatch.setenv("HALO_TRITON_GROUPED_MM", "0")
    warm_triton_grouped_mm(2816, 704, device=torch.device("cuda", 0))
    warm_triton_grouped_mm_2dt2d(704, 2816, device=torch.device("cuda", 0))


def test_triton_kernels_2d3d_and_2dt2d_parity_and_launch_keys_under_interpreter():
    pytest.importorskip("triton")
    marker = "TRITON_GROUPED_MM_FINDINGS:"
    probe = textwrap.dedent(
        f"""
        import os; os.environ["TRITON_INTERPRET"] = "1"
        import torch
        from halo.kernels import triton_grouped_mm as mod
        from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys
        mod._grouped_mm_2d3d_kernel._do_bench = lambda fn, quantiles: (fn() or [0.0, 0.0, 0.0])
        mod._grouped_mm_2dt2d_kernel._do_bench = lambda fn, quantiles: (fn() or [0.0, 0.0, 0.0])
        mod._device_sm_count = lambda _idx: 4
        def ref_2d3d(a, b, offs):
            out, st = torch.zeros((a.shape[0], b.shape[2]), dtype=a.dtype), 0
            for g in range(b.shape[0]):
                en = int(offs[g])
                if en > st: out[st:en] = (a[st:en].float() @ b[g].float()).to(a.dtype)
                st = en
            return out
        findings = []; torch.manual_seed(0); f16 = torch.float16
        counts = [0, 7, 35, 0, 1, 64, 0]; e = len(counts); m_tot = sum(counts)
        offs = torch.cumsum(torch.tensor(counts, dtype=torch.int32), 0).to(torch.int32)
        a = torch.randn(m_tot, 45, dtype=f16) * 0.3
        b_c = torch.randn(e, 45, 39, dtype=f16) * 0.2
        b_t = (torch.randn(e, 39, 45, dtype=f16) * 0.2).transpose(1, 2)
        a_t = (torch.randn(45, m_tot, dtype=f16) * 0.3).t()
        b_s = (torch.randn(e * 2, 90, 78, dtype=f16) * 0.2)[::2, ::2, ::2]
        mk = lambda m, k, n, o: (torch.randn(m, k, dtype=f16) * 0.3, torch.randn(len(o), k, n, dtype=f16) * 0.2, torch.tensor(o, dtype=torch.int32))
        cases_2d3d = [("contig", a, b_c, offs), ("trans_b", a, b_t, offs), ("trans_ab", a_t, b_t, offs), ("strided_b", a, b_s, offs)] + [
            (nm, *mk(m, k, n, o)) for nm, m, k, n, o in (
                ("short_unaligned", 70, 32, 48, [5, 5, 17]), ("short_n128", 70, 40, 128, [5, 5, 17]),
                ("all_empty", 70, 32, 48, [0, 0, 0]), ("small_k8", 40, 8, 50, [10, 10, 25, 40]),
                ("b0_n32", 20, 32, 32, [7, 20]), ("b1_n64", 90, 40, 64, [35, 90]), ("b1_n128", 90, 64, 128, [25, 90]),
                ("b2_n128", 170, 64, 128, [85, 170]), ("b2_n130", 170, 32, 130, [85, 170]),
                ("n192_odd64", 90, 64, 192, [0, 35, 90]),
            )
        ]
        for name, x, w, o in cases_2d3d:
            diff = (mod.triton_grouped_mm_2d3d(x, w, o).float() - ref_2d3d(x, w, o).float()).abs().max().item()
            if diff > 2e-2: findings.append(f"2d3d {{name}}: {{diff}}")
        b4, b6 = torch.randn(4, 32, 48, dtype=f16), torch.randn(6, 32, 48, dtype=f16)
        with recorded_launch_keys([mod._grouped_mm_2d3d_kernel.fn]) as ls:
            for m, bf, o_l in ((80, b4, [20, 40, 60, 80]), (97, b4, [20, 41, 61, 97]), (130, b6, [20, 40, 60, 80, 100, 130])):
                mod.triton_grouped_mm_2d3d(torch.randn(m, 32, dtype=f16), bf, torch.tensor(o_l, dtype=torch.int32))
        _, names, k0 = ls[-3]
        for ki in ls[-2:]:
            if moved_arguments(names, ki[2], k0): findings.append("2d3d launch key drift")

        # 2dt2d (dW) parity: empty experts (first, middle, last, all-empty), multi-chunk K, odd/aligned dims, transposed.
        counts_dw = [0, 7, 73, 0, 128, 1, 0]
        offs_dw = torch.cumsum(torch.tensor(counts_dw, dtype=torch.int32), 0).to(torch.int32)
        m_dw = sum(counts_dw)
        a_dw = torch.randn(m_dw, 45, dtype=f16) * 0.25
        g_dw = torch.randn(m_dw, 39, dtype=f16) * 0.25
        a_dw_t = (torch.randn(45, m_dw, dtype=f16) * 0.25).t()
        g_dw_t = (torch.randn(39, m_dw, dtype=f16) * 0.25).t()
        mk_dw = lambda m, di, do, o: (torch.randn(m, di, dtype=f16) * 0.2, torch.randn(m, do, dtype=f16) * 0.2, torch.tensor(o, dtype=torch.int32))
        cases_2dt2d = [
            ("contig_empty_edges", a_dw, g_dw, offs_dw, (0, 3, 6)),
            ("trans_a", a_dw_t, g_dw, offs_dw, (0, 3, 6)),
            ("trans_ab", a_dw_t, g_dw_t, offs_dw, (0, 3, 6)),
            ("aligned_64_128", *mk_dw(140, 64, 128, [0, 64, 64, 135]), (0, 2)),
            ("odd64_192_64", *mk_dw(100, 192, 64, [33, 33, 100]), (1,)),
            ("all_empty", *mk_dw(40, 64, 64, [0, 0, 0]), (0, 1, 2)),
            ("small_32_32", *mk_dw(70, 32, 32, [0, 5, 70]), (0,)),
        ]
        for name, x, dy, o, empty_ids in cases_2dt2d:
            got = mod.triton_grouped_mm_2dt2d(x, dy, o)
            ref = mod.grouped_mm_2dt2d_eager(x, dy, o)
            diff = (got.float() - ref.float()).abs().max().item()
            if diff > 2e-2: findings.append(f"2dt2d {{name}}: {{diff}}")
            for eid in empty_ids:
                if got[eid].abs().max().item() != 0.0:
                    findings.append(f"2dt2d {{name}} empty expert {{eid}} not exact zero")
        with recorded_launch_keys([mod._grouped_mm_2dt2d_kernel.fn]) as ls2:
            for m, o_l in ((80, [20, 40, 60, 80]), (137, [0, 41, 61, 137]), (190, [20, 40, 60, 80, 100, 190])):
                mod.triton_grouped_mm_2dt2d(
                    torch.randn(m, 64, dtype=f16), torch.randn(m, 64, dtype=f16), torch.tensor(o_l, dtype=torch.int32)
                )
        _, names2, k0_2 = ls2[-3]
        for ki in ls2[-2:]:
            if moved_arguments(names2, ki[2], k0_2): findings.append("2dt2d launch key drift")
        print({marker!r} + "|".join(findings))
        """
    )
    findings = probe_findings(probe, marker)
    assert not findings, "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
