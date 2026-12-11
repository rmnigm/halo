#!/usr/bin/env python
"""GPU parity, autograd, sync-free execution, and Gemma 4 EP=2 microbench suite for
``halo.kernels.triton_grouped_mm`` (2D x 3D fwd/dX and 2D^T x 2D dW) and ``halo.kernels.grouped_mm``."""

import torch
import torch.nn.functional as F

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.triton_grouped_mm import (
    _grouped_mm_2d3d_kernel,
    _grouped_mm_2dt2d_kernel,
    triton_grouped_mm_2d3d,
    triton_grouped_mm_2dt2d,
    use_triton_grouped_mm,
    use_triton_grouped_mm_2dt2d,
    warm_triton_grouped_mm,
    warm_triton_grouped_mm_2dt2d,
)
from tests.common.harness import cuda_syncs_are_errors, gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

DEV, BF = "cuda", torch.bfloat16
_BENCH_WARMUP = 5
_BENCH_ITERS = 20


def _rn(*sh, dt=BF, scale=1.0):
    t = torch.randn(*sh, device=DEV, dtype=dt)
    return t * scale if scale != 1.0 else t


def _offsets(counts: list[int] | tuple[int, ...]) -> torch.Tensor:
    return torch.cumsum(torch.tensor(counts, device=DEV, dtype=torch.int32), 0).to(torch.int32)


def _fp32_ref_2d3d(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    out, st = torch.zeros((a.shape[0], b.shape[2]), device=a.device, dtype=torch.float32), 0
    for g in range(b.shape[0]):
        en = int(offs[g])
        if en > st:
            out[st:en] = a[st:en].float() @ b[g].float()
        st = en
    return out


def _fp32_ref_2dt2d(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((offs.shape[0], a.shape[1], b.shape[1]), device=a.device, dtype=torch.float32)
    st = 0
    for g in range(offs.shape[0]):
        en = int(offs[g])
        if en > st:
            out[g] = a[st:en].float().t() @ b[st:en].float()
        st = en
    return out


def _assert_parity_2d3d(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, label: str, *, cmp_torch: bool = True
) -> None:
    got = triton_grouped_mm_2d3d(a, b, offs)
    assert got.shape == (a.shape[0], b.shape[2]) and got.dtype == a.dtype
    assert got.is_contiguous() and torch.isfinite(got).all()
    tol = 2e-2 if a.dtype == BF else 5e-3
    assert fro_rel_err(got, _fp32_ref_2d3d(a, b, offs)) < tol, label
    if cmp_torch:
        assert fro_rel_err(got, F.grouped_mm(a, b, offs=offs).float()) < tol, label


def _assert_parity_2dt2d(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    empty_ids: tuple[int, ...],
    label: str,
    *,
    cmp_torch: bool = True,
) -> None:
    got = triton_grouped_mm_2dt2d(a, b, offs)
    assert got.shape == (offs.shape[0], a.shape[1], b.shape[1]) and got.dtype == a.dtype
    assert got.is_contiguous() and torch.isfinite(got).all()
    for eid in empty_ids:
        assert got[eid].abs().max().item() == 0.0, f"{label}: empty expert {eid} non-zero"
    tol = 2e-2 if a.dtype == BF else 5e-3
    ref = _fp32_ref_2dt2d(a, b, offs)
    if ref.abs().max().item() == 0.0:
        assert got.abs().max().item() == 0.0, label
        return
    assert fro_rel_err(got, ref) < tol, label
    if cmp_torch:
        assert fro_rel_err(got, F.grouped_mm(a.transpose(-2, -1), b, offs=offs).float()) < tol, label


def _bench_ms(fn) -> float:
    for _ in range(_BENCH_WARMUP):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(_BENCH_ITERS):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / _BENCH_ITERS


def test_gemma4_ep2_shapes_and_edge_cases_parity() -> None:
    torch.manual_seed(0)
    e = 64
    counts = [(g * 19 + 5) % 131 for g in range(e)]
    empty_ids = (0, 17, e - 1)
    for eid in empty_ids:
        counts[eid] = 0
    offs, m_tot = _offsets(counts), sum(counts)

    # Gemma 4 26B-A4B EP=2: H=2816, M_moe=704, 2*M_moe=1408 (fwd, dX incl. N=704, and dW).
    for k, n in ((2816, 1408), (704, 2816), (2816, 704), (1408, 2816)):
        for dt in (BF, torch.float16):
            a, bc = _rn(m_tot, k, dt=dt, scale=0.2), _rn(e, k, n, dt=dt, scale=0.05)
            bt = _rn(e, n, k, dt=dt, scale=0.05).transpose(1, 2)
            assert not bt.is_contiguous() and bt.stride(1) == 1
            _assert_parity_2d3d(a, bc, offs, f"2d3d_contig_{k}_{n}_{dt}")
            _assert_parity_2d3d(a, bt, offs, f"2d3d_trans_{k}_{n}_{dt}")

    for d_in, d_out in ((2816, 1408), (704, 2816)):
        for dt in (BF, torch.float16):
            a = _rn(m_tot, d_in, dt=dt, scale=0.2)
            dy = _rn(m_tot, d_out, dt=dt, scale=0.2)
            _assert_parity_2dt2d(a, dy, offs, empty_ids, f"2dt2d_{d_in}_{d_out}_{dt}")

    # Edge cases: empty M_total=0, all-empty experts, small/odd dims, transposed inputs, trailing unassigned rows.
    torch.manual_seed(1)
    z_offs = _offsets([0, 0, 0, 0])
    assert triton_grouped_mm_2d3d(torch.empty(0, 64, device=DEV, dtype=BF), _rn(4, 64, 32), z_offs).shape == (0, 32)
    z_dw = triton_grouped_mm_2dt2d(
        torch.empty(0, 64, device=DEV, dtype=BF), torch.empty(0, 32, device=DEV, dtype=BF), z_offs
    )
    assert z_dw.shape == (4, 64, 32) and z_dw.abs().max().item() == 0.0
    _assert_parity_2dt2d(_rn(40, 64, scale=0.2), _rn(40, 64, scale=0.2), z_offs, (0, 1, 2, 3), "2dt2d_all_empty")

    oc = [0, 5, 0, 19, 3, 0]
    ao = _rn(45, sum(oc), scale=0.3).t()
    assert not ao.is_contiguous() and ao.stride(0) == 1
    _assert_parity_2d3d(ao, _rn(len(oc), 45, 39, scale=0.1), _offsets(oc), "2d3d_odd", cmp_torch=False)
    _assert_parity_2dt2d(ao, _rn(sum(oc), 39, scale=0.2), _offsets(oc), (0, 2, 5), "2dt2d_odd", cmp_torch=False)
    _assert_parity_2d3d(
        _rn(100, 64, scale=0.3), _rn(3, 64, 48, scale=0.1), _offsets([4, 0, 9]), "short", cmp_torch=False
    )
    _assert_parity_2dt2d(
        _rn(100, 64, scale=0.3), _rn(100, 48, scale=0.2), _offsets([4, 0, 9]), (1,), "2dt2d_short", cmp_torch=False
    )


def test_autograd_dispatch_warmup_and_sync_free_execution() -> None:
    torch.manual_seed(2)
    cnts = [0, 15, 64, 0, 31, 129, 0, 8]
    offs, m = _offsets(cnts), sum(cnts)
    x0, w0, cot = _rn(m, 704, scale=0.2), _rn(len(cnts), 704, 256, scale=0.05), _rn(m, 256, scale=0.2)
    for nb in (False, True):
        x, w = x0.detach().clone().requires_grad_(True), w0.detach().clone().requires_grad_(nb)
        grouped_mm(x, w, offs=offs).backward(cot)
        xr, wr = x0.float().detach().clone().requires_grad_(True), w0.float().detach().clone().requires_grad_(nb)
        ro = _fp32_ref_2d3d(xr, wr, offs)
        ro.backward(cot.float())
        out = grouped_mm(x0, w0, offs=offs)
        assert fro_rel_err(out, ro.detach()) < 2e-2 and fro_rel_err(x.grad, xr.grad) < 2e-2
        if nb:
            assert w.grad is not None and w.grad[0].abs().max().item() == w.grad[3].abs().max().item() == 0.0
            assert w.grad[6].abs().max().item() == 0.0
            assert fro_rel_err(w.grad, wr.grad) < 2e-2
        else:
            assert w.grad is None

    major = torch.cuda.get_device_capability(0)[0]
    assert use_triton_grouped_mm(_rn(32, 64), _rn(2, 64, 64), _offsets([16, 32])) is (major >= 12)
    assert use_triton_grouped_mm_2dt2d(_rn(32, 64), _rn(32, 64), _offsets([16, 32])) is (major >= 12)

    # Warm-up + zero recompilation and zero host syncs across varying token counts.
    e, k, n = 64, 704, 256
    warm_triton_grouped_mm(k, n, num_experts=e)
    warm_triton_grouped_mm_2dt2d(k, n, num_experts=e)
    w = _rn(e, k, n)
    triton_grouped_mm_2d3d(_rn(e * 129, k), w, _offsets([129] * e))
    triton_grouped_mm_2dt2d(_rn(e * 129, k), _rn(e * 129, n), _offsets([129] * e))
    torch.cuda.synchronize()
    cases = []
    for ex in (10, 37, 255):
        c = [128] * e
        c[5] += ex
        c[0] = 0
        cases.append((_rn(sum(c), k), _rn(sum(c), n), _offsets(c), sum(c)))
    torch.cuda.synchronize()
    dev_i = torch.cuda.current_device()
    before_2d3d = len(_grouped_mm_2d3d_kernel.fn.device_caches[dev_i][0])
    before_2dt2d = len(_grouped_mm_2dt2d_kernel.fn.device_caches[dev_i][0])
    with cuda_syncs_are_errors():
        for x, dy, co, tot in cases:
            assert triton_grouped_mm_2d3d(x, w, co).shape == (tot, n)
            assert triton_grouped_mm_2dt2d(x, dy, co).shape == (e, k, n)
    assert len(_grouped_mm_2d3d_kernel.fn.device_caches[dev_i][0]) == before_2d3d
    assert len(_grouped_mm_2dt2d_kernel.fn.device_caches[dev_i][0]) == before_2dt2d


def _microbench_gemma4_ep2() -> dict[str, float]:
    e, h, m_moe = 64, 2816, 704
    counts = [128] * e
    counts[0] = counts[-1] = 0
    offs, m_tot = _offsets(counts), sum(counts)
    x_h = _rn(m_tot, h, scale=0.2)
    x_m = _rn(m_tot, m_moe, scale=0.2)
    dy_2m = _rn(m_tot, 2 * m_moe, scale=0.2)
    w_gu = _rn(e, h, 2 * m_moe, scale=0.05)
    w_dn_t = _rn(e, h, m_moe, scale=0.05)
    return {
        "ms_triton_2d3d_gate_up_fwd": _bench_ms(lambda: triton_grouped_mm_2d3d(x_h, w_gu, offs)),
        "ms_torch_2d3d_gate_up_fwd": _bench_ms(lambda: F.grouped_mm(x_h, w_gu, offs=offs)),
        "ms_triton_2d3d_down_dx_n704": _bench_ms(lambda: triton_grouped_mm_2d3d(x_h, w_dn_t, offs)),
        "ms_torch_2d3d_down_dx_n704": _bench_ms(lambda: F.grouped_mm(x_h, w_dn_t, offs=offs)),
        "ms_triton_2dt2d_gate_up_dw": _bench_ms(lambda: triton_grouped_mm_2dt2d(x_h, dy_2m, offs)),
        "ms_torch_2dt2d_gate_up_dw": _bench_ms(lambda: F.grouped_mm(x_h.transpose(-2, -1), dy_2m, offs=offs)),
        "ms_triton_2dt2d_down_dw": _bench_ms(lambda: triton_grouped_mm_2dt2d(x_m, x_h, offs)),
        "ms_torch_2dt2d_down_dw": _bench_ms(lambda: F.grouped_mm(x_m.transpose(-2, -1), x_h, offs=offs)),
    }


@gpu_test_main(exact_world_size=1, prefix="triton_grouped_mm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "gemma4_ep2_shapes_and_edge_cases_parity", test_gemma4_ep2_shapes_and_edge_cases_parity)
    record_check(
        checks,
        "autograd_dispatch_warmup_and_sync_free_execution",
        test_autograd_dispatch_warmup_and_sync_free_execution,
    )
    return {"checks": checks, "metrics": _microbench_gemma4_ep2()}


if __name__ == "__main__":
    run()
