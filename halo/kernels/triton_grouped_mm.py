"""Triton 2D x 3D (fwd/dX) and 2D^T x 2D (dW) grouped GEMMs for SM120+ (Blackwell workstation without CUTLASS
grouped_mm): strides directly over contiguous or transposed operands, zeros empty experts and trailing unassigned rows,
and keeps shared memory under SM120's 100 KB/SM limit."""

from __future__ import annotations

from contextlib import nullcontext
from functools import cache
from types import SimpleNamespace

import torch

from halo.env import triton_grouped_mm_enabled

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only hosts (macOS) still import the dispatch predicates; every launch needs Triton.
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_MIN_TRITON_SM_MAJOR = 12
_TINY_M_MEAN_THRESHOLD = 16
_MID_M_MEAN_THRESHOLD = 80
TRITON_GROUPED_MM_MID_M_WARMUP_ROWS = 48


def _triton_config(kwargs: dict, num_stages: int, num_warps: int):
    if triton is None:
        return SimpleNamespace(kwargs=kwargs, num_stages=num_stages, num_warps=num_warps)
    return triton.Config(kwargs, num_stages=num_stages, num_warps=num_warps)


def _triton_jit(*args, **kwargs):
    if triton is not None:
        return triton.jit(*args, **kwargs)
    return args[0] if args and callable(args[0]) and not kwargs else (lambda fn: fn)


def _triton_autotune(**kwargs):
    return triton.autotune(**kwargs) if triton is not None else (lambda fn: fn)


_SM120_CONFIGS = [
    _triton_config(
        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_SIZE_M": 4, "CTAS_PER_SM": ctas},
        num_stages=stages,
        num_warps=warps,
    )
    for bm, bn, bk, ctas, stages, warps in (
        (128, 128, 64, 1, 3, 8),
        (64, 128, 64, 1, 4, 8),
        (64, 128, 32, 2, 4, 4),
        (32, 128, 64, 2, 4, 4),
        (128, 64, 64, 1, 3, 8),
        (64, 64, 64, 2, 3, 4),
        (32, 64, 64, 2, 3, 4),
        (64, 32, 64, 2, 3, 4),
        (32, 32, 64, 2, 3, 4),
    )
]

_SM120_2DT2D_CONFIGS = [
    _triton_config(
        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_SIZE_M": 4},
        num_stages=stages,
        num_warps=warps,
    )
    for bm, bn, bk, stages, warps in (
        (64, 64, 64, 2, 4),
        (64, 64, 64, 3, 4),
        (128, 64, 64, 2, 4),
        (64, 128, 64, 2, 4),
        (128, 128, 64, 2, 8),
        (32, 64, 64, 2, 4),
        (64, 32, 64, 2, 4),
        (32, 32, 64, 2, 4),
    )
]


def _resolve_m_bucket(m_total: int, e: int) -> int:
    return 0 if m_total <= e * _TINY_M_MEAN_THRESHOLD else (1 if m_total <= e * _MID_M_MEAN_THRESHOLD else 2)


def _is_dim_aligned(dim: int) -> bool:
    """True when ``dim`` is an exact multiple of every tile width :func:`_prune_dim` keeps for it."""
    return dim % (32 if dim <= 32 else 64) == 0


def _prune_dim(configs, key: str, dim: int | None):
    if dim is None:
        return configs
    if dim <= 32:
        return [c for c in configs if c.kwargs[key] == 32]
    if dim <= 64:
        return [c for c in configs if c.kwargs[key] <= 64]
    # Odd multiples of 64 (e.g. Gemma 4 M_moe = 704 = 11 * 64) pin to 64-wide tiles so zero lanes are padded.
    if dim % 128 != 0 and dim % 64 == 0:
        return [c for c in configs if c.kwargs[key] == 64]
    return [c for c in configs if c.kwargs[key] >= 64]


def _prune_configs(configs, named_args, **kwargs):
    n = named_args.get("N", kwargs.get("N"))
    m_bucket = named_args.get("m_bucket", kwargs.get("m_bucket", 2))
    pruned = _prune_dim(configs, "BLOCK_N", n)
    if m_bucket == 0:
        bucketed = [c for c in pruned if c.kwargs["BLOCK_M"] == 32]
    elif m_bucket == 1:
        bucketed = [c for c in pruned if c.kwargs["BLOCK_M"] <= 64]
    else:
        bucketed = [c for c in pruned if c.kwargs["BLOCK_M"] >= 64]
    return bucketed or pruned or configs[:1]


def _prune_2dt2d_configs(configs, named_args, **kwargs):
    m = named_args.get("M", kwargs.get("M"))
    n = named_args.get("N", kwargs.get("N"))
    pruned = _prune_dim(_prune_dim(configs, "BLOCK_M", m), "BLOCK_N", n)
    return pruned or configs[:1]


@cache
def _device_sm_major(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


@cache
def _device_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _device_index(device: torch.device) -> int:
    return (device.index if device.index is not None else torch.cuda.current_device()) if device.type == "cuda" else 0


def _make_grouped_grid(m_total: int, n: int, e: int, num_sms: int):
    k_max = min(m_total, e + 1)

    def grid(meta):
        max_m_tiles = k_max + (m_total - k_max) // meta["BLOCK_M"]
        return (max(1, min(max_m_tiles * triton.cdiv(n, meta["BLOCK_N"]), num_sms * meta["CTAS_PER_SM"])),)

    return grid


def _make_2dt2d_grid(d_in: int, d_out: int, e: int):
    def grid(meta):
        return (triton.cdiv(d_in, meta["BLOCK_M"]) * triton.cdiv(d_out, meta["BLOCK_N"]), e)

    return grid


def _validate_2dt2d_inputs(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> None:
    if mat_a.ndim != 2 or mat_b.ndim != 2:
        raise ValueError(f"expected 2D mat_a and 2D mat_b, got {tuple(mat_a.shape)} and {tuple(mat_b.shape)}")
    if offs.ndim != 1 or offs.dtype != torch.int32:
        raise ValueError(f"offs must be 1D int32, got {offs.dtype} {tuple(offs.shape)}")
    if mat_a.shape[0] != mat_b.shape[0]:
        raise ValueError(f"contraction dim mismatch: mat_a {tuple(mat_a.shape)} vs mat_b {tuple(mat_b.shape)}")
    if mat_a.dtype not in _SUPPORTED_DTYPES or mat_a.dtype != mat_b.dtype:
        raise ValueError(f"expected matching bf16/fp16 operands, got {mat_a.dtype} and {mat_b.dtype}")
    if mat_a.device != mat_b.device or mat_a.device != offs.device:
        raise ValueError(f"operands must share a device, got {mat_a.device}, {mat_b.device}, {offs.device}")


def is_triton_grouped_mm_device(device: torch.device) -> bool:
    """Whether ``device`` is an SM120+ CUDA GPU with Triton grouped GEMM dispatch enabled."""
    return (
        triton_grouped_mm_enabled()
        and device.type == "cuda"
        and _device_sm_major(_device_index(device)) >= _MIN_TRITON_SM_MAJOR
    )


def use_triton_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    """Whether ``(mat_a, mat_b, offs)`` dispatches to :func:`triton_grouped_mm_2d3d`: 2D x 3D CUDA bf16/fp16 on SM120+
    with cumulative ``offs`` and ``HALO_TRITON_GROUPED_MM`` enabled."""
    return (
        triton_grouped_mm_enabled()
        and offs is not None
        and mat_a.is_cuda
        and mat_a.device == mat_b.device == offs.device
        and mat_a.ndim == 2
        and mat_b.ndim == 3
        and offs.ndim == 1
        and mat_a.dtype in _SUPPORTED_DTYPES
        and mat_a.dtype == mat_b.dtype
        and _device_sm_major(_device_index(mat_a.device)) >= _MIN_TRITON_SM_MAJOR
    )


def use_triton_grouped_mm_2dt2d(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    """Whether ``(mat_a, mat_b, offs)`` dispatches to :func:`triton_grouped_mm_2dt2d`: 2D^T x 2D CUDA bf16/fp16 on
    SM120+ with cumulative ``offs`` and ``HALO_TRITON_GROUPED_MM`` enabled."""
    return (
        triton_grouped_mm_enabled()
        and offs is not None
        and mat_a.is_cuda
        and mat_a.device == mat_b.device == offs.device
        and mat_a.ndim == 2
        and mat_b.ndim == 2
        and offs.ndim == 1
        and mat_a.dtype in _SUPPORTED_DTYPES
        and mat_a.dtype == mat_b.dtype
        and _device_sm_major(_device_index(mat_a.device)) >= _MIN_TRITON_SM_MAJOR
    )


@_triton_jit
def _swizzle_tile(local_tile, num_m_tiles, num_pid_in_group, GROUP_SIZE_M: tl.constexpr):
    group_id = local_tile // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_SIZE_M)
    in_group = local_tile % num_pid_in_group
    return first_pid_m + (in_group % group_size_m), in_group // group_size_m


@_triton_jit
def _b_tile_ptrs(b_expert, offs_k, offs_n, stride_bk, stride_bn, B_K_CONTIG: tl.constexpr, B_N_CONTIG: tl.constexpr):
    if B_N_CONTIG:
        return b_expert + tl.cast(offs_k[:, None], tl.int64) * stride_bk + offs_n[None, :]
    if B_K_CONTIG:
        return b_expert + offs_k[:, None] + tl.cast(offs_n[None, :], tl.int64) * stride_bn
    return b_expert + tl.cast(offs_k[:, None], tl.int64) * stride_bk + tl.cast(offs_n[None, :], tl.int64) * stride_bn


@_triton_jit
def _zero_tail_rows(
    out_ptr,
    g_start,
    M_total,
    N,
    stride_om,
    tile_idx,
    acc_tiles,
    num_pids,
    num_n_tiles,
    out_dtype: tl.constexpr,
    N_ALIGNED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Zero any trailing rows past offs[-1] without host-syncing on offs[-1] or zeroing the whole output up front.
    tail_m = M_total - g_start
    if tail_m > 0:
        end_tiles = acc_tiles + tl.cdiv(tail_m, BLOCK_M) * num_n_tiles
        if tile_idx < end_tiles:
            out_tail = out_ptr + tl.cast(g_start, tl.int64) * stride_om
            zero_tile = tl.zeros((BLOCK_M, BLOCK_N), dtype=out_dtype)
            while tile_idx < end_tiles:
                local_tile = tile_idx - acc_tiles
                offs_m = (local_tile // num_n_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_n = tl.max_contiguous(
                    tl.multiple_of((local_tile % num_n_tiles) * BLOCK_N + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N
                )
                mask_out = (
                    (offs_m[:, None] < tail_m) if N_ALIGNED else ((offs_m[:, None] < tail_m) & (offs_n[None, :] < N))
                )
                tl.store(
                    out_tail + tl.cast(offs_m[:, None], tl.int64) * stride_om + offs_n[None, :],
                    zero_tile,
                    mask=mask_out,
                )
                tile_idx += num_pids


@_triton_autotune(
    configs=_SM120_CONFIGS,
    key=["N", "K", "A_K_CONTIG", "B_K_CONTIG", "B_N_CONTIG", "N_ALIGNED", "m_bucket"],
    prune_configs_by={"early_config_prune": _prune_configs},
    cache_results=True,
)
@_triton_jit(
    do_not_specialize=["M_total", "E", "m_bucket"],
    do_not_specialize_on_alignment=["offs_ptr"],
)
def _grouped_mm_2d3d_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    offs_ptr,
    M_total,
    N,
    K,
    E,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_om,
    m_bucket,
    A_K_CONTIG: tl.constexpr,
    B_K_CONTIG: tl.constexpr,
    B_N_CONTIG: tl.constexpr,
    N_ALIGNED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    CTAS_PER_SM: tl.constexpr,
):
    pid, num_pids = tl.program_id(0), tl.num_programs(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    tile_idx = pid
    acc_tiles = tl.full((), 0, dtype=tl.int32)
    g_start = tl.full((), 0, dtype=tl.int32)
    out_dtype = out_ptr.dtype.element_ty
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
    # Branching on contiguous strides avoids i64 stride multiplies so Triton emits cp.async + 128-bit ld.global.v4.
    a_k_step = BLOCK_K if A_K_CONTIG else BLOCK_K * tl.cast(stride_ak, tl.int64)
    b_k_step = BLOCK_K if B_K_CONTIG else BLOCK_K * tl.cast(stride_bk, tl.int64)

    for g in range(E):
        g_end = tl.load(offs_ptr + g)
        m_g = g_end - g_start
        if m_g > 0:
            num_m_tiles = tl.cdiv(m_g, BLOCK_M)
            end_tiles = acc_tiles + num_m_tiles * num_n_tiles
            if tile_idx < end_tiles:
                num_pid_in_group = GROUP_SIZE_M * num_n_tiles
                a_expert = a_ptr + tl.cast(g_start, tl.int64) * stride_am
                b_expert = b_ptr + tl.cast(g, tl.int64) * stride_be
                out_expert = out_ptr + tl.cast(g_start, tl.int64) * stride_om
                while tile_idx < end_tiles:
                    tile_m, tile_n = _swizzle_tile(tile_idx - acc_tiles, num_m_tiles, num_pid_in_group, GROUP_SIZE_M)
                    offs_m = tl.max_contiguous(
                        tl.multiple_of(tile_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M
                    )
                    offs_n = tl.max_contiguous(
                        tl.multiple_of(tile_n * BLOCK_N + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N
                    )
                    mask_m = offs_m < m_g
                    if not N_ALIGNED:
                        mask_n = offs_n < N

                    if A_K_CONTIG:
                        a_ptrs = a_expert + tl.cast(offs_m[:, None], tl.int64) * stride_am + offs_k[None, :]
                    else:
                        a_ptrs = (
                            a_expert
                            + tl.cast(offs_m[:, None], tl.int64) * stride_am
                            + tl.cast(offs_k[None, :], tl.int64) * stride_ak
                        )
                    b_ptrs = _b_tile_ptrs(b_expert, offs_k, offs_n, stride_bk, stride_bn, B_K_CONTIG, B_N_CONTIG)

                    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    num_full_k = K // BLOCK_K
                    for _ in range(num_full_k):
                        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                        b = tl.load(b_ptrs) if N_ALIGNED else tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
                        acc = tl.dot(a, b, acc)
                        a_ptrs += a_k_step
                        b_ptrs += b_k_step

                    rem_k = K - num_full_k * BLOCK_K
                    if rem_k > 0:
                        mask_k = offs_k < rem_k
                        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                        b = tl.load(
                            b_ptrs,
                            mask=mask_k[:, None] if N_ALIGNED else (mask_k[:, None] & mask_n[None, :]),
                            other=0.0,
                        )
                        acc = tl.dot(a, b, acc)

                    out_ptrs = out_expert + tl.cast(offs_m[:, None], tl.int64) * stride_om + offs_n[None, :]
                    tl.store(
                        out_ptrs,
                        acc.to(out_dtype),
                        mask=mask_m[:, None] if N_ALIGNED else (mask_m[:, None] & mask_n[None, :]),
                    )
                    tile_idx += num_pids
            acc_tiles = end_tiles
        g_start = g_end

    _zero_tail_rows(
        out_ptr,
        g_start,
        M_total,
        N,
        stride_om,
        tile_idx,
        acc_tiles,
        num_pids,
        num_n_tiles,
        out_dtype,
        N_ALIGNED,
        BLOCK_M,
        BLOCK_N,
    )


@_triton_autotune(
    configs=_SM120_2DT2D_CONFIGS,
    key=["M", "N", "A_M_CONTIG", "B_N_CONTIG", "M_ALIGNED", "N_ALIGNED"],
    prune_configs_by={"early_config_prune": _prune_2dt2d_configs},
    cache_results=True,
)
@_triton_jit(do_not_specialize_on_alignment=["offs_ptr"])
def _grouped_mm_2dt2d_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    offs_ptr,
    M,
    N,
    stride_a_tok,
    stride_a_in,
    stride_b_tok,
    stride_b_out,
    stride_oe,
    stride_om,
    A_M_CONTIG: tl.constexpr,
    B_N_CONTIG: tl.constexpr,
    M_ALIGNED: tl.constexpr,
    N_ALIGNED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    g = tl.program_id(1)
    num_m_tiles = tl.cdiv(M, BLOCK_M)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    tile_m, tile_n = _swizzle_tile(pid_mn, num_m_tiles, GROUP_SIZE_M * num_n_tiles, GROUP_SIZE_M)

    offs_m = tl.max_contiguous(tl.multiple_of(tile_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
    offs_n = tl.max_contiguous(tl.multiple_of(tile_n * BLOCK_N + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N)
    if not M_ALIGNED:
        mask_m = offs_m < M
    if not N_ALIGNED:
        mask_n = offs_n < N

    g_start = tl.full((), 0, dtype=tl.int32)
    if g > 0:
        g_start = tl.load(offs_ptr + (g - 1))
    g_end = tl.load(offs_ptr + g)
    k_g = g_end - g_start

    # Empty experts (k_g <= 0) skip the K loop and write this exact zero tile directly to out[g].
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if k_g > 0:
        offs_k = tl.arange(0, BLOCK_K)
        a_expert = a_ptr + tl.cast(g_start, tl.int64) * stride_a_tok
        b_expert = b_ptr + tl.cast(g_start, tl.int64) * stride_b_tok
        if A_M_CONTIG:
            a_ptrs = a_expert + tl.cast(offs_k[:, None], tl.int64) * stride_a_tok + offs_m[None, :]
        else:
            a_ptrs = (
                a_expert
                + tl.cast(offs_k[:, None], tl.int64) * stride_a_tok
                + tl.cast(offs_m[None, :], tl.int64) * stride_a_in
            )
        if B_N_CONTIG:
            b_ptrs = b_expert + tl.cast(offs_k[:, None], tl.int64) * stride_b_tok + offs_n[None, :]
        else:
            b_ptrs = (
                b_expert
                + tl.cast(offs_k[:, None], tl.int64) * stride_b_tok
                + tl.cast(offs_n[None, :], tl.int64) * stride_b_out
            )
        a_k_step = BLOCK_K * tl.cast(stride_a_tok, tl.int64)
        b_k_step = BLOCK_K * tl.cast(stride_b_tok, tl.int64)

        num_full_k = k_g // BLOCK_K
        for _ in range(num_full_k):
            a = tl.load(a_ptrs) if M_ALIGNED else tl.load(a_ptrs, mask=mask_m[None, :], other=0.0)
            b = tl.load(b_ptrs) if N_ALIGNED else tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
            acc = tl.dot(tl.trans(a), b, acc)
            a_ptrs += a_k_step
            b_ptrs += b_k_step

        rem_k = k_g - num_full_k * BLOCK_K
        if rem_k > 0:
            mask_k = offs_k < rem_k
            a = tl.load(
                a_ptrs,
                mask=mask_k[:, None] if M_ALIGNED else (mask_k[:, None] & mask_m[None, :]),
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=mask_k[:, None] if N_ALIGNED else (mask_k[:, None] & mask_n[None, :]),
                other=0.0,
            )
            acc = tl.dot(tl.trans(a), b, acc)

    out_dtype = out_ptr.dtype.element_ty
    out_ptrs = (
        out_ptr + tl.cast(g, tl.int64) * stride_oe + tl.cast(offs_m[:, None], tl.int64) * stride_om + offs_n[None, :]
    )
    if M_ALIGNED and N_ALIGNED:
        tl.store(out_ptrs, acc.to(out_dtype))
    elif M_ALIGNED:
        tl.store(out_ptrs, acc.to(out_dtype), mask=mask_n[None, :])
    elif N_ALIGNED:
        tl.store(out_ptrs, acc.to(out_dtype), mask=mask_m[:, None])
    else:
        tl.store(out_ptrs, acc.to(out_dtype), mask=mask_m[:, None] & mask_n[None, :])


def triton_grouped_mm_2d3d(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Persistent Triton grouped GEMM matching ``F.grouped_mm(mat_a, mat_b, offs=offs)`` for 2D ``[M_total, K]`` x
    3D ``[E, K, N]`` bf16/fp16 tensors on CUDA without copying transposed ``mat_b``."""
    if mat_a.ndim != 2 or mat_b.ndim != 3:
        raise ValueError(f"expected 2D mat_a and 3D mat_b, got {tuple(mat_a.shape)} and {tuple(mat_b.shape)}")
    if offs.ndim != 1 or offs.shape[0] != mat_b.shape[0] or offs.dtype != torch.int32:
        raise ValueError(f"offs must have int32 shape [{mat_b.shape[0]}], got {offs.dtype} {tuple(offs.shape)}")
    if mat_a.shape[1] != mat_b.shape[1]:
        raise ValueError(f"contraction dim mismatch: mat_a {tuple(mat_a.shape)} vs mat_b {tuple(mat_b.shape)}")
    if mat_a.dtype not in _SUPPORTED_DTYPES or mat_a.dtype != mat_b.dtype:
        raise ValueError(f"expected matching bf16/fp16 operands, got {mat_a.dtype} and {mat_b.dtype}")
    if mat_a.device != mat_b.device or mat_a.device != offs.device:
        raise ValueError(f"operands must share a device, got {mat_a.device}, {mat_b.device}, {offs.device}")

    m_total, k = mat_a.shape
    e, _, n = mat_b.shape
    if m_total == 0 or n == 0:
        return torch.empty((m_total, n), dtype=mat_a.dtype, device=mat_a.device)
    if k == 0 or e == 0:
        return torch.zeros((m_total, n), dtype=mat_a.dtype, device=mat_a.device)

    offs = offs if offs.stride(0) == 1 else offs.contiguous()
    out = torch.empty((m_total, n), dtype=mat_a.dtype, device=mat_a.device)
    b_n_contig = mat_b.stride(2) == 1
    grid = _make_grouped_grid(m_total, n, e, _device_sm_count(_device_index(mat_a.device)))
    with torch.cuda.device(mat_a.device) if mat_a.device.type == "cuda" else nullcontext():
        _grouped_mm_2d3d_kernel[grid](
            mat_a,
            mat_b,
            out,
            offs,
            m_total,
            n,
            k,
            e,
            *mat_a.stride(),
            *mat_b.stride(),
            out.stride(0),
            _resolve_m_bucket(m_total, e),
            A_K_CONTIG=mat_a.stride(1) == 1,
            B_K_CONTIG=(mat_b.stride(1) == 1) and not b_n_contig,
            B_N_CONTIG=b_n_contig,
            N_ALIGNED=_is_dim_aligned(n),
        )
    return out


def grouped_mm_2dt2d_eager(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Exact eager per-expert ``mat_a[start:end].T @ mat_b[start:end]`` (fp32 accumulation, exact zeros for empty
    experts) for CPU verification and fallback."""
    _validate_2dt2d_inputs(mat_a, mat_b, offs)
    m_total, d_in = mat_a.shape
    _, d_out = mat_b.shape
    e = offs.shape[0]
    if e == 0 or d_in == 0 or d_out == 0:
        return torch.empty((e, d_in, d_out), dtype=mat_a.dtype, device=mat_a.device)
    out = torch.zeros((e, d_in, d_out), dtype=mat_a.dtype, device=mat_a.device)
    if m_total == 0:
        return out
    start = 0
    for g, end in enumerate(offs.tolist()):
        if end > start:
            out[g] = (mat_a[start:end].float().t() @ mat_b[start:end].float()).to(mat_a.dtype)
        start = end
    return out


def triton_grouped_mm_2dt2d(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Triton weight-gradient grouped GEMM matching ``F.grouped_mm(mat_a.T, mat_b, offs=offs)`` for 2D
    ``[M_total, D_in]`` and ``[M_total, D_out]`` bf16/fp16 tensors, writing exact zeros for empty experts."""
    _validate_2dt2d_inputs(mat_a, mat_b, offs)
    m_total, d_in = mat_a.shape
    _, d_out = mat_b.shape
    e = offs.shape[0]
    if e == 0 or d_in == 0 or d_out == 0:
        return torch.empty((e, d_in, d_out), dtype=mat_a.dtype, device=mat_a.device)
    if m_total == 0:
        return torch.zeros((e, d_in, d_out), dtype=mat_a.dtype, device=mat_a.device)

    offs = offs if offs.stride(0) == 1 else offs.contiguous()
    out = torch.empty((e, d_in, d_out), dtype=mat_a.dtype, device=mat_a.device)
    grid = _make_2dt2d_grid(d_in, d_out, e)
    with torch.cuda.device(mat_a.device) if mat_a.device.type == "cuda" else nullcontext():
        _grouped_mm_2dt2d_kernel[grid](
            mat_a,
            mat_b,
            out,
            offs,
            d_in,
            d_out,
            *mat_a.stride(),
            *mat_b.stride(),
            out.stride(0),
            out.stride(1),
            A_M_CONTIG=mat_a.stride(1) == 1,
            B_N_CONTIG=mat_b.stride(1) == 1,
            M_ALIGNED=_is_dim_aligned(d_in),
            N_ALIGNED=_is_dim_aligned(d_out),
        )
    return out


def warm_triton_grouped_mm(
    k: int,
    n: int,
    *,
    num_experts: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | None = None,
    transposed_b: bool = False,
) -> None:
    """Precompile and autotune :func:`triton_grouped_mm_2d3d` across all three M buckets on SM120+."""
    target = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    if not is_triton_grouped_mm_device(target) or dtype not in _SUPPORTED_DTYPES:
        return
    b = (
        torch.zeros((num_experts, n, k), dtype=dtype, device=target).transpose(1, 2)
        if transposed_b
        else torch.zeros((num_experts, k, n), dtype=dtype, device=target)
    )
    for rows_per_expert in (1, TRITON_GROUPED_MM_MID_M_WARMUP_ROWS, _MID_M_MEAN_THRESHOLD + 1):
        total = num_experts * rows_per_expert
        a = torch.zeros((total, k), dtype=dtype, device=target)
        offs = torch.arange(rows_per_expert, total + 1, rows_per_expert, dtype=torch.int32, device=target)
        triton_grouped_mm_2d3d(a, b, offs)


def warm_triton_grouped_mm_2dt2d(
    d_in: int,
    d_out: int,
    *,
    num_experts: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | None = None,
) -> None:
    """Precompile and autotune :func:`triton_grouped_mm_2dt2d` for ``[E, d_in, d_out]`` on SM120+."""
    target = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    if not is_triton_grouped_mm_device(target) or dtype not in _SUPPORTED_DTYPES:
        return
    rows_per_expert = 64
    total = num_experts * rows_per_expert
    a = torch.zeros((total, d_in), dtype=dtype, device=target)
    b = torch.zeros((total, d_out), dtype=dtype, device=target)
    offs = torch.arange(rows_per_expert, total + 1, rows_per_expert, dtype=torch.int32, device=target)
    triton_grouped_mm_2dt2d(a, b, offs)
