"""Frozen row-wise FP8 E4M3 and packed BF16/FP16 linear autograd functions with in-place ``addmm`` LoRA slices.

Provides Triton row-wise FP8 quantization, adjoint row-scale folding, tiled byte transpose and dequantization kernels
paired with ``torch._scaled_mm`` on CUDA SM90+ and eager CPU fallbacks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import FrozenFP8BaseMode, frozen_fp8_base_mode
from halo.kernels.lora_dropout_linear import (
    _SUPPORTED_DTYPES as _LORA_SUPPORTED_DTYPES,
)
from halo.kernels.lora_dropout_linear import (
    X_SRC_CENTERED_RMSNORM,
    X_SRC_IDENTITY,
    X_SRC_PACKED_SILU_MUL,
    X_SRC_SIGMOID_MUL,
    _is_plain_tensor,
    fused_add_dropout_lora_a_dx_,
    fused_dropout_lora_a_dwa,
    fused_dropout_lora_a_fwd,
    sample_lora_dropout_seeds,
    supports_fused_lora_dropout_linear,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

FP8_E4M3_MAX = 448.0
FP8_SCALE_EPS = 1e-12
FP8_DIM_ALIGNMENT = 16
FP8_MIN_CAPABILITY = (9, 0)
FP8_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

_MAX_SINGLE_PASS_COLS = 8192
_LOOP_BLOCK_COLS = 2048
_DEQUANT_BLOCK_K = 1024
_TRANSPOSE_BLOCK = 128

_FP8_E4M3_MAX_CE = tl.constexpr(FP8_E4M3_MAX) if _HAS_TRITON else FP8_E4M3_MAX
_FP8_SCALE_EPS_CE = tl.constexpr(FP8_SCALE_EPS) if _HAS_TRITON else FP8_SCALE_EPS

_capability_cache: dict[int, tuple[int, int]] = {}


def _triton_jit(*args, **kwargs):
    if _HAS_TRITON:
        return triton.jit(*args, **kwargs)
    if args and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


def _row_quant_launch_config(n_cols: int) -> tuple[int, bool, int]:
    """``(block_cols, single_pass, num_warps)`` for row-wise FP8 quantization at width ``n_cols``."""
    if n_cols <= _MAX_SINGLE_PASS_COLS:
        if _HAS_TRITON:
            block = max(triton.next_power_of_2(max(n_cols, 1)), 64)
        else:
            block = max(1 << (max(n_cols, 1) - 1).bit_length(), 64)
        num_warps = 4 if block <= 1024 else 8
        return block, True, num_warps
    return _LOOP_BLOCK_COLS, False, 8


def _as_2d_row_major(tensor: torch.Tensor) -> torch.Tensor:
    """Return a 2D view/tensor with ``stride(1) == 1`` (copying only when the trailing dimension is strided)."""
    if tensor.ndim == 2 and tensor.stride(1) == 1:
        return tensor
    if tensor.stride(-1) == 1:
        try:
            return tensor.view(-1, tensor.shape[-1])
        except RuntimeError:
            pass
    return tensor.contiguous().reshape(-1, tensor.shape[-1])


@_triton_jit
def _max_nan_combine(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@_triton_jit
def _quantize_rowwise_fp8_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    n_cols,
    stride_x,
    stride_out,
    BLOCK_K: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * stride_x
    out_row = out_ptr + row * stride_out
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_K)
        mask = cols < n_cols
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.reduce(tl.abs(x), axis=0, combine_fn=_max_nan_combine)
        scale = tl.maximum(amax * (1.0 / _FP8_E4M3_MAX_CE), _FP8_SCALE_EPS_CE, propagate_nan=tl.PropagateNan.ALL)
        inv_scale = 1.0 / scale
        vals = x * inv_scale
        q = tl.where(vals == vals, tl.clamp(vals, -_FP8_E4M3_MAX_CE, _FP8_E4M3_MAX_CE), float("nan")).to(tl.float8e4nv)
        tl.store(out_row + cols, q, mask=mask)
        tl.store(scale_ptr + row, scale)
    else:
        amax_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_K):
            cols = start + tl.arange(0, BLOCK_K)
            mask = cols < n_cols
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            amax_acc = tl.maximum(amax_acc, tl.abs(x), propagate_nan=tl.PropagateNan.ALL)
        amax = tl.reduce(amax_acc, axis=0, combine_fn=_max_nan_combine)
        scale = tl.maximum(amax * (1.0 / _FP8_E4M3_MAX_CE), _FP8_SCALE_EPS_CE, propagate_nan=tl.PropagateNan.ALL)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)
        for start in range(0, n_cols, BLOCK_K):
            cols = start + tl.arange(0, BLOCK_K)
            mask = cols < n_cols
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            vals = x * inv_scale
            q = tl.where(vals == vals, tl.clamp(vals, -_FP8_E4M3_MAX_CE, _FP8_E4M3_MAX_CE), float("nan")).to(
                tl.float8e4nv
            )
            tl.store(out_row + cols, q, mask=mask)


@_triton_jit
def _scale_and_quantize_rowwise_fp8_kernel(
    dy_ptr,
    w_scale_ptr,
    out_ptr,
    scale_ptr,
    n_cols,
    stride_dy,
    stride_out,
    BLOCK_N: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dy_row = dy_ptr + row * stride_dy
    out_row = out_ptr + row * stride_out
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        dy = tl.load(dy_row + cols, mask=mask, other=0.0).to(tl.float32)
        ws = tl.load(w_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        scaled = dy * ws
        amax = tl.reduce(tl.abs(scaled), axis=0, combine_fn=_max_nan_combine)
        scale = tl.maximum(amax * (1.0 / _FP8_E4M3_MAX_CE), _FP8_SCALE_EPS_CE, propagate_nan=tl.PropagateNan.ALL)
        inv_scale = 1.0 / scale
        vals = scaled * inv_scale
        q = tl.where(vals == vals, tl.clamp(vals, -_FP8_E4M3_MAX_CE, _FP8_E4M3_MAX_CE), float("nan")).to(tl.float8e4nv)
        tl.store(out_row + cols, q, mask=mask)
        tl.store(scale_ptr + row, scale)
    else:
        amax_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            dy = tl.load(dy_row + cols, mask=mask, other=0.0).to(tl.float32)
            ws = tl.load(w_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            amax_acc = tl.maximum(amax_acc, tl.abs(dy * ws), propagate_nan=tl.PropagateNan.ALL)
        amax = tl.reduce(amax_acc, axis=0, combine_fn=_max_nan_combine)
        scale = tl.maximum(amax * (1.0 / _FP8_E4M3_MAX_CE), _FP8_SCALE_EPS_CE, propagate_nan=tl.PropagateNan.ALL)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)
        for start in range(0, n_cols, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            dy = tl.load(dy_row + cols, mask=mask, other=0.0).to(tl.float32)
            ws = tl.load(w_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            vals = (dy * ws) * inv_scale
            q = tl.where(vals == vals, tl.clamp(vals, -_FP8_E4M3_MAX_CE, _FP8_E4M3_MAX_CE), float("nan")).to(
                tl.float8e4nv
            )
            tl.store(out_row + cols, q, mask=mask)


# Keep default divisibility-by-16 specialization so aligned FP8 shapes share one vectorized ld.global.v4/st.global.v4 binary.
@_triton_jit
def _transpose_fp8_kernel(
    in_ptr,
    out_ptr,
    n_rows,
    n_cols,
    stride_in,
    stride_out,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    tile = tl.load(in_ptr + rows[:, None] * stride_in + cols[None, :], mask=mask, other=0)
    tile_t = tl.trans(tile)
    mask_t = (cols[:, None] < n_cols) & (rows[None, :] < n_rows)
    tl.store(out_ptr + cols[:, None] * stride_out + rows[None, :], tile_t, mask=mask_t)


@_triton_jit
def _dequant_rowwise_fp8_kernel(
    w_ptr,
    scale_ptr,
    out_ptr,
    n_cols,
    stride_w,
    stride_out,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col0 = tl.program_id(1).to(tl.int64) * BLOCK_K
    cols = col0 + tl.arange(0, BLOCK_K)
    mask = cols < n_cols
    scale = tl.load(scale_ptr + row)
    w = tl.load(w_ptr + row * stride_w + cols, mask=mask, other=0.0).to(tl.float32)
    out = (w * scale).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + cols, out, mask=mask)


def _device_capability(device: torch.device) -> tuple[int, int]:
    index = torch.cuda.current_device() if device.index is None else device.index
    cap = _capability_cache.get(index)
    if cap is None:
        cap = torch.cuda.get_device_capability(index)
        _capability_cache[index] = cap
    return cap


def supports_frozen_fp8_device(device: torch.device) -> bool:
    """True when ``device`` is a CUDA SM90+ GPU supporting row-wise ``torch._scaled_mm``."""
    if device.type != "cuda":
        return False
    return _device_capability(device) >= FP8_MIN_CAPABILITY


def quantize_rowwise_fp8(
    x: torch.Tensor,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D ``x [M, K]`` row-wise to ``(float8_e4m3fn [M, K], float32 [M, 1])``."""
    x_2d = _as_2d_row_major(x)
    n_rows, n_cols = x_2d.shape
    fp8 = (
        out_fp8
        if out_fp8 is not None
        else torch.empty((n_rows, n_cols), device=x_2d.device, dtype=torch.float8_e4m3fn)
    )
    scale = out_scale if out_scale is not None else torch.empty((n_rows, 1), device=x_2d.device, dtype=torch.float32)
    if n_rows == 0 or n_cols == 0:
        return fp8, scale

    if _HAS_TRITON and x_2d.is_cuda:
        block_k, single_pass, num_warps = _row_quant_launch_config(n_cols)
        _quantize_rowwise_fp8_kernel[(n_rows,)](
            x_2d,
            fp8,
            scale,
            n_cols,
            x_2d.stride(0),
            fp8.stride(0),
            BLOCK_K=block_k,
            SINGLE_PASS=single_pass,
            num_warps=num_warps,
        )
        return fp8, scale

    x_f32 = x_2d.float()
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    row_scale = (amax * (1.0 / FP8_E4M3_MAX)).clamp(min=FP8_SCALE_EPS)
    q = (x_f32 / row_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    if out_fp8 is not None:
        out_fp8.copy_(q)
    else:
        fp8 = q
    if out_scale is not None:
        out_scale.copy_(row_scale)
    else:
        scale = row_scale
    return fp8, scale


def scale_and_quantize_rowwise_fp8(
    dy: torch.Tensor,
    w_scale_norm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``dy * w_scale_norm`` and row-wise quantize ``[M, N]`` to ``(float8_e4m3fn [M, N], float32 [M, 1])``."""
    dy_2d = _as_2d_row_major(dy)
    n_rows, n_cols = dy_2d.shape
    fp8 = torch.empty((n_rows, n_cols), device=dy_2d.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((n_rows, 1), device=dy_2d.device, dtype=torch.float32)
    if n_rows == 0 or n_cols == 0:
        return fp8, scale

    ws = w_scale_norm.contiguous()
    if _HAS_TRITON and dy_2d.is_cuda:
        block_n, single_pass, num_warps = _row_quant_launch_config(n_cols)
        _scale_and_quantize_rowwise_fp8_kernel[(n_rows,)](
            dy_2d,
            ws,
            fp8,
            scale,
            n_cols,
            dy_2d.stride(0),
            fp8.stride(0),
            BLOCK_N=block_n,
            SINGLE_PASS=single_pass,
            num_warps=num_warps,
        )
        return fp8, scale

    scaled = dy_2d.float() * ws.float().unsqueeze(0)
    amax = scaled.abs().amax(dim=-1, keepdim=True)
    row_scale = (amax * (1.0 / FP8_E4M3_MAX)).clamp(min=FP8_SCALE_EPS)
    q = (scaled / row_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q, row_scale


def transpose_fp8_col_major(w_fp8: torch.Tensor) -> torch.Tensor:
    """Return a column-major ``[N, K]`` view (``stride == (1, N)``) of row-major ``w_fp8 [N, K]`` for ``_scaled_mm``."""
    n_rows, n_cols = w_fp8.shape
    if n_rows == 0 or n_cols == 0:
        return w_fp8.t().contiguous().t()
    if _HAS_TRITON and w_fp8.is_cuda:
        w_in = w_fp8.contiguous().view(torch.uint8)
        w_t = torch.empty((n_cols, n_rows), device=w_fp8.device, dtype=torch.uint8)
        grid = (triton.cdiv(n_rows, _TRANSPOSE_BLOCK), triton.cdiv(n_cols, _TRANSPOSE_BLOCK))
        _transpose_fp8_kernel[grid](
            w_in,
            w_t,
            n_rows,
            n_cols,
            w_in.stride(0),
            w_t.stride(0),
            BLOCK_M=_TRANSPOSE_BLOCK,
            BLOCK_N=_TRANSPOSE_BLOCK,
            num_warps=8,
        )
        return w_t.view(torch.float8_e4m3fn).t()
    return w_fp8.t().contiguous().t()


def dequantize_rowwise_fp8(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize row-wise FP8 ``w_fp8 [N, K]`` with ``w_scale [N]`` into ``out_dtype``."""
    w_2d = _as_2d_row_major(w_fp8)
    n_rows, n_cols = w_2d.shape
    out = torch.empty((n_rows, n_cols), device=w_2d.device, dtype=out_dtype)
    if n_rows == 0 or n_cols == 0:
        return out

    scales_1d = w_scale.reshape(-1).contiguous()
    if _HAS_TRITON and w_2d.is_cuda:
        grid = (n_rows, triton.cdiv(n_cols, _DEQUANT_BLOCK_K))
        _dequant_rowwise_fp8_kernel[grid](
            w_2d,
            scales_1d,
            out,
            n_cols,
            w_2d.stride(0),
            out.stride(0),
            BLOCK_K=_DEQUANT_BLOCK_K,
            num_warps=4,
        )
        return out

    return (w_2d.float() * scales_1d.float().unsqueeze(1)).to(out_dtype)


@dataclass
class FrozenFP8Weight:
    """Frozen row-wise FP8 E4M3 weight ``[N, K]`` with adjoint-folded backward scales."""

    w_fp8: torch.Tensor
    w_scale: torch.Tensor
    w_scale_norm: torch.Tensor
    s_median_1xK: torch.Tensor
    orig_dtype: torch.dtype
    w_col_cache: torch.Tensor | None = field(default=None, repr=False, compare=False)

    @property
    def out_features(self) -> int:
        return int(self.w_fp8.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.w_fp8.shape[1])

    @property
    def device(self) -> torch.device:
        return self.w_fp8.device

    @property
    def nbytes(self) -> int:
        total = (
            self.w_fp8.numel() * self.w_fp8.element_size()
            + self.w_scale.numel() * self.w_scale.element_size()
            + self.w_scale_norm.numel() * self.w_scale_norm.element_size()
            + self.s_median_1xK.numel() * self.s_median_1xK.element_size()
        )
        if self.w_col_cache is not None:
            total += self.w_col_cache.numel() * self.w_col_cache.element_size()
        return total

    def cache_col_major(self) -> int:
        """Materialize and cache the column-major FP8 transpose once; returns extra bytes allocated."""
        if self.w_col_cache is not None:
            return 0
        self.w_col_cache = transpose_fp8_col_major(self.w_fp8)
        return self.w_col_cache.numel() * self.w_col_cache.element_size()

    def clear_col_major_cache(self) -> None:
        """Release any cached column-major FP8 transpose."""
        self.w_col_cache = None

    @classmethod
    def from_quantized(
        cls,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        *,
        orig_dtype: torch.dtype,
    ) -> FrozenFP8Weight:
        """Build from already-quantized contiguous ``w_fp8 [N, K]`` and ``w_scale [N]`` with zero host sync."""
        w_fp8_c = w_fp8.contiguous()
        w_scale_1d = w_scale.reshape(-1).to(dtype=torch.float32).contiguous()
        if w_scale_1d.numel() > 0:
            s_median = w_scale_1d.median().clamp(min=FP8_SCALE_EPS)
            w_scale_norm = (w_scale_1d / s_median).contiguous()
            s_median_1xK = s_median.expand(1, w_fp8_c.shape[1]).contiguous()
        else:
            w_scale_norm = torch.empty_like(w_scale_1d)
            s_median_1xK = torch.ones((1, w_fp8_c.shape[1]), device=w_fp8_c.device, dtype=torch.float32)
        return cls(
            w_fp8=w_fp8_c,
            w_scale=w_scale_1d,
            w_scale_norm=w_scale_norm,
            s_median_1xK=s_median_1xK,
            orig_dtype=orig_dtype,
        )

    @classmethod
    @torch.no_grad()
    def from_tensor(cls, weight: torch.Tensor) -> FrozenFP8Weight:
        """Row-wise quantize one 2D BF16/FP16 weight ``[N, K]``."""
        w_fp8, w_scale = quantize_rowwise_fp8(weight)
        return cls.from_quantized(w_fp8, w_scale, orig_dtype=weight.dtype)

    @classmethod
    @torch.no_grad()
    def from_slices(cls, weights: Sequence[torch.Tensor]) -> FrozenFP8Weight:
        """Quantize multiple ``[N_i, K]`` weights directly into one contiguous FP8 weight without a BF16 concat copy."""
        if len(weights) == 1:
            return cls.from_tensor(weights[0])
        first = weights[0]
        total_out = sum(int(w.shape[0]) for w in weights)
        in_features = int(first.shape[1])
        w_fp8 = torch.empty((total_out, in_features), device=first.device, dtype=torch.float8_e4m3fn)
        w_scale = torch.empty((total_out, 1), device=first.device, dtype=torch.float32)
        offset = 0
        for weight in weights:
            out_f = int(weight.shape[0])
            quantize_rowwise_fp8(
                weight,
                out_fp8=w_fp8.narrow(0, offset, out_f),
                out_scale=w_scale.narrow(0, offset, out_f),
            )
            offset += out_f
        return cls.from_quantized(w_fp8, w_scale, orig_dtype=first.dtype)

    def dequantize(
        self,
        start: int = 0,
        length: int | None = None,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Materialize ``[start : start + length, K]`` in ``out_dtype`` (defaults to ``orig_dtype``)."""
        rows = self.out_features - start if length is None else length
        dtype = self.orig_dtype if out_dtype is None else out_dtype
        return dequantize_rowwise_fp8(
            self.w_fp8.narrow(0, start, rows),
            self.w_scale.narrow(0, start, rows),
            dtype,
        )


def _scaled_mm_rowwise(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    # PyTorch 2.11's SM100+/SM120 row-wise cuBLASLt kernel only produces accurate results for out_dtype=bfloat16;
    # SM90 Hopper supports native float16 output directly.
    mm_out_dtype = (
        torch.bfloat16 if (out_dtype == torch.float16 and _device_capability(mat_a.device) >= (10, 0)) else out_dtype
    )
    out = torch._scaled_mm(
        mat_a,
        mat_b,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=mm_out_dtype,
        use_fast_accum=True,
    )
    return out if mm_out_dtype == out_dtype else out.to(out_dtype)


def fp8_rowwise_forward(x_2d: torch.Tensor, fp8_weight: FrozenFP8Weight) -> torch.Tensor:
    """Compute ``x_2d @ W^T`` using row-wise FP8 ``torch._scaled_mm`` on CUDA (eager FP8 simulation on CPU)."""
    x_fp8, scale_x = quantize_rowwise_fp8(x_2d)
    w_t = fp8_weight.w_fp8.t()
    scale_b = fp8_weight.w_scale.view(1, fp8_weight.out_features)
    if x_fp8.is_cuda:
        return _scaled_mm_rowwise(x_fp8, w_t, scale_x, scale_b, x_2d.dtype)
    return ((x_fp8.float() @ w_t.float()) * scale_x * scale_b).to(x_2d.dtype)


def fp8_rowwise_backward_dx(
    grad_2d: torch.Tensor,
    fp8_weight: FrozenFP8Weight,
    bwd_mode: FrozenFP8BaseMode,
) -> torch.Tensor:
    """Compute ``grad_2d @ W`` under ``fp8_bwd`` (adjoint row-scale folding) or ``bf16_bwd`` (on-the-fly dequant)."""
    if bwd_mode == "fp8_bwd":
        dy_fp8, scale_dy = scale_and_quantize_rowwise_fp8(grad_2d, fp8_weight.w_scale_norm)
        w_col = (
            fp8_weight.w_col_cache if fp8_weight.w_col_cache is not None else transpose_fp8_col_major(fp8_weight.w_fp8)
        )
        if dy_fp8.is_cuda:
            return _scaled_mm_rowwise(dy_fp8, w_col, scale_dy, fp8_weight.s_median_1xK, grad_2d.dtype)
        return ((dy_fp8.float() @ w_col.float()) * scale_dy * fp8_weight.s_median_1xK).to(grad_2d.dtype)
    if bwd_mode == "bf16_bwd":
        w_deq = dequantize_rowwise_fp8(fp8_weight.w_fp8, fp8_weight.w_scale, out_dtype=grad_2d.dtype)
        return torch.matmul(grad_2d, w_deq)
    raise ValueError(f"fp8_rowwise_backward_dx expected 'fp8_bwd' or 'bf16_bwd', got {bwd_mode!r}")


def _apply_lora_addmm_slices(
    out_2d: torch.Tensor,
    lora_specs: tuple[tuple[int, int, float], ...],
    lora_pairs: tuple[torch.Tensor, ...],
    saved_tensors: list[torch.Tensor],
) -> tuple[list[tuple[int, int, float, int | None, int | None]], tuple[torch.Size, ...]]:
    """Add ``scaling * a_i @ wb_i^T`` in-place into column slices of ``out_2d`` and record backward tensors."""
    save_meta: list[tuple[int, int, float, int | None, int | None]] = []
    a_shapes: list[torch.Size] = []
    for idx, (offset, length, scaling) in enumerate(lora_specs):
        a_i = lora_pairs[2 * idx]
        wb_i = lora_pairs[2 * idx + 1]
        a_shapes.append(a_i.shape)
        a_2d = a_i.reshape(-1, a_i.shape[-1])
        if out_2d.shape[0] > 0 and length > 0 and a_2d.shape[1] > 0:
            out_slice = out_2d.narrow(1, offset, length)
            torch.addmm(out_slice, a_2d, wb_i.t(), beta=1.0, alpha=scaling, out=out_slice)

        wb_idx = None
        if a_i.requires_grad:
            wb_idx = len(saved_tensors)
            saved_tensors.append(wb_i)
        a_idx = None
        if wb_i.requires_grad:
            a_idx = len(saved_tensors)
            saved_tensors.append(a_2d)
        save_meta.append((offset, length, scaling, wb_idx, a_idx))
    return save_meta, tuple(a_shapes)


def _backward_lora_slices(
    grad_2d: torch.Tensor,
    saved: tuple[torch.Tensor, ...],
    save_meta: list[tuple[int, int, float, int | None, int | None]],
    a_shapes: tuple[torch.Size, ...],
    needs_input_grad: tuple[bool, ...],
    lora_arg_offset: int,
) -> list[torch.Tensor | None]:
    """Compute exact BF16/FP32 ``(da, dwb)`` gradients for each LoRA slice."""
    lora_grads: list[torch.Tensor | None] = []
    for idx, (offset, length, scaling, wb_idx, a_idx) in enumerate(save_meta):
        need_da = needs_input_grad[lora_arg_offset + 2 * idx]
        need_dwb = needs_input_grad[lora_arg_offset + 2 * idx + 1]
        g_slice = grad_2d.narrow(1, offset, length) if (need_da or need_dwb) else None

        da = None
        if need_da:
            assert wb_idx is not None and g_slice is not None
            wb_i = saved[wb_idx]
            da_2d = torch.matmul(g_slice, wb_i)
            if scaling != 1.0:
                da_2d = da_2d * scaling
            da = da_2d.view(a_shapes[idx])

        dwb = None
        if need_dwb:
            assert a_idx is not None and g_slice is not None
            a_2d = saved[a_idx]
            dwb = torch.matmul(g_slice.t(), a_2d)
            if scaling != 1.0:
                dwb = dwb * scaling

        lora_grads.append(da)
        lora_grads.append(dwb)
    return lora_grads


def _try_view_2d_row_major(tensor: torch.Tensor) -> torch.Tensor | None:
    """Zero-copy 2D view with ``stride(1) == 1``, or ``None`` if reshaping would allocate a copy."""
    if tensor.ndim == 2 and tensor.stride(1) == 1:
        return tensor
    if tensor.ndim >= 1 and tensor.stride(-1) == 1:
        try:
            return tensor.view(-1, tensor.shape[-1])
        except RuntimeError:
            return None
    return None


def _prepare_x_source_for_save(
    x_2d: torch.Tensor,
    x_source: tuple | None,
    use_triton: bool,
) -> tuple[int, tuple[torch.Tensor, ...]]:
    """Validate optional ``x_source`` for zero-extra-VRAM activation pruning; returns ``(X_SRC_IDENTITY, ())`` on any
    unsupported shape/dtype/stride so callers safely fall back to saving ``x_2d``."""
    if x_source is None or not use_triton or not isinstance(x_source, tuple) or len(x_source) < 2:
        return X_SRC_IDENTITY, ()
    m, k = x_2d.shape
    if m == 0 or k == 0:
        return X_SRC_IDENTITY, ()
    device = x_2d.device
    kind = x_source[0]
    if kind == X_SRC_CENTERED_RMSNORM and len(x_source) == 4:
        _, h, w, rstd = x_source
        if (
            isinstance(h, torch.Tensor)
            and isinstance(w, torch.Tensor)
            and isinstance(rstd, torch.Tensor)
            and _is_plain_tensor(h)
            and _is_plain_tensor(w)
            and _is_plain_tensor(rstd)
            and h.device == device
            and w.device == device
            and rstd.device == device
            and h.dtype in _LORA_SUPPORTED_DTYPES
            and w.dtype in _LORA_SUPPORTED_DTYPES
            and rstd.dtype == torch.float32
            and w.ndim == 1
            and w.is_contiguous()
            and w.shape[0] == k
            and rstd.is_contiguous()
            and rstd.numel() == m
        ):
            h_2d = _try_view_2d_row_major(h)
            if h_2d is not None and h_2d.shape == (m, k):
                return X_SRC_CENTERED_RMSNORM, (h_2d, w, rstd.view(m))
    elif kind == X_SRC_PACKED_SILU_MUL and len(x_source) == 2:
        (_, gate_up) = x_source
        if (
            isinstance(gate_up, torch.Tensor)
            and _is_plain_tensor(gate_up)
            and gate_up.device == device
            and gate_up.dtype in _LORA_SUPPORTED_DTYPES
        ):
            gu_2d = _try_view_2d_row_major(gate_up)
            if gu_2d is not None and gu_2d.shape == (m, 2 * k):
                return X_SRC_PACKED_SILU_MUL, (gu_2d,)
    elif kind == X_SRC_SIGMOID_MUL and len(x_source) == 3:
        _, attn_out, gate = x_source
        if (
            isinstance(attn_out, torch.Tensor)
            and isinstance(gate, torch.Tensor)
            and _is_plain_tensor(attn_out)
            and _is_plain_tensor(gate)
            and attn_out.device == device
            and gate.device == device
            and attn_out.dtype in _LORA_SUPPORTED_DTYPES
            and gate.dtype in _LORA_SUPPORTED_DTYPES
        ):
            a_2d = _try_view_2d_row_major(attn_out)
            g_2d = _try_view_2d_row_major(gate)
            if a_2d is not None and g_2d is not None and a_2d.shape == (m, k) and g_2d.shape == (m, k):
                return X_SRC_SIGMOID_MUL, (a_2d, g_2d)
    return X_SRC_IDENTITY, ()


def _split_fused_lora_args(
    lora_specs: tuple[tuple[int, int, float], ...],
    rest: tuple,
) -> tuple[tuple[torch.Tensor, ...], tuple | None, bool]:
    """Accept optional trailing ``x_source`` after ``*lora_weights`` while keeping existing positional calls intact."""
    n_w = 2 * len(lora_specs)
    if len(rest) == n_w + 1 and (rest[-1] is None or isinstance(rest[-1], tuple)):
        return rest[:-1], rest[-1], True
    return rest, None, False


def _forward_fused_lora_slices(
    x_2d: torch.Tensor,
    out_2d: torch.Tensor,
    lora_specs: tuple[tuple[int, int, float], ...],
    dropout_p: float,
    lora_weights: tuple[torch.Tensor, ...],
    saved_tensors: list[torch.Tensor],
    *,
    needs_input_grad: tuple[bool, ...],
    lora_arg_offset: int,
    x_source: tuple | None = None,
) -> tuple[
    int | None,
    int,
    tuple[int, ...],
    list[tuple[int, int, float, int | None, int | None, int | None, torch.dtype, torch.dtype]],
    tuple[int, ...],
    bool,
]:
    """Compute grouped Philox ``dropout + lora_A`` and add ``scaling * h_a_i @ wb_i^T`` into ``out_2d`` slices without
    saving ``x_drop`` or dropout masks. When ``x_source`` is provided and valid, saves the producer's already-saved
    tensors instead of ``x_2d`` so ``x_2d`` is freed immediately after forward."""
    num_branches = len(lora_specs)
    if len(lora_weights) != 2 * num_branches:
        raise ValueError(
            f"Expected {2 * num_branches} LoRA weight tensors for {num_branches} slices, got {len(lora_weights)}"
        )
    if num_branches == 0:
        return None, X_SRC_IDENTITY, (), [], (), False

    eff_p = float(dropout_p)
    compute_dtype = x_2d.dtype
    orig_was = tuple(lora_weights[2 * idx] for idx in range(num_branches))
    orig_wbs = tuple(lora_weights[2 * idx + 1] for idx in range(num_branches))
    w_a_list = tuple(
        _as_2d_row_major(w_a if w_a.dtype == compute_dtype else w_a.to(compute_dtype)) for w_a in orig_was
    )
    w_b_list = tuple(w_b if w_b.dtype == compute_dtype else w_b.to(compute_dtype) for w_b in orig_wbs)
    use_triton = supports_fused_lora_dropout_linear(x_2d, w_a_list, eff_p)

    if eff_p == 0.0:
        seeds = (0,) * num_branches
        h_a_list = tuple(torch.mm(x_2d, w_a.t()) for w_a in w_a_list)
    elif use_triton:
        seeds = sample_lora_dropout_seeds(num_branches)
        h_a_list = fused_dropout_lora_a_fwd(x_2d, w_a_list, eff_p, seeds)
    else:
        raise ValueError(
            f"Fused LoRA dropout (p={eff_p}) requires CUDA (or TRITON_INTERPRET=1) inputs accepted by "
            "supports_fused_lora_dropout_linear."
        )

    for (offset, length, scaling), h_a_i, wb_i in zip(lora_specs, h_a_list, w_b_list, strict=True):
        if out_2d.shape[0] > 0 and length > 0 and h_a_i.shape[1] > 0:
            out_slice = out_2d.narrow(1, offset, length)
            torch.addmm(out_slice, h_a_i, wb_i.t(), beta=1.0, alpha=scaling, out=out_slice)

    need_dx = needs_input_grad[0]
    needs_wa = tuple(needs_input_grad[lora_arg_offset + 2 * i] for i in range(num_branches))
    needs_wb = tuple(needs_input_grad[lora_arg_offset + 2 * i + 1] for i in range(num_branches))
    x_idx: int | None = None
    x_src_kind = X_SRC_IDENTITY
    x_src_indices: tuple[int, ...] = ()
    if any(needs_wa):
        x_src_kind, x_src_tensors = _prepare_x_source_for_save(x_2d, x_source, use_triton)
        if x_src_kind != X_SRC_IDENTITY:
            start_idx = len(saved_tensors)
            saved_tensors.extend(x_src_tensors)
            x_src_indices = tuple(range(start_idx, start_idx + len(x_src_tensors)))
        else:
            x_idx = len(saved_tensors)
            saved_tensors.append(x_2d)

    save_meta: list[tuple[int, int, float, int | None, int | None, int | None, torch.dtype, torch.dtype]] = []
    for (offset, length, scaling), h_a_i, orig_wa, wa_i, orig_wb, wb_i, need_wa, need_wb in zip(
        lora_specs, h_a_list, orig_was, w_a_list, orig_wbs, w_b_list, needs_wa, needs_wb, strict=True
    ):
        wa_idx: int | None = None
        if need_dx:
            wa_idx = len(saved_tensors)
            saved_tensors.append(wa_i)
        wb_idx: int | None = None
        if need_dx or need_wa:
            wb_idx = len(saved_tensors)
            saved_tensors.append(wb_i)
        ha_idx: int | None = None
        if need_wb:
            ha_idx = len(saved_tensors)
            saved_tensors.append(h_a_i)
        save_meta.append((offset, length, scaling, wa_idx, wb_idx, ha_idx, orig_wa.dtype, orig_wb.dtype))
    return x_idx, x_src_kind, x_src_indices, save_meta, seeds, use_triton


def _backward_fused_lora_slices(
    grad_2d: torch.Tensor,
    dx_base: torch.Tensor | None,
    saved: tuple[torch.Tensor, ...],
    x_idx: int | None,
    x_src_kind: int,
    x_src_indices: tuple[int, ...],
    save_meta: list[tuple[int, int, float, int | None, int | None, int | None, torch.dtype, torch.dtype]],
    dropout_p: float,
    seeds: tuple[int, ...],
    use_triton: bool,
    needs_input_grad: tuple[bool, ...],
    lora_arg_offset: int,
) -> tuple[torch.Tensor | None, list[torch.Tensor | None]]:
    """Compute fused ``(dW_A, dW_B)`` gradients and accumulate LoRA ``dx`` in-place into ``dx_base``, folding
    per-branch ``scaling`` directly into the Triton kernels / ``addmm`` to avoid elementwise ``d_ha * scaling``."""
    num_branches = len(save_meta)
    need_dx = dx_base is not None
    lora_grads: list[torch.Tensor | None] = [None] * (2 * num_branches)
    dwa_indices: list[int] = []
    dwa_dhas: list[torch.Tensor] = []
    dwa_seeds: list[int] = []
    dwa_scalings: list[float] = []
    dwa_dtypes: list[torch.dtype] = []
    dx_dhas: list[torch.Tensor] = []
    dx_was: list[torch.Tensor] = []
    dx_seeds: list[int] = []
    dx_scalings: list[float] = []

    for idx, (offset, length, scaling, wa_idx, wb_idx, ha_idx, wa_dtype, wb_dtype) in enumerate(save_meta):
        need_wa = needs_input_grad[lora_arg_offset + 2 * idx]
        need_wb = needs_input_grad[lora_arg_offset + 2 * idx + 1]
        need_dha = need_dx or need_wa
        g_slice = grad_2d.narrow(1, offset, length) if (need_dha or need_wb) else None

        if need_dha:
            assert wb_idx is not None and g_slice is not None
            wb_i = saved[wb_idx]
            d_ha_i = torch.matmul(g_slice, wb_i)
            if need_wa:
                dwa_indices.append(idx)
                dwa_dhas.append(d_ha_i)
                dwa_seeds.append(seeds[idx])
                dwa_scalings.append(scaling)
                dwa_dtypes.append(wa_dtype)
            if need_dx:
                assert wa_idx is not None
                dx_dhas.append(d_ha_i)
                dx_was.append(saved[wa_idx])
                dx_seeds.append(seeds[idx])
                dx_scalings.append(scaling)

        if need_wb:
            assert ha_idx is not None and g_slice is not None
            h_a_i = saved[ha_idx]
            dwb_i = torch.matmul(g_slice.t(), h_a_i)
            if scaling != 1.0:
                dwb_i = dwb_i * scaling
            if dwb_i.dtype != wb_dtype:
                dwb_i = dwb_i.to(wb_dtype)
            lora_grads[2 * idx + 1] = dwb_i

    if dwa_indices:
        if x_src_kind != X_SRC_IDENTITY:
            x_src = (x_src_kind, *(saved[i] for i in x_src_indices))
            computed_dwa = fused_dropout_lora_a_dwa(
                None, dwa_dhas, dropout_p, dwa_seeds, scalings=dwa_scalings, x_source=x_src
            )
        else:
            assert x_idx is not None
            x_2d = saved[x_idx]
            if dropout_p > 0.0 and use_triton:
                computed_dwa = fused_dropout_lora_a_dwa(x_2d, dwa_dhas, dropout_p, dwa_seeds, scalings=dwa_scalings)
            else:
                computed_dwa_list: list[torch.Tensor] = []
                for d_ha, s in zip(dwa_dhas, dwa_scalings, strict=True):
                    mm = torch.mm(d_ha.t(), x_2d)
                    computed_dwa_list.append(mm * s if s != 1.0 else mm)
                computed_dwa = tuple(computed_dwa_list)
        for idx, grad_wa, wa_dtype in zip(dwa_indices, computed_dwa, dwa_dtypes, strict=True):
            lora_grads[2 * idx] = grad_wa if grad_wa.dtype == wa_dtype else grad_wa.to(wa_dtype)

    if dx_base is not None and dx_dhas:
        if use_triton and (dropout_p > 0.0 or len(dx_dhas) > 1):
            if dx_base.stride(1) != 1:
                dx_base = dx_base.contiguous()
            fused_add_dropout_lora_a_dx_(dx_base, dx_dhas, dx_was, dropout_p, dx_seeds, scalings=dx_scalings)
        else:
            for d_ha_i, wa_i, s in zip(dx_dhas, dx_was, dx_scalings, strict=True):
                if dx_base.shape[0] > 0 and d_ha_i.shape[1] > 0 and dx_base.shape[1] > 0:
                    torch.addmm(dx_base, d_ha_i, wa_i, beta=1.0, alpha=s, out=dx_base)

    return dx_base, lora_grads


class PackedLinearWithLoRA(torch.autograd.Function):
    """Fused frozen-base ``F.linear(x, packed_w)`` plus zero-allocation ``addmm`` LoRA updates into output slices."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_w: torch.Tensor,
        lora_specs: tuple[tuple[int, int, float], ...],
        *lora_pairs: torch.Tensor,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        out_2d = F.linear(x_2d, packed_w)

        saved_tensors: list[torch.Tensor] = [packed_w]
        save_meta, a_shapes = _apply_lora_addmm_slices(out_2d, lora_specs, lora_pairs, saved_tensors)

        ctx.save_for_backward(*saved_tensors)
        ctx.x_shape = x_shape
        ctx.save_meta = save_meta
        ctx.a_shapes = a_shapes
        return out_2d.view(*x_shape[:-1], packed_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        packed_w = saved[0]
        grad_2d = grad_out.reshape(-1, packed_w.shape[0])
        dx = torch.matmul(grad_2d, packed_w).view(ctx.x_shape) if ctx.needs_input_grad[0] else None
        lora_grads = _backward_lora_slices(
            grad_2d, saved, ctx.save_meta, ctx.a_shapes, ctx.needs_input_grad, lora_arg_offset=3
        )
        return dx, None, None, *lora_grads


class FrozenFP8LinearWithLoRA(torch.autograd.Function):
    """Row-wise FP8 E4M3 frozen-base linear via ``torch._scaled_mm`` plus exact-precision in-place ``addmm`` LoRA."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        fp8_weight: FrozenFP8Weight,
        bwd_mode: FrozenFP8BaseMode,
        lora_specs: tuple[tuple[int, int, float], ...],
        *lora_pairs: torch.Tensor,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        if x_2d.shape[0] == 0:
            out_2d = x_2d.new_empty((0, fp8_weight.out_features))
        else:
            out_2d = fp8_rowwise_forward(x_2d, fp8_weight)

        saved_tensors: list[torch.Tensor] = []
        save_meta, a_shapes = _apply_lora_addmm_slices(out_2d, lora_specs, lora_pairs, saved_tensors)

        ctx.save_for_backward(*saved_tensors)
        ctx.fp8_weight = fp8_weight
        ctx.bwd_mode = bwd_mode
        ctx.x_shape = x_shape
        ctx.save_meta = save_meta
        ctx.a_shapes = a_shapes
        return out_2d.view(*x_shape[:-1], fp8_weight.out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        fp8_weight: FrozenFP8Weight = ctx.fp8_weight
        saved = ctx.saved_tensors
        grad_2d = grad_out.reshape(-1, fp8_weight.out_features)
        dx = None
        if ctx.needs_input_grad[0]:
            if grad_2d.shape[0] == 0:
                dx = grad_2d.new_empty((0, fp8_weight.in_features)).view(ctx.x_shape)
            else:
                dx = fp8_rowwise_backward_dx(grad_2d, fp8_weight, ctx.bwd_mode).view(ctx.x_shape)

        lora_grads = _backward_lora_slices(
            grad_2d, saved, ctx.save_meta, ctx.a_shapes, ctx.needs_input_grad, lora_arg_offset=4
        )
        return dx, None, None, None, *lora_grads


class PackedLinearWithFusedLoRA(torch.autograd.Function):
    """Fused frozen-base ``F.linear(x, packed_w)`` plus stateless Philox LoRA ``dropout + lora_A`` and zero-allocation
    ``addmm`` LoRA-B updates."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_w: torch.Tensor,
        lora_specs: tuple[tuple[int, int, float], ...],
        dropout_p: float,
        *rest,
    ) -> torch.Tensor:
        lora_weights, x_source, has_x_source_arg = _split_fused_lora_args(lora_specs, rest)
        x_shape = x.shape
        x_2d = _as_2d_row_major(x)
        out_2d = F.linear(x_2d, packed_w)

        saved_tensors: list[torch.Tensor] = [packed_w]
        x_idx, x_src_kind, x_src_indices, save_meta, seeds, use_triton = _forward_fused_lora_slices(
            x_2d,
            out_2d,
            lora_specs,
            dropout_p,
            lora_weights,
            saved_tensors,
            needs_input_grad=ctx.needs_input_grad,
            lora_arg_offset=4,
            x_source=x_source,
        )

        ctx.save_for_backward(*saved_tensors)
        ctx.x_shape = x_shape
        ctx.x_idx = x_idx
        ctx.x_src_kind = x_src_kind
        ctx.x_src_indices = x_src_indices
        ctx.has_x_source_arg = has_x_source_arg
        ctx.save_meta = save_meta
        ctx.dropout_p = float(dropout_p)
        ctx.seeds = seeds
        ctx.use_triton = use_triton
        return out_2d.view(*x_shape[:-1], packed_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        packed_w = saved[0]
        grad_2d = _as_2d_row_major(grad_out)
        dx_base = torch.matmul(grad_2d, packed_w) if ctx.needs_input_grad[0] else None
        dx_base, lora_grads = _backward_fused_lora_slices(
            grad_2d,
            dx_base,
            saved,
            ctx.x_idx,
            ctx.x_src_kind,
            ctx.x_src_indices,
            ctx.save_meta,
            ctx.dropout_p,
            ctx.seeds,
            ctx.use_triton,
            ctx.needs_input_grad,
            lora_arg_offset=4,
        )
        dx = dx_base.view(ctx.x_shape) if dx_base is not None else None
        if ctx.has_x_source_arg:
            return dx, None, None, None, *lora_grads, None
        return dx, None, None, None, *lora_grads


class FrozenFP8LinearWithFusedLoRA(torch.autograd.Function):
    """Row-wise FP8 E4M3 frozen-base linear via ``torch._scaled_mm`` plus stateless Philox LoRA ``dropout + lora_A``
    and exact-precision in-place ``addmm`` LoRA-B updates."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        fp8_weight: FrozenFP8Weight,
        bwd_mode: FrozenFP8BaseMode,
        lora_specs: tuple[tuple[int, int, float], ...],
        dropout_p: float,
        *rest,
    ) -> torch.Tensor:
        lora_weights, x_source, has_x_source_arg = _split_fused_lora_args(lora_specs, rest)
        x_shape = x.shape
        x_2d = _as_2d_row_major(x)
        if x_2d.shape[0] == 0:
            out_2d = x_2d.new_empty((0, fp8_weight.out_features))
        else:
            out_2d = fp8_rowwise_forward(x_2d, fp8_weight)

        saved_tensors: list[torch.Tensor] = []
        x_idx, x_src_kind, x_src_indices, save_meta, seeds, use_triton = _forward_fused_lora_slices(
            x_2d,
            out_2d,
            lora_specs,
            dropout_p,
            lora_weights,
            saved_tensors,
            needs_input_grad=ctx.needs_input_grad,
            lora_arg_offset=5,
            x_source=x_source,
        )

        ctx.save_for_backward(*saved_tensors)
        ctx.fp8_weight = fp8_weight
        ctx.bwd_mode = bwd_mode
        ctx.x_shape = x_shape
        ctx.x_idx = x_idx
        ctx.x_src_kind = x_src_kind
        ctx.x_src_indices = x_src_indices
        ctx.has_x_source_arg = has_x_source_arg
        ctx.save_meta = save_meta
        ctx.dropout_p = float(dropout_p)
        ctx.seeds = seeds
        ctx.use_triton = use_triton
        return out_2d.view(*x_shape[:-1], fp8_weight.out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        fp8_weight: FrozenFP8Weight = ctx.fp8_weight
        saved = ctx.saved_tensors
        grad_2d = _as_2d_row_major(grad_out)
        dx_base = None
        if ctx.needs_input_grad[0]:
            if grad_2d.shape[0] == 0:
                dx_base = grad_2d.new_empty((0, fp8_weight.in_features))
            else:
                dx_base = fp8_rowwise_backward_dx(grad_2d, fp8_weight, ctx.bwd_mode)

        dx_base, lora_grads = _backward_fused_lora_slices(
            grad_2d,
            dx_base,
            saved,
            ctx.x_idx,
            ctx.x_src_kind,
            ctx.x_src_indices,
            ctx.save_meta,
            ctx.dropout_p,
            ctx.seeds,
            ctx.use_triton,
            ctx.needs_input_grad,
            lora_arg_offset=5,
        )
        dx = dx_base.view(ctx.x_shape) if dx_base is not None else None
        if ctx.has_x_source_arg:
            return dx, None, None, None, None, *lora_grads, None
        return dx, None, None, None, None, *lora_grads


def warm_frozen_fp8_kernels(model: nn.Module) -> None:
    """Pre-compile frozen row-wise FP8 Triton kernels for ``model``'s CUDA device and linear widths. Rank-local."""
    mode = frozen_fp8_base_mode()
    if mode == "off" or not _HAS_TRITON or not torch.cuda.is_available():
        return

    device: torch.device | None = None
    dtype: torch.dtype | None = None
    widths: set[int] = set()
    for module in model.modules():
        if type(module) is nn.Linear and module.bias is None:
            w = module.weight
            if w.is_cuda and w.dtype in FP8_SUPPORTED_DTYPES and type(w.data) is torch.Tensor:
                if device is None:
                    device = w.device
                    dtype = w.dtype
                if module.in_features % FP8_DIM_ALIGNMENT == 0:
                    widths.add(module.in_features)
                if module.out_features % FP8_DIM_ALIGNMENT == 0:
                    widths.add(module.out_features)
        sibling_out_by_in: dict[int, int] = {}
        for child in module.children():
            base = getattr(child, "base_layer", child)
            if type(base) is nn.Linear and base.bias is None:
                w = base.weight
                if w.is_cuda and w.dtype in FP8_SUPPORTED_DTYPES and type(w.data) is torch.Tensor:
                    sibling_out_by_in[base.in_features] = (
                        sibling_out_by_in.get(base.in_features, 0) + base.out_features
                    )
        for packed_out in sibling_out_by_in.values():
            if packed_out > 0 and packed_out % FP8_DIM_ALIGNMENT == 0:
                widths.add(packed_out)

    if device is None or dtype is None or not supports_frozen_fp8_device(device):
        return

    # Always include the looped (> 8192) variant for packed gate+up / qkvg widths.
    widths.add(_MAX_SINGLE_PASS_COLS + FP8_DIM_ALIGNMENT)

    seen_configs: set[tuple[int, bool]] = set()
    with torch.no_grad():
        for width in sorted(widths):
            block, single_pass, _ = _row_quant_launch_config(width)
            cfg = (block, single_pass)
            if cfg in seen_configs:
                continue
            seen_configs.add(cfg)
            probe_cols = width if single_pass else (_MAX_SINGLE_PASS_COLS + FP8_DIM_ALIGNMENT)
            dummy = torch.zeros((2, probe_cols), device=device, dtype=dtype)
            quantize_rowwise_fp8(dummy)
            if mode == "fp8_bwd":
                scale_norm = torch.ones((probe_cols,), device=device, dtype=torch.float32)
                scale_and_quantize_rowwise_fp8(dummy, scale_norm)

        sample_fp8 = torch.zeros((16, 16), device=device, dtype=torch.float8_e4m3fn)
        sample_scale = torch.ones((16,), device=device, dtype=torch.float32)
        dequantize_rowwise_fp8(sample_fp8, sample_scale, dtype)
        if mode == "fp8_bwd":
            transpose_fp8_col_major(sample_fp8)
