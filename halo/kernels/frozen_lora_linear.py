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

from halo.env import (
    FrozenFP8BaseMode,
    frozen_fp8_base_mode,
    frozen_fp8_bwd_nvfp4_enabled,
    frozen_fp8_bwd_nvfp4_streaming_enabled,
    frozen_nvfp4_base_mode,
    frozen_nvfp4_hadamard_enabled,
)
from halo.kernels.frozen_nvfp4_linear import (
    NVFP4_DIM_ALIGNMENT,
    FrozenNVFP4Weight,
    nvfp4_bwd_global_scale_from_fp8_scale,
    nvfp4_mm,
    nvfp4_mm_prequant,
    nvfp4_quantized_nbytes,
    quantize_bwd_from_fp8,
    supports_frozen_nvfp4_device,
)
from halo.kernels.lora_dropout_linear import (
    _SUPPORTED_DTYPES as _LORA_SUPPORTED_DTYPES,
)
from halo.kernels.lora_dropout_linear import (
    X_SRC_CENTERED_RMSNORM,
    X_SRC_IDENTITY,
    X_SRC_PACKED_SILU_MUL,
    X_SRC_PACKED_SILU_MUL_FP8,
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
_precomputed_grad_amax: dict[tuple, _PrecomputedGradAmax] = {}
_precomputed_grad_nvfp4: dict[tuple, _PrecomputedGradNVFP4] = {}


@dataclass(frozen=True, slots=True, kw_only=True)
class _PrecomputedGradAmax:
    tensor: torch.Tensor
    amax: torch.Tensor
    version: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _PrecomputedGradNVFP4:
    tensor: torch.Tensor
    q: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor
    version: int


def _grad_amax_key(tensor: torch.Tensor) -> tuple:
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device


def register_precomputed_grad_amax(tensor: torch.Tensor, amax: torch.Tensor) -> None:
    """Retain a full contiguous gradient's maximum until one matching consumer pops it, with at most eight entries."""
    if not tensor.is_contiguous() or tensor.is_inference():
        return
    if amax.dtype != torch.float32 or amax.ndim != 0 or amax.device != tensor.device:
        raise ValueError("A precomputed gradient amax must be a float32 scalar on the gradient device.")
    key = _grad_amax_key(tensor)
    entry = _PrecomputedGradAmax(tensor=tensor.detach(), amax=amax.detach(), version=tensor._version)
    _precomputed_grad_amax.pop(key, None)
    _precomputed_grad_amax[key] = entry
    if len(_precomputed_grad_amax) > 8:
        del _precomputed_grad_amax[next(iter(_precomputed_grad_amax))]


def pop_precomputed_grad_amax(tensor: torch.Tensor) -> torch.Tensor | None:
    """Consume a full gradient's maximum only while its retained storage and mutation version still match."""
    if not tensor.is_contiguous() or tensor.is_inference():
        return None
    entry = _precomputed_grad_amax.pop(_grad_amax_key(tensor), None)
    if entry is None or tensor._version != entry.version or entry.tensor._version != entry.version:
        return None
    return entry.amax


def register_precomputed_grad_nvfp4(
    tensor: torch.Tensor, q: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor
) -> None:
    """Retain a full contiguous gradient's swizzled NVFP4 payload until one matching consumer pops it (max 8)."""
    if not tensor.is_contiguous() or tensor.is_inference():
        return
    if tensor.ndim < 1 or tensor.shape[-1] == 0 or tensor.shape[-1] % 16:
        raise ValueError("A precomputed NVFP4 gradient requires a non-empty last dimension divisible by 16.")
    n_cols = tensor.shape[-1]
    n_rows = tensor.numel() // n_cols
    expected_scales = ((n_rows + 127) // 128) * (((n_cols // 16) + 3) // 4) * 512
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    if (
        q.ndim != 2
        or not q.is_contiguous()
        or q.device != tensor.device
        or q.shape != (n_rows, n_cols // 2)
        or (fp4_dtype is not None and q.dtype != fp4_dtype)
        or scales.ndim != 1
        or not scales.is_contiguous()
        or scales.dtype != torch.float8_e4m3fn
        or scales.device != tensor.device
        or scales.numel() != expected_scales
        or global_scale.ndim != 0
        or global_scale.dtype != torch.float32
        or global_scale.device != tensor.device
    ):
        raise ValueError(
            "Precomputed NVFP4 gradient payload must match the gradient device, shape and SWIZZLE_32_4_4 layout."
        )
    key = _grad_amax_key(tensor)
    entry = _PrecomputedGradNVFP4(
        tensor=tensor.detach(),
        q=q.detach(),
        scales=scales.detach(),
        global_scale=global_scale.detach(),
        version=tensor._version,
    )
    _precomputed_grad_nvfp4.pop(key, None)
    _precomputed_grad_nvfp4[key] = entry
    if len(_precomputed_grad_nvfp4) > 8:
        del _precomputed_grad_nvfp4[next(iter(_precomputed_grad_nvfp4))]


def pop_precomputed_grad_nvfp4(
    tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Consume a full gradient's NVFP4 payload only while its retained storage and mutation version still match."""
    if not tensor.is_contiguous() or tensor.is_inference():
        return None
    entry = _precomputed_grad_nvfp4.pop(_grad_amax_key(tensor), None)
    if entry is None or tensor._version != entry.version or entry.tensor._version != entry.version:
        return None
    return entry.q, entry.scales, entry.global_scale


def _triton_jit(*args, **kwargs):
    if _HAS_TRITON:
        return triton.jit(*args, **kwargs)
    return args[0] if (args and callable(args[0]) and not kwargs) else (lambda fn: fn)


def _row_quant_launch_config(n_cols: int) -> tuple[int, bool, int]:
    """``(block_cols, single_pass, num_warps)`` for row-wise FP8 quantization at width ``n_cols``."""
    if n_cols <= _MAX_SINGLE_PASS_COLS:
        n = max(n_cols, 1)
        block = max(triton.next_power_of_2(n) if _HAS_TRITON else (1 << (n - 1).bit_length()), 64)
        return block, True, 4 if block <= 1024 else 8
    return _LOOP_BLOCK_COLS, False, 8


def try_view_2d_row_major(tensor: torch.Tensor) -> torch.Tensor | None:
    """Zero-copy 2D view with ``stride(1) == 1``, or ``None`` if reshaping would allocate a copy."""
    if tensor.ndim == 2 and tensor.stride(1) == 1:
        return tensor
    if tensor.ndim >= 1 and tensor.stride(-1) == 1:
        try:
            return tensor.view(-1, tensor.shape[-1])
        except RuntimeError:
            return None
    return None


def as_2d_row_major(tensor: torch.Tensor) -> torch.Tensor:
    """Return a row-major 2D view of ``tensor``, copying only when reshaping is not zero-copy."""
    view = try_view_2d_row_major(tensor)
    return view if view is not None else tensor.contiguous().reshape(-1, tensor.shape[-1])


_try_view_2d_row_major = try_view_2d_row_major
_as_2d_row_major = as_2d_row_major


@_triton_jit
def max_nan_combine(a, b):
    """Combine maxima without discarding NaNs."""
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


_max_nan_combine = max_nan_combine


@_triton_jit
def to_fp8_nan_preserving(vals):
    """Clamp fp32 values to E4M3 range and cast to ``float8e4nv`` while preserving NaNs."""
    return tl.where(vals == vals, tl.clamp(vals, -_FP8_E4M3_MAX_CE, _FP8_E4M3_MAX_CE), float("nan")).to(tl.float8e4nv)


@_triton_jit
def quantize_fp8_row_values(values_f32):
    """Quantize one register-resident row, with zero in masked lanes, preserving NaNs."""
    amax = tl.reduce(tl.abs(values_f32), axis=0, combine_fn=_max_nan_combine)
    scale = tl.maximum(amax * (1.0 / _FP8_E4M3_MAX_CE), _FP8_SCALE_EPS_CE, propagate_nan=tl.PropagateNan.ALL)
    return to_fp8_nan_preserving(values_f32 * (1.0 / scale)), scale


@_triton_jit
def _load_scaled_f32(x_row, w_scale_ptr, cols, mask, HAS_W_SCALE: tl.constexpr):
    v = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    return v * tl.load(w_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32) if HAS_W_SCALE else v


@_triton_jit
def _rowwise_fp8_quant_impl(
    x_ptr,
    w_scale_ptr,
    out_ptr,
    scale_ptr,
    n_cols,
    stride_x,
    stride_out,
    BLOCK_K: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    HAS_W_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row, out_row = x_ptr + row * stride_x, out_ptr + row * stride_out
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_K)
        mask = cols < n_cols
        vals_in = _load_scaled_f32(x_row, w_scale_ptr, cols, mask, HAS_W_SCALE)
        values_fp8, scale = quantize_fp8_row_values(vals_in)
        tl.store(out_row + cols, values_fp8, mask=mask)
        tl.store(scale_ptr + row, scale)
    else:
        amax_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_K):
            cols = start + tl.arange(0, BLOCK_K)
            v = _load_scaled_f32(x_row, w_scale_ptr, cols, cols < n_cols, HAS_W_SCALE)
            amax_acc = tl.maximum(amax_acc, tl.abs(v), propagate_nan=tl.PropagateNan.ALL)
        amax = tl.reduce(amax_acc, axis=0, combine_fn=_max_nan_combine)
        scale = tl.maximum(amax * (1.0 / _FP8_E4M3_MAX_CE), _FP8_SCALE_EPS_CE, propagate_nan=tl.PropagateNan.ALL)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)
        for start in range(0, n_cols, BLOCK_K):
            cols = start + tl.arange(0, BLOCK_K)
            mask = cols < n_cols
            v = _load_scaled_f32(x_row, w_scale_ptr, cols, mask, HAS_W_SCALE)
            tl.store(out_row + cols, to_fp8_nan_preserving(v * inv_scale), mask=mask)


@_triton_jit
def _quantize_rowwise_fp8_kernel(
    x_ptr, out_ptr, scale_ptr, n_cols, stride_x, stride_out, BLOCK_K: tl.constexpr, SINGLE_PASS: tl.constexpr
):
    _rowwise_fp8_quant_impl(
        x_ptr, x_ptr, out_ptr, scale_ptr, n_cols, stride_x, stride_out, BLOCK_K, SINGLE_PASS, False
    )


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
    _rowwise_fp8_quant_impl(
        dy_ptr, w_scale_ptr, out_ptr, scale_ptr, n_cols, stride_dy, stride_out, BLOCK_N, SINGLE_PASS, True
    )


# Keep default divisibility-by-16 specialization so aligned FP8 shapes share one vectorized ld.global.v4/st.global.v4 binary.
@_triton_jit
def _transpose_fp8_kernel(
    in_ptr, out_ptr, n_rows, n_cols, stride_in, stride_out, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    tile = tl.load(
        in_ptr + rows[:, None] * stride_in + cols[None, :],
        mask=(rows[:, None] < n_rows) & (cols[None, :] < n_cols),
        other=0,
    )
    tl.store(
        out_ptr + cols[:, None] * stride_out + rows[None, :],
        tl.trans(tile),
        mask=(cols[:, None] < n_cols) & (rows[None, :] < n_rows),
    )


@_triton_jit
def _dequant_rowwise_fp8_kernel(w_ptr, scale_ptr, out_ptr, n_cols, stride_w, stride_out, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = cols < n_cols
    scale = tl.load(scale_ptr + row)
    w = tl.load(w_ptr + row * stride_w + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_out + cols, (w * scale).to(out_ptr.dtype.element_ty), mask=mask)


def _device_capability(device: torch.device) -> tuple[int, int]:
    index = torch.cuda.current_device() if device.index is None else device.index
    cap = _capability_cache.get(index)
    if cap is None:
        cap = _capability_cache[index] = torch.cuda.get_device_capability(index)
    return cap


def supports_frozen_fp8_device(device: torch.device) -> bool:
    """True when ``device`` is a CUDA SM90+ GPU supporting row-wise ``torch._scaled_mm``."""
    return device.type == "cuda" and _device_capability(device) >= FP8_MIN_CAPABILITY


def supports_frozen_fp8_bwd_nvfp4(device: torch.device, out_features: int, in_features: int) -> bool:
    """True when ``FrozenFP8Weight`` should cache and run 2-level NVFP4 backward ``dX`` on ``device``."""
    return (
        frozen_fp8_bwd_nvfp4_enabled()
        and out_features > 0
        and in_features > 0
        and out_features % NVFP4_DIM_ALIGNMENT == 0
        and in_features % NVFP4_DIM_ALIGNMENT == 0
        and supports_frozen_nvfp4_device(device)
    )


def _quantize_rowwise_fp8_eager(vals_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    row_scale = (vals_f32.abs().amax(dim=-1, keepdim=True) * (1.0 / FP8_E4M3_MAX)).clamp(min=FP8_SCALE_EPS)
    return (vals_f32 / row_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn), row_scale


def _run_rowwise_fp8_quant(
    x: torch.Tensor,
    w_scale_norm: torch.Tensor | None = None,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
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
    ws = w_scale_norm.contiguous() if w_scale_norm is not None else None
    if _HAS_TRITON and x_2d.is_cuda:
        block, single_pass, num_warps = _row_quant_launch_config(n_cols)
        dims = (n_cols, x_2d.stride(0), fp8.stride(0))
        if ws is None:
            _quantize_rowwise_fp8_kernel[(n_rows,)](
                x_2d, fp8, scale, *dims, BLOCK_K=block, SINGLE_PASS=single_pass, num_warps=num_warps
            )
        else:
            _scale_and_quantize_rowwise_fp8_kernel[(n_rows,)](
                x_2d, ws, fp8, scale, *dims, BLOCK_N=block, SINGLE_PASS=single_pass, num_warps=num_warps
            )
        return fp8, scale
    vals = x_2d.float() if ws is None else (x_2d.float() * ws.float().unsqueeze(0))
    q, row_scale = _quantize_rowwise_fp8_eager(vals)
    if out_fp8 is not None:
        out_fp8.copy_(q)
        q = out_fp8
    if out_scale is not None:
        out_scale.copy_(row_scale)
        row_scale = out_scale
    return q, row_scale


def quantize_rowwise_fp8(
    x: torch.Tensor, *, out_fp8: torch.Tensor | None = None, out_scale: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D ``x [M, K]`` row-wise to ``(float8_e4m3fn [M, K], float32 [M, 1])``."""
    return _run_rowwise_fp8_quant(x, out_fp8=out_fp8, out_scale=out_scale)


def scale_and_quantize_rowwise_fp8(dy: torch.Tensor, w_scale_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``dy * w_scale_norm`` and row-wise quantize ``[M, N]`` to ``(float8_e4m3fn [M, N], float32 [M, 1])``."""
    return _run_rowwise_fp8_quant(dy, w_scale_norm)


def transpose_fp8_col_major(w_fp8: torch.Tensor) -> torch.Tensor:
    """Return a column-major ``[N, K]`` view (``stride == (1, N)``) of row-major ``w_fp8 [N, K]`` for ``_scaled_mm``."""
    n_rows, n_cols = w_fp8.shape
    if n_rows == 0 or n_cols == 0 or not (_HAS_TRITON and w_fp8.is_cuda):
        return w_fp8.t().contiguous().t()
    w_in = w_fp8.contiguous().view(torch.uint8)
    w_t = torch.empty((n_cols, n_rows), device=w_fp8.device, dtype=torch.uint8)
    grid = (triton.cdiv(n_rows, _TRANSPOSE_BLOCK), triton.cdiv(n_cols, _TRANSPOSE_BLOCK))
    dims = (n_rows, n_cols, w_in.stride(0), w_t.stride(0))
    _transpose_fp8_kernel[grid](w_in, w_t, *dims, BLOCK_M=_TRANSPOSE_BLOCK, BLOCK_N=_TRANSPOSE_BLOCK, num_warps=8)
    return w_t.view(torch.float8_e4m3fn).t()


def dequantize_rowwise_fp8(w_fp8: torch.Tensor, w_scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Dequantize row-wise FP8 ``w_fp8 [N, K]`` with ``w_scale [N]`` into ``out_dtype``."""
    w_2d = _as_2d_row_major(w_fp8)
    n_rows, n_cols = w_2d.shape
    out = torch.empty((n_rows, n_cols), device=w_2d.device, dtype=out_dtype)
    if n_rows == 0 or n_cols == 0:
        return out
    scales_1d = w_scale.reshape(-1).contiguous()
    if _HAS_TRITON and w_2d.is_cuda:
        _dequant_rowwise_fp8_kernel[(n_rows, triton.cdiv(n_cols, _DEQUANT_BLOCK_K))](
            w_2d, scales_1d, out, n_cols, w_2d.stride(0), out.stride(0), BLOCK_K=_DEQUANT_BLOCK_K, num_warps=4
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
    w_nvfp4_bwd_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None = field(
        default=None, repr=False, compare=False
    )
    nvfp4_bwd_global_scale: torch.Tensor | None = field(default=None, repr=False, compare=False)
    dgu_amax_ema: torch.Tensor | None = field(default=None, repr=False, compare=False)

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
    def has_bwd_cache(self) -> bool:
        return self.w_col_cache is not None or self.w_nvfp4_bwd_cache is not None

    @property
    def uses_nvfp4_bwd_cache(self) -> bool:
        return supports_frozen_fp8_bwd_nvfp4(self.device, self.out_features, self.in_features)

    @property
    def col_cache_bytes(self) -> int:
        """Extra bytes needed to materialize the backward weight cache (0 if already cached)."""
        if self.has_bwd_cache:
            return 0
        if self.uses_nvfp4_bwd_cache:
            return nvfp4_quantized_nbytes(self.in_features, self.out_features)
        return self.w_fp8.numel() * self.w_fp8.element_size()

    @property
    def nbytes(self) -> int:
        total = sum(
            t.numel() * t.element_size() for t in (self.w_fp8, self.w_scale, self.w_scale_norm, self.s_median_1xK)
        )
        if self.w_col_cache is not None:
            total += self.w_col_cache.numel() * self.w_col_cache.element_size()
        if self.w_nvfp4_bwd_cache is not None:
            total += sum(t.numel() * t.element_size() for t in self.w_nvfp4_bwd_cache[:3])
        return total

    def nvfp4_bwd_global_scale_for(self, *, hadamard: bool) -> torch.Tensor | None:
        """Return the precomputed NVFP4 backward global scale for ``hadamard`` without host sync."""
        if self.nvfp4_bwd_global_scale is None:
            return None
        if not hadamard:
            return self.nvfp4_bwd_global_scale
        return nvfp4_bwd_global_scale_from_fp8_scale(self.w_scale, hadamard=True)

    def cache_col_major(self) -> int:
        """Materialize and cache the backward weight once (NVFP4 on Blackwell when enabled, else col-major FP8);
        returns extra bytes allocated."""
        if self.has_bwd_cache:
            return 0
        if self.uses_nvfp4_bwd_cache:
            hadamard = frozen_nvfp4_hadamard_enabled()
            w_bwd, scale_bwd, global_scale_bwd = quantize_bwd_from_fp8(
                self.w_fp8,
                self.w_scale,
                out_dtype=self.orig_dtype,
                hadamard=hadamard,
                global_scale=self.nvfp4_bwd_global_scale_for(hadamard=hadamard),
            )
            self.w_nvfp4_bwd_cache = (w_bwd, scale_bwd, global_scale_bwd.clone(), hadamard)
            return sum(t.numel() * t.element_size() for t in self.w_nvfp4_bwd_cache[:3])
        self.w_col_cache = transpose_fp8_col_major(self.w_fp8)
        return self.w_col_cache.numel() * self.w_col_cache.element_size()

    def clear_col_major_cache(self) -> None:
        """Release any cached backward weight (FP8 col-major transpose or NVFP4 backward cache)."""
        self.w_col_cache = None
        self.w_nvfp4_bwd_cache = None
        self.dgu_amax_ema = None

    @classmethod
    def from_quantized(cls, w_fp8: torch.Tensor, w_scale: torch.Tensor, *, orig_dtype: torch.dtype) -> FrozenFP8Weight:
        """Build from already-quantized contiguous ``w_fp8 [N, K]`` and ``w_scale [N]`` with zero host sync."""
        w_fp8_c, w_scale_1d = w_fp8.contiguous(), w_scale.reshape(-1).to(dtype=torch.float32).contiguous()
        if w_scale_1d.numel() > 0:
            s_med = w_scale_1d.median().clamp(min=FP8_SCALE_EPS)
            w_scale_norm, s_med_1xk = (w_scale_1d / s_med).contiguous(), s_med.expand(1, w_fp8_c.shape[1]).contiguous()
            nvfp4_gs = nvfp4_bwd_global_scale_from_fp8_scale(w_scale_1d, hadamard=False)
        else:
            w_scale_norm = torch.empty_like(w_scale_1d)
            s_med_1xk = torch.ones((1, w_fp8_c.shape[1]), device=w_fp8_c.device, dtype=torch.float32)
            nvfp4_gs = None
        return cls(w_fp8_c, w_scale_1d, w_scale_norm, s_med_1xk, orig_dtype, nvfp4_bwd_global_scale=nvfp4_gs)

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
        total_out, in_features = sum(int(w.shape[0]) for w in weights), int(first.shape[1])
        w_fp8 = torch.empty((total_out, in_features), device=first.device, dtype=torch.float8_e4m3fn)
        w_scale = torch.empty((total_out, 1), device=first.device, dtype=torch.float32)
        offset = 0
        for weight in weights:
            out_f = int(weight.shape[0])
            quantize_rowwise_fp8(
                weight, out_fp8=w_fp8.narrow(0, offset, out_f), out_scale=w_scale.narrow(0, offset, out_f)
            )
            offset += out_f
        return cls.from_quantized(w_fp8, w_scale, orig_dtype=first.dtype)

    def dequantize(
        self, start: int = 0, length: int | None = None, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """Materialize ``[start : start + length, K]`` in ``out_dtype`` (defaults to ``orig_dtype``)."""
        rows = self.out_features - start if length is None else length
        return dequantize_rowwise_fp8(
            self.w_fp8.narrow(0, start, rows),
            self.w_scale.narrow(0, start, rows),
            self.orig_dtype if out_dtype is None else out_dtype,
        )


def _scaled_mm_rowwise(
    mat_a: torch.Tensor, mat_b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    # PyTorch 2.11's SM100+/SM120 row-wise cuBLASLt kernel only produces accurate results for out_dtype=bfloat16.
    mm_out_dtype = (
        torch.bfloat16 if (out_dtype == torch.float16 and _device_capability(mat_a.device) >= (10, 0)) else out_dtype
    )
    out = torch._scaled_mm(mat_a, mat_b, scale_a=scale_a, scale_b=scale_b, out_dtype=mm_out_dtype, use_fast_accum=True)
    return out if mm_out_dtype == out_dtype else out.to(out_dtype)


def _validate_prequant_fp8(
    x_2d: torch.Tensor, fp8_weight: FrozenFP8Weight, prequant_fp8: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """Validate producer FP8 shapes, dtypes and CUDA layouts without normalizing or copying tensors."""
    if not isinstance(prequant_fp8, tuple) or len(prequant_fp8) != 2:
        raise ValueError("prequant_fp8 must be an (FP8 activation, FP32 row scale) tuple.")
    x_fp8, scale_x = prequant_fp8
    if (
        not isinstance(fp8_weight, FrozenFP8Weight)
        or not x_2d.is_cuda
        or x_2d.ndim != 2
        or x_2d.dtype not in FP8_SUPPORTED_DTYPES
        or not _is_plain_tensor(x_2d)
        or fp8_weight.device != x_2d.device
        or x_2d.shape[1] != fp8_weight.in_features
        or not isinstance(x_fp8, torch.Tensor)
        or not isinstance(scale_x, torch.Tensor)
        or not _is_plain_tensor(x_fp8)
        or not _is_plain_tensor(scale_x)
        or x_fp8.device != x_2d.device
        or scale_x.device != x_2d.device
        or x_fp8.dtype != torch.float8_e4m3fn
        or scale_x.dtype != torch.float32
        or x_fp8.shape != x_2d.shape
        or scale_x.shape != (x_2d.shape[0], 1)
        or x_fp8.stride(1) != 1
        or x_fp8.stride(0) < x_2d.shape[1]
        or not scale_x.is_contiguous()
    ):
        raise ValueError(
            "prequant_fp8 requires a matching CUDA FrozenFP8Weight, row-major float8_e4m3fn [M, K] activation "
            "and contiguous float32 [M, 1] scale on the input device."
        )


def fp8_rowwise_forward(
    x_2d: torch.Tensor,
    fp8_weight: FrozenFP8Weight,
    prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute ``x_2d @ W^T``, optionally consuming a CUDA producer's forward-only row-wise FP8 activation."""
    if prequant_fp8 is None:
        x_fp8, scale_x = quantize_rowwise_fp8(x_2d)
    else:
        _validate_prequant_fp8(x_2d, fp8_weight, prequant_fp8)
        x_fp8, scale_x = prequant_fp8
        if x_2d.shape[0] == 0:
            return x_2d.new_empty((0, fp8_weight.out_features))
    w_t = fp8_weight.w_fp8.t()
    scale_b = fp8_weight.w_scale.view(1, fp8_weight.out_features)
    if x_fp8.is_cuda:
        return _scaled_mm_rowwise(x_fp8, w_t, scale_x, scale_b, x_2d.dtype)
    return ((x_fp8.float() @ w_t.float()) * scale_x * scale_b).to(x_2d.dtype)


def fp8_rowwise_backward_dx(
    grad_2d: torch.Tensor,
    fp8_weight: FrozenFP8Weight,
    bwd_mode: FrozenFP8BaseMode,
    *,
    amax: torch.Tensor | None = None,
    prequant_nvfp4: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute ``grad_2d @ W`` under ``fp8_bwd`` (cached/streaming NVFP4 on Blackwell or adjoint row-scale FP8) or
    ``bf16_bwd`` (on-the-fly dequant)."""
    if bwd_mode == "fp8_bwd":
        if fp8_weight.w_nvfp4_bwd_cache is not None:
            w_bwd, scale_bwd, global_scale_bwd, hadamard = fp8_weight.w_nvfp4_bwd_cache
            if prequant_nvfp4 is not None and not hadamard:
                return nvfp4_mm_prequant(*prequant_nvfp4, w_bwd, scale_bwd, global_scale_bwd, grad_2d.dtype)
            return nvfp4_mm(grad_2d, w_bwd, scale_bwd, global_scale_bwd, hadamard=hadamard, amax=amax)
        if (
            fp8_weight.w_col_cache is None
            and fp8_weight.uses_nvfp4_bwd_cache
            and frozen_fp8_bwd_nvfp4_streaming_enabled()
        ):
            hadamard = frozen_nvfp4_hadamard_enabled()
            w_bwd, scale_bwd, global_scale_bwd = quantize_bwd_from_fp8(
                fp8_weight.w_fp8,
                fp8_weight.w_scale,
                out_dtype=fp8_weight.orig_dtype,
                hadamard=hadamard,
                global_scale=fp8_weight.nvfp4_bwd_global_scale_for(hadamard=hadamard),
            )
            if prequant_nvfp4 is not None and not hadamard:
                return nvfp4_mm_prequant(*prequant_nvfp4, w_bwd, scale_bwd, global_scale_bwd, grad_2d.dtype)
            return nvfp4_mm(grad_2d, w_bwd, scale_bwd, global_scale_bwd, hadamard=hadamard, amax=amax)
        dy_fp8, scale_dy = scale_and_quantize_rowwise_fp8(grad_2d, fp8_weight.w_scale_norm)
        w_col = (
            fp8_weight.w_col_cache if fp8_weight.w_col_cache is not None else transpose_fp8_col_major(fp8_weight.w_fp8)
        )
        if dy_fp8.is_cuda:
            return _scaled_mm_rowwise(dy_fp8, w_col, scale_dy, fp8_weight.s_median_1xK, grad_2d.dtype)
        return ((dy_fp8.float() @ w_col.float()) * scale_dy * fp8_weight.s_median_1xK).to(grad_2d.dtype)
    if bwd_mode == "bf16_bwd":
        return torch.matmul(
            grad_2d, dequantize_rowwise_fp8(fp8_weight.w_fp8, fp8_weight.w_scale, out_dtype=grad_2d.dtype)
        )
    raise ValueError(f"fp8_rowwise_backward_dx expected 'fp8_bwd' or 'bf16_bwd', got {bwd_mode!r}")


def base_forward_2d(
    x_2d: torch.Tensor,
    base_w: torch.Tensor | FrozenFP8Weight | FrozenNVFP4Weight,
    prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute the frozen base projection ``x_2d @ W^T`` for dense, FP8, or NVFP4 weights."""
    if isinstance(base_w, FrozenFP8Weight):
        if x_2d.shape[0] == 0 and prequant_fp8 is None:
            return x_2d.new_empty((0, base_w.out_features))
        return fp8_rowwise_forward(x_2d, base_w, prequant_fp8=prequant_fp8)
    if prequant_fp8 is not None:
        raise ValueError("prequant_fp8 requires a FrozenFP8Weight consumer.")
    if isinstance(base_w, torch.Tensor):
        return F.linear(x_2d, base_w)
    if x_2d.shape[0] == 0:
        return x_2d.new_empty((0, base_w.out_features))
    return base_w.forward(x_2d)


def base_backward_dx_2d(
    grad_2d: torch.Tensor,
    base_w: torch.Tensor | FrozenFP8Weight | FrozenNVFP4Weight,
    bwd_mode,
    *,
    amax: torch.Tensor | None = None,
    prequant_nvfp4: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute the frozen base input gradient ``grad_2d @ W`` for dense, FP8, or NVFP4 weights."""
    if isinstance(base_w, torch.Tensor):
        return torch.matmul(grad_2d, base_w)
    if not isinstance(base_w, FrozenFP8Weight):
        return base_w.backward_dx(grad_2d)
    assert bwd_mode is not None
    return (
        grad_2d.new_empty((0, base_w.in_features))
        if grad_2d.shape[0] == 0
        else fp8_rowwise_backward_dx(grad_2d, base_w, bwd_mode, amax=amax, prequant_nvfp4=prequant_nvfp4)
    )


_base_forward_2d = base_forward_2d
_base_backward_dx_2d = base_backward_dx_2d


def _ok_src_tensor(
    t: object, device: torch.device, *, dtypes: tuple[torch.dtype, ...] = _LORA_SUPPORTED_DTYPES
) -> bool:
    return isinstance(t, torch.Tensor) and _is_plain_tensor(t) and t.device == device and t.dtype in dtypes


def prepare_x_source_for_save(
    x_2d: torch.Tensor, x_source: tuple | None, use_triton: bool
) -> tuple[int, tuple[torch.Tensor, ...]]:
    """Validate optional ``x_source`` for zero-extra-VRAM activation pruning; returns ``(X_SRC_IDENTITY, ())`` on any
    unsupported shape/dtype/stride so callers safely fall back to saving ``x_2d``."""
    m, k = x_2d.shape
    if x_source is None or not use_triton or not isinstance(x_source, tuple) or len(x_source) < 2 or m == 0 or k == 0:
        return X_SRC_IDENTITY, ()
    device, kind = x_2d.device, x_source[0]

    def _ok_2d(t: object, shape: tuple[int, int]) -> torch.Tensor | None:
        if _ok_src_tensor(t, device) and (v := _try_view_2d_row_major(t)) is not None and v.shape == shape:
            return v
        return None

    if kind == X_SRC_CENTERED_RMSNORM and len(x_source) == 4:
        _, h, w, rstd = x_source
        h_2d = _ok_2d(h, (m, k))
        if (
            h_2d is not None
            and _ok_src_tensor(w, device)
            and _ok_src_tensor(rstd, device, dtypes=(torch.float32,))
            and w.shape == (k,)
            and w.is_contiguous()
            and rstd.is_contiguous()
            and rstd.numel() == m
        ):
            return X_SRC_CENTERED_RMSNORM, (h_2d, w, rstd.view(m))
    elif kind == X_SRC_PACKED_SILU_MUL and len(x_source) == 2:
        if (gu_2d := _ok_2d(x_source[1], (m, 2 * k))) is not None:
            return X_SRC_PACKED_SILU_MUL, (gu_2d,)
    elif kind == X_SRC_PACKED_SILU_MUL_FP8 and len(x_source) == 3:
        _, gu, scales = x_source
        if (
            _ok_src_tensor(gu, device, dtypes=(torch.float8_e4m3fn,))
            and gu.is_cuda
            and gu.shape == (m, 2 * k)
            and gu.stride(1) == 1
            and _ok_src_tensor(scales, device, dtypes=(torch.float32,))
            and scales.is_cuda
            and scales.shape == (m, 2)
            and scales.is_contiguous()
        ):
            return X_SRC_PACKED_SILU_MUL_FP8, (gu, scales)
    elif kind == X_SRC_SIGMOID_MUL and len(x_source) == 3:
        a_2d, g_2d = _ok_2d(x_source[1], (m, k)), _ok_2d(x_source[2], (m, k))
        if a_2d is not None and g_2d is not None:
            return X_SRC_SIGMOID_MUL, (a_2d, g_2d)
    return X_SRC_IDENTITY, ()


_prepare_x_source_for_save = prepare_x_source_for_save


def _save_if(saved: list[torch.Tensor], cond: bool, t: torch.Tensor) -> int | None:
    if not cond:
        return None
    saved.append(t)
    return len(saved) - 1


def _addmm_slice(out_2d: torch.Tensor, offset: int, length: int, scaling: float, a_2d: torch.Tensor, wb: torch.Tensor):
    if out_2d.shape[0] > 0 and length > 0 and a_2d.shape[1] > 0:
        sl = out_2d.narrow(1, offset, length)
        torch.addmm(sl, a_2d, wb.t(), beta=1.0, alpha=scaling, out=sl)


def scaled_mm_2d(mat1: torch.Tensor, mat2: torch.Tensor, scaling: float) -> torch.Tensor:
    """Compute ``(mat1 @ mat2) * scaling``, fusing ``scaling`` into ``torch.addmm``'s GEMM epilogue."""
    m, k = mat1.shape
    n = mat2.shape[1]
    if m == 0 or k == 0 or n == 0 or scaling == 0.0:
        return mat1.new_zeros((m, n))
    if scaling == 1.0:
        return torch.mm(mat1, mat2)
    out = torch.empty((m, n), device=mat1.device, dtype=mat1.dtype)
    return torch.addmm(out, mat1, mat2, beta=0.0, alpha=scaling, out=out)


_scaled_mm_2d = scaled_mm_2d


def _out_features(base_w: torch.Tensor | FrozenFP8Weight | FrozenNVFP4Weight) -> int:
    return base_w.shape[0] if isinstance(base_w, torch.Tensor) else base_w.out_features


def lora_linear_forward(
    ctx,
    x: torch.Tensor,
    base_w: torch.Tensor | FrozenFP8Weight | FrozenNVFP4Weight,
    bwd_mode,
    lora_specs,
    lora_pairs,
    prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply a frozen base and precomputed LoRA branches, saving only tensors needed by their backward."""
    x_shape = x.shape
    out_2d = _base_forward_2d(x.reshape(-1, x_shape[-1]), base_w, prequant_fp8=prequant_fp8)
    saved: list[torch.Tensor] = [base_w] if isinstance(base_w, torch.Tensor) else []
    save_meta, a_shapes = [], []
    for idx, (offset, length, scaling) in enumerate(lora_specs):
        a_i, wb_i = lora_pairs[2 * idx], lora_pairs[2 * idx + 1]
        a_shapes.append(a_i.shape)
        a_2d = a_i.reshape(-1, a_i.shape[-1])
        _addmm_slice(out_2d, offset, length, scaling, a_2d, wb_i)
        save_meta.append(
            (
                offset,
                length,
                scaling,
                _save_if(saved, a_i.requires_grad, wb_i),
                _save_if(saved, wb_i.requires_grad, a_2d),
            )
        )
    ctx.save_for_backward(*saved)
    ctx.quantized_weight = None if isinstance(base_w, torch.Tensor) else base_w
    ctx.bwd_mode, ctx.x_shape, ctx.save_meta, ctx.a_shapes = bwd_mode, x_shape, save_meta, tuple(a_shapes)
    return out_2d.view(*x_shape[:-1], _out_features(base_w))


def lora_linear_backward(ctx, grad_out: torch.Tensor, lora_arg_offset: int):
    """Differentiate the saved LoRA branches and dispatch the frozen base input gradient."""
    amax = pop_precomputed_grad_amax(grad_out)
    prequant_nvfp4 = pop_precomputed_grad_nvfp4(grad_out)
    saved = ctx.saved_tensors
    base_w = ctx.quantized_weight if ctx.quantized_weight is not None else saved[0]
    grad_2d = grad_out.reshape(-1, _out_features(base_w))
    lora_grads: list[torch.Tensor | None] = []
    # Consume grad_2d in LoRA dA/dWB first while grad_2d is hot in L2 before base dX streams frozen weights.
    for idx, (offset, length, scaling, wb_idx, a_idx) in enumerate(ctx.save_meta):
        need_da, need_dwb = (
            ctx.needs_input_grad[lora_arg_offset + 2 * idx],
            ctx.needs_input_grad[lora_arg_offset + 2 * idx + 1],
        )
        g_slice = grad_2d.narrow(1, offset, length) if (need_da or need_dwb) else None
        da = dwb = None
        if need_da:
            assert wb_idx is not None and g_slice is not None
            da = _scaled_mm_2d(g_slice, saved[wb_idx], scaling).view(ctx.a_shapes[idx])
        if need_dwb:
            assert a_idx is not None and g_slice is not None
            dwb = _scaled_mm_2d(g_slice.t(), saved[a_idx], scaling)
        lora_grads.extend((da, dwb))
    dx = (
        _base_backward_dx_2d(grad_2d, base_w, ctx.bwd_mode, amax=amax, prequant_nvfp4=prequant_nvfp4).view(ctx.x_shape)
        if ctx.needs_input_grad[0]
        else None
    )
    return dx, lora_grads


def fused_lora_linear_forward(
    ctx,
    x: torch.Tensor,
    base_w: torch.Tensor | FrozenFP8Weight | FrozenNVFP4Weight,
    bwd_mode,
    lora_specs,
    dropout_p: float,
    rest,
    lora_arg_offset: int,
    prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply a frozen base with fused LoRA dropout and optional activation reconstruction for backward."""
    n_b = len(lora_specs)
    has_x_src = len(rest) == 2 * n_b + 1 and (rest[-1] is None or isinstance(rest[-1], tuple))
    lora_weights, x_source = (rest[:-1], rest[-1]) if has_x_src else (rest, None)
    if len(lora_weights) != 2 * n_b:
        raise ValueError(f"Expected {2 * n_b} LoRA weight tensors for {n_b} slices, got {len(lora_weights)}")

    x_shape, x_2d = x.shape, _as_2d_row_major(x)
    out_2d = _base_forward_2d(x_2d, base_w, prequant_fp8=prequant_fp8)
    saved: list[torch.Tensor] = [base_w] if isinstance(base_w, torch.Tensor) else []
    eff_p, x_idx = float(dropout_p), None
    x_src_kind, x_src_indices, save_meta, seeds, use_triton = X_SRC_IDENTITY, (), [], (), False
    if n_b > 0:
        dt = x_2d.dtype
        orig_was, orig_wbs = tuple(lora_weights[0::2]), tuple(lora_weights[1::2])
        w_a_list = tuple(_as_2d_row_major(w if w.dtype == dt else w.to(dt)) for w in orig_was)
        w_b_list = tuple(w if w.dtype == dt else w.to(dt) for w in orig_wbs)
        use_triton = supports_fused_lora_dropout_linear(x_2d, w_a_list, eff_p)
        if eff_p == 0.0:
            seeds, h_a_list = (0,) * n_b, tuple(torch.mm(x_2d, w_a.t()) for w_a in w_a_list)
        elif use_triton:
            seeds = sample_lora_dropout_seeds(n_b)
            h_a_list = fused_dropout_lora_a_fwd(x_2d, w_a_list, eff_p, seeds)
        else:
            raise ValueError(f"Fused LoRA dropout (p={eff_p}) requires CUDA (or TRITON_INTERPRET=1) inputs.")
        for (offset, length, scaling), h_a_i, wb_i in zip(lora_specs, h_a_list, w_b_list, strict=True):
            _addmm_slice(out_2d, offset, length, scaling, h_a_i, wb_i)

        need_dx = ctx.needs_input_grad[0]
        needs_wa = tuple(ctx.needs_input_grad[lora_arg_offset + 2 * i] for i in range(n_b))
        needs_wb = tuple(ctx.needs_input_grad[lora_arg_offset + 2 * i + 1] for i in range(n_b))
        if any(needs_wa):
            x_src_kind, x_src_tensors = _prepare_x_source_for_save(x_2d, x_source, use_triton)
            if x_src_kind != X_SRC_IDENTITY:
                x_src_indices = tuple(range(len(saved), len(saved) + len(x_src_tensors)))
                saved.extend(x_src_tensors)
            else:
                x_idx = _save_if(saved, True, x_2d)

        save_meta = [
            (
                off,
                ln,
                sc,
                _save_if(saved, need_dx, wa_i),
                _save_if(saved, need_dx or n_wa, wb_i),
                _save_if(saved, n_wb, h_a_i),
                o_wa.dtype,
                o_wb.dtype,
            )
            for (off, ln, sc), h_a_i, o_wa, wa_i, o_wb, wb_i, n_wa, n_wb in zip(
                lora_specs, h_a_list, orig_was, w_a_list, orig_wbs, w_b_list, needs_wa, needs_wb, strict=True
            )
        ]

    ctx.save_for_backward(*saved)
    ctx.quantized_weight = None if isinstance(base_w, torch.Tensor) else base_w
    ctx.bwd_mode, ctx.x_shape, ctx.has_x_source_arg, ctx.dropout_p = bwd_mode, x_shape, has_x_src, eff_p
    ctx.x_idx, ctx.x_src_kind, ctx.x_src_indices = x_idx, x_src_kind, x_src_indices
    ctx.save_meta, ctx.seeds, ctx.use_triton = save_meta, seeds, use_triton
    return out_2d.view(*x_shape[:-1], _out_features(base_w))


def fused_lora_linear_backward(ctx, grad_out: torch.Tensor, lora_arg_offset: int):
    """Replay LoRA dropout while accumulating its input gradient onto the frozen base input gradient."""
    amax = pop_precomputed_grad_amax(grad_out)
    prequant_nvfp4 = pop_precomputed_grad_nvfp4(grad_out)
    saved = ctx.saved_tensors
    base_w = ctx.quantized_weight if ctx.quantized_weight is not None else saved[0]
    grad_2d = _as_2d_row_major(grad_out)
    need_dx = ctx.needs_input_grad[0]
    lora_grads: list[torch.Tensor | None] = [None] * (2 * len(ctx.save_meta))
    dwa_items: list[tuple[int, torch.Tensor, int, float, torch.dtype]] = []
    dx_items: list[tuple[torch.Tensor, torch.Tensor, int, float]] = []

    # Consume grad_2d in LoRA dHA/dWB first while grad_2d is hot in L2 before base dX streams frozen weights.
    for idx, (offset, length, scaling, wa_idx, wb_idx, ha_idx, wa_dtype, wb_dtype) in enumerate(ctx.save_meta):
        need_wa = ctx.needs_input_grad[lora_arg_offset + 2 * idx]
        need_wb = ctx.needs_input_grad[lora_arg_offset + 2 * idx + 1]
        g_slice = grad_2d.narrow(1, offset, length) if (need_dx or need_wa or need_wb) else None
        if need_dx or need_wa:
            assert wb_idx is not None and g_slice is not None
            d_ha_i = torch.matmul(g_slice, saved[wb_idx])
            if need_wa:
                dwa_items.append((idx, d_ha_i, ctx.seeds[idx], scaling, wa_dtype))
            if need_dx:
                assert wa_idx is not None
                dx_items.append((d_ha_i, saved[wa_idx], ctx.seeds[idx], scaling))
        if need_wb:
            assert ha_idx is not None and g_slice is not None
            dwb_i = _scaled_mm_2d(g_slice.t(), saved[ha_idx], scaling)
            lora_grads[2 * idx + 1] = dwb_i if dwb_i.dtype == wb_dtype else dwb_i.to(wb_dtype)

    dx_base = (
        _base_backward_dx_2d(grad_2d, base_w, ctx.bwd_mode, amax=amax, prequant_nvfp4=prequant_nvfp4)
        if need_dx
        else None
    )
    if dx_base is not None and dx_items:
        dx_dhas, dx_was, dx_seeds, dx_scalings = zip(*dx_items, strict=True)
        if ctx.use_triton and (ctx.dropout_p > 0.0 or len(dx_dhas) > 1):
            if dx_base.stride(1) != 1:
                dx_base = dx_base.contiguous()
            fused_add_dropout_lora_a_dx_(dx_base, dx_dhas, dx_was, ctx.dropout_p, dx_seeds, scalings=dx_scalings)
        else:
            for d_ha_i, wa_i, s in zip(dx_dhas, dx_was, dx_scalings, strict=True):
                if dx_base.shape[0] > 0 and d_ha_i.shape[1] > 0 and dx_base.shape[1] > 0:
                    torch.addmm(dx_base, d_ha_i, wa_i, beta=1.0, alpha=s, out=dx_base)

    if dwa_items:
        dwa_indices, dwa_dhas, dwa_seeds, dwa_scalings, dwa_dtypes = zip(*dwa_items, strict=True)
        if ctx.x_src_kind != X_SRC_IDENTITY:
            x_src = (ctx.x_src_kind, *(saved[i] for i in ctx.x_src_indices))
            computed_dwa = fused_dropout_lora_a_dwa(
                None, dwa_dhas, ctx.dropout_p, dwa_seeds, scalings=dwa_scalings, x_source=x_src
            )
        else:
            assert ctx.x_idx is not None
            x_2d = saved[ctx.x_idx]
            computed_dwa = (
                fused_dropout_lora_a_dwa(x_2d, dwa_dhas, ctx.dropout_p, dwa_seeds, scalings=dwa_scalings)
                if (ctx.dropout_p > 0.0 and ctx.use_triton)
                else tuple(_scaled_mm_2d(d_ha.t(), x_2d, s) for d_ha, s in zip(dwa_dhas, dwa_scalings, strict=True))
            )
        for idx, grad_wa, wa_dtype in zip(dwa_indices, computed_dwa, dwa_dtypes, strict=True):
            lora_grads[2 * idx] = grad_wa if grad_wa.dtype == wa_dtype else grad_wa.to(wa_dtype)

    dx = dx_base.view(ctx.x_shape) if dx_base is not None else None
    return dx, (*lora_grads, None) if ctx.has_x_source_arg else tuple(lora_grads)


class PackedLinearWithLoRA(torch.autograd.Function):
    """Fused frozen-base ``F.linear(x, packed_w)`` plus zero-allocation ``addmm`` LoRA updates into output slices."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, packed_w: torch.Tensor, lora_specs, *lora_pairs: torch.Tensor) -> torch.Tensor:
        return lora_linear_forward(ctx, x, packed_w, None, lora_specs, lora_pairs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        dx, lora_grads = lora_linear_backward(ctx, grad_out, lora_arg_offset=3)
        return dx, None, None, *lora_grads


class FrozenFP8LinearWithLoRA(torch.autograd.Function):
    """Row-wise FP8 base plus LoRA; ``apply`` accepts a final forward-only ``prequant_fp8`` tuple."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, fp8_weight: FrozenFP8Weight, bwd_mode, lora_specs, *lora_pairs: torch.Tensor):
        ctx.has_prequant_arg = len(lora_pairs) == 2 * len(lora_specs) + 1
        prequant_fp8 = None
        if ctx.has_prequant_arg:
            lora_pairs, prequant_fp8 = lora_pairs[:-1], lora_pairs[-1]
        if len(lora_pairs) != 2 * len(lora_specs):
            raise ValueError(f"Expected {2 * len(lora_specs)} LoRA tensors, got {len(lora_pairs)}")
        return lora_linear_forward(ctx, x, fp8_weight, bwd_mode, lora_specs, lora_pairs, prequant_fp8=prequant_fp8)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dx, lora_grads = lora_linear_backward(ctx, grad_out, lora_arg_offset=4)
        return dx, None, None, None, *lora_grads, *((None,) if ctx.has_prequant_arg else ())


class PackedLinearWithFusedLoRA(torch.autograd.Function):
    """Fused frozen-base ``F.linear(x, packed_w)`` plus stateless Philox LoRA ``dropout + lora_A`` and zero-allocation
    ``addmm`` LoRA-B updates."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, packed_w: torch.Tensor, lora_specs, dropout_p: float, *rest) -> torch.Tensor:
        return fused_lora_linear_forward(ctx, x, packed_w, None, lora_specs, dropout_p, rest, lora_arg_offset=4)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dx, tail = fused_lora_linear_backward(ctx, grad_out, lora_arg_offset=4)
        return dx, None, None, None, *tail


class FrozenFP8LinearWithFusedLoRA(torch.autograd.Function):
    """Row-wise FP8 base plus fused LoRA; optional ``x_source`` and ``prequant_fp8`` are final ``apply`` arguments."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, fp8_weight: FrozenFP8Weight, bwd_mode, lora_specs, dropout_p: float, *rest):
        n_weights = 2 * len(lora_specs)
        ctx.has_prequant_arg = len(rest) == n_weights + 2 or (
            len(rest) == n_weights + 1
            and isinstance(rest[-1], tuple)
            and len(rest[-1]) > 0
            and isinstance(rest[-1][0], torch.Tensor)
        )
        prequant_fp8 = None
        if ctx.has_prequant_arg:
            rest, prequant_fp8 = rest[:-1], rest[-1]
        return fused_lora_linear_forward(
            ctx, x, fp8_weight, bwd_mode, lora_specs, dropout_p, rest, lora_arg_offset=5, prequant_fp8=prequant_fp8
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dx, tail = fused_lora_linear_backward(ctx, grad_out, lora_arg_offset=5)
        return dx, None, None, None, None, *tail, *((None,) if ctx.has_prequant_arg else ())


class FrozenNVFP4LinearWithLoRA(torch.autograd.Function):
    """Frozen NVFP4 GEMM plus full-precision LoRA updates in packed output slices."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: FrozenNVFP4Weight, lora_specs, *lora_pairs):
        return lora_linear_forward(ctx, x, weight, None, lora_specs, lora_pairs)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dx, grads = lora_linear_backward(ctx, grad_out, lora_arg_offset=3)
        return dx, None, None, *grads


class FrozenNVFP4LinearWithFusedLoRA(torch.autograd.Function):
    """Frozen NVFP4 GEMM with Philox-8x LoRA dropout and optional reconstructed backward activations."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: FrozenNVFP4Weight, lora_specs, dropout_p: float, *rest):
        return fused_lora_linear_forward(ctx, x, weight, None, lora_specs, dropout_p, rest, lora_arg_offset=4)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dx, tail = fused_lora_linear_backward(ctx, grad_out, lora_arg_offset=4)
        return dx, None, None, None, *tail


def warm_frozen_fp8_kernels(model: nn.Module) -> None:
    """Pre-compile frozen row-wise FP8 Triton kernels for ``model``'s CUDA device and linear widths. Rank-local."""
    mode = frozen_fp8_base_mode()
    if mode == "off" and frozen_nvfp4_base_mode() != "off":
        mode = "fp8_bwd"
    if mode == "off" or not _HAS_TRITON or not torch.cuda.is_available():
        return

    def _ok(m: object) -> bool:
        return (
            type(m) is nn.Linear
            and m.bias is None
            and m.weight.is_cuda
            and m.weight.dtype in FP8_SUPPORTED_DTYPES
            and type(m.weight.data) is torch.Tensor
        )

    device = dtype = None
    widths: set[int] = {_MAX_SINGLE_PASS_COLS + FP8_DIM_ALIGNMENT}
    for module in model.modules():
        if _ok(module):
            if device is None:
                device, dtype = module.weight.device, module.weight.dtype
            widths.update(d for d in (module.in_features, module.out_features) if d % FP8_DIM_ALIGNMENT == 0)
        sib: dict[int, int] = {}
        for child in module.children():
            if _ok(base := getattr(child, "base_layer", child)):
                sib[base.in_features] = sib.get(base.in_features, 0) + base.out_features
        widths.update(o for o in sib.values() if o > 0 and o % FP8_DIM_ALIGNMENT == 0)
    if device is None or dtype is None or not supports_frozen_fp8_device(device):
        return

    seen: set[tuple[int, bool]] = set()
    with torch.no_grad():
        for width in sorted(widths):
            block, single_pass, _ = _row_quant_launch_config(width)
            if (block, single_pass) in seen:
                continue
            seen.add((block, single_pass))
            cols = width if single_pass else (_MAX_SINGLE_PASS_COLS + FP8_DIM_ALIGNMENT)
            dummy = torch.zeros((2, cols), device=device, dtype=dtype)
            quantize_rowwise_fp8(dummy)
            if mode == "fp8_bwd":
                scale_and_quantize_rowwise_fp8(dummy, torch.ones((cols,), device=device, dtype=torch.float32))
        s_fp8 = torch.zeros((16, 16), device=device, dtype=torch.float8_e4m3fn)
        dequantize_rowwise_fp8(s_fp8, torch.ones((16,), device=device, dtype=torch.float32), dtype)
        if mode == "fp8_bwd":
            transpose_fp8_col_major(s_fp8)
