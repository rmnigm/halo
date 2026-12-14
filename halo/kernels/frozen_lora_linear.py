"""Frozen FP8 and dense LoRA projections with optional NVFP4 backward and Philox dropout."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import once_differentiable

from halo.env import frozen_fp8_base_enabled, frozen_fp8_bwd_nvfp4_enabled
from halo.kernels.frozen_nvfp4_linear import (
    NVFP4_BWD_K_ALIGNMENT,
    NVFP4_DIM_ALIGNMENT,
    nvfp4_bwd_global_scale_from_fp8_scale,
    nvfp4_mm,
    nvfp4_mm_prequant,
    nvfp4_quantized_nbytes,
    nvfp4_scale_count,
    quantize_bwd_from_fp8,
    supports_frozen_nvfp4_device,
)
from halo.kernels.frozen_nvfp4_linear import cuda_device_capability as _cap
from halo.kernels.frozen_nvfp4_linear import nvfp4_max_nan as max_nan_combine
from halo.kernels.lora_dropout_linear import (
    X_SRC_IDENTITY,
    as_2d_row_major,
    fused_add_dropout_lora_a_dx_,
    fused_dropout_lora_a_dwa,
    fused_dropout_lora_a_fwd,
    is_plain_tensor,
    prepare_x_source_for_save,
    sample_lora_dropout_seeds,
    supports_fused_lora_dropout_linear,
)

FP8_E4M3_MAX = 448.0
FP8_SCALE_EPS = 1e-12
FP8_DIM_ALIGNMENT = 16
FP8_MIN_CAPABILITY = (9, 0)
FP8_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

_MAX_SINGLE_PASS_COLS = 8192
_LOOP_BLOCK_COLS = 2048
_DEQUANT_BLOCK_K = 1024
_TRANSPOSE_BLOCK = 128

_FP8_E4M3_MAX_CE = tl.constexpr(FP8_E4M3_MAX)
_FP8_SCALE_EPS_CE = tl.constexpr(FP8_SCALE_EPS)


class _PrecomputedGradCache:
    """Keep gradient storage alive through a single handoff. Only recomputable payloads can be evicted."""

    def __init__(self, *, broadcast: bool = False) -> None:
        self._broadcast = broadcast
        self._entries: dict[tuple, tuple[Tensor, object, int]] = {}

    @staticmethod
    def _key(tensor: Tensor) -> tuple:
        return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device

    def register(self, tensor: Tensor, payload) -> None:
        key = self._key(tensor)
        self._entries.pop(key, None)
        self._entries[key] = (tensor.detach(), payload, tensor._version)
        if not self._broadcast and len(self._entries) > 8:
            del self._entries[next(iter(self._entries))]

    def pop(self, tensor: Tensor):
        valid_layout = tensor.stride() == (0,) * tensor.ndim if self._broadcast else tensor.is_contiguous()
        if not valid_layout or tensor.is_inference():
            return None
        entry = self._entries.pop(self._key(tensor), None)
        if entry is None or tensor._version != entry[2] or entry[0]._version != entry[2]:
            return None
        return entry[1]


_precomputed_grad_amax = _PrecomputedGradCache()
_precomputed_grad_nvfp4 = _PrecomputedGradCache()
_precomputed_grad_fused_glu = _PrecomputedGradCache(broadcast=True)
_lora_b_handoff: ContextVar[list | None] = ContextVar("lora_b_handoff", default=None)
_lora_b_fwd_consumer: ContextVar[object | None] = ContextVar("lora_b_fwd_consumer", default=None)


@contextmanager
def capture_lora_b_handoff(out_list: list | None, *, fwd_consumer=None):
    """Capture gate/up operands (and optional chunked forward consumer) only in this projection."""
    token = _lora_b_handoff.set(out_list)
    fwd_token = _lora_b_fwd_consumer.set(fwd_consumer)
    try:
        yield
    finally:
        _lora_b_fwd_consumer.reset(fwd_token)
        _lora_b_handoff.reset(token)


def _matches(t, shape, dtype, device, *, padded=False) -> bool:
    if not isinstance(t, Tensor) or not is_plain_tensor(t) or (t.shape, t.dtype, t.device) != (shape, dtype, device):
        return False
    return t.stride(1) == 1 and t.stride(0) >= t.shape[1] if padded else t.is_contiguous()


def register_precomputed_grad_amax(tensor: Tensor, amax: Tensor) -> None:
    if tensor.is_contiguous() and not tensor.is_inference():
        if not _matches(amax, (), torch.float32, tensor.device):
            raise ValueError("A precomputed gradient amax must be a float32 scalar on the gradient device.")
        _precomputed_grad_amax.register(tensor, amax.detach())


def pop_precomputed_grad_amax(tensor: Tensor) -> Tensor | None:
    return _precomputed_grad_amax.pop(tensor)


def _checked_grad_nvfp4(tensor: Tensor, q: Tensor, scales: Tensor, global_scale: Tensor):
    if not tensor.ndim or not tensor.shape[-1] or tensor.shape[-1] % 16:
        raise ValueError("Precomputed NVFP4 gradient requires non-empty last dim divisible by 16.")
    cols, dev = tensor.shape[-1], tensor.device
    rows = tensor.numel() // cols
    if not (
        _matches(q, (rows, cols // 2), torch.float4_e2m1fn_x2, dev)
        and _matches(scales, (nvfp4_scale_count(rows, cols),), torch.float8_e4m3fn, dev)
        and _matches(global_scale, (), torch.float32, dev)
    ):
        raise ValueError("Precomputed NVFP4 payload must match gradient device, shape and SWIZZLE_32_4_4 layout.")
    return q.detach(), scales.detach(), global_scale.detach()


def register_precomputed_grad_nvfp4(tensor: Tensor, q: Tensor, scales: Tensor, global_scale: Tensor) -> None:
    if tensor.is_contiguous() and not tensor.is_inference():
        _precomputed_grad_nvfp4.register(tensor, _checked_grad_nvfp4(tensor, q, scales, global_scale))


def pop_precomputed_grad_nvfp4(tensor: Tensor) -> tuple[Tensor, Tensor, Tensor] | None:
    return _precomputed_grad_nvfp4.pop(tensor)


def register_precomputed_grad_fused_glu(placeholder: Tensor, nvfp4_payload, lora_b_grads) -> None:
    """Associate the GLU gradients with a single-element broadcast used only as an autograd edge."""
    if placeholder.stride() != (0,) * placeholder.ndim or placeholder.is_inference():
        raise ValueError("Fused GLU backward requires a zero-stride gradient placeholder outside inference mode.")
    payload = _checked_grad_nvfp4(placeholder, *nvfp4_payload)
    _precomputed_grad_fused_glu.register(placeholder, (payload, lora_b_grads))


def pop_precomputed_grad_fused_glu(tensor: Tensor):
    return _precomputed_grad_fused_glu.pop(tensor)


def _row_quant_launch_config(n_cols: int) -> tuple[int, bool, int]:
    if n_cols <= _MAX_SINGLE_PASS_COLS:
        block = max(triton.next_power_of_2(max(n_cols, 1)), 64)
        return block, True, 4 if block <= 1024 else 8
    return _LOOP_BLOCK_COLS, False, 8


@triton.jit
def to_fp8_nan_preserving(vals):
    """Clamp fp32 values to E4M3 range and cast to ``float8e4nv`` while preserving NaNs."""
    return tl.where(vals == vals, tl.clamp(vals, -_FP8_E4M3_MAX_CE, _FP8_E4M3_MAX_CE), float("nan")).to(tl.float8e4nv)


@triton.jit
def quantize_fp8_row_values(values_f32):
    """Quantize one register-resident row, with zero in masked lanes, preserving NaNs."""
    amax = tl.reduce(tl.abs(values_f32), axis=0, combine_fn=max_nan_combine)
    scale = tl.maximum(amax * (1.0 / _FP8_E4M3_MAX_CE), _FP8_SCALE_EPS_CE, propagate_nan=tl.PropagateNan.ALL)
    return to_fp8_nan_preserving(values_f32 * (1.0 / scale)), scale


@triton.jit
def _load_scaled_f32(x_row, w_scale_ptr, cols, mask, HAS_W_SCALE: tl.constexpr):
    v = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    return v * tl.load(w_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32) if HAS_W_SCALE else v


@triton.jit
def _rowwise_fp8_quant_impl(
    x, ws, out, scale_ptr, n_cols, sx, so, BLOCK_K: tl.constexpr, SINGLE_PASS: tl.constexpr, HAS_WS: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    x_row, out_row = x + row * sx, out + row * so
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_K)
        mask = cols < n_cols
        vals_in = _load_scaled_f32(x_row, ws, cols, mask, HAS_WS)
        values_fp8, scale = quantize_fp8_row_values(vals_in)
        tl.store(out_row + cols, values_fp8, mask=mask)
        tl.store(scale_ptr + row, scale)
    else:
        amax_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_K):
            cols = start + tl.arange(0, BLOCK_K)
            v = _load_scaled_f32(x_row, ws, cols, cols < n_cols, HAS_WS)
            amax_acc = tl.maximum(amax_acc, tl.abs(v), propagate_nan=tl.PropagateNan.ALL)
        amax = tl.reduce(amax_acc, axis=0, combine_fn=max_nan_combine)
        scale = tl.maximum(amax * (1.0 / _FP8_E4M3_MAX_CE), _FP8_SCALE_EPS_CE, propagate_nan=tl.PropagateNan.ALL)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)
        for start in range(0, n_cols, BLOCK_K):
            cols = start + tl.arange(0, BLOCK_K)
            mask = cols < n_cols
            v = _load_scaled_f32(x_row, ws, cols, mask, HAS_WS)
            tl.store(out_row + cols, to_fp8_nan_preserving(v * inv_scale), mask=mask)


@triton.jit
def _quantize_rowwise_fp8_kernel(
    x_ptr, out_ptr, scale_ptr, n_cols, stride_x, stride_out, BLOCK_K: tl.constexpr, SINGLE_PASS: tl.constexpr
):
    _rowwise_fp8_quant_impl(
        x_ptr, x_ptr, out_ptr, scale_ptr, n_cols, stride_x, stride_out, BLOCK_K, SINGLE_PASS, False
    )


@triton.jit
def _scale_and_quantize_rowwise_fp8_kernel(
    dy_ptr, w_scale_ptr, out_ptr, scale_ptr, n_cols, stride_dy, stride_out,
    BLOCK_N: tl.constexpr, SINGLE_PASS: tl.constexpr,
):  # fmt: skip
    _rowwise_fp8_quant_impl(
        dy_ptr, w_scale_ptr, out_ptr, scale_ptr, n_cols, stride_dy, stride_out, BLOCK_N, SINGLE_PASS, True
    )


# Keep default divisibility-by-16 specialization for vectorized ld.global.v4/st.global.v4 loads and stores.
@triton.jit
def _transpose_fp8_kernel(
    in_ptr, out_ptr, n_rows, n_cols, stride_in, stride_out, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    tile = tl.load(in_ptr + rows[:, None] * stride_in + cols[None, :], mask, other=0)
    mask_t = (cols[:, None] < n_cols) & (rows[None, :] < n_rows)
    tl.store(out_ptr + cols[:, None] * stride_out + rows[None, :], tl.trans(tile), mask_t)


@triton.jit
def _dequant_rowwise_fp8_kernel(w_ptr, scale_ptr, out_ptr, n_cols, stride_w, stride_out, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = cols < n_cols
    scale = tl.load(scale_ptr + row)
    w = tl.load(w_ptr + row * stride_w + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_out + cols, (w * scale).to(out_ptr.dtype.element_ty), mask=mask)


def supports_frozen_fp8_device(device: torch.device) -> bool:
    """True when ``device`` is a CUDA SM90+ GPU supporting row-wise ``torch._scaled_mm``."""
    return device.type == "cuda" and _cap(device) >= FP8_MIN_CAPABILITY


def supports_frozen_fp8_bwd_nvfp4(device: torch.device, out_features: int, in_features: int) -> bool:
    """True when ``FrozenFP8Weight`` should use 2-level NVFP4 backward ``dX`` on ``device``."""
    return (
        frozen_fp8_bwd_nvfp4_enabled()
        and out_features > 0
        and in_features > 0
        and out_features % NVFP4_BWD_K_ALIGNMENT == 0
        and in_features % NVFP4_DIM_ALIGNMENT == 0
        and supports_frozen_nvfp4_device(device)
    )


def _scale_vector(scale, size, device):
    plain = isinstance(scale, Tensor) and is_plain_tensor(scale)
    if not plain or (scale.numel(), scale.device, scale.dtype) != (size, device, torch.float32):
        raise ValueError(f"Expected {size} float32 scales on {device}.")
    return scale.reshape(-1).contiguous()


def _run_rowwise_fp8_quant(x, w_scale_norm=None, *, out_fp8=None, out_scale=None):
    x = as_2d_row_major(x)
    rows, cols = x.shape
    ws = None if w_scale_norm is None else _scale_vector(w_scale_norm, cols, x.device)
    if out_fp8 is not None or out_scale is not None:
        ptrs = {x.untyped_storage().data_ptr()}
        for name, buf, shape, dtype in (
            ("out_fp8", out_fp8, x.shape, torch.float8_e4m3fn),
            ("out_scale", out_scale, (rows, 1), torch.float32),
        ):
            if buf is None:
                continue
            if not _matches(buf, shape, dtype, x.device) or buf.requires_grad or buf.stride(1) != 1:
                raise ValueError(f"{name} must be contiguous {dtype} {tuple(shape)} on {x.device} without gradients.")
            ptr = buf.untyped_storage().data_ptr()
            if buf.numel() and ptr in ptrs:
                raise ValueError(f"{name} must have separate storage.")
            ptrs.add(ptr)
    if x.numel() and not x.is_cuda:
        vals = x.float() if ws is None else x.float() * ws
        scales = (vals.abs().amax(dim=1, keepdim=True) * (1.0 / FP8_E4M3_MAX)).clamp(min=FP8_SCALE_EPS)
        q = (vals / scales).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return (q if out_fp8 is None else out_fp8.copy_(q), scales if out_scale is None else out_scale.copy_(scales))
    q = x.new_empty(x.shape, dtype=torch.float8_e4m3fn) if out_fp8 is None else out_fp8
    scales = x.new_empty((rows, 1), dtype=torch.float32) if out_scale is None else out_scale
    if rows and not cols:
        scales.fill_(FP8_SCALE_EPS)
    elif rows:
        block, single_pass, warps = _row_quant_launch_config(cols)
        args = (q, scales, cols, x.stride(0), q.stride(0), block, single_pass)
        if ws is None:
            _quantize_rowwise_fp8_kernel[(rows,)](x, *args, num_warps=warps)
        else:
            _scale_and_quantize_rowwise_fp8_kernel[(rows,)](x, ws, *args, num_warps=warps)
    return q, scales


def quantize_rowwise_fp8(
    x: Tensor, *, out_fp8: Tensor | None = None, out_scale: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Quantize 2D ``x [M, K]`` row-wise to ``(float8_e4m3fn [M, K], float32 [M, 1])``."""
    return _run_rowwise_fp8_quant(x, out_fp8=out_fp8, out_scale=out_scale)


def scale_and_quantize_rowwise_fp8(dy: Tensor, w_scale_norm: Tensor) -> tuple[Tensor, Tensor]:
    """Compute ``dy * w_scale_norm`` and row-wise quantize ``[M, N]`` to ``(float8_e4m3fn [M, N], float32 [M, 1])``."""
    return _run_rowwise_fp8_quant(dy, w_scale_norm)


def transpose_fp8_col_major(w_fp8: Tensor) -> Tensor:
    """Return a col-major ``[N, K]`` view (``stride == (1, N)``) of row-major ``w_fp8`` for ``_scaled_mm``."""
    if w_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected row-wise E4M3 weight.")
    n_rows, n_cols = w_fp8.shape
    if n_rows == 0 or n_cols == 0 or not w_fp8.is_cuda:
        return w_fp8.t().contiguous().t()
    w_in = w_fp8.contiguous().view(torch.uint8)
    w_t = torch.empty((n_cols, n_rows), device=w_fp8.device, dtype=torch.uint8)
    grid = (triton.cdiv(n_rows, _TRANSPOSE_BLOCK), triton.cdiv(n_cols, _TRANSPOSE_BLOCK))
    dims = (n_rows, n_cols, w_in.stride(0), w_t.stride(0))
    _transpose_fp8_kernel[grid](w_in, w_t, *dims, BLOCK_M=_TRANSPOSE_BLOCK, BLOCK_N=_TRANSPOSE_BLOCK, num_warps=8)
    return w_t.view(torch.float8_e4m3fn).t()


def dequantize_rowwise_fp8(w_fp8: Tensor, w_scale: Tensor, out_dtype: torch.dtype) -> Tensor:
    """Dequantize row-wise FP8 ``w_fp8 [N, K]`` with ``w_scale [N]`` into ``out_dtype``."""
    w_2d = as_2d_row_major(w_fp8)
    n_rows, n_cols = w_2d.shape
    scales_1d = _scale_vector(w_scale, n_rows, w_2d.device)
    if not w_2d.is_cuda or not w_2d.numel():
        return (w_2d.float() * scales_1d[:, None]).to(out_dtype)
    out = w_2d.new_empty(w_2d.shape, dtype=out_dtype)
    _dequant_rowwise_fp8_kernel[(n_rows, triton.cdiv(n_cols, _DEQUANT_BLOCK_K))](
        w_2d, scales_1d, out, n_cols, w_2d.stride(0), out.stride(0), BLOCK_K=_DEQUANT_BLOCK_K, num_warps=4
    )
    return out


@dataclass
class FrozenFP8Weight:
    """Frozen FP8 weights with a lazy adjoint scale and optional FP8 or NVFP4 backward cache."""

    w_fp8: Tensor
    w_scale: Tensor
    orig_dtype: torch.dtype
    w_col_cache: Tensor | None = field(default=None, repr=False, compare=False)
    w_nvfp4_bwd_cache: tuple[Tensor, Tensor, Tensor] | None = field(default=None, repr=False, compare=False)
    nvfp4_bwd_global_scale: Tensor | None = field(default=None, repr=False, compare=False)
    dgu_amax_ema: Tensor | None = field(default=None, repr=False, compare=False)

    @property
    def out_features(self) -> int:
        return self.w_fp8.shape[0]

    @property
    def in_features(self) -> int:
        return self.w_fp8.shape[1]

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
        return self.w_fp8.nbytes

    @functools.cached_property
    def _fp8_scales(self) -> tuple[Tensor, Tensor]:
        # NVFP4 consumes the original row scales and never needs the FP8 adjoint normalization.
        scale = self.w_scale
        median = scale.median().clamp(min=FP8_SCALE_EPS) if scale.numel() else scale.new_ones(())
        return scale / median, median.expand(1, self.in_features).contiguous()

    @property
    def w_scale_norm(self) -> Tensor:
        return self._fp8_scales[0]

    @property
    def s_median_1xK(self) -> Tensor:
        return self._fp8_scales[1]

    @property
    def nbytes(self) -> int:
        scales = self.__dict__.get("_fp8_scales", ())
        tensors = (self.w_fp8, self.w_scale, self.w_col_cache, *scales, *(self.w_nvfp4_bwd_cache or ()))
        return sum(t.nbytes for t in tensors if t is not None)

    def nvfp4_backward(self) -> tuple[Tensor, Tensor, Tensor]:
        """Read the cached payload or stream one conversion without retaining it."""
        return self.w_nvfp4_bwd_cache or quantize_bwd_from_fp8(
            self.w_fp8, self.w_scale, out_dtype=self.orig_dtype, global_scale=self.nvfp4_bwd_global_scale
        )

    def fp8_backward(self) -> Tensor:
        return self.w_col_cache if self.w_col_cache is not None else transpose_fp8_col_major(self.w_fp8)

    def cache_col_major(self) -> int:
        """Materialize and cache backward weight once (NVFP4 on Blackwell when enabled, else col-major FP8)."""
        if self.has_bwd_cache:
            return 0
        if self.uses_nvfp4_bwd_cache:
            w_bwd, s_bwd, gs_bwd = self.nvfp4_backward()
            self.w_nvfp4_bwd_cache = (w_bwd, s_bwd, gs_bwd.clone())
            return sum(t.nbytes for t in self.w_nvfp4_bwd_cache)
        self.w_col_cache = self.fp8_backward()
        return self.w_col_cache.nbytes

    def clear_col_major_cache(self) -> None:
        self.w_col_cache = self.w_nvfp4_bwd_cache = self.dgu_amax_ema = None

    @classmethod
    def from_quantized(cls, w_fp8: Tensor, w_scale: Tensor, *, orig_dtype: torch.dtype) -> FrozenFP8Weight:
        """Build from already-quantized contiguous ``w_fp8 [N, K]`` and ``w_scale [N]`` with zero host sync."""
        if w_fp8.ndim != 2 or w_fp8.dtype != torch.float8_e4m3fn:
            raise ValueError("Expected E4M3 [N, K] weights.")
        scales = _scale_vector(w_scale.float(), w_fp8.shape[0], w_fp8.device)
        gs = nvfp4_bwd_global_scale_from_fp8_scale(scales) if scales.numel() else None
        return cls(w_fp8.contiguous(), scales, orig_dtype, nvfp4_bwd_global_scale=gs)

    @classmethod
    @torch.no_grad()
    def from_tensor(cls, weight: Tensor) -> FrozenFP8Weight:
        """Row-wise quantize one 2D BF16/FP16 weight ``[N, K]``."""
        return cls.from_quantized(*quantize_rowwise_fp8(weight), orig_dtype=weight.dtype)

    @classmethod
    @torch.no_grad()
    def from_slices(cls, weights: Sequence[Tensor]) -> FrozenFP8Weight:
        """Quantize ``[N_i, K]`` weights directly into one contiguous FP8 weight without a BF16 concat copy."""
        if len(weights) == 1:
            return cls.from_tensor(weights[0])
        first = weights[0]
        dims = [w.shape[0] for w in weights]
        w_fp8 = first.new_empty((sum(dims), first.shape[1]), dtype=torch.float8_e4m3fn)
        w_scale = first.new_empty((sum(dims), 1), dtype=torch.float32)
        for w, q, scale in zip(weights, w_fp8.split(dims), w_scale.split(dims), strict=True):
            quantize_rowwise_fp8(w, out_fp8=q, out_scale=scale)
        return cls.from_quantized(w_fp8, w_scale, orig_dtype=first.dtype)

    def dequantize(self, start: int = 0, length: int | None = None, *, out_dtype: torch.dtype | None = None) -> Tensor:
        """Materialize ``[start : start + length, K]`` in ``out_dtype`` (defaults to ``orig_dtype``)."""
        rows = self.out_features - start if length is None else length
        w, scale = self.w_fp8.narrow(0, start, rows), self.w_scale.narrow(0, start, rows)
        return dequantize_rowwise_fp8(w, scale, self.orig_dtype if out_dtype is None else out_dtype)


def fp8_weight_uses_nvfp4_bwd(fp8_weight: FrozenFP8Weight) -> bool:
    return fp8_weight.w_nvfp4_bwd_cache is not None or (
        fp8_weight.w_col_cache is None and fp8_weight.uses_nvfp4_bwd_cache
    )


def scaled_mm_rowwise(
    mat_a: Tensor, mat_b: Tensor, scale_a: Tensor, scale_b: Tensor, out_dtype: torch.dtype
) -> Tensor:
    """Row-wise FP8 ``torch._scaled_mm`` handling PyTorch 2.11's SM100+/SM120 fp16 output quirk."""
    mm_out_dtype = torch.bfloat16 if (out_dtype == torch.float16 and _cap(mat_a.device) >= (10, 0)) else out_dtype
    out = torch._scaled_mm(mat_a, mat_b, scale_a=scale_a, scale_b=scale_b, out_dtype=mm_out_dtype, use_fast_accum=True)
    return out.to(out_dtype)


def fp8_mm(a: Tensor, b: Tensor, sa: Tensor, sb: Tensor, dtype: torch.dtype) -> Tensor:
    if a.is_cuda:
        return scaled_mm_rowwise(a, b, sa, sb, dtype)
    return ((a.float() @ b.float()) * sa * sb).to(dtype)


def _is_zero_stride_placeholder(t: Tensor) -> bool:
    return t.ndim >= 2 and all(s == 0 for s in t.stride()) and t.untyped_storage().nbytes() == t.element_size()


def is_fp8_only_input(x: Tensor, prequant_fp8: tuple[Tensor, Tensor] | None) -> bool:
    """A producer can replace the dense autograd edge only when it supplies the row-wise values."""
    return prequant_fp8 is not None and _is_zero_stride_placeholder(x)


def _validate_prequant_fp8(x_2d: Tensor, fp8_weight: FrozenFP8Weight, prequant_fp8: tuple[Tensor, Tensor]) -> None:
    if not isinstance(prequant_fp8, tuple) or len(prequant_fp8) != 2:
        raise ValueError("prequant_fp8 must be an (FP8 activation, FP32 row scale) tuple.")
    q, scales = prequant_fp8
    matrix = x_2d.is_cuda and x_2d.ndim == 2 and x_2d.dtype in FP8_SUPPORTED_DTYPES and is_plain_tensor(x_2d)
    if not matrix or not isinstance(fp8_weight, FrozenFP8Weight):
        raise ValueError("prequant_fp8 requires a CUDA activation matrix and a frozen FP8 weight.")
    if not (
        (fp8_weight.device, fp8_weight.in_features) == (x_2d.device, x_2d.shape[1])
        and _matches(q, x_2d.shape, torch.float8_e4m3fn, x_2d.device, padded=True)
        and _matches(scales, (x_2d.shape[0], 1), torch.float32, x_2d.device)
    ):
        raise ValueError("prequant_fp8 requires matching CUDA FrozenFP8Weight, row-major E4M3 [M, K] and fp32 [M, 1].")


def fp8_rowwise_forward(
    x_2d: Tensor, fp8_weight: FrozenFP8Weight, prequant_fp8: tuple[Tensor, Tensor] | None = None
) -> Tensor:
    """Compute ``x_2d @ W^T``, optionally consuming a CUDA producer's forward-only row-wise FP8 activation."""
    if prequant_fp8 is None:
        x_fp8, scale_x = quantize_rowwise_fp8(x_2d)
    else:
        _validate_prequant_fp8(x_2d, fp8_weight, prequant_fp8)
        x_fp8, scale_x = prequant_fp8
    if x_2d.shape[0] == 0:
        return x_2d.new_empty((0, fp8_weight.out_features))
    return fp8_mm(x_fp8, fp8_weight.w_fp8.t(), scale_x, fp8_weight.w_scale[None, :], x_2d.dtype)


def fp8_rowwise_backward_dx(
    grad_2d: Tensor,
    fp8_weight: FrozenFP8Weight,
    *,
    amax: Tensor | None = None,
    prequant_nvfp4: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Compute ``grad_2d @ W`` via cached/streaming Blackwell NVFP4 or adjoint row-scale FP8."""
    if not grad_2d.shape[0]:
        return grad_2d.new_empty((0, fp8_weight.in_features))
    if fp8_weight_uses_nvfp4_bwd(fp8_weight):
        payload = fp8_weight.nvfp4_backward()
        if prequant_nvfp4 is not None:
            return nvfp4_mm_prequant(*prequant_nvfp4, *payload, grad_2d.dtype)
        return nvfp4_mm(grad_2d, *payload, amax=amax)
    dy_fp8, scale_dy = scale_and_quantize_rowwise_fp8(grad_2d, fp8_weight.w_scale_norm)
    return fp8_mm(dy_fp8, fp8_weight.fp8_backward(), scale_dy, fp8_weight.s_median_1xK, grad_2d.dtype)


def _base_bwd_dx_2d(grad, base, amax, nvfp4):
    if isinstance(base, Tensor):
        return torch.matmul(grad, base)
    return fp8_rowwise_backward_dx(grad, base, amax=amax, prequant_nvfp4=nvfp4)


def _save_if(saved: list[Tensor], cond: bool, t: Tensor) -> int | None:
    if not cond:
        return None
    saved.append(t)
    return len(saved) - 1


def scaled_mm_2d(mat1: Tensor, mat2: Tensor, scaling: float) -> Tensor:
    """Compute ``(mat1 @ mat2) * scaling``, fusing ``scaling`` into ``torch.addmm``'s GEMM epilogue."""
    m, k = mat1.shape
    n = mat2.shape[1]
    if m == 0 or k == 0 or n == 0 or scaling == 0.0:
        return mat1.new_zeros((m, n))
    if scaling == 1.0:
        return torch.mm(mat1, mat2)
    out = torch.empty((m, n), device=mat1.device, dtype=mat1.dtype)
    return torch.addmm(out, mat1, mat2, beta=0.0, alpha=scaling, out=out)


def _prepare_dha_wb(g_slice: Tensor, wb: Tensor) -> Tensor:
    """Avoid the slow SM120 NNNN tile for large non-power-of-two M by forcing col-major WB."""
    m = g_slice.shape[0]
    if g_slice.is_cuda and m > 8192 and (m & (m - 1)) != 0 and wb.shape[0] >= 4096 and wb.is_contiguous():
        return wb.t().contiguous().t()
    return wb


def _reshape_nonview(t: Tensor, shape: tuple[int, ...]) -> Tensor:
    """Reshape a fresh contiguous tensor without creating an autograd view (safe for downstream ``mark_dirty``)."""
    if t.shape == shape:
        return t
    if t.is_contiguous() and t.storage_offset() == 0:
        return torch.empty(0, device=t.device, dtype=t.dtype).set_(t.untyped_storage(), 0, shape)
    return t.reshape(shape)


class _ValidatedLoRASpecs(tuple):
    """A packed group whose adapter shapes, dtypes, layout and dropout have already been checked."""


def _capture_gate_up(ctx, saved, dtype, out_list):
    offset_g, width, scale_g, _, wb_g_idx, ha_g_idx, _, _, bdt_g = ctx.branches[0]
    offset_u, length, scale_u, _, wb_u_idx, ha_u_idx, _, _, bdt_u = ctx.branches[1]
    base = ctx.quantized_weight
    if (
        base is None
        or (offset_g, offset_u, length, base.out_features) != (0, width, width, 2 * width)
        or not width
        or width % 64
        or None in (wb_g_idx, wb_u_idx, ha_g_idx, ha_u_idx)
        or not fp8_weight_uses_nvfp4_bwd(base)
    ):
        return
    wb_g, wb_u = saved[wb_g_idx], saved[wb_u_idx]
    if (
        1 <= wb_g.shape[1] == wb_u.shape[1] <= 64
        and wb_g.dtype == wb_u.dtype == dtype
        and wb_g.is_contiguous()
        and wb_u.is_contiguous()
    ):
        out_list.append((saved[ha_g_idx], saved[ha_u_idx], wb_g, wb_u, scale_g, scale_u, bdt_g, bdt_u))


def _linear_forward(ctx, x, base, specs, args, p=None):
    fused = p is not None
    start, n = (4 if fused else 3), len(specs)
    pairs, tail = args[: 2 * n], args[2 * n :]
    if len(pairs) != 2 * n or len(tail) > 1 + fused:
        raise ValueError(f"Expected {2 * n} LoRA tensors for {n} slices, got {len(args)} arguments")
    source = prequant = None
    if tail:
        last = tail[-1]
        if not fused or len(tail) == 2 or (isinstance(last, tuple) and last and isinstance(last[0], Tensor)):
            prequant, tail = last, tail[:-1]
        if tail:
            if tail[0] is not None and not isinstance(tail[0], tuple):
                raise ValueError("Expected a LoRA x_source tuple.")
            source = tail[0]
    fp8_only = is_fp8_only_input(x, prequant)
    if fp8_only:
        x2 = x.view(-1, x.shape[-1])
    else:
        x2 = as_2d_row_major(x) if fused or not x.shape[-1] else x.reshape(-1, x.shape[-1])
    ctx.quantized_weight = base if isinstance(base, FrozenFP8Weight) else None
    if ctx.quantized_weight is not None:
        out, saved = fp8_rowwise_forward(x2, base, prequant), []
    else:
        if prequant is not None:
            raise ValueError("prequant_fp8 requires a FrozenFP8Weight consumer.")
        out, saved = F.linear(x2, base), [base]
    ctx.x_shape, ctx.p, ctx.branches = x.shape, p, []
    ctx.seeds = (0,) * n
    if fused and n:
        wa = tuple(as_2d_row_major(w.to(x.dtype)) for w in pairs[::2])
        ctx.trusted = type(specs) is _ValidatedLoRASpecs and x.is_cuda
        ctx.use_triton = fp8_only or ctx.trusted or supports_fused_lora_dropout_linear(x2, wa, p)
        if fp8_only and source is None:
            raise ValueError("FP8-only LoRA requires an x_source for backward reconstruction.")
        if not fp8_only and p == 0:
            activations = tuple(torch.mm(x2, w.t()) for w in wa)
        elif ctx.use_triton:
            if p:
                ctx.seeds = sample_lora_dropout_seeds(n)
            values, scales = prequant if fp8_only else (x2, None)
            activations = fused_dropout_lora_a_fwd(values, wa, p, ctx.seeds, x_scale=scales, _trusted=ctx.trusted)
        else:
            raise ValueError(f"Fused LoRA dropout (p={p}) requires CUDA (or TRITON_INTERPRET=1) inputs.")
    needs = ctx.needs_input_grad
    need_dx = fused and needs[0]
    fwd_consumer = _lora_b_fwd_consumer.get() if fused and n == 2 else None
    use_fwd_consumer = (
        fwd_consumer is not None
        and ctx.quantized_weight is not None
        and out.is_cuda
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and out.shape[0] >= 2048
        and specs[0][0] == 0
        and specs[0][1] == specs[1][0] == specs[1][1]
        and 2 * specs[0][1] == out.shape[1]
    )
    deferred = [] if use_fwd_consumer else None
    for i, (offset, length, scaling) in enumerate(specs):
        a, b = pairs[2 * i : 2 * i + 2]
        need_a, need_b = needs[start + 2 * i : start + 2 * i + 2]
        ha, wb = (activations[i], b.to(x.dtype)) if fused else (a.reshape(x2.shape[0], a.shape[-1]), b)
        if fused and not ctx.trusted and (a.ndim != 2 or a.shape[1] != x.shape[-1] or b.shape != (length, a.shape[0])):
            raise ValueError("Fused LoRA expects weights [rank, K] and [slice width, rank].")
        if deferred is not None:
            deferred.append((offset, length, scaling, ha, wb))
        elif out.shape[0] and length and ha.shape[1]:
            dst = out.narrow(1, offset, length)
            torch.addmm(dst, ha, wb.t(), beta=1.0, alpha=scaling, out=dst)
        wa_idx = _save_if(saved, need_dx, wa[i]) if fused else None
        wb_idx = _save_if(saved, need_dx or need_a, wb)
        ha_idx = _save_if(saved, need_b, ha)
        ctx.branches.append((offset, length, scaling, wa_idx, wb_idx, ha_idx, a.shape, a.dtype, b.dtype))
    if deferred is not None:
        if all(ha.shape[1] and wb.is_contiguous() for _, _, _, ha, wb in deferred):
            fwd_consumer(
                out,
                deferred[0][3],
                deferred[0][4],
                deferred[0][2],
                deferred[1][3],
                deferred[1][4],
                deferred[1][2],
            )
        else:
            for offset, length, scaling, ha, wb in deferred:
                if out.shape[0] and length and ha.shape[1]:
                    dst = out.narrow(1, offset, length)
                    torch.addmm(dst, ha, wb.t(), beta=1.0, alpha=scaling, out=dst)
    if fused and n == 2 and (out_list := _lora_b_handoff.get()) is not None:
        _capture_gate_up(ctx, saved, x.dtype, out_list)
    if fused and any(needs[start : start + 2 * n : 2]):
        ctx.kind, tensors = prepare_x_source_for_save(x2, source, ctx.use_triton)
        if fp8_only and ctx.kind == X_SRC_IDENTITY:
            raise ValueError("FP8-only LoRA requires a valid x_source matching the activation shape and device.")
        ctx.source_start = len(saved)
        saved.extend(tensors or (x2,))
    ctx.save_for_backward(*saved)
    return _reshape_nonview(out, (*x.shape[:-1], out.shape[1]))


def _accumulate_dx(ctx, dx, branches):
    grads, weights, seeds, scales = zip(*branches, strict=True)
    if ctx.use_triton and (ctx.p > 0 or len(grads) > 1):
        dx = dx.contiguous()
        fused_add_dropout_lora_a_dx_(dx, grads, weights, ctx.p, seeds, scalings=scales, _trusted=ctx.trusted)
    else:
        for grad, w, scale in zip(grads, weights, scales, strict=True):
            if dx.numel() and grad.shape[1]:
                torch.addmm(dx, grad, w, beta=1.0, alpha=scale, out=dx)
    return dx


def _compute_dwa(ctx, tensors, branches, result):
    indices, grads, seeds, scales, dtypes = zip(*branches, strict=True)
    source = (ctx.kind, *tensors) if ctx.kind != X_SRC_IDENTITY else None
    if source is not None or ctx.p > 0:
        dwa = fused_dropout_lora_a_dwa(
            None if source else tensors[0], grads, ctx.p, seeds, scalings=scales, x_source=source, _trusted=ctx.trusted
        )
    else:
        dwa = (scaled_mm_2d(g.t(), tensors[0], s) for g, s in zip(grads, scales, strict=True))
    for idx, grad, dtype in zip(indices, dwa, dtypes, strict=True):
        result[idx] = grad.to(dtype)


class FrozenLinearWithLoRA(torch.autograd.Function):
    """Frozen base plus precomputed LoRA slices and an optional final prequantized input."""

    @staticmethod
    def forward(ctx, x: Tensor, base_w: Tensor | FrozenFP8Weight, lora_specs, *lora_pairs):
        return _linear_forward(ctx, x, base_w, lora_specs, lora_pairs)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        fused = ctx.p is not None
        fused_glu = pop_precomputed_grad_fused_glu(grad_out) if fused and len(ctx.branches) == 2 else None
        if fused_glu is None:
            amax, nvfp4 = pop_precomputed_grad_amax(grad_out), pop_precomputed_grad_nvfp4(grad_out)
        else:
            nvfp4, lora_b_grads = fused_glu
        saved, needs = ctx.saved_tensors, ctx.needs_input_grad
        base = ctx.quantized_weight if ctx.quantized_weight is not None else saved[0]
        if fused_glu is None:
            grad = as_2d_row_major(grad_out)
        result, dx_items, dwa_items = [None] * len(needs), [], []
        # Consume dHA and dWB while grad is hot in L2, before dX streams the frozen weights.
        for i, (offset, length, scale, wa, wb, ha, shape, adt, bdt) in enumerate(ctx.branches):
            j = (4 if fused else 3) + 2 * i
            if fused_glu is not None:
                dha, dwb = lora_b_grads[i]
            else:
                g = grad.narrow(1, offset, length)
                if wb is not None:
                    w = _prepare_dha_wb(g, saved[wb])
                    if fused:
                        dha = torch.matmul(g, w)
                    else:
                        result[j] = scaled_mm_2d(g, w, scale).view(shape)
                if ha is not None:
                    dwb = scaled_mm_2d(g.t(), saved[ha], scale).to(bdt)
            if fused and wb is not None:
                if needs[j]:
                    dwa_items.append((j, dha, ctx.seeds[i], scale, adt))
                if wa is not None:
                    dx_items.append((dha, saved[wa], ctx.seeds[i], scale))
            if ha is not None:
                result[j + 1] = dwb
        if needs[0]:
            if fused_glu is not None:
                dx = nvfp4_mm_prequant(*nvfp4, *base.nvfp4_backward(), grad_out.dtype)
            else:
                dx = _base_bwd_dx_2d(grad, base, amax, nvfp4)
            if dx_items:
                dx = _accumulate_dx(ctx, dx, dx_items)
            result[0] = dx.view(ctx.x_shape)
        if dwa_items:
            _compute_dwa(ctx, saved[ctx.source_start :], dwa_items, result)
        return tuple(result)


class FrozenLinearWithFusedLoRA(FrozenLinearWithLoRA):
    """Fuse Philox LoRA and optionally reconstruct dWA inputs from a validated producer source."""

    @classmethod
    def apply_validated(cls, x, base, specs, p, *args):
        """Internal entry for a live packed projection plan with all adapter guards satisfied."""
        return cls.apply(x, base, _ValidatedLoRASpecs(specs), p, *args)

    @staticmethod
    def forward(ctx, x: Tensor, base_w: Tensor | FrozenFP8Weight, lora_specs, dropout_p: float, *rest):
        return _linear_forward(ctx, x, base_w, lora_specs, rest, float(dropout_p))


@torch.no_grad()
def warm_frozen_fp8_kernels(model: nn.Module) -> None:
    """Pre-compile frozen row-wise FP8 Triton kernels for ``model``'s CUDA device and linear widths. Rank-local."""
    if not frozen_fp8_base_enabled() or not torch.cuda.is_available():
        return

    def _ok(m: object) -> bool:
        if type(m) is not nn.Linear or m.bias is not None:
            return False
        w = m.weight
        return w.is_cuda and w.dtype in FP8_SUPPORTED_DTYPES and is_plain_tensor(w)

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

    by_tile = {_row_quant_launch_config(width): width for width in widths}
    for (_, single_pass, _), width in by_tile.items():
        cols = width if single_pass else _MAX_SINGLE_PASS_COLS + FP8_DIM_ALIGNMENT
        dummy = torch.zeros((2, cols), device=device, dtype=dtype)
        quantize_rowwise_fp8(dummy)
        scale_and_quantize_rowwise_fp8(dummy, torch.ones((cols,), device=device, dtype=torch.float32))
    s_fp8 = torch.zeros((16, 16), device=device, dtype=torch.float8_e4m3fn)
    dequantize_rowwise_fp8(s_fp8, torch.ones((16,), device=device, dtype=torch.float32), dtype)
    transpose_fp8_col_major(s_fp8)
