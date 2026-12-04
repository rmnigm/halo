"""Fused chunked softcapped linear cross-entropy for Muse Glimmer's language-modeling head."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
from liger_kernel.ops.fused_linear_cross_entropy import MAX_FUSED_SIZE
from liger_kernel.ops.utils import is_hip
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from torch.autograd.function import once_differentiable

from halo.env import FrozenFP8BaseMode, frozen_fp8_base_mode
from halo.kernels.frozen_lora_linear import (
    FrozenFP8Weight,
    _scaled_mm_rowwise,
    dequantize_rowwise_fp8,
    fp8_rowwise_forward,
    scale_and_quantize_rowwise_fp8,
    transpose_fp8_col_major,
)
from halo.kernels.frozen_nvfp4_linear import FrozenNVFP4Weight, _nvfp4_mm
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Liger FLCE already syncs on target_mask.sum().item(), so compacting masked rows pays off down to short sequences.
_SPARSE_COMPACTION_MIN_TOKENS = 128
# Transient logits cap (~789 MiB for chunk_size=2048 bf16 at V=202,048), preventing 16x lm_head reread thrashing.
_TARGET_LOGITS_BYTES = 800 * 1024 * 1024


def _floor_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1) if n >= 1 else 1


def _resolve_chunk_mem_const(
    num_tokens: int,
    hidden_size: int,
    vocab_size: int,
    element_size: int,
    *,
    target_logits_bytes: int = _TARGET_LOGITS_BYTES,
) -> int:
    """Largest positive ``chunk_mem_const`` whose Liger FLCE ``chunk_size`` stays within ``target_logits_bytes``."""
    if num_tokens <= 0 or hidden_size <= 0 or vocab_size <= 0 or element_size <= 0:
        return 1
    min_inc = math.ceil(num_tokens / _floor_pow2(target_logits_bytes // (vocab_size * element_size)))
    return (
        max(1, math.ceil(vocab_size / hidden_size))
        if min_inc <= 1
        else max(1, (vocab_size - 1) // (hidden_size * (min_inc - 1)))
    )


def _resolve_quantized_chunk_size(
    num_tokens: int,
    vocab_size: int,
    element_size: int,
    *,
    needs_quantized_bwd: bool,
    target_logits_bytes: int = _TARGET_LOGITS_BYTES,
) -> int:
    """Bound logits and quantized-gradient storage by a power-of-two chunk size."""
    if num_tokens <= 0 or vocab_size <= 0 or element_size <= 0:
        return max(num_tokens, 1)
    if num_tokens <= _floor_pow2(target_logits_bytes // (vocab_size * element_size)):
        return num_tokens
    return min(
        num_tokens,
        max(_floor_pow2(target_logits_bytes // (vocab_size * (element_size + int(needs_quantized_bwd)))), 1),
    )


def _eager_ce_chunk(
    logits_chunk,
    target_chunk,
    loss_slice,
    acc_slice,
    *,
    softcap,
    ignore_index: int,
    label_smoothing: float,
    needs_grad: bool,
) -> torch.Tensor | None:
    """CPU reference matching ``liger_cross_entropy_kernel`` (``reduction='sum'``) for non-CUDA tests."""
    with torch.enable_grad():
        lf = logits_chunk.detach().float().requires_grad_(needs_grad)
        capped = softcap * torch.tanh(lf / softcap) if softcap is not None else lf
        loss_1d = F.cross_entropy(
            capped, target_chunk, ignore_index=ignore_index, reduction="none", label_smoothing=label_smoothing
        )
        loss_slice.copy_(loss_1d.detach())
        acc_slice.copy_(((capped.detach().argmax(dim=-1) == target_chunk) & (target_chunk != ignore_index)).float())
        return torch.autograd.grad(loss_1d.sum(), (lf,))[0].to(dtype=logits_chunk.dtype) if needs_grad else None


class _FrozenQuantizedMuseHeadLoss(torch.autograd.Function):
    """Chunked frozen quantized head loss without full logits or a dense head weight."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        targets: torch.Tensor,
        quantized_weight: FrozenFP8Weight | FrozenNVFP4Weight,
        bwd_mode: FrozenFP8BaseMode,
        softcap: float | None,
        ignore_index: int,
        label_smoothing: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        is_nvfp4 = isinstance(quantized_weight, FrozenNVFP4Weight)
        if not is_nvfp4 and bwd_mode not in ("fp8_bwd", "bf16_bwd"):
            raise ValueError(f"_FrozenQuantizedMuseHeadLoss expected 'fp8_bwd' or 'bf16_bwd', got {bwd_mode!r}")

        x_2d, targets_1d = x.contiguous(), targets.contiguous()
        num_tokens, vocab, device, dtype = x_2d.shape[0], quantized_weight.out_features, x_2d.device, x_2d.dtype
        needs_dx = ctx.needs_input_grad[0]
        chunk_size = _resolve_quantized_chunk_size(
            num_tokens,
            vocab,
            x_2d.element_size(),
            needs_quantized_bwd=needs_dx and (is_nvfp4 or bwd_mode == "fp8_bwd"),
        )

        loss_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device)
        token_accuracy_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device)
        grad_input = torch.empty_like(x_2d) if needs_dx else None
        w_bwd: torch.Tensor | None = None
        use_triton_ce = x_2d.is_cuda
        block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(max(vocab, 1))) if use_triton_ce else 0
        num_warps = 32 if not is_hip() else 16

        for start_idx in range(0, num_tokens, chunk_size):
            end_idx = min(start_idx + chunk_size, num_tokens)
            logits_chunk = (
                quantized_weight.forward(x_2d[start_idx:end_idx])
                if is_nvfp4
                else fp8_rowwise_forward(x_2d[start_idx:end_idx], quantized_weight)
            )

            target_chunk = targets_1d[start_idx:end_idx]
            loss_slice, acc_slice = loss_1d[start_idx:end_idx], token_accuracy_1d[start_idx:end_idx]
            if use_triton_ce:
                liger_cross_entropy_kernel[(end_idx - start_idx,)](
                    X_ptr=logits_chunk,
                    X_stride=logits_chunk.stride(-2),
                    Y_ptr=target_chunk,
                    Y_stride=target_chunk.stride(-1),
                    weight_ptr=None,
                    loss_ptr=loss_slice,
                    z_loss_ptr=None,
                    loss_stride=loss_slice.stride(-1),
                    token_accuracy_ptr=acc_slice,
                    token_accuracy_stride=acc_slice.stride(-1),
                    predicted_tokens_ptr=None,
                    predicted_tokens_stride=0,
                    n_cols=vocab,
                    n_non_ignore=1,
                    sum_non_ignore_weight=1,
                    weight_sum=0.0,
                    ignore_index=ignore_index,
                    lse_square_scale=0.0,
                    label_smoothing=label_smoothing,
                    reduction="sum",
                    softcap=softcap,
                    RETURN_Z_LOSS=False,
                    RETURN_TOKEN_ACCURACY=True,
                    RETURN_PREDICTED_TOKENS=False,
                    HAS_WEIGHT=False,
                    HAS_SOFTCAPPING=softcap is not None,
                    HAS_GRADIENTS=needs_dx,
                    BLOCK_SIZE=block_size,
                    num_warps=num_warps,
                )
                d_logits: torch.Tensor | None = logits_chunk
            else:
                d_logits = _eager_ce_chunk(
                    logits_chunk,
                    target_chunk,
                    loss_slice,
                    acc_slice,
                    softcap=softcap,
                    ignore_index=ignore_index,
                    label_smoothing=label_smoothing,
                    needs_grad=needs_dx,
                )
            del logits_chunk

            if needs_dx:
                assert grad_input is not None and d_logits is not None
                if is_nvfp4:
                    grad_input[start_idx:end_idx].copy_(quantized_weight.backward_dx(d_logits))
                    del d_logits
                elif bwd_mode == "fp8_bwd" and quantized_weight.w_nvfp4_bwd_cache is not None:
                    w_nv, scale_nv, global_nv, hadamard = quantized_weight.w_nvfp4_bwd_cache
                    grad_input[start_idx:end_idx].copy_(
                        _nvfp4_mm(d_logits, w_nv, scale_nv, global_nv, hadamard=hadamard)
                    )
                    del d_logits
                elif bwd_mode == "fp8_bwd":
                    dy_fp8, scale_dy = scale_and_quantize_rowwise_fp8(d_logits, quantized_weight.w_scale_norm)
                    del d_logits
                    # Lazily transpose once after freeing d_logits so single-chunk peak stays below BF16.
                    if w_bwd is None:
                        w_bwd = (
                            quantized_weight.w_col_cache
                            if quantized_weight.w_col_cache is not None
                            else transpose_fp8_col_major(quantized_weight.w_fp8)
                        )
                    dx_chunk = (
                        _scaled_mm_rowwise(dy_fp8, w_bwd, scale_dy, quantized_weight.s_median_1xK, dtype)
                        if dy_fp8.is_cuda
                        else ((dy_fp8.float() @ w_bwd.float()) * scale_dy * quantized_weight.s_median_1xK).to(dtype)
                    )
                    del dy_fp8, scale_dy
                    grad_input[start_idx:end_idx].copy_(dx_chunk)
                    del dx_chunk
                else:
                    if w_bwd is None:
                        w_bwd = dequantize_rowwise_fp8(
                            quantized_weight.w_fp8, quantized_weight.w_scale, out_dtype=dtype
                        )
                    if d_logits.is_cuda:
                        torch.mm(d_logits, w_bwd, out=grad_input[start_idx:end_idx])
                    else:
                        grad_input[start_idx:end_idx].copy_((d_logits.float() @ w_bwd.float()).to(dtype))
                    del d_logits
            else:
                del d_logits

        del w_bwd
        valid_count = (targets_1d != ignore_index).sum()
        token_accuracy = torch.where(
            valid_count > 0,
            token_accuracy_1d.sum() / valid_count.clamp(min=1).float(),
            token_accuracy_1d.new_zeros(()),
        )
        ctx.mark_non_differentiable(token_accuracy)
        if needs_dx:
            ctx.save_for_backward(grad_input)
        return loss_1d.sum(), token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor, _grad_accuracy: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        (grad_input,) = ctx.saved_tensors
        return (
            (grad_input.float() * grad_output.float()).to(dtype=grad_input.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_muse_head_loss(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    output_multiplier: float | None,
    softcap: float | None,
    num_items_in_batch: torch.Tensor | int | None = None,
    sparse_compaction: bool = False,
    quantized_weight: FrozenFP8Weight | FrozenNVFP4Weight | None = None,
    fp8_bwd_mode: FrozenFP8BaseMode | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked fp32 cross-entropy loss and next-token accuracy for a bias-free softcapped head with
    ``output_multiplier`` folded onto ``hidden_states``. Matches ``ForCausalLMLoss`` normalization with or without
    ``num_items_in_batch``."""
    weight_requires_grad = False if quantized_weight is not None else weight.requires_grad
    weight_dtype = quantized_weight.orig_dtype if quantized_weight is not None else weight.dtype

    if shift_labels is None:
        if labels is None:
            raise ValueError("fused_muse_head_loss requires either labels or shift_labels.")
        shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[:, 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.reshape(-1)

    if shift_targets.numel() == 0:
        zero_loss = (shift_hidden.sum() * 0.0).float() + (
            (weight.sum() * 0.0).float() if weight_requires_grad else 0.0
        )
        return zero_loss, shift_hidden.new_zeros((), dtype=torch.float32)

    active_hidden, active_targets = shift_hidden, shift_targets
    if sparse_compaction and not weight_requires_grad and shift_targets.numel() >= _SPARSE_COMPACTION_MIN_TOKENS:
        valid_idx = (shift_targets != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return (shift_hidden.sum() * 0.0).float(), shift_hidden.new_zeros((), dtype=torch.float32)
        if valid_idx.numel() < shift_targets.numel():
            active_hidden, active_targets = (
                shift_hidden.index_select(0, valid_idx),
                shift_targets.index_select(0, valid_idx),
            )

    scaled_hidden = (
        active_hidden * output_multiplier
        if output_multiplier is not None and output_multiplier != 1.0
        else active_hidden
    )
    if scaled_hidden.dtype != weight_dtype:
        scaled_hidden = scaled_hidden.to(weight_dtype)

    targets = active_targets.to(dtype=torch.long).contiguous()
    if quantized_weight is not None:
        bwd_mode = frozen_fp8_base_mode() if fp8_bwd_mode is None else fp8_bwd_mode
        loss_sum, raw_acc = _FrozenQuantizedMuseHeadLoss.apply(
            scaled_hidden.contiguous(), targets, quantized_weight, bwd_mode, softcap, LABEL_IGNORE_INDEX, 0.0
        )
    else:
        result = liger_fused_linear_cross_entropy(
            scaled_hidden.contiguous(),
            weight,
            targets,
            bias=None,
            ignore_index=LABEL_IGNORE_INDEX,
            reduction="sum",
            softcap=softcap,
            accum_dtype=torch.float32,
            return_token_accuracy=True,
            chunk_mem_const=_resolve_chunk_mem_const(
                scaled_hidden.shape[0], scaled_hidden.shape[1], weight.shape[0], scaled_hidden.element_size()
            ),
        )
        loss_sum, raw_acc = result.loss, result.token_accuracy

    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
            if isinstance(num_items_in_batch, torch.Tensor)
            else loss_sum.new_tensor(num_items_in_batch, dtype=loss_sum.dtype)
        )
        denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    else:
        denom = (targets != LABEL_IGNORE_INDEX).sum().clamp(min=1).to(dtype=loss_sum.dtype)

    # Liger divides by total_n_non_ignore without clamping, yielding NaN on an all-masked batch.
    return loss_sum / denom, torch.nan_to_num(raw_acc.detach(), nan=0.0).to(torch.float32)
