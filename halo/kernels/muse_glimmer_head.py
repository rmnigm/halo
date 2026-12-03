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
    quantize_rowwise_fp8,
    scale_and_quantize_rowwise_fp8,
    transpose_fp8_col_major,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Liger FLCE already syncs on target_mask.sum().item(), so compacting masked rows pays off down to short sequences.
_SPARSE_COMPACTION_MIN_TOKENS = 128
# Transient logits cap (~789 MiB for chunk_size=2048 bf16 or 1024 fp32 at V=202,048), avoiding Liger's default
# chunk_mem_const=1 16x lm_head.weight reread thrashing while keeping peak memory bounded at 16k-32k.
_TARGET_LOGITS_BYTES = 800 * 1024 * 1024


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
    max_tokens = target_logits_bytes // (vocab_size * element_size)
    target_tokens = 1 << (max_tokens.bit_length() - 1) if max_tokens >= 1 else 1
    min_inc_factor = math.ceil(num_tokens / target_tokens)
    if min_inc_factor <= 1:
        return max(1, math.ceil(vocab_size / hidden_size))
    return max(1, (vocab_size - 1) // (hidden_size * (min_inc_factor - 1)))


def _resolve_fp8_chunk_size(
    num_tokens: int,
    vocab_size: int,
    element_size: int,
    *,
    needs_fp8_bwd: bool,
    target_logits_bytes: int = _TARGET_LOGITS_BYTES,
) -> int:
    """Power-of-two chunk size capping transient ``logits`` (+ ``dy_fp8`` when multi-chunk) within
    ``target_logits_bytes``."""
    if num_tokens <= 0 or vocab_size <= 0 or element_size <= 0:
        return max(num_tokens, 1)
    single_max = target_logits_bytes // (vocab_size * element_size)
    single_cap = 1 << (single_max.bit_length() - 1) if single_max >= 1 else 1
    if num_tokens <= single_cap:
        return num_tokens
    bytes_per_elem = element_size + (1 if needs_fp8_bwd else 0)
    multi_max = target_logits_bytes // (vocab_size * bytes_per_elem)
    multi_cap = 1 << (multi_max.bit_length() - 1) if multi_max >= 1 else 1
    return min(num_tokens, max(multi_cap, 1))


def _eager_ce_chunk(
    logits_chunk: torch.Tensor,
    target_chunk: torch.Tensor,
    loss_1d_slice: torch.Tensor,
    acc_1d_slice: torch.Tensor,
    *,
    softcap: float | None,
    ignore_index: int,
    label_smoothing: float,
    needs_grad: bool,
) -> torch.Tensor | None:
    """CPU reference matching ``liger_cross_entropy_kernel`` (``reduction='sum'``) for non-CUDA tests."""
    with torch.enable_grad():
        logits_f = logits_chunk.detach().float().requires_grad_(needs_grad)
        capped = softcap * torch.tanh(logits_f / softcap) if softcap is not None else logits_f
        per_token_loss = F.cross_entropy(
            capped,
            target_chunk,
            ignore_index=ignore_index,
            reduction="none",
            label_smoothing=label_smoothing,
        )
        loss_1d_slice.copy_(per_token_loss.detach())
        valid = target_chunk != ignore_index
        acc_1d_slice.copy_(((capped.detach().argmax(dim=-1) == target_chunk) & valid).to(torch.float32))
        if not needs_grad:
            return None
        (d_logits,) = torch.autograd.grad(per_token_loss.sum(), (logits_f,))
        return d_logits.to(dtype=logits_chunk.dtype)


class _FrozenFP8MuseHeadLoss(torch.autograd.Function):
    """Chunked row-wise FP8 ``lm_head`` forward + Liger CE + adjoint FP8/BF16 ``dx`` without materializing full
    ``[BT, V]`` logits or storing a BF16 ``[V, H]`` head weight."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        targets: torch.Tensor,
        fp8_weight: FrozenFP8Weight,
        bwd_mode: FrozenFP8BaseMode,
        softcap: float | None,
        ignore_index: int,
        label_smoothing: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if bwd_mode not in ("fp8_bwd", "bf16_bwd"):
            raise ValueError(f"_FrozenFP8MuseHeadLoss expected 'fp8_bwd' or 'bf16_bwd', got {bwd_mode!r}")

        x_2d = x.contiguous()
        targets_1d = targets.contiguous()
        num_tokens = x_2d.shape[0]
        vocab = fp8_weight.out_features
        device = x_2d.device
        dtype = x_2d.dtype
        needs_dx = ctx.needs_input_grad[0]

        chunk_size = _resolve_fp8_chunk_size(
            num_tokens,
            vocab,
            x_2d.element_size(),
            needs_fp8_bwd=needs_dx and bwd_mode == "fp8_bwd",
        )

        loss_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device)
        token_accuracy_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device)
        grad_input = torch.empty_like(x_2d) if needs_dx else None

        w_t = fp8_weight.w_fp8.t()
        scale_b = fp8_weight.w_scale.view(1, vocab)
        w_bwd: torch.Tensor | None = None
        use_triton_ce = x_2d.is_cuda
        block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(max(vocab, 1))) if use_triton_ce else 0
        num_warps = 32 if not is_hip() else 16

        for start_idx in range(0, num_tokens, chunk_size):
            end_idx = min(start_idx + chunk_size, num_tokens)
            x_chunk = x_2d[start_idx:end_idx]
            target_chunk = targets_1d[start_idx:end_idx]

            x_fp8, scale_x = quantize_rowwise_fp8(x_chunk)
            if x_fp8.is_cuda:
                logits_chunk = _scaled_mm_rowwise(x_fp8, w_t, scale_x, scale_b, dtype)
            else:
                logits_chunk = ((x_fp8.float() @ w_t.float()) * scale_x * scale_b).to(dtype)
            del x_fp8, scale_x

            loss_1d_slice = loss_1d[start_idx:end_idx]
            acc_1d_slice = token_accuracy_1d[start_idx:end_idx]
            if use_triton_ce:
                liger_cross_entropy_kernel[(end_idx - start_idx,)](
                    X_ptr=logits_chunk,
                    X_stride=logits_chunk.stride(-2),
                    Y_ptr=target_chunk,
                    Y_stride=target_chunk.stride(-1),
                    weight_ptr=None,
                    loss_ptr=loss_1d_slice,
                    z_loss_ptr=None,
                    loss_stride=loss_1d_slice.stride(-1),
                    token_accuracy_ptr=acc_1d_slice,
                    token_accuracy_stride=acc_1d_slice.stride(-1),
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
                d_logits_chunk: torch.Tensor | None = logits_chunk
            else:
                d_logits_chunk = _eager_ce_chunk(
                    logits_chunk,
                    target_chunk,
                    loss_1d_slice,
                    acc_1d_slice,
                    softcap=softcap,
                    ignore_index=ignore_index,
                    label_smoothing=label_smoothing,
                    needs_grad=needs_dx,
                )
            del logits_chunk

            if needs_dx:
                assert grad_input is not None and d_logits_chunk is not None
                if bwd_mode == "fp8_bwd":
                    dy_fp8, scale_dy = scale_and_quantize_rowwise_fp8(d_logits_chunk, fp8_weight.w_scale_norm)
                    del d_logits_chunk
                    # Lazily transpose once after freeing d_logits_chunk so single-chunk peak stays below BF16.
                    if w_bwd is None:
                        w_bwd = (
                            fp8_weight.w_col_cache
                            if fp8_weight.w_col_cache is not None
                            else transpose_fp8_col_major(fp8_weight.w_fp8)
                        )
                    if dy_fp8.is_cuda:
                        dx_chunk = _scaled_mm_rowwise(dy_fp8, w_bwd, scale_dy, fp8_weight.s_median_1xK, dtype)
                    else:
                        dx_chunk = ((dy_fp8.float() @ w_bwd.float()) * scale_dy * fp8_weight.s_median_1xK).to(dtype)
                    del dy_fp8, scale_dy
                    grad_input[start_idx:end_idx].copy_(dx_chunk)
                    del dx_chunk
                else:
                    if w_bwd is None:
                        w_bwd = dequantize_rowwise_fp8(fp8_weight.w_fp8, fp8_weight.w_scale, out_dtype=dtype)
                    if d_logits_chunk.is_cuda:
                        torch.mm(d_logits_chunk, w_bwd, out=grad_input[start_idx:end_idx])
                    else:
                        grad_input[start_idx:end_idx].copy_((d_logits_chunk.float() @ w_bwd.float()).to(dtype))
                    del d_logits_chunk
            else:
                del d_logits_chunk

        del w_bwd

        loss_sum = loss_1d.sum()
        valid_count = (targets_1d != ignore_index).sum()
        token_accuracy = torch.where(
            valid_count > 0,
            token_accuracy_1d.sum() / valid_count.clamp(min=1).to(dtype=torch.float32),
            token_accuracy_1d.new_zeros(()),
        )

        ctx.mark_non_differentiable(token_accuracy)
        if needs_dx:
            ctx.save_for_backward(grad_input)
        return loss_sum, token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor, _grad_accuracy: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        (grad_input,) = ctx.saved_tensors
        dx = (grad_input.float() * grad_output.float()).to(dtype=grad_input.dtype)
        return dx, None, None, None, None, None, None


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
    fp8_weight: FrozenFP8Weight | None = None,
    fp8_bwd_mode: FrozenFP8BaseMode | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked fp32 cross-entropy loss and next-token accuracy for a bias-free softcapped head with
    ``output_multiplier`` folded onto ``hidden_states``. Matches ``ForCausalLMLoss`` normalization with or without
    ``num_items_in_batch``."""
    weight_requires_grad = False if fp8_weight is not None else weight.requires_grad
    weight_dtype = fp8_weight.orig_dtype if fp8_weight is not None else weight.dtype

    if shift_labels is None:
        if labels is None:
            raise ValueError("fused_muse_head_loss requires either labels or shift_labels.")
        shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[:, 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.reshape(-1)

    if shift_targets.numel() == 0:
        zero_loss = (shift_hidden.sum() * 0.0).float()
        if weight_requires_grad:
            zero_loss = zero_loss + (weight.sum() * 0.0).float()
        return zero_loss, shift_hidden.new_zeros((), dtype=torch.float32)

    active_hidden = shift_hidden
    active_targets = shift_targets
    if sparse_compaction and not weight_requires_grad and shift_targets.numel() >= _SPARSE_COMPACTION_MIN_TOKENS:
        valid_idx = (shift_targets != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return (shift_hidden.sum() * 0.0).float(), shift_hidden.new_zeros((), dtype=torch.float32)
        if valid_idx.numel() < shift_targets.numel():
            active_hidden = shift_hidden.index_select(0, valid_idx)
            active_targets = shift_targets.index_select(0, valid_idx)

    scaled_hidden = (
        active_hidden * output_multiplier
        if output_multiplier is not None and output_multiplier != 1.0
        else active_hidden
    )
    if scaled_hidden.dtype != weight_dtype:
        scaled_hidden = scaled_hidden.to(weight_dtype)

    targets = active_targets.to(dtype=torch.long).contiguous()
    if fp8_weight is not None:
        bwd_mode = frozen_fp8_base_mode() if fp8_bwd_mode is None else fp8_bwd_mode
        loss_sum, raw_token_accuracy = _FrozenFP8MuseHeadLoss.apply(
            scaled_hidden.contiguous(),
            targets,
            fp8_weight,
            bwd_mode,
            softcap,
            LABEL_IGNORE_INDEX,
            0.0,
        )
    else:
        chunk_mem_const = _resolve_chunk_mem_const(
            scaled_hidden.shape[0],
            scaled_hidden.shape[1],
            weight.shape[0],
            scaled_hidden.element_size(),
        )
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
            chunk_mem_const=chunk_mem_const,
        )
        loss_sum = result.loss
        raw_token_accuracy = result.token_accuracy

    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
            if isinstance(num_items_in_batch, torch.Tensor)
            else loss_sum.new_tensor(num_items_in_batch, dtype=loss_sum.dtype)
        )
        denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        loss = loss_sum / denom
    else:
        valid_count = (targets != LABEL_IGNORE_INDEX).sum().clamp(min=1).to(dtype=loss_sum.dtype)
        loss = loss_sum / valid_count

    # Liger divides by total_n_non_ignore without clamping, yielding NaN on an all-masked batch.
    token_accuracy = torch.nan_to_num(raw_token_accuracy.detach(), nan=0.0).to(torch.float32)
    return loss, token_accuracy
