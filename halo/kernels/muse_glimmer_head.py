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

from halo.kernels.frozen_lora_linear import (
    FrozenFP8Weight,
    fp8_mm,
    fp8_rowwise_forward,
    fp8_weight_uses_nvfp4_bwd,
    scale_and_quantize_rowwise_fp8,
)
from halo.kernels.frozen_nvfp4_linear import nvfp4_mm_prequant, quantize_nvfp4_swizzled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_dropout_linear import SUPPORTED_DTYPES

# Compact masked rows only once the head GEMM outweighs nonzero() host-sync overhead.
_SPARSE_COMPACTION_MIN_TOKENS = 2048
_TARGET_LOGITS_BYTES = 800 * 1024 * 1024


def _floor_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1) if n >= 1 else 1


def _resolve_chunk_mem_const(
    num_tokens, hidden_size, vocab_size, element_size, *, target_logits_bytes=_TARGET_LOGITS_BYTES
) -> int:
    if num_tokens <= 0 or hidden_size <= 0 or vocab_size <= 0 or element_size <= 0:
        return 1
    min_inc = math.ceil(num_tokens / _floor_pow2(target_logits_bytes // (vocab_size * element_size)))
    if min_inc <= 1:
        return max(1, math.ceil(vocab_size / hidden_size))
    return max(1, (vocab_size - 1) // (hidden_size * (min_inc - 1)))


def _resolve_quantized_chunk_size(
    num_tokens, vocab_size, element_size, *, needs_quantized_bwd, target_logits_bytes=_TARGET_LOGITS_BYTES
) -> int:
    if num_tokens <= 0 or vocab_size <= 0 or element_size <= 0:
        return max(num_tokens, 1)
    if num_tokens <= _floor_pow2(target_logits_bytes // (vocab_size * element_size)):
        return num_tokens
    denom = vocab_size * (element_size + int(needs_quantized_bwd))
    return _floor_pow2(target_logits_bytes // denom)


def _ce_chunk(logits, targets, loss, acc, softcap, needs_dx):
    if logits.size(0) != targets.numel() or logits.stride(1) != 1:
        raise ValueError("CE requires one contiguous vocabulary row per target.")
    if logits.is_cuda:
        vocab = logits.size(1)
        liger_cross_entropy_kernel[(targets.numel(),)](
            logits, logits.stride(0), targets, targets.stride(0), None,
            loss, None, loss.stride(0), acc, acc.stride(0), None, 0,
            n_cols=vocab, n_non_ignore=1, sum_non_ignore_weight=1, weight_sum=0.0,
            ignore_index=LABEL_IGNORE_INDEX, lse_square_scale=0.0, label_smoothing=0.0, reduction="sum",
            softcap=softcap, RETURN_Z_LOSS=False, RETURN_TOKEN_ACCURACY=True, RETURN_PREDICTED_TOKENS=False,
            HAS_WEIGHT=False, HAS_SOFTCAPPING=softcap is not None, HAS_GRADIENTS=needs_dx,
            BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab)), num_warps=16 if is_hip() else 32,
        )  # fmt: skip
        return logits
    with torch.enable_grad():
        x = logits.detach().float().requires_grad_(needs_dx)
        capped = softcap * torch.tanh(x / softcap) if softcap is not None else x
        losses = F.cross_entropy(capped, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="none")
        loss.copy_(losses.detach())
        acc.copy_(capped.detach().argmax(dim=-1) == targets)
        return torch.autograd.grad(losses.sum(), x)[0].to(logits.dtype) if needs_dx else None


def warm_muse_head_ce(weight: torch.Tensor, softcap: float | None) -> None:
    """Warm the same direct Liger calls the frozen head makes, without packing its weights."""
    targets = torch.zeros(1, dtype=torch.long, device=weight.device)
    loss = targets.float()
    for needs_dx in (True, False):
        _ce_chunk(weight.new_zeros((1, weight.size(0))), targets, loss, torch.empty_like(loss), softcap, needs_dx)


class _FrozenQuantizedMuseHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, targets: torch.Tensor, qw: FrozenFP8Weight, softcap: float | None):
        n, dtype = x.size(0), x.dtype
        needs_dx = ctx.needs_input_grad[0]
        chunk = _resolve_quantized_chunk_size(n, qw.out_features, x.element_size(), needs_quantized_bwd=needs_dx)
        loss = x.new_zeros((n,), dtype=torch.float32)
        acc = torch.empty_like(loss)
        grad_in = torch.empty_like(x) if needs_dx else None
        backward_weight = None
        use_nvfp4 = fp8_weight_uses_nvfp4_bwd(qw)
        for start in range(0, n, chunk):
            rows = slice(start, start + chunk)
            dy = _ce_chunk(fp8_rowwise_forward(x[rows], qw), targets[rows], loss[rows], acc[rows], softcap, needs_dx)
            if not needs_dx:
                del dy
                continue
            # Release the logits plane before materializing a streamed weight once for all chunks.
            payload = quantize_nvfp4_swizzled(dy) if use_nvfp4 else scale_and_quantize_rowwise_fp8(dy, qw.w_scale_norm)
            del dy
            if backward_weight is None:
                backward_weight = qw.nvfp4_backward() if use_nvfp4 else qw.fp8_backward()
            if use_nvfp4:
                dx = nvfp4_mm_prequant(*payload, *backward_weight, dtype)
            else:
                dx = fp8_mm(payload[0], backward_weight, payload[1], qw.s_median_1xK, dtype)
            grad_in[rows].copy_(dx)
            del payload, dx
        if needs_dx:
            ctx.save_for_backward(grad_in)
        correct = acc.sum()
        ctx.mark_non_differentiable(correct)
        return loss.sum(), correct

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output, _grad_accuracy):
        (grad_in,) = ctx.saved_tensors
        out, scale = torch.empty_like(grad_in), grad_output.float()
        # Scale before the low-precision cast. Retained graphs must see the same unscaled gradient.
        for start in range(0, grad_in.size(0), 2048):
            rows = slice(start, start + 2048)
            out[rows].copy_(grad_in[rows].float() * scale)
        return out, None, None, None


def fused_muse_head_loss(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    output_multiplier: float | None,
    softcap: float | None,
    num_items_in_batch: torch.Tensor | int | None = None,
    sparse_compaction: bool = True,
    quantized_weight: FrozenFP8Weight | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked fp32 cross-entropy loss and next-token accuracy for a bias-free softcapped head."""
    h, qw = hidden_states, quantized_weight
    if not isinstance(h, torch.Tensor) or h.ndim != 3 or h.dtype not in SUPPORTED_DTYPES:
        raise ValueError("hidden_states must be a floating [batch, sequence, hidden] tensor (fp16, bf16 or fp32).")
    b, seq, width = h.shape
    w = weight if qw is None else qw.w_fp8
    dtype = getattr(weight, "dtype", None) if qw is None else qw.orig_dtype
    valid_weight = isinstance(w, torch.Tensor) and w.ndim == 2 and w.numel() > 0 and w.size(1) == width
    if not valid_weight or w.device != h.device or dtype not in SUPPORTED_DTYPES:
        raise ValueError("Head weight must be [vocab, hidden] on the hidden_states device.")
    if labels is None and shift_labels is None:
        raise ValueError("fused_muse_head_loss requires either labels or shift_labels.")
    for name, t in (("labels", labels), ("shift_labels", shift_labels)):
        if t is None:
            continue
        matched = isinstance(t, torch.Tensor) and t.shape == (b, seq) and t.device == h.device
        if not matched or t.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be int32 or int64 with shape {(b, seq)} on {h.device}.")

    shifted = shift_labels is None
    targets = (labels[:, 1:] if shifted else shift_labels).reshape(-1)
    train_w = qw is None and weight.requires_grad
    valid = None
    if sparse_compaction and not train_w and targets.numel() >= _SPARSE_COMPACTION_MIN_TOKENS:
        idx = (targets != LABEL_IGNORE_INDEX).nonzero().flatten()
        valid = h.new_full((), idx.numel(), dtype=torch.float32)
        if idx.numel() < targets.numel():
            targets = targets.index_select(0, idx)
            # Flattened shifted rows omit the last hidden state of each preceding sequence.
            rows = idx + idx // (seq - 1) if shifted and b > 1 else idx
            h = h.reshape(-1, width).index_select(0, rows)
    if not targets.numel():
        zero = h[:, :0].sum().float()
        return zero + (weight[:0].sum().float() if train_w else 0.0), zero.detach()
    if h.ndim == 3:
        h = (h[:, :-1] if shifted else h).reshape(-1, width)
    if h.size(0) != targets.numel():
        raise ValueError("Shifted target count does not match hidden rows.")
    if output_multiplier not in (None, 1.0):
        h = h * output_multiplier
    h, targets = h.to(dtype).contiguous(), targets.long().contiguous()
    if targets.is_cuda:
        in_vocab = (targets >= 0) & (targets < w.size(0))
        torch._assert_async((in_vocab | (targets == LABEL_IGNORE_INDEX)).all(), "Head target outside vocabulary")
    if valid is None and (qw is not None or num_items_in_batch is None):
        valid = (targets != LABEL_IGNORE_INDEX).sum().clamp_min(1).float()
    if qw is not None:
        loss, correct = _FrozenQuantizedMuseHeadLoss.apply(h, targets, qw, softcap)
        acc = correct / valid
    else:
        result = liger_fused_linear_cross_entropy(
            h,
            weight,
            targets,
            bias=None,
            ignore_index=LABEL_IGNORE_INDEX,
            reduction="sum",
            softcap=softcap,
            accum_dtype=torch.float32,
            return_token_accuracy=True,
            chunk_mem_const=_resolve_chunk_mem_const(h.size(0), width, w.size(0), h.element_size()),
        )
        loss, acc = result.loss, result.token_accuracy
    denom = valid
    if isinstance(num_items_in_batch, torch.Tensor):
        count = num_items_in_batch.to(loss)
        denom = torch.where(count > 0, count, 1.0)
    elif num_items_in_batch is not None:
        denom = loss.new_full((), max(1, num_items_in_batch))
    return loss / denom, torch.nan_to_num(acc.detach(), nan=0.0).float()
