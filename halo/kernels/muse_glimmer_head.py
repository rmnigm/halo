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
    fp8_rowwise_forward,
    scale_and_quantize_rowwise_fp8,
    scaled_mm_rowwise,
    transpose_fp8_col_major,
)
from halo.kernels.frozen_nvfp4_linear import nvfp4_mm_prequant, quantize_bwd_from_fp8, quantize_nvfp4_swizzled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Compact masked rows only once the head GEMM outweighs nonzero() host-sync overhead.
_SPARSE_COMPACTION_MIN_TOKENS = 2048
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
    if num_tokens <= 0 or hidden_size <= 0 or vocab_size <= 0 or element_size <= 0:
        return 1
    min_inc = math.ceil(num_tokens / _floor_pow2(target_logits_bytes // (vocab_size * element_size)))
    if min_inc <= 1:
        return max(1, math.ceil(vocab_size / hidden_size))
    return max(1, (vocab_size - 1) // (hidden_size * (min_inc - 1)))


def _resolve_quantized_chunk_size(
    num_tokens: int,
    vocab_size: int,
    element_size: int,
    *,
    needs_quantized_bwd: bool,
    target_logits_bytes: int = _TARGET_LOGITS_BYTES,
) -> int:
    if num_tokens <= 0 or vocab_size <= 0 or element_size <= 0:
        return max(num_tokens, 1)
    if num_tokens <= _floor_pow2(target_logits_bytes // (vocab_size * element_size)):
        return num_tokens
    denom = vocab_size * (element_size + int(needs_quantized_bwd))
    return min(num_tokens, max(_floor_pow2(target_logits_bytes // denom), 1))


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
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        targets: torch.Tensor,
        qw: FrozenFP8Weight,
        softcap: float | None,
        ignore_index: int,
        label_smoothing: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d, targets_1d = x.contiguous(), targets.contiguous()
        n_tok, vocab, dev, dt = x_2d.shape[0], qw.out_features, x_2d.device, x_2d.dtype
        needs_dx = ctx.needs_input_grad[0]
        chunk_size = _resolve_quantized_chunk_size(n_tok, vocab, x_2d.element_size(), needs_quantized_bwd=needs_dx)

        loss_1d = torch.zeros(n_tok, dtype=torch.float32, device=dev)
        acc_1d = torch.zeros(n_tok, dtype=torch.float32, device=dev)
        grad_in = torch.empty_like(x_2d) if needs_dx else None
        w_bwd: torch.Tensor | None = None
        w_nvfp4 = qw.w_nvfp4_bwd_cache
        use_nvfp4 = w_nvfp4 is not None or (qw.w_col_cache is None and qw.uses_nvfp4_bwd_cache)
        use_triton = x_2d.is_cuda
        block_sz = min(MAX_FUSED_SIZE, triton.next_power_of_2(max(vocab, 1))) if use_triton else 0
        num_warps = 16 if is_hip() else 32

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            logits = fp8_rowwise_forward(x_2d[start:end], qw)
            t_ch, l_sl, a_sl = targets_1d[start:end], loss_1d[start:end], acc_1d[start:end]
            if use_triton:
                liger_cross_entropy_kernel[(end - start,)](
                    X_ptr=logits,
                    X_stride=logits.stride(-2),
                    Y_ptr=t_ch,
                    Y_stride=t_ch.stride(-1),
                    weight_ptr=None,
                    loss_ptr=l_sl,
                    z_loss_ptr=None,
                    loss_stride=l_sl.stride(-1),
                    token_accuracy_ptr=a_sl,
                    token_accuracy_stride=a_sl.stride(-1),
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
                    BLOCK_SIZE=block_sz,
                    num_warps=num_warps,
                )
                d_logits: torch.Tensor | None = logits
            else:
                d_logits = _eager_ce_chunk(
                    logits,
                    t_ch,
                    l_sl,
                    a_sl,
                    softcap=softcap,
                    ignore_index=ignore_index,
                    label_smoothing=label_smoothing,
                    needs_grad=needs_dx,
                )
            del logits

            if needs_dx:
                assert grad_in is not None and d_logits is not None
                if use_nvfp4:
                    q_dy, s_dy, g_dy = quantize_nvfp4_swizzled(d_logits)
                    del d_logits
                    if w_nvfp4 is None:
                        w_nvfp4 = quantize_bwd_from_fp8(
                            qw.w_fp8, qw.w_scale, out_dtype=qw.orig_dtype, global_scale=qw.nvfp4_bwd_global_scale
                        )
                    grad_in[start:end].copy_(nvfp4_mm_prequant(q_dy, s_dy, g_dy, *w_nvfp4, dt))
                    del q_dy, s_dy, g_dy
                else:
                    dy_fp8, s_dy = scale_and_quantize_rowwise_fp8(d_logits, qw.w_scale_norm)
                    del d_logits
                    if w_bwd is None:
                        w_bwd = qw.w_col_cache if qw.w_col_cache is not None else transpose_fp8_col_major(qw.w_fp8)
                    dx_ch = (
                        scaled_mm_rowwise(dy_fp8, w_bwd, s_dy, qw.s_median_1xK, dt)
                        if dy_fp8.is_cuda
                        else ((dy_fp8.float() @ w_bwd.float()) * s_dy * qw.s_median_1xK).to(dt)
                    )
                    del dy_fp8, s_dy
                    grad_in[start:end].copy_(dx_ch)
                    del dx_ch
            else:
                del d_logits

        del w_bwd, w_nvfp4
        valid = (targets_1d != ignore_index).sum()
        acc = torch.where(valid > 0, acc_1d.sum() / valid.clamp(min=1).float(), acc_1d.new_zeros(()))
        ctx.mark_non_differentiable(acc)
        if needs_dx:
            ctx.save_for_backward(grad_in)
        return loss_1d.sum(), acc

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor, _grad_accuracy: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        (grad_in,) = ctx.saved_tensors
        return (grad_in.float() * grad_output.float()).to(dtype=grad_in.dtype), None, None, None, None, None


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
    w_req_grad = False if quantized_weight is not None else weight.requires_grad
    w_dt = quantized_weight.orig_dtype if quantized_weight is not None else weight.dtype

    if shift_labels is None:
        if labels is None:
            raise ValueError("fused_muse_head_loss requires either labels or shift_labels.")
        sh_h, sh_t = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1]), labels[:, 1:].reshape(-1)
    else:
        sh_h, sh_t = hidden_states.reshape(-1, hidden_states.shape[-1]), shift_labels.reshape(-1)

    if sh_t.numel() == 0:
        z = (sh_h.sum() * 0.0).float() + ((weight.sum() * 0.0).float() if w_req_grad else 0.0)
        return z, sh_h.new_zeros((), dtype=torch.float32)

    act_h, act_t = sh_h, sh_t
    if sparse_compaction and not w_req_grad and sh_t.numel() >= _SPARSE_COMPACTION_MIN_TOKENS:
        valid_idx = (sh_t != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return (sh_h.sum() * 0.0).float(), sh_h.new_zeros((), dtype=torch.float32)
        if valid_idx.numel() < sh_t.numel():
            act_h, act_t = sh_h.index_select(0, valid_idx), sh_t.index_select(0, valid_idx)

    scaled_h = act_h * output_multiplier if output_multiplier not in (None, 1.0) else act_h
    if scaled_h.dtype != w_dt:
        scaled_h = scaled_h.to(w_dt)

    targets = act_t.to(dtype=torch.long).contiguous()
    if quantized_weight is not None:
        loss_sum, raw_acc = _FrozenQuantizedMuseHeadLoss.apply(
            scaled_h.contiguous(), targets, quantized_weight, softcap, LABEL_IGNORE_INDEX, 0.0
        )
    else:
        res = liger_fused_linear_cross_entropy(
            scaled_h.contiguous(),
            weight,
            targets,
            bias=None,
            ignore_index=LABEL_IGNORE_INDEX,
            reduction="sum",
            softcap=softcap,
            accum_dtype=torch.float32,
            return_token_accuracy=True,
            chunk_mem_const=_resolve_chunk_mem_const(
                scaled_h.shape[0], scaled_h.shape[1], weight.shape[0], scaled_h.element_size()
            ),
        )
        loss_sum, raw_acc = res.loss, res.token_accuracy

    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
            if isinstance(num_items_in_batch, torch.Tensor)
            else loss_sum.new_tensor(num_items_in_batch, dtype=loss_sum.dtype)
        )
        denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    else:
        denom = (targets != LABEL_IGNORE_INDEX).sum().clamp(min=1).to(dtype=loss_sum.dtype)

    return loss_sum / denom, torch.nan_to_num(raw_acc.detach(), nan=0.0).to(torch.float32)
