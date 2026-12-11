"""Fused Triton attention front-end kernels for Gemma 4: single-launch Q/K/V RMSNorm, RoPE, and head transpose
(including single-read ``k_eq_v`` global layers), plus standalone Q/K norm+RoPE+transpose. Every kernel uses exact
IEEE fp32 ``1 / sqrt``, 64-bit pointer offsets, deterministic zero-atomic partial-group ``dW``, and eager fallbacks."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.gemma4_norms import (
    HAS_TRITON,
    SUPPORTED_DTYPES,
    is_triton_eligible,
    reduce_stacked_pdw,
    resolve_dw_groups,
    rms_norm_gemma_eager,
    tl,
    triton,
    triton_jit,
)

# Register-resident head-dim ceiling (half_d <= 2048); Gemma 4 uses D=256 (sliding) and D=512 (global).
_MAX_HEAD_DIM = 4096


def _ensure_last_contig(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _promote_rope_dtype(act_dtype: torch.dtype, cos: torch.Tensor, sin: torch.Tensor) -> torch.dtype:
    return torch.promote_types(act_dtype, torch.promote_types(cos.dtype, sin.dtype))


def _require_rope_shapes(
    batch: int, seq_len: int, head_dim: int, device: torch.device, cos: torch.Tensor, sin: torch.Tensor, name: str
) -> None:
    if cos.ndim != 3 or sin.ndim != 3 or cos.shape != sin.shape:
        raise ValueError(
            f"{name}: cos {tuple(cos.shape)} and sin {tuple(sin.shape)} must be matching 3D [B, S, D] tensors"
        )
    if cos.shape[0] not in (1, batch) or cos.shape[1] != seq_len or cos.shape[2] != head_dim:
        raise ValueError(
            f"{name}: cos/sin shape {tuple(cos.shape)} incompatible with [B={batch}, S={seq_len}, D={head_dim}]"
        )
    if cos.device != device or sin.device != device:
        raise ValueError(f"{name}: cos ({cos.device}) and sin ({sin.device}) must match input device {device}")


def _require_head_weight(weight: torch.Tensor, head_dim: int, device: torch.device, name: str) -> None:
    if weight.ndim != 1 or weight.shape[0] != head_dim:
        raise ValueError(f"{name}: weight shape {tuple(weight.shape)} incompatible with head_dim={head_dim}")
    if weight.device != device:
        raise ValueError(f"{name}: weight on {weight.device} does not match input on {device}")


def _require_qk_inputs(x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    if x.ndim != 4:
        raise ValueError(f"fused_qk_norm_rope_transpose: expected 4D [B, S, H, D] input, got shape {tuple(x.shape)}")
    batch, seq_len, _, head_dim = x.shape
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"fused_qk_norm_rope_transpose: head_dim must be positive and even, got {head_dim}")
    _require_head_weight(weight, head_dim, x.device, "fused_qk_norm_rope_transpose (weight)")
    _require_rope_shapes(batch, seq_len, head_dim, x.device, cos, sin, "fused_qk_norm_rope_transpose")


def _require_qkv_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(
            f"fused_gemma4_qkv_prep: expected 4D [B, S, H, D] q and k, got {tuple(q.shape)} and {tuple(k.shape)}"
        )
    batch, seq_len, _, head_dim = q.shape
    if k.shape[0] != batch or k.shape[1] != seq_len or k.shape[3] != head_dim or k.device != q.device:
        raise ValueError(
            f"fused_gemma4_qkv_prep: k ({tuple(k.shape)}, {k.device}) incompatible with q ({tuple(q.shape)}, {q.device})"
        )
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"fused_gemma4_qkv_prep: head_dim must be positive and even, got {head_dim}")
    if v is not None and (v.shape != k.shape or v.device != k.device):
        raise ValueError(
            f"fused_gemma4_qkv_prep: v ({tuple(v.shape)}, {v.device}) does not match k ({tuple(k.shape)}, {k.device})"
        )
    _require_head_weight(w_q, head_dim, q.device, "fused_gemma4_qkv_prep (w_q)")
    _require_head_weight(w_k, head_dim, k.device, "fused_gemma4_qkv_prep (w_k)")
    _require_rope_shapes(batch, seq_len, head_dim, q.device, cos, sin, "fused_gemma4_qkv_prep")


def _attn_launch_config(half_d: int) -> tuple[int, int]:
    block_half = max(triton.next_power_of_2(max(half_d, 1)), 16)
    num_warps = 4 if block_half <= 256 else (8 if block_half <= 1024 else 16)
    return block_half, num_warps


def _apply_rope_eager(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x_rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos.unsqueeze(2)) + (x_rot * sin.unsqueeze(2))


# --------------------------------------------------------------------------------------------------------------------
# 1. Fused Q/K/V Norm + RoPE + Head Transpose (Sliding & Global k_eq_v)
# --------------------------------------------------------------------------------------------------------------------


@triton_jit(do_not_specialize=["S", "H_q", "H_kv", "stride_cos_b", "stride_sin_b"])
def _gemma4_qkv_prep_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    rstd_v_ptr,
    S,
    H_q,
    H_kv,
    half_d,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    eps,
    K_EQ_V: tl.constexpr,
    OUT_BSHD: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    z64 = tl.full([], 0, tl.int64)
    tok = tl.program_id(0).to(tl.int64)
    s_i64 = z64 + S
    b = tok // s_i64
    s = tok % s_i64
    hq_i64 = z64 + H_q
    hkv_i64 = z64 + H_kv
    half_i64 = z64 + half_d
    head_dim = 2 * half_i64
    cols = tl.arange(0, BLOCK_HALF)
    mask = cols < half_d

    q_dtype = q_ptr.dtype.element_ty
    k_dtype = k_ptr.dtype.element_ty
    v_dtype = v_ptr.dtype.element_ty
    q_out_dtype = q_out_ptr.dtype.element_ty
    k_out_dtype = k_out_ptr.dtype.element_ty

    # Load RoPE cos/sin once per token and reuse across all Q and K heads.
    cos_base = b * stride_cos_b + s * stride_cos_s
    sin_base = b * stride_sin_b + s * stride_sin_s
    c1 = tl.load(cos_ptr + cos_base + cols, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cos_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + sin_base + cols, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + sin_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)

    wq1 = tl.load(wq_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    wq2 = tl.load(wq_ptr + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
    q_tok_base = b * stride_qb + s * stride_qs
    for h_i in range(H_q):
        h = z64 + h_i
        q_in = q_tok_base + h * stride_qh
        q1 = tl.load(q_ptr + q_in + cols, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + q_in + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_q = 1.0 / tl.sqrt(tl.sum(q1 * q1 + q2 * q2, axis=0) / head_dim + eps)
        tl.store(rstd_q_ptr + tok * hq_i64 + h, rstd_q)
        # Round RMSNorm output and each RoPE product to output dtype before add/sub; launched with
        # enable_fp_fusion=False so LLVM emits mul.rn + sub.rn/add.rn instead of fusing fma.rn.bf16
        # across the product rounding boundary (which otherwise shifts ~24% of bf16 outputs by 1 ULP).
        qn1 = (q1 * rstd_q * wq1).to(q_dtype).to(tl.float32)
        qn2 = (q2 * rstd_q * wq2).to(q_dtype).to(tl.float32)
        qy1 = ((qn1 * c1).to(q_out_dtype).to(tl.float32) - (qn2 * s1).to(q_out_dtype).to(tl.float32)).to(q_out_dtype)
        qy2 = ((qn2 * c2).to(q_out_dtype).to(tl.float32) + (qn1 * s2).to(q_out_dtype).to(tl.float32)).to(q_out_dtype)
        q_out = (tok * hq_i64 + h) * head_dim if OUT_BSHD else ((b * hq_i64 + h) * s_i64 + s) * head_dim
        tl.store(q_out_ptr + q_out + cols, qy1, mask=mask)
        tl.store(q_out_ptr + q_out + half_i64 + cols, qy2, mask=mask)

    wk1 = tl.load(wk_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    wk2 = tl.load(wk_ptr + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
    k_tok_base = b * stride_kb + s * stride_ks
    for h_i in range(H_kv):
        h = z64 + h_i
        k_in = k_tok_base + h * stride_kh
        k1 = tl.load(k_ptr + k_in + cols, mask=mask, other=0.0).to(tl.float32)
        k2 = tl.load(k_ptr + k_in + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_k = 1.0 / tl.sqrt(tl.sum(k1 * k1 + k2 * k2, axis=0) / head_dim + eps)
        tl.store(rstd_k_ptr + tok * hkv_i64 + h, rstd_k)
        kh1 = k1 * rstd_k
        kh2 = k2 * rstd_k
        kv_out = (tok * hkv_i64 + h) * head_dim if OUT_BSHD else ((b * hkv_i64 + h) * s_i64 + s) * head_dim
        if K_EQ_V:
            tl.store(v_out_ptr + kv_out + cols, kh1.to(k_dtype), mask=mask)
            tl.store(v_out_ptr + kv_out + half_i64 + cols, kh2.to(k_dtype), mask=mask)
        kn1 = (kh1 * wk1).to(k_dtype).to(tl.float32)
        kn2 = (kh2 * wk2).to(k_dtype).to(tl.float32)
        ky1 = ((kn1 * c1).to(k_out_dtype).to(tl.float32) - (kn2 * s1).to(k_out_dtype).to(tl.float32)).to(k_out_dtype)
        ky2 = ((kn2 * c2).to(k_out_dtype).to(tl.float32) + (kn1 * s2).to(k_out_dtype).to(tl.float32)).to(k_out_dtype)
        tl.store(k_out_ptr + kv_out + cols, ky1, mask=mask)
        tl.store(k_out_ptr + kv_out + half_i64 + cols, ky2, mask=mask)

    if not K_EQ_V:
        v_tok_base = b * stride_vb + s * stride_vs
        for h_i in range(H_kv):
            h = z64 + h_i
            v_in = v_tok_base + h * stride_vh
            v1 = tl.load(v_ptr + v_in + cols, mask=mask, other=0.0).to(tl.float32)
            v2 = tl.load(v_ptr + v_in + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_v = 1.0 / tl.sqrt(tl.sum(v1 * v1 + v2 * v2, axis=0) / head_dim + eps)
            tl.store(rstd_v_ptr + tok * hkv_i64 + h, rstd_v)
            v_out = (tok * hkv_i64 + h) * head_dim if OUT_BSHD else ((b * hkv_i64 + h) * s_i64 + s) * head_dim
            tl.store(v_out_ptr + v_out + cols, (v1 * rstd_v).to(v_dtype), mask=mask)
            tl.store(v_out_ptr + v_out + half_i64 + cols, (v2 * rstd_v).to(v_dtype), mask=mask)


@triton_jit(do_not_specialize=["n_tokens", "S", "H_q", "H_kv", "num_groups", "stride_cos_b", "stride_sin_b"])
def _gemma4_qkv_prep_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    dv_out_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    rstd_v_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    pdw_q_ptr,
    pdw_k_ptr,
    n_tokens,
    S,
    H_q,
    H_kv,
    half_d,
    num_groups,
    stride_dqo_b,
    stride_dqo_h,
    stride_dqo_s,
    stride_dko_b,
    stride_dko_h,
    stride_dko_s,
    stride_dvo_b,
    stride_dvo_h,
    stride_dvo_s,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    K_EQ_V: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    COMPUTE_DQ: tl.constexpr,
    COMPUTE_DK: tl.constexpr,
    COMPUTE_DV: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    z64 = tl.full([], 0, tl.int64)
    pid = tl.program_id(0)
    s_i64 = z64 + S
    hq_i64 = z64 + H_q
    hkv_i64 = z64 + H_kv
    half_i64 = z64 + half_d
    head_dim = 2 * half_i64
    cols = tl.arange(0, BLOCK_HALF)
    mask = cols < half_d

    dq_dtype = dq_ptr.dtype.element_ty
    dk_dtype = dk_ptr.dtype.element_ty
    dv_dtype = dv_ptr.dtype.element_ty

    wq1 = tl.load(wq_ptr + cols, mask=mask, other=0.0).to(tl.float32) if COMPUTE_DQ else 0.0
    wq2 = tl.load(wq_ptr + half_i64 + cols, mask=mask, other=0.0).to(tl.float32) if COMPUTE_DQ else 0.0
    wk1 = tl.load(wk_ptr + cols, mask=mask, other=0.0).to(tl.float32) if COMPUTE_DK else 0.0
    wk2 = tl.load(wk_ptr + half_i64 + cols, mask=mask, other=0.0).to(tl.float32) if COMPUTE_DK else 0.0

    dw_q1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32) if COMPUTE_DW else 0.0
    dw_q2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32) if COMPUTE_DW else 0.0
    dw_k1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32) if COMPUTE_DW else 0.0
    dw_k2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32) if COMPUTE_DW else 0.0

    for tok_i in range(pid, n_tokens, num_groups):
        tok = z64 + tok_i
        b = tok // s_i64
        s = tok % s_i64

        if COMPUTE_DQ or COMPUTE_DK or COMPUTE_DW:
            cos_base = b * stride_cos_b + s * stride_cos_s
            sin_base = b * stride_sin_b + s * stride_sin_s
            c1 = tl.load(cos_ptr + cos_base + cols, mask=mask, other=0.0).to(tl.float32)
            c2 = tl.load(cos_ptr + cos_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + sin_base + cols, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + sin_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)

        if COMPUTE_DQ or COMPUTE_DW:
            q_tok_base = b * stride_qb + s * stride_qs
            dqo_bs = b * stride_dqo_b + s * stride_dqo_s
            for h_i in range(H_q):
                h = z64 + h_i
                dqo_base = dqo_bs + h * stride_dqo_h
                dqo1 = tl.load(dq_out_ptr + dqo_base + cols, mask=mask, other=0.0).to(tl.float32)
                dqo2 = tl.load(dq_out_ptr + dqo_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
                # Adjoint of [x1*c1 - x2*s1, x2*c2 + x1*s2].
                dqn1 = dqo1 * c1 + dqo2 * s2
                dqn2 = dqo2 * c2 - dqo1 * s1

                q_in = q_tok_base + h * stride_qh
                q1 = tl.load(q_ptr + q_in + cols, mask=mask, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_in + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
                rstd_q = tl.load(rstd_q_ptr + tok * hq_i64 + h)
                qh1 = q1 * rstd_q
                qh2 = q2 * rstd_q

                if COMPUTE_DW:
                    dw_q1_acc += dqn1 * qh1
                    dw_q2_acc += dqn2 * qh2
                if COMPUTE_DQ:
                    mq1 = dqn1 * wq1
                    mq2 = dqn2 * wq2
                    dot_q = tl.sum(mq1 * qh1 + mq2 * qh2, axis=0) / head_dim
                    dq_base = (tok * hq_i64 + h) * head_dim
                    tl.store(dq_ptr + dq_base + cols, (rstd_q * (mq1 - qh1 * dot_q)).to(dq_dtype), mask=mask)
                    tl.store(
                        dq_ptr + dq_base + half_i64 + cols, (rstd_q * (mq2 - qh2 * dot_q)).to(dq_dtype), mask=mask
                    )

        if COMPUTE_DK or COMPUTE_DW:
            k_tok_base = b * stride_kb + s * stride_ks
            dko_bs = b * stride_dko_b + s * stride_dko_s
            dvo_bs = b * stride_dvo_b + s * stride_dvo_s
            for h_i in range(H_kv):
                h = z64 + h_i
                dko_base = dko_bs + h * stride_dko_h
                dko1 = tl.load(dk_out_ptr + dko_base + cols, mask=mask, other=0.0).to(tl.float32)
                dko2 = tl.load(dk_out_ptr + dko_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
                dkn1 = dko1 * c1 + dko2 * s2
                dkn2 = dko2 * c2 - dko1 * s1

                k_in = k_tok_base + h * stride_kh
                k1 = tl.load(k_ptr + k_in + cols, mask=mask, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_in + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
                rstd_k = tl.load(rstd_k_ptr + tok * hkv_i64 + h)
                kh1 = k1 * rstd_k
                kh2 = k2 * rstd_k

                if COMPUTE_DW:
                    dw_k1_acc += dkn1 * kh1
                    dw_k2_acc += dkn2 * kh2
                if COMPUTE_DK:
                    mk1 = dkn1 * wk1
                    mk2 = dkn2 * wk2
                    if K_EQ_V:
                        # k_norm and weightless v_norm share rstd_k, so their input-grad projections fold into one dot.
                        dvo_base = dvo_bs + h * stride_dvo_h
                        mk1 = mk1 + tl.load(dv_out_ptr + dvo_base + cols, mask=mask, other=0.0).to(tl.float32)
                        mk2 = mk2 + tl.load(dv_out_ptr + dvo_base + half_i64 + cols, mask=mask, other=0.0).to(
                            tl.float32
                        )
                    dot_k = tl.sum(mk1 * kh1 + mk2 * kh2, axis=0) / head_dim
                    dk_base = (tok * hkv_i64 + h) * head_dim
                    tl.store(dk_ptr + dk_base + cols, (rstd_k * (mk1 - kh1 * dot_k)).to(dk_dtype), mask=mask)
                    tl.store(
                        dk_ptr + dk_base + half_i64 + cols, (rstd_k * (mk2 - kh2 * dot_k)).to(dk_dtype), mask=mask
                    )

        if (not K_EQ_V) and COMPUTE_DV:
            v_tok_base = b * stride_vb + s * stride_vs
            dvo_bs = b * stride_dvo_b + s * stride_dvo_s
            for h_i in range(H_kv):
                h = z64 + h_i
                dvo_base = dvo_bs + h * stride_dvo_h
                dvo1 = tl.load(dv_out_ptr + dvo_base + cols, mask=mask, other=0.0).to(tl.float32)
                dvo2 = tl.load(dv_out_ptr + dvo_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
                v_in = v_tok_base + h * stride_vh
                v1 = tl.load(v_ptr + v_in + cols, mask=mask, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_in + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
                rstd_v = tl.load(rstd_v_ptr + tok * hkv_i64 + h)
                vh1 = v1 * rstd_v
                vh2 = v2 * rstd_v
                dot_v = tl.sum(dvo1 * vh1 + dvo2 * vh2, axis=0) / head_dim
                dv_base = (tok * hkv_i64 + h) * head_dim
                tl.store(dv_ptr + dv_base + cols, (rstd_v * (dvo1 - vh1 * dot_v)).to(dv_dtype), mask=mask)
                tl.store(dv_ptr + dv_base + half_i64 + cols, (rstd_v * (dvo2 - vh2 * dot_v)).to(dv_dtype), mask=mask)

    if COMPUTE_DW:
        pdw_base = pid.to(tl.int64) * head_dim
        tl.store(pdw_q_ptr + pdw_base + cols, dw_q1_acc, mask=mask)
        tl.store(pdw_q_ptr + pdw_base + half_i64 + cols, dw_q2_acc, mask=mask)
        tl.store(pdw_k_ptr + pdw_base + cols, dw_k1_acc, mask=mask)
        tl.store(pdw_k_ptr + pdw_base + half_i64 + cols, dw_k2_acc, mask=mask)


class _FusedGemma4QkvPrep(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor | None,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        out_bshd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq_len, h_q, head_dim = q.shape
        h_kv = k.shape[2]
        k_eq_v = v is None
        dev = q.device
        q_c = _ensure_last_contig(q)
        k_c = _ensure_last_contig(k)
        v_c = None if k_eq_v else _ensure_last_contig(v)
        wq_c = w_q.contiguous()
        wk_c = w_k.contiguous()
        cos_c = _ensure_last_contig(cos)
        sin_c = _ensure_last_contig(sin)

        q_out_dtype = _promote_rope_dtype(q_c.dtype, cos_c, sin_c)
        k_out_dtype = _promote_rope_dtype(k_c.dtype, cos_c, sin_c)
        v_out_dtype = k_c.dtype if k_eq_v else v_c.dtype

        if out_bshd:
            q_buf = torch.empty((batch, seq_len, h_q, head_dim), device=dev, dtype=q_out_dtype)
            k_buf = torch.empty((batch, seq_len, h_kv, head_dim), device=dev, dtype=k_out_dtype)
            v_buf = torch.empty((batch, seq_len, h_kv, head_dim), device=dev, dtype=v_out_dtype)
        else:
            q_buf = torch.empty((batch, h_q, seq_len, head_dim), device=dev, dtype=q_out_dtype)
            k_buf = torch.empty((batch, h_kv, seq_len, head_dim), device=dev, dtype=k_out_dtype)
            v_buf = torch.empty((batch, h_kv, seq_len, head_dim), device=dev, dtype=v_out_dtype)

        n_tokens = batch * seq_len
        rstd_q = torch.empty((n_tokens, h_q), device=dev, dtype=torch.float32)
        rstd_k = torch.empty((n_tokens, h_kv), device=dev, dtype=torch.float32)
        rstd_v = None if k_eq_v else torch.empty((n_tokens, h_kv), device=dev, dtype=torch.float32)

        if n_tokens > 0:
            half_d = head_dim // 2
            block_half, num_warps = _attn_launch_config(half_d)
            v_b = k_c if k_eq_v else v_c
            rstd_v_b = rstd_k if k_eq_v else rstd_v
            stride_cos_b = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
            stride_sin_b = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
            _gemma4_qkv_prep_fwd_kernel[(n_tokens,)](
                q_c,
                k_c,
                v_b,
                wq_c,
                wk_c,
                cos_c,
                sin_c,
                q_buf,
                k_buf,
                v_buf,
                rstd_q,
                rstd_k,
                rstd_v_b,
                seq_len,
                h_q,
                h_kv,
                half_d,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_b.stride(0),
                v_b.stride(1),
                v_b.stride(2),
                stride_cos_b,
                cos_c.stride(1),
                stride_sin_b,
                sin_c.stride(1),
                float(eps),
                K_EQ_V=k_eq_v,
                OUT_BSHD=out_bshd,
                BLOCK_HALF=block_half,
                num_warps=num_warps,
                # Prevent LLVM from fusing RoPE mul+add/sub into fma.rn.bf16 across the bf16 product boundary.
                enable_fp_fusion=False,
            )

        ctx.save_for_backward(q_c, k_c, v_c, wq_c, wk_c, cos_c, sin_c, rstd_q, rstd_k, rstd_v)
        ctx.k_eq_v = k_eq_v
        ctx.q_out_dtype = q_out_dtype
        ctx.k_out_dtype = k_out_dtype
        ctx.v_out_dtype = v_out_dtype
        if out_bshd:
            return q_buf.transpose(1, 2), k_buf.transpose(1, 2), v_buf.transpose(1, 2)
        return q_buf, k_buf, v_buf

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        grad_q_out: torch.Tensor | None,
        grad_k_out: torch.Tensor | None,
        grad_v_out: torch.Tensor | None,
    ):
        q_c, k_c, v_c, wq_c, wk_c, cos_c, sin_c, rstd_q, rstd_k, rstd_v = ctx.saved_tensors
        k_eq_v = ctx.k_eq_v
        need_dq, need_dk, need_dv_in, need_dw_q, need_dw_k = ctx.needs_input_grad[:5]
        need_dv = (not k_eq_v) and need_dv_in
        need_dw = need_dw_q or need_dw_k
        if (grad_q_out is None and grad_k_out is None and grad_v_out is None) or not (
            need_dq or need_dk or need_dv or need_dw
        ):
            return None, None, None, None, None, None, None, None, None

        batch, seq_len, h_q, head_dim = q_c.shape
        h_kv = k_c.shape[2]
        n_tokens = batch * seq_len
        dev = q_c.device
        if n_tokens == 0:
            return (
                torch.empty(q_c.shape, device=dev, dtype=q_c.dtype) if need_dq else None,
                torch.empty(k_c.shape, device=dev, dtype=k_c.dtype) if need_dk else None,
                torch.empty(v_c.shape, device=dev, dtype=v_c.dtype) if need_dv else None,
                torch.zeros_like(wq_c) if need_dw_q else None,
                torch.zeros_like(wk_c) if need_dw_k else None,
                None,
                None,
                None,
                None,
            )

        dqo = (
            _ensure_last_contig(grad_q_out)
            if grad_q_out is not None
            else torch.zeros((batch, h_q, seq_len, head_dim), device=dev, dtype=ctx.q_out_dtype)
        )
        dko = (
            _ensure_last_contig(grad_k_out)
            if grad_k_out is not None
            else torch.zeros((batch, h_kv, seq_len, head_dim), device=dev, dtype=ctx.k_out_dtype)
        )
        dvo = (
            _ensure_last_contig(grad_v_out)
            if grad_v_out is not None
            else torch.zeros((batch, h_kv, seq_len, head_dim), device=dev, dtype=ctx.v_out_dtype)
        )

        half_d = head_dim // 2
        block_half, num_warps = _attn_launch_config(half_d)
        num_groups = resolve_dw_groups(n_tokens, dev) if need_dw else n_tokens

        dq = torch.empty(q_c.shape, device=dev, dtype=q_c.dtype) if need_dq else None
        dk = torch.empty(k_c.shape, device=dev, dtype=k_c.dtype) if need_dk else None
        dv = torch.empty(v_c.shape, device=dev, dtype=v_c.dtype) if need_dv else None
        pdw = torch.empty((2, num_groups, head_dim), device=dev, dtype=torch.float32) if need_dw else None

        v_b = k_c if k_eq_v else v_c
        rstd_v_b = rstd_k if k_eq_v else rstd_v
        dq_b = dq if dq is not None else q_c
        dk_b = dk if dk is not None else k_c
        dv_b = dv if dv is not None else v_b
        pdw_q_b = pdw[0] if pdw is not None else rstd_q
        pdw_k_b = pdw[1] if pdw is not None else rstd_k

        stride_cos_b = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
        stride_sin_b = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
        _gemma4_qkv_prep_bwd_kernel[(num_groups,)](
            dqo,
            dko,
            dvo,
            q_c,
            k_c,
            v_b,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            rstd_q,
            rstd_k,
            rstd_v_b,
            dq_b,
            dk_b,
            dv_b,
            pdw_q_b,
            pdw_k_b,
            n_tokens,
            seq_len,
            h_q,
            h_kv,
            half_d,
            num_groups,
            dqo.stride(0),
            dqo.stride(1),
            dqo.stride(2),
            dko.stride(0),
            dko.stride(1),
            dko.stride(2),
            dvo.stride(0),
            dvo.stride(1),
            dvo.stride(2),
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_b.stride(0),
            v_b.stride(1),
            v_b.stride(2),
            stride_cos_b,
            cos_c.stride(1),
            stride_sin_b,
            sin_c.stride(1),
            K_EQ_V=k_eq_v,
            BLOCK_HALF=block_half,
            COMPUTE_DQ=need_dq,
            COMPUTE_DK=need_dk,
            COMPUTE_DV=need_dv,
            COMPUTE_DW=need_dw,
            num_warps=num_warps,
        )

        dw_q, dw_k = reduce_stacked_pdw(pdw, (wq_c, wk_c), (need_dw_q, need_dw_k)) if pdw is not None else (None, None)
        return dq, dk, dv, dw_q, dw_k, None, None, None, None


def _gemma4_qkv_prep_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    out_bshd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_bshd = _apply_rope_eager(rms_norm_gemma_eager(q, w_q, eps), cos, sin)
    k_bshd = _apply_rope_eager(rms_norm_gemma_eager(k, w_k, eps), cos, sin)
    v_src = k if v is None else v
    v_bshd = rms_norm_gemma_eager(v_src, None, eps)
    if out_bshd:
        return (
            q_bshd.contiguous().transpose(1, 2),
            k_bshd.contiguous().transpose(1, 2),
            v_bshd.contiguous().transpose(1, 2),
        )
    return (
        q_bshd.transpose(1, 2).contiguous(),
        k_bshd.transpose(1, 2).contiguous(),
        v_bshd.transpose(1, 2).contiguous(),
    )


def fused_gemma4_qkv_prep(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    out_layout: Literal["bhsd", "bshd"] = "bhsd",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch Gemma 4 Q/K/V RMSNorm, RoPE, and ``[B, S, H, D] -> [B, H, S, D]`` head transpose.
    Pass ``v=None`` on global ``attention_k_eq_v`` layers to emit weightless ``v_out`` from the same ``k`` read.
    ``out_layout="bhsd"`` (default) emits contiguous ``[B, H, S, D]`` tensors; ``out_layout="bshd"`` writes contiguous
    ``[B, S, H, D]`` storage and returns zero-copy ``[B, H, S, D]`` views so ``.transpose(1, 2).contiguous()`` is a
    zero-copy no-op for BSHD attention backends (e.g. Hopper FA3)."""
    _require_qkv_inputs(q, k, v, w_q, w_k, cos, sin)
    if out_layout not in ("bhsd", "bshd"):
        raise ValueError(f"fused_gemma4_qkv_prep: out_layout must be 'bhsd' or 'bshd', got {out_layout!r}")
    out_bshd = out_layout == "bshd"
    eps_f = float(eps)
    tensors = (q, k, w_q, w_k, cos, sin) if v is None else (q, k, v, w_q, w_k, cos, sin)
    if (
        is_triton_eligible(*tensors)
        and not cos.requires_grad
        and not sin.requires_grad
        and q.shape[-1] <= _MAX_HEAD_DIM
    ):
        return _FusedGemma4QkvPrep.apply(q, k, v, w_q, w_k, cos, sin, eps_f, out_bshd)
    return _gemma4_qkv_prep_eager(q, k, v, w_q, w_k, cos, sin, eps_f, out_bshd)


# --------------------------------------------------------------------------------------------------------------------
# 2. Standalone Fused Q/K RMSNorm + RoPE + Head Transpose (e.g. KV-Shared Layers)
# --------------------------------------------------------------------------------------------------------------------


@triton_jit(do_not_specialize=["S", "H", "stride_cos_b", "stride_sin_b"])
def _qk_norm_rope_transpose_fwd_kernel(
    x_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    rstd_ptr,
    S,
    H,
    half_d,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    eps,
    BLOCK_HALF: tl.constexpr,
):
    z64 = tl.full([], 0, tl.int64)
    tok = tl.program_id(0).to(tl.int64)
    s_i64 = z64 + S
    b = tok // s_i64
    s = tok % s_i64
    h_i64 = z64 + H
    half_i64 = z64 + half_d
    head_dim = 2 * half_i64
    cols = tl.arange(0, BLOCK_HALF)
    mask = cols < half_d

    x_dtype = x_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty

    cos_base = b * stride_cos_b + s * stride_cos_s
    sin_base = b * stride_sin_b + s * stride_sin_s
    c1 = tl.load(cos_ptr + cos_base + cols, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cos_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + sin_base + cols, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + sin_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)

    x_tok_base = b * stride_xb + s * stride_xs
    for h_i in range(H):
        h = z64 + h_i
        x_in = x_tok_base + h * stride_xh
        x1 = tl.load(x_ptr + x_in + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_in + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) / head_dim + eps)
        tl.store(rstd_ptr + tok * h_i64 + h, rstd)
        # Launched with enable_fp_fusion=False so LLVM emits mul.rn + sub.rn/add.rn instead of fma.rn.bf16.
        xn1 = (x1 * rstd * w1).to(x_dtype).to(tl.float32)
        xn2 = (x2 * rstd * w2).to(x_dtype).to(tl.float32)
        y1 = ((xn1 * c1).to(out_dtype).to(tl.float32) - (xn2 * s1).to(out_dtype).to(tl.float32)).to(out_dtype)
        y2 = ((xn2 * c2).to(out_dtype).to(tl.float32) + (xn1 * s2).to(out_dtype).to(tl.float32)).to(out_dtype)
        out_base = ((b * h_i64 + h) * s_i64 + s) * head_dim
        tl.store(out_ptr + out_base + cols, y1, mask=mask)
        tl.store(out_ptr + out_base + half_i64 + cols, y2, mask=mask)


@triton_jit(do_not_specialize=["n_tokens", "S", "H", "num_groups", "stride_cos_b", "stride_sin_b"])
def _qk_norm_rope_transpose_bwd_kernel(
    dout_ptr,
    x_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dx_ptr,
    pdw_ptr,
    n_tokens,
    S,
    H,
    half_d,
    num_groups,
    stride_do_b,
    stride_do_h,
    stride_do_s,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    BLOCK_HALF: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    z64 = tl.full([], 0, tl.int64)
    pid = tl.program_id(0)
    s_i64 = z64 + S
    h_i64 = z64 + H
    half_i64 = z64 + half_d
    head_dim = 2 * half_i64
    cols = tl.arange(0, BLOCK_HALF)
    mask = cols < half_d
    dx_dtype = dx_ptr.dtype.element_ty

    w1 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) if COMPUTE_DX else 0.0
    w2 = tl.load(w_ptr + half_i64 + cols, mask=mask, other=0.0).to(tl.float32) if COMPUTE_DX else 0.0
    dw1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32) if COMPUTE_DW else 0.0
    dw2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32) if COMPUTE_DW else 0.0

    for tok_i in range(pid, n_tokens, num_groups):
        tok = z64 + tok_i
        b = tok // s_i64
        s = tok % s_i64

        cos_base = b * stride_cos_b + s * stride_cos_s
        sin_base = b * stride_sin_b + s * stride_sin_s
        c1 = tl.load(cos_ptr + cos_base + cols, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_base + cols, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)

        x_tok_base = b * stride_xb + s * stride_xs
        do_bs = b * stride_do_b + s * stride_do_s
        for h_i in range(H):
            h = z64 + h_i
            do_base = do_bs + h * stride_do_h
            do1 = tl.load(dout_ptr + do_base + cols, mask=mask, other=0.0).to(tl.float32)
            do2 = tl.load(dout_ptr + do_base + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            dn1 = do1 * c1 + do2 * s2
            dn2 = do2 * c2 - do1 * s1

            x_in = x_tok_base + h * stride_xh
            x1 = tl.load(x_ptr + x_in + cols, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_in + half_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + tok * h_i64 + h)
            xh1 = x1 * rstd
            xh2 = x2 * rstd

            if COMPUTE_DW:
                dw1_acc += dn1 * xh1
                dw2_acc += dn2 * xh2
            if COMPUTE_DX:
                m1 = dn1 * w1
                m2 = dn2 * w2
                dot = tl.sum(m1 * xh1 + m2 * xh2, axis=0) / head_dim
                dx_base = (tok * h_i64 + h) * head_dim
                tl.store(dx_ptr + dx_base + cols, (rstd * (m1 - xh1 * dot)).to(dx_dtype), mask=mask)
                tl.store(dx_ptr + dx_base + half_i64 + cols, (rstd * (m2 - xh2 * dot)).to(dx_dtype), mask=mask)

    if COMPUTE_DW:
        pdw_base = pid.to(tl.int64) * head_dim
        tl.store(pdw_ptr + pdw_base + cols, dw1_acc, mask=mask)
        tl.store(pdw_ptr + pdw_base + half_i64 + cols, dw2_acc, mask=mask)


class _FusedQkNormRopeTranspose(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        batch, seq_len, n_heads, head_dim = x.shape
        dev = x.device
        x_c = _ensure_last_contig(x)
        w_c = weight.contiguous()
        cos_c = _ensure_last_contig(cos)
        sin_c = _ensure_last_contig(sin)
        out_dtype = _promote_rope_dtype(x_c.dtype, cos_c, sin_c)
        out = torch.empty((batch, n_heads, seq_len, head_dim), device=dev, dtype=out_dtype)
        n_tokens = batch * seq_len
        rstd = torch.empty((n_tokens, n_heads), device=dev, dtype=torch.float32)

        if n_tokens > 0:
            half_d = head_dim // 2
            block_half, num_warps = _attn_launch_config(half_d)
            stride_cos_b = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
            stride_sin_b = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
            _qk_norm_rope_transpose_fwd_kernel[(n_tokens,)](
                x_c,
                w_c,
                cos_c,
                sin_c,
                out,
                rstd,
                seq_len,
                n_heads,
                half_d,
                x_c.stride(0),
                x_c.stride(1),
                x_c.stride(2),
                stride_cos_b,
                cos_c.stride(1),
                stride_sin_b,
                sin_c.stride(1),
                float(eps),
                BLOCK_HALF=block_half,
                num_warps=num_warps,
                # Prevent LLVM from fusing RoPE mul+add/sub into fma.rn.bf16 across the bf16 product boundary.
                enable_fp_fusion=False,
            )

        ctx.save_for_backward(x_c, w_c, cos_c, sin_c, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        x_c, w_c, cos_c, sin_c, rstd = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_out is None or not (need_dx or need_dw):
            return None, None, None, None, None
        batch, seq_len, n_heads, head_dim = x_c.shape
        n_tokens = batch * seq_len
        dev = x_c.device
        if n_tokens == 0:
            return (
                torch.empty(x_c.shape, device=dev, dtype=x_c.dtype) if need_dx else None,
                torch.zeros_like(w_c) if need_dw else None,
                None,
                None,
                None,
            )

        do_c = _ensure_last_contig(grad_out)
        half_d = head_dim // 2
        block_half, num_warps = _attn_launch_config(half_d)
        num_groups = resolve_dw_groups(n_tokens, dev) if need_dw else n_tokens
        dx = torch.empty(x_c.shape, device=dev, dtype=x_c.dtype) if need_dx else None
        pdw = torch.empty((num_groups, head_dim), device=dev, dtype=torch.float32) if need_dw else None

        dx_b = dx if dx is not None else x_c
        pdw_b = pdw if pdw is not None else rstd
        stride_cos_b = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
        stride_sin_b = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
        _qk_norm_rope_transpose_bwd_kernel[(num_groups,)](
            do_c,
            x_c,
            w_c,
            cos_c,
            sin_c,
            rstd,
            dx_b,
            pdw_b,
            n_tokens,
            seq_len,
            n_heads,
            half_d,
            num_groups,
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            stride_cos_b,
            cos_c.stride(1),
            stride_sin_b,
            sin_c.stride(1),
            BLOCK_HALF=block_half,
            COMPUTE_DX=need_dx,
            COMPUTE_DW=need_dw,
            num_warps=num_warps,
        )
        return dx, pdw.sum(dim=0).to(w_c.dtype) if pdw is not None else None, None, None, None


def _qk_norm_rope_transpose_eager(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return _apply_rope_eager(rms_norm_gemma_eager(x, weight, eps), cos, sin).transpose(1, 2).contiguous()


def fused_qk_norm_rope_transpose(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused Gemma 4 RMSNorm, RoPE, and ``[B, S, H, D] -> [B, H, S, D]`` contiguous transpose for one Q or K tensor."""
    _require_qk_inputs(x, weight, cos, sin)
    eps_f = float(eps)
    if (
        is_triton_eligible(x, weight, cos, sin)
        and not cos.requires_grad
        and not sin.requires_grad
        and x.shape[-1] <= _MAX_HEAD_DIM
    ):
        return _FusedQkNormRopeTranspose.apply(x, weight, cos, sin, eps_f)
    return _qk_norm_rope_transpose_eager(x, weight, cos, sin, eps_f)


# --------------------------------------------------------------------------------------------------------------------
# Load-Time Kernel Warm-Up
# --------------------------------------------------------------------------------------------------------------------


def warm_gemma4_attn_kernels(
    head_dims: int | Iterable[int],
    dtype: torch.dtype,
    device: torch.device,
    *,
    norm_dtype: torch.dtype | None = None,
    rope_dtype: torch.dtype | None = None,
    warm_standalone_qk: bool = True,
    warm_bshd: bool = False,
) -> None:
    """Pre-compile Gemma 4 attention front-end Triton kernels (forward and backward, ``k_eq_v`` off/on, trainable and
    frozen norm weights, plus ``out_layout="bshd"`` when ``warm_bshd=True``) on ``device`` so nothing compiles mid-step.
    Rank-local."""
    if not HAS_TRITON or device.type != "cuda" or not torch.cuda.is_available():
        return
    if dtype not in SUPPORTED_DTYPES:
        return
    dims = (head_dims,) if isinstance(head_dims, int) else tuple(dict.fromkeys(int(d) for d in head_dims))
    w_dtype = norm_dtype if (norm_dtype is not None and norm_dtype in SUPPORTED_DTYPES) else dtype
    r_dtype = rope_dtype if (rope_dtype is not None and rope_dtype in SUPPORTED_DTYPES) else dtype
    layouts: tuple[Literal["bhsd", "bshd"], ...] = ("bhsd", "bshd") if warm_bshd else ("bhsd",)

    def _zeros(shape, dt, req_grad=True):
        return torch.zeros(shape, device=device, dtype=dt, requires_grad=req_grad)

    with torch.inference_mode(False), torch.enable_grad():
        for head_dim in dims:
            if not (0 < head_dim <= _MAX_HEAD_DIM and head_dim % 2 == 0):
                continue
            cos = torch.ones((2, 2, head_dim), device=device, dtype=r_dtype)
            sin = torch.zeros((2, 2, head_dim), device=device, dtype=r_dtype)
            for w_grad in (False, True):
                for k_eq_v in (False, True):
                    for layout in layouts:
                        q = _zeros((2, 2, 4, head_dim), dtype)
                        k = _zeros((2, 2, 2, head_dim), dtype)
                        v = None if k_eq_v else _zeros((2, 2, 2, head_dim), dtype)
                        w_q = _zeros((head_dim,), w_dtype, w_grad)
                        w_k = _zeros((head_dim,), w_dtype, w_grad)
                        q_out, k_out, v_out = fused_gemma4_qkv_prep(
                            q, k, v, w_q, w_k, cos, sin, 1e-6, out_layout=layout
                        )
                        targets = (
                            q,
                            k,
                            *((v,) if v is not None else ()),
                            *((w_q, w_k) if w_grad else ()),
                        )
                        torch.autograd.grad(
                            (q_out, k_out, v_out),
                            targets,
                            (torch.ones_like(q_out), torch.ones_like(k_out), torch.ones_like(v_out)),
                        )

                if warm_standalone_qk:
                    x = _zeros((2, 2, 4, head_dim), dtype)
                    w = _zeros((head_dim,), w_dtype, w_grad)
                    out = fused_qk_norm_rope_transpose(x, w, cos, sin, 1e-6)
                    torch.autograd.grad(out, (x, w) if w_grad else (x,), torch.ones_like(out))
