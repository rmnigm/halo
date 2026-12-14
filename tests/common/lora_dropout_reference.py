"""Shared CUDA Philox dropout reference mask and activation-reconstruction fixtures for LoRA tests."""

import torch
import triton
import triton.language as tl

from halo.kernels import lora_dropout_linear as ld

LORA_KERNELS = (
    ld._lora_dropout_fwd_kernel,
    ld._lora_dropout_dwa_kernel,
    ld._lora_dropout_dx_kernel,
    ld._grouped_split_reduce_cast_kernel,
)


@triton.jit
def _ref_philox_mask_kernel(out, m: tl.int32, k: tl.int32, seed: tl.int64, offset: tl.int64, threshold: tl.int32):
    rows, cols = tl.program_id(0) * 64 + tl.arange(0, 64), tl.program_id(1) * 64 + tl.arange(0, 64)
    octet = (rows[:, None].to(tl.int64) + offset) * tl.cdiv(k, 8) + (cols[None, :] // 8).to(tl.int64)
    a, b, c, d = tl.randint4x(seed, octet, n_rounds=7)
    pair = (cols[None, :] % 8) // 2
    word = tl.where(pair == 0, a, tl.where(pair == 1, b, tl.where(pair == 2, c, d))).to(tl.uint32, bitcast=True)
    lane = tl.where(cols[None, :] % 2 == 0, word & 0xFFFF, word >> 16).to(tl.int32)
    dest = out + rows[:, None].to(tl.int64) * k + cols[None, :]
    tl.store(dest, (lane >= threshold).to(tl.float32), mask=(rows[:, None] < m) & (cols[None, :] < k))


def ref_mask(m: int, k: int, p: float, seed: int, *, row_offset: int = 0) -> torch.Tensor:
    if not p:
        return torch.ones((m, k), device="cuda", dtype=torch.float32)
    out = torch.empty((m, k), device="cuda", dtype=torch.float32)
    signed = (seed + (1 << 63)) % (1 << 64) - (1 << 63)
    _ref_philox_mask_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 64))](out, m, k, signed, row_offset, round(p * 65536))
    return out


def activation_cases(rand, m: int, k: int):
    """FP32 references for LoRA activation reconstruction, including a strided attention gate."""
    h, wn = rand(m, k, scale=0.5), rand(k, scale=0.2)
    rstd = torch.rsqrt(h.float().square().mean(-1) + 1e-5)
    gu = rand(m, 2 * k, scale=0.5)
    g, u = gu.float().chunk(2, -1)
    ao, gate = rand(m, k, scale=0.5), rand(m, 2 * k + 512, scale=0.5)[:, k + 512 :]
    return (
        (h.float() * rstd[:, None] * (1 + wn.float()), (ld.X_SRC_CENTERED_RMSNORM, h, wn, rstd)),
        (g * g.sigmoid() * u, (ld.X_SRC_PACKED_SILU_MUL, gu)),
        (ao.float() * gate.float().sigmoid(), (ld.X_SRC_SIGMOID_MUL, ao, gate)),
    )
