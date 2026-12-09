"""CPU contracts for Blackwell NVFP4 backward quantization, SWIZZLE_32_4_4 layout, and SM120 PTX zero-spill checks."""

from __future__ import annotations

import re
import subprocess

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import frozen_nvfp4_linear as nvfp4
from halo.kernels.frozen_lora_linear import FrozenFP8Weight, fp8_rowwise_backward_dx
from halo.kernels.frozen_nvfp4_linear import (
    nvfp4_bwd_global_scale_from_fp8_scale,
    nvfp4_mm,
    nvfp4_mm_prequant,
    nvfp4_quantized_nbytes,
    quantize_bwd_from_fp8,
    quantize_nvfp4_swizzled,
    supports_frozen_nvfp4_device,
    swizzle_nvfp4_scales,
    unswizzle_nvfp4_scales,
)
from tests.common.numerics import fro_rel_err

_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_GEMM_REL_TOL = 0.16


def _canonical_blocked(scales: torch.Tensor) -> torch.Tensor:
    rows, blocks = scales.shape
    mt, kt = (rows + 127) // 128, (blocks + 3) // 4
    padded = torch.zeros((mt * 128, kt * 4), dtype=scales.dtype)
    padded[:rows, :blocks] = scales
    tiles = padded.reshape(mt, 128, kt, 4).permute(0, 2, 1, 3)
    return tiles.reshape(mt, kt, 4, 32, 4).transpose(2, 3).contiguous().flatten()


def _oracle_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = x.float().reshape(x.shape[0], -1, 16)
    global_scale = (values.abs().amax() / 2688.0).clamp(min=torch.finfo(torch.float32).tiny)
    scales = (values.abs().amax(dim=-1) / 6.0 / global_scale).clamp(max=448.0).to(torch.float8_e4m3fn)
    divisor = scales.float().unsqueeze(-1) * global_scale
    normalized = torch.where(divisor == 0, 0.0, values / torch.where(divisor == 0, 1.0, divisor))
    priority = torch.tensor((0, 2, 4, 6, 1, 3, 5, 7))
    nearest = (normalized.abs().unsqueeze(-1) - torch.tensor(_LEVELS)[priority]).abs().argmin(dim=-1)
    codes = (priority[nearest].to(torch.uint8) | (torch.signbit(normalized).to(torch.uint8) << 3)).reshape_as(x)
    return codes[:, ::2] | (codes[:, 1::2] << 4), scales, global_scale


@pytest.mark.parametrize("rows,blocks", [(1, 1), (33, 5), (127, 7), (128, 8), (257, 13)])
def test_swizzle_matches_canonical_blocked_layout(rows, blocks):
    raw = (torch.arange(rows * blocks).reshape(rows, blocks) % 127).to(torch.uint8)
    scales = raw.view(torch.float8_e4m3fn)
    actual = swizzle_nvfp4_scales(scales)
    assert actual.dtype == torch.float8_e4m3fn and actual.is_contiguous() and actual.ndim == 1
    assert torch.equal(actual.view(torch.uint8), _canonical_blocked(raw))
    assert torch.equal(unswizzle_nvfp4_scales(actual, rows, blocks).view(torch.uint8), raw)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("rows,cols", [(1, 16), (127, 80), (129, 128)])
def test_quantization_oracle_midpoints_strided_empty_and_validation(dtype, rows, cols):
    x = torch.randn(rows, cols, generator=torch.Generator().manual_seed(109), dtype=dtype)
    x[0, :16] = 0
    q, scales, gs = quantize_nvfp4_swizzled(x)
    ref_q, ref_scales, ref_gs = _oracle_quantize(x)
    assert q.shape == (rows, cols // 2) and q.dtype == torch.float4_e2m1fn_x2
    assert torch.equal(q.view(torch.uint8), ref_q) and torch.equal(gs, ref_gs)
    assert torch.equal(scales.view(torch.uint8), _canonical_blocked(ref_scales.view(torch.uint8)))
    assert torch.count_nonzero(q.view(torch.uint8)[0, :8]) == 0


def test_midpoints_edges_nonfinite_and_validation():
    x = torch.zeros((1, 32), dtype=torch.bfloat16)
    x[0, :16] = torch.tensor((0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, 6.0))
    x[0, 16] = 2688.0
    q, scales, gs = quantize_nvfp4_swizzled(x)
    expected = torch.tensor((0, 8, 0, 8, 2, 10, 2, 10, 4, 12, 4, 12, 6, 14, 6, 7), dtype=torch.uint8)
    assert torch.equal(q.view(torch.uint8)[0, :8], expected[::2] | (expected[1::2] << 4))
    assert gs == 1 and unswizzle_nvfp4_scales(scales, 1, 2).float()[0, 0] == 1

    # Strided, empty, non-finite, and invalid shapes/dtypes.
    s = torch.randn(7, 256, generator=torch.Generator().manual_seed(113), dtype=torch.bfloat16)[:, ::2]
    for a, e in zip(quantize_nvfp4_swizzled(s), quantize_nvfp4_swizzled(s.contiguous()), strict=True):
        assert torch.equal(a.view(torch.uint8), e.view(torch.uint8)) if a.ndim else torch.equal(a, e)
    qe, se, gse = quantize_nvfp4_swizzled(torch.empty(0, 128, dtype=torch.bfloat16))
    assert qe.shape == (0, 64) and se.numel() == 0 and torch.isfinite(gse) and gse > 0
    for val in (float("nan"), float("inf"), -float("inf")):
        nf = torch.ones(3, 128, dtype=torch.bfloat16)
        nf[1, 19] = val
        assert not torch.isfinite(quantize_nvfp4_swizzled(nf)[2])
    for bad_shape in ((128,), (2, 0), (2, 15)):
        with pytest.raises(ValueError, match="2D matrix with positive K divisible by 16"):
            quantize_nvfp4_swizzled(torch.zeros(bad_shape, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="bfloat16, float16 or float32"):
        quantize_nvfp4_swizzled(torch.zeros(3, 128, dtype=torch.float64))


@pytest.mark.parametrize("capability,expected", [((9, 0), False), ((10, 0), True), ((10, 3), True), ((12, 0), True)])
def test_device_support_guards(monkeypatch, capability, expected):
    assert not supports_frozen_nvfp4_device(torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(nvfp4, "_device_capability", lambda _index: capability)
    assert supports_frozen_nvfp4_device(torch.device("cuda")) is expected
    monkeypatch.delattr(F, "scaled_mm")
    assert not supports_frozen_nvfp4_device(torch.device("cuda:0"))


@pytest.mark.parametrize("architecture", [100, 103, 120])
def test_triton_kernels_compile_and_sm120_zero_spills(tmp_path, architecture):
    target = GPUTarget("cuda", architecture, 32)
    for divisor in (2688.0, 6.0):
        triton_compile(
            ASTSource(
                nvfp4._global_scale_kernel,
                signature={"amax_ptr": "*fp32", "out_ptr": "*fp32"},
                constexprs={"FLOOR": torch.finfo(torch.float32).tiny, "DIVISOR": divisor},
            ),
            target=target,
            options={"num_warps": 1},
        )
    quant = triton_compile(
        ASTSource(
            nvfp4._quantize_nvfp4_kernel,
            signature={
                "x_ptr": "*bf16",
                "amax_ptr": "*fp32",
                "global_out_ptr": "*fp32",
                "q_ptr": "*u8",
                "scale_ptr": "*fp8e4nv",
                **{key: "i32" for key in ("m", "k", "sx0", "sx1", "sq", "k_tiles")},
            },
            constexprs={"BLOCKS": 128, "FLOOR": torch.finfo(torch.float32).tiny, "DIVISOR": 2688.0},
        ),
        target=target,
        options={"num_warps": 4, "enable_fp_fusion": False},
    )
    assert "cvt.rn.satfinite.e2m1x2.f32" in quant.asm["ptx"] and "div.rn.f32" in quant.asm["ptx"]
    bwd_fp8 = triton_compile(
        ASTSource(
            nvfp4._quantize_bwd_from_fp8_kernel,
            signature={
                "w_ptr": "*fp8e4nv",
                "w_scale_ptr": "*fp32",
                "global_ptr": "*fp32",
                "q_ptr": "*u8",
                "scale_ptr": "*fp8e4nv",
                **{key: "i32" for key in ("n", "k", "sw0", "sq", "k_tiles")},
            },
            constexprs={"BK": nvfp4._BWD_FP8_BK, "BN": nvfp4._BWD_FP8_BN},
        ),
        target=target,
        options={"num_warps": nvfp4._BWD_FP8_NUM_WARPS, "enable_fp_fusion": False},
    )
    assert "cvt.rn.satfinite.e2m1x2.f32" in bwd_fp8.asm["ptx"] and "div.rn.f32" in bwd_fp8.asm["ptx"]
    if architecture == 120:
        for name, asm in (("quant", quant.asm["ptx"]), ("bwd_fp8", bwd_fp8.asm["ptx"])):
            ptx_path = tmp_path / f"{name}.ptx"
            ptx_path.write_text(asm)
            res = subprocess.run(
                [
                    triton.knobs.nvidia.ptxas.path,
                    "-v",
                    "--regAllocOptLevel=2",
                    "--gpu-name=sm_120a",
                    str(ptx_path),
                    "-o",
                    str(tmp_path / f"{name}.cubin"),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", res.stderr)
            assert spills and all(s == l == "0" for s, l in spills), f"{name}: {res.stderr}"


def test_quantize_bwd_from_fp8_streaming_and_prequant_mm(monkeypatch):
    gen = torch.Generator().manual_seed(173)
    w = torch.randn(256, 128, generator=gen, dtype=torch.bfloat16) * 0.25
    dy = torch.randn(19, 256, generator=gen, dtype=torch.bfloat16)
    fw = FrozenFP8Weight.from_tensor(w)
    assert fw.nvfp4_bwd_global_scale is not None
    torch.testing.assert_close(fw.nvfp4_bwd_global_scale, nvfp4_bwd_global_scale_from_fp8_scale(fw.w_scale), rtol=0, atol=0)

    qb, sb, gb = quantize_bwd_from_fp8(fw.w_fp8, fw.w_scale, global_scale=fw.nvfp4_bwd_global_scale)
    assert sum(t.numel() * t.element_size() for t in (qb, sb, gb)) == nvfp4_quantized_nbytes(128, 256)
    q_dy, s_dy, g_dy = quantize_nvfp4_swizzled(dy, amax=dy.abs().amax().float())
    dx_pre = nvfp4_mm_prequant(q_dy, s_dy, g_dy, qb, sb, gb, dy.dtype)
    assert torch.equal(dx_pre, nvfp4_mm(dy, qb, sb, gb, amax=dy.abs().amax().float()))
    assert fro_rel_err(dx_pre, dy @ w) < _GEMM_REL_TOL

    monkeypatch.setattr(fl, "supports_frozen_nvfp4_device", lambda _d: True)
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        # lm_head-like out_features % 64 == 0 (K_bwd = 202048) with in_features % 128 == 0 is eligible.
        assert fl.supports_frozen_fp8_bwd_nvfp4(torch.device("cpu"), 202_048, 6_656)
        assert not fl.supports_frozen_fp8_bwd_nvfp4(torch.device("cpu"), 202_048, 64)
        assert not fl.supports_frozen_fp8_bwd_nvfp4(torch.device("cpu"), 96, 128)
        dx_stream = fp8_rowwise_backward_dx(dy, fw)
        assert fw.w_nvfp4_bwd_cache is None and fw.w_col_cache is None and torch.equal(dx_stream, dx_pre)
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "0"):
        dx_fp8 = fp8_rowwise_backward_dx(dy, fw)
        assert not torch.equal(dx_fp8, dx_pre) and fro_rel_err(dx_fp8, dy @ w) < 0.05


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
