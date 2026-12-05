"""CPU contracts for frozen NVFP4 encoding, dual weight layouts and LoRA gradients."""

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

from halo.env import env_pinned, frozen_nvfp4_hadamard_enabled
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import frozen_nvfp4_linear as nvfp4
from halo.kernels.frozen_lora_linear import (
    FrozenFP8Weight,
    FrozenNVFP4LinearWithFusedLoRA,
    FrozenNVFP4LinearWithLoRA,
    fp8_rowwise_backward_dx,
    quantize_rowwise_fp8,
)
from halo.kernels.frozen_nvfp4_linear import (
    FrozenNVFP4Weight,
    dequantize_nvfp4,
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
_QUANT_REL_TOL = 0.11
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
    normalized = values / torch.where(divisor == 0, 1.0, divisor)
    normalized = torch.where(divisor == 0, 0.0, normalized)
    # Even codes precede odd codes, so argmin resolves every exact midpoint to even.
    priority = torch.tensor((0, 2, 4, 6, 1, 3, 5, 7))
    levels = torch.tensor(_LEVELS)[priority]
    nearest = (normalized.abs().unsqueeze(-1) - levels).abs().argmin(dim=-1)
    codes = priority[nearest].to(torch.uint8) | (torch.signbit(normalized).to(torch.uint8) << 3)
    codes = codes.reshape_as(x)
    return codes[:, ::2] | (codes[:, 1::2] << 4), scales, global_scale


def _decode_codes(packed: torch.Tensor) -> torch.Tensor:
    raw = packed.view(torch.uint8)
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(raw.shape[0], -1)
    return torch.tensor(_LEVELS)[(codes & 7).long()] * torch.where((codes & 8) != 0, -1.0, 1.0)


@pytest.mark.parametrize("rows,blocks", [(1, 1), (31, 3), (33, 5), (127, 7), (128, 8), (129, 9), (257, 13)])
def test_swizzle_matches_canonical_blocked_layout(rows, blocks):
    raw = (torch.arange(rows * blocks).reshape(rows, blocks) % 127).to(torch.uint8)
    scales = raw.view(torch.float8_e4m3fn)
    actual = swizzle_nvfp4_scales(scales)
    expected = _canonical_blocked(raw)
    assert actual.dtype == torch.float8_e4m3fn
    assert actual.is_contiguous() and actual.ndim == 1
    assert torch.equal(actual.view(torch.uint8), expected)
    restored = unswizzle_nvfp4_scales(actual, rows, blocks)
    assert torch.equal(restored.view(torch.uint8), raw)


def test_swizzle_matches_torchao_when_available():
    canonical = pytest.importorskip("torchao.prototype.mx_formats.utils")
    raw = (torch.arange(259 * 11).reshape(259, 11) % 127).to(torch.uint8)
    scales = raw.view(torch.float8_e4m3fn)
    assert torch.equal(swizzle_nvfp4_scales(scales).view(torch.uint8), canonical.to_blocked(scales).view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("rows,cols", [(1, 16), (3, 48), (127, 80), (129, 128)])
def test_quantization_bytes_scales_and_padding_match_independent_oracle(dtype, rows, cols):
    gen = torch.Generator().manual_seed(109)
    x = torch.randn(rows, cols, generator=gen, dtype=dtype)
    x[0, :16] = 0
    q, scales, global_scale = quantize_nvfp4_swizzled(x)
    ref_q, ref_scales, ref_global = _oracle_quantize(x)
    assert q.shape == (rows, cols // 2) and q.dtype == torch.float4_e2m1fn_x2
    assert global_scale.shape == () and global_scale.dtype == torch.float32
    assert torch.equal(q.view(torch.uint8), ref_q)
    assert torch.equal(scales.view(torch.uint8), _canonical_blocked(ref_scales.view(torch.uint8)))
    assert torch.equal(global_scale, ref_global)
    assert torch.count_nonzero(q.view(torch.uint8)[0, :8]) == 0


def test_e2m1_rounds_midpoints_to_even_and_preserves_signed_zero():
    x = torch.zeros((1, 32), dtype=torch.bfloat16)
    x[0, :16] = torch.tensor(
        (0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, 6.0)
    )
    x[0, 16] = 2688.0
    q, scales, global_scale = quantize_nvfp4_swizzled(x)
    expected_codes = torch.tensor((0, 8, 0, 8, 2, 10, 2, 10, 4, 12, 4, 12, 6, 14, 6, 7), dtype=torch.uint8)
    assert torch.equal(q.view(torch.uint8)[0, :8], expected_codes[::2] | (expected_codes[1::2] << 4))
    assert global_scale == 1
    assert unswizzle_nvfp4_scales(scales, 1, 2).float()[0, 0] == 1


@pytest.mark.parametrize("magnitude", [0.0, 1e-30, 1e-8, 1.0, 1e30])
def test_zero_small_and_large_values_remain_finite(magnitude):
    x = torch.linspace(-1, 1, 131 * 80).reshape(131, 80).mul(magnitude).to(torch.bfloat16)
    q, scales, global_scale = quantize_nvfp4_swizzled(x)
    restored = dequantize_nvfp4(q, scales, global_scale, out_dtype=torch.float32)
    assert torch.isfinite(scales.float()).all() and torch.isfinite(global_scale)
    assert global_scale > 0 and torch.isfinite(restored).all()
    if magnitude == 0:
        assert torch.count_nonzero(restored) == 0
    else:
        assert fro_rel_err(restored, x) < _QUANT_REL_TOL


def test_strided_input_and_empty_rows():
    x = torch.randn(7, 256, generator=torch.Generator().manual_seed(113), dtype=torch.bfloat16)[:, ::2]
    actual, expected = quantize_nvfp4_swizzled(x), quantize_nvfp4_swizzled(x.contiguous())
    for a, e in zip(actual, expected, strict=True):
        assert torch.equal(a.view(torch.uint8), e.view(torch.uint8)) if a.ndim else torch.equal(a, e)
    q, scales, global_scale = quantize_nvfp4_swizzled(torch.empty(0, 128, dtype=torch.bfloat16))
    assert q.shape == (0, 64) and scales.numel() == 0
    assert torch.isfinite(global_scale) and global_scale > 0
    assert dequantize_nvfp4(q, scales, global_scale).shape == (0, 128)


def test_weight_dual_quantization_dequantization_and_slice_round_trip():
    w = torch.randn(256, 128, generator=torch.Generator().manual_seed(127), dtype=torch.bfloat16)
    frozen = FrozenNVFP4Weight.from_tensor(w)
    sliced = FrozenNVFP4Weight.from_slices((w[:128], w[128:]))
    for name in ("w_fwd", "scale_fwd", "w_bwd", "scale_bwd"):
        assert torch.equal(getattr(frozen, name).view(torch.uint8), getattr(sliced, name).view(torch.uint8))
    for name in ("global_scale_fwd", "global_scale_bwd"):
        assert torch.equal(getattr(frozen, name), getattr(sliced, name))
    for source, q, scales, global_scale in (
        (w, frozen.w_fwd, frozen.scale_fwd, frozen.global_scale_fwd),
        (w.t(), frozen.w_bwd, frozen.scale_bwd, frozen.global_scale_bwd),
    ):
        ref_q, ref_scales, ref_global = _oracle_quantize(source)
        assert torch.equal(q.view(torch.uint8), ref_q)
        assert torch.equal(scales.view(torch.uint8), _canonical_blocked(ref_scales.view(torch.uint8)))
        assert torch.equal(global_scale, ref_global)
    block_scales = unswizzle_nvfp4_scales(frozen.scale_fwd, 256, 8).float().repeat_interleave(16, dim=1)
    expected = _decode_codes(frozen.w_fwd) * block_scales * frozen.global_scale_fwd
    torch.testing.assert_close(frozen.dequantize(out_dtype=torch.float32), expected, rtol=1e-7, atol=0)
    assert torch.equal(frozen.dequantize(17, 139), frozen.dequantize()[17:156])
    assert torch.equal(frozen.dequantize(128), frozen.dequantize()[128:])
    assert frozen.dequantize(256, 0).shape == (0, 128)
    assert (frozen.out_features, frozen.in_features, frozen.device) == (256, 128, w.device)
    assert frozen.nbytes == 256 * 128 + 2 * 256 * 128 // 16 + 8
    assert fro_rel_err(frozen.dequantize(), w) < _QUANT_REL_TOL


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_eager_forward_backward_accuracy_against_bf16_reference(dtype):
    gen = torch.Generator().manual_seed(131)
    x, w, dy = (torch.randn(shape, generator=gen, dtype=dtype) for shape in ((17, 128), (256, 128), (17, 256)))
    frozen = FrozenNVFP4Weight.from_tensor(w)
    assert fro_rel_err(frozen.forward(x), F.linear(x, w)) < _GEMM_REL_TOL
    assert fro_rel_err(frozen.backward_dx(dy), dy @ w) < _GEMM_REL_TOL


@pytest.mark.parametrize("requires_x,flags", [(True, (True, True)), (False, (True, False)), (False, (False, True))])
def test_fused_lora_exact_adapter_gradients_and_partial_gradients(requires_x, flags):
    gen = torch.Generator().manual_seed(137)
    x = torch.randn(2, 3, 128, generator=gen, dtype=torch.bfloat16).requires_grad_(requires_x)
    w = torch.randn(256, 128, generator=gen, dtype=torch.bfloat16) * 0.1
    wa = torch.randn(8, 128, generator=gen, dtype=torch.bfloat16).requires_grad_(flags[0])
    wb = torch.randn(256, 8, generator=gen, dtype=torch.bfloat16).requires_grad_(flags[1])
    cot = torch.randn(2, 3, 256, generator=gen, dtype=torch.bfloat16)
    frozen = FrozenNVFP4Weight.from_tensor(w)
    output = FrozenNVFP4LinearWithFusedLoRA.apply(x, frozen, ((0, 256, 1.0),), 0.0, wa, wb)
    output.backward(cot)
    xr, ar, br = (t.detach().clone().requires_grad_(t.requires_grad) for t in (x, wa, wb))
    lora = F.linear(F.linear(xr, ar), br)
    lora.backward(cot)
    for actual, reference in ((wa, ar), (wb, br)):
        assert torch.equal(actual.grad, reference.grad) if actual.requires_grad else actual.grad is None
    if requires_x:
        expected = frozen.backward_dx(cot.reshape(-1, 256))
        torch.addmm(expected, cot.reshape(-1, 256) @ wb.detach(), wa.detach(), out=expected)
        assert torch.equal(x.grad, expected.reshape_as(x))
    else:
        assert x.grad is None


def test_precomputed_lora_slices_match_fused_gradients():
    gen = torch.Generator().manual_seed(139)
    x = torch.randn(5, 128, generator=gen, dtype=torch.bfloat16)
    w = FrozenNVFP4Weight.from_tensor(torch.randn(256, 128, generator=gen, dtype=torch.bfloat16))
    specs = ((0, 96, 2.0), (96, 160, 0.5))
    params = tuple(
        torch.randn(shape, generator=gen, dtype=torch.bfloat16) for shape in ((8, 128), (96, 8), (4, 128), (160, 4))
    )
    fused = tuple(p.clone().requires_grad_() for p in params)
    precomputed = tuple(p.clone().requires_grad_() for p in params)
    cot = torch.randn(5, 256, generator=gen, dtype=torch.bfloat16)
    yf = FrozenNVFP4LinearWithFusedLoRA.apply(x, w, specs, 0.0, *fused)
    pairs = tuple(v for a, b in zip(precomputed[::2], precomputed[1::2], strict=True) for v in (F.linear(x, a), b))
    yp = FrozenNVFP4LinearWithLoRA.apply(x, w, specs, *pairs)
    assert torch.equal(yf, yp)
    yf.backward(cot)
    yp.backward(cot)
    assert all(torch.equal(a.grad, b.grad) for a, b in zip(fused, precomputed, strict=True))


@pytest.mark.parametrize("shape", [(128,), (2, 0, 128)])
def test_fused_lora_vector_and_empty_input(shape):
    gen = torch.Generator().manual_seed(149)
    x = torch.randn(shape, generator=gen, dtype=torch.bfloat16).requires_grad_()
    w = FrozenNVFP4Weight.from_tensor(torch.randn(128, 128, generator=gen, dtype=torch.bfloat16))
    wa = torch.randn(8, 128, generator=gen, dtype=torch.bfloat16).requires_grad_()
    wb = torch.randn(128, 8, generator=gen, dtype=torch.bfloat16).requires_grad_()
    y = FrozenNVFP4LinearWithFusedLoRA.apply(x, w, ((0, 128, 1.0),), 0.0, wa, wb)
    y.sum().backward()
    assert y.shape == (*shape[:-1], 128) and x.grad.shape == shape
    if x.numel() == 0:
        assert torch.count_nonzero(wa.grad) == torch.count_nonzero(wb.grad) == 0


def test_cpu_device_is_not_a_hardware_fast_path():
    assert not supports_frozen_nvfp4_device(torch.device("cpu"))


@pytest.mark.parametrize("capability,expected", [((9, 0), False), ((10, 0), True), ((10, 3), True), ((12, 0), True)])
def test_device_support_requires_blackwell(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(nvfp4, "_device_capability", lambda _index: capability)
    assert supports_frozen_nvfp4_device(torch.device("cuda")) is expected
    assert supports_frozen_nvfp4_device(torch.device("cuda:1")) is expected


@pytest.mark.parametrize("missing", ["cuda", "dtype", "scaled_mm"])
def test_device_support_requires_cuda_dtype_and_scaled_mm(monkeypatch, missing):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: missing != "cuda")
    monkeypatch.setattr(nvfp4, "_device_capability", lambda _index: (12, 0))
    if missing == "dtype":
        monkeypatch.delattr(torch, "float4_e2m1fn_x2")
    elif missing == "scaled_mm":
        monkeypatch.delattr(F, "scaled_mm")
    assert not supports_frozen_nvfp4_device(torch.device("cuda:0"))


@pytest.mark.parametrize("shape", [(128,), (2, 3, 128), (2, 0), (2, 15), (2, 33)])
def test_quantization_rejects_invalid_shapes(shape):
    with pytest.raises(ValueError, match="2D matrix with positive K divisible by 16"):
        quantize_nvfp4_swizzled(torch.zeros(shape, dtype=torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.float64, torch.int32, torch.bool])
def test_quantization_rejects_invalid_dtype(dtype):
    with pytest.raises(ValueError, match="bfloat16, float16 or float32"):
        quantize_nvfp4_swizzled(torch.zeros(3, 128, dtype=dtype))


@pytest.mark.parametrize("shape", [(0, 128), (128, 0), (127, 128), (128, 127)])
def test_weight_rejects_unaligned_dimensions(shape):
    with pytest.raises(ValueError, match="positive dimensions divisible by 128"):
        FrozenNVFP4Weight.from_tensor(torch.zeros(shape, dtype=torch.bfloat16))


def test_weight_rejects_empty_or_mismatched_slices():
    with pytest.raises(ValueError, match="at least one weight"):
        FrozenNVFP4Weight.from_slices(())
    with pytest.raises(ValueError, match="2D weights"):
        FrozenNVFP4Weight.from_tensor(torch.zeros(128, dtype=torch.bfloat16))
    first = torch.zeros(128, 128, dtype=torch.bfloat16)
    for other in (
        torch.zeros(128, 256, dtype=torch.bfloat16),
        torch.zeros(128, 128, dtype=torch.float16),
        torch.zeros(128, 128, device="meta", dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError, match="matching dtype/device/K"):
            FrozenNVFP4Weight.from_slices((first, other))


@pytest.mark.parametrize("start,length", [(-1, 1), (0, -1), (127, 2), (129, None)])
def test_weight_dequantize_rejects_invalid_row_range(start, length):
    weight = FrozenNVFP4Weight.from_tensor(torch.ones(128, 128, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="row range is outside"):
        weight.dequantize(start, length)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_input_remains_nonfinite(value):
    x = torch.ones(3, 128, dtype=torch.bfloat16)
    x[1, 19] = value
    q, scales, global_scale = quantize_nvfp4_swizzled(x)
    assert not torch.isfinite(global_scale)
    decoded = dequantize_nvfp4(q, scales, global_scale)
    assert not torch.isfinite(decoded).all()


def test_underflowed_block_scale_produces_zero_codes():
    x = torch.full((1, 32), -0.001, dtype=torch.bfloat16)
    x[0, :16] = 2688.0
    q, scales, global_scale = quantize_nvfp4_swizzled(x)
    ref_q, ref_scales, ref_global = _oracle_quantize(x)
    assert torch.equal(q.view(torch.uint8), ref_q)
    assert torch.equal(scales.view(torch.uint8), _canonical_blocked(ref_scales.view(torch.uint8)))
    assert torch.equal(global_scale, ref_global)
    assert torch.count_nonzero(q.view(torch.uint8)[:, 8:]) == 0
    assert torch.count_nonzero(dequantize_nvfp4(q, scales, global_scale)[:, 16:]) == 0


@pytest.mark.parametrize("architecture", [100, 103, 120])
def test_triton_kernels_compile_for_blackwell_architectures(architecture):
    target = GPUTarget("cuda", architecture, 32)
    for divisor in (2688.0, 672.0, 6.0, 1.5):
        triton_compile(
            ASTSource(
                nvfp4._global_scale_kernel,
                signature={"amax_ptr": "*fp32", "out_ptr": "*fp32"},
                constexprs={"FLOOR": torch.finfo(torch.float32).tiny, "DIVISOR": divisor},
            ),
            target=target,
            options={"num_warps": 1},
        )
    for x_ty in ("*bf16", "*fp16"):
        for is_contig in (True, False):
            triton_compile(
                ASTSource(
                    nvfp4._abs_amax_kernel,
                    signature={
                        "x_ptr": x_ty,
                        "out_bits_ptr": "*i32",
                        "m": "i32",
                        "k": "i32",
                        "sx0": "i32",
                        "sx1": "i32",
                        "n": "i32",
                    },
                    constexprs={"BLOCK": nvfp4._AMAX_BLOCK, "IS_CONTIGUOUS": is_contig},
                ),
                target=target,
                options={"num_warps": 8},
            )
    quant_signature = {
        "x_ptr": "*bf16",
        "global_ptr": "*fp32",
        "q_ptr": "*u8",
        "scale_ptr": "*fp8e4nv",
        **{key: "i32" for key in ("m", "k", "sx0", "sx1", "sq", "k_tiles", "row_offset", "block_offset")},
    }
    bwd_fp8_signature = {
        "w_ptr": "*fp8e4nv",
        "w_scale_ptr": "*fp32",
        "global_ptr": "*fp32",
        "q_ptr": "*u8",
        "scale_ptr": "*fp8e4nv",
        **{key: "i32" for key in ("n", "k", "sw0", "sq", "k_tiles")},
    }
    dequant_signature = {
        "q_ptr": "*u8",
        "s_ptr": "*fp8e4nv",
        "g_ptr": "*fp32",
        "out_ptr": "*bf16",
        "rows": "i32",
        "cols": "i32",
        "start": "i32",
    }
    for use_hadamard in (False, True):
        quant = triton_compile(
            ASTSource(
                nvfp4._quantize_nvfp4_kernel,
                signature=quant_signature,
                constexprs={"BLOCKS": 128, "USE_HADAMARD": use_hadamard},
            ),
            target=target,
            options={"num_warps": 4, "enable_fp_fusion": False},
        )
        assert "cvt.rn.satfinite.e2m1x2.f32" in quant.asm["ptx"]
        assert "div.rn.f32" in quant.asm["ptx"]
        bwd_fp8 = triton_compile(
            ASTSource(
                nvfp4._quantize_bwd_from_fp8_kernel,
                signature=bwd_fp8_signature,
                constexprs={"BK": nvfp4._BWD_FP8_BK, "BN": nvfp4._BWD_FP8_BN, "USE_HADAMARD": use_hadamard},
            ),
            target=target,
            options={"num_warps": 4, "enable_fp_fusion": False},
        )
        assert "cvt.rn.satfinite.e2m1x2.f32" in bwd_fp8.asm["ptx"]
        assert "div.rn.f32" in bwd_fp8.asm["ptx"]
        triton_compile(
            ASTSource(
                nvfp4._dequantize_nvfp4_kernel,
                signature=dequant_signature,
                constexprs={"BLOCK": 1024, "USE_HADAMARD": use_hadamard},
            ),
            target=target,
            options={"num_warps": 4, "enable_fp_fusion": False},
        )


@pytest.mark.parametrize("use_hadamard", [False, True], ids=["std", "hadamard"])
def test_sm120_quantize_bwd_from_fp8_zero_spills(tmp_path, use_hadamard):
    target = GPUTarget("cuda", 120, 32)
    compiled = triton_compile(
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
            constexprs={"BK": nvfp4._BWD_FP8_BK, "BN": nvfp4._BWD_FP8_BN, "USE_HADAMARD": use_hadamard},
        ),
        target=target,
        options={"num_warps": 4, "enable_fp_fusion": False},
    )
    ptx_path = tmp_path / "bwd_fp8.ptx"
    ptx_path.write_text(compiled.asm["ptx"])
    result = subprocess.run(
        [
            triton.knobs.nvidia.ptxas.path,
            "-v",
            "--regAllocOptLevel=2",
            "--gpu-name=sm_120a",
            str(ptx_path),
            "-o",
            str(tmp_path / "bwd_fp8.cubin"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", result.stderr)
    assert spills and all(stores == loads == "0" for stores, loads in spills), result.stderr


def test_wht16_hadamard_quantization_dequantization_and_gemm_parity():
    gen = torch.Generator().manual_seed(157)
    x = torch.randn(19, 128, generator=gen, dtype=torch.bfloat16)
    w = torch.randn(256, 128, generator=gen, dtype=torch.bfloat16)
    dy = torch.randn(19, 256, generator=gen, dtype=torch.bfloat16)

    # Constant block must not saturate under WHT-16's 4x L_inf growth.
    ones = torch.ones((4, 32), dtype=torch.bfloat16)
    q1, s1, g1 = quantize_nvfp4_swizzled(ones, hadamard=True)
    torch.testing.assert_close(dequantize_nvfp4(q1, s1, g1, hadamard=True), ones.float(), rtol=0, atol=1e-6)

    q, s, g = quantize_nvfp4_swizzled(x, hadamard=True)
    restored = dequantize_nvfp4(q, s, g, hadamard=True)
    assert fro_rel_err(restored, x) < _QUANT_REL_TOL

    with env_pinned("HALO_FROZEN_NVFP4_HADAMARD", "1"):
        assert frozen_nvfp4_hadamard_enabled()
        frozen = FrozenNVFP4Weight.from_tensor(w)
    assert frozen.hadamard
    assert fro_rel_err(frozen.dequantize(), w) < _QUANT_REL_TOL
    assert fro_rel_err(frozen.forward(x), F.linear(x, w)) < _GEMM_REL_TOL
    assert fro_rel_err(frozen.backward_dx(dy), dy @ w) < _GEMM_REL_TOL


@pytest.mark.parametrize("n_rows", [128, 1280])
@pytest.mark.parametrize("hadamard", [False, True])
def test_quantize_bwd_from_fp8_matches_dequant_transpose(n_rows, hadamard):
    gen = torch.Generator().manual_seed(163)
    w = torch.randn(n_rows, 128, generator=gen, dtype=torch.bfloat16) * 0.2
    w_fp8, w_scale = quantize_rowwise_fp8(w)
    qb, sb, gb = quantize_bwd_from_fp8(w_fp8, w_scale, out_dtype=torch.bfloat16, hadamard=hadamard)
    deq_t = (w_fp8.float() * w_scale.reshape(-1, 1)).to(torch.bfloat16).t()
    rq, rs, rg = quantize_nvfp4_swizzled(deq_t, hadamard=hadamard)
    assert torch.equal(qb.view(torch.uint8), rq.view(torch.uint8))
    assert torch.equal(sb.view(torch.uint8), rs.view(torch.uint8))
    assert torch.equal(gb, rg)
    assert sum(t.numel() * t.element_size() for t in (qb, sb, gb)) == nvfp4_quantized_nbytes(128, n_rows)


def test_bwd_global_scale_streaming_and_prequant_mm(monkeypatch):
    gen = torch.Generator().manual_seed(173)
    w = torch.randn(256, 128, generator=gen, dtype=torch.bfloat16) * 0.25
    dy = torch.randn(19, 256, generator=gen, dtype=torch.bfloat16)
    fw = FrozenFP8Weight.from_tensor(w)
    assert fw.nvfp4_bwd_global_scale is not None
    torch.testing.assert_close(
        fw.nvfp4_bwd_global_scale,
        nvfp4_bwd_global_scale_from_fp8_scale(fw.w_scale, hadamard=False),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        nvfp4_bwd_global_scale_from_fp8_scale(fw.w_scale, hadamard=True),
        fw.nvfp4_bwd_global_scale * 4.0,
        rtol=1e-6,
        atol=0,
    )

    qb, sb, gb = quantize_bwd_from_fp8(fw.w_fp8, fw.w_scale, hadamard=False, global_scale=fw.nvfp4_bwd_global_scale)
    assert torch.equal(gb, fw.nvfp4_bwd_global_scale)
    q_dy, s_dy, g_dy = quantize_nvfp4_swizzled(dy, amax=dy.abs().amax().float())
    dx_pre = nvfp4_mm_prequant(q_dy, s_dy, g_dy, qb, sb, gb, dy.dtype)
    dx_mm = nvfp4_mm(dy, qb, sb, gb, amax=dy.abs().amax().float())
    assert torch.equal(dx_pre, dx_mm)
    assert fro_rel_err(dx_pre, dy @ w) < _GEMM_REL_TOL

    monkeypatch.setattr(fl, "supports_frozen_nvfp4_device", lambda _d: True)
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"), env_pinned("HALO_FROZEN_FP8_BWD_NVFP4_STREAMING", "1"):
        assert fw.w_nvfp4_bwd_cache is None and fw.w_col_cache is None
        dx_stream = fp8_rowwise_backward_dx(dy, fw, "fp8_bwd")
        assert fw.w_nvfp4_bwd_cache is None and fw.w_col_cache is None
        assert torch.equal(dx_stream, dx_pre)
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"), env_pinned("HALO_FROZEN_FP8_BWD_NVFP4_STREAMING", "0"):
        dx_fp8 = fp8_rowwise_backward_dx(dy, fw, "fp8_bwd")
        assert not torch.equal(dx_fp8, dx_pre)
        assert fro_rel_err(dx_fp8, dy @ w) < 0.05


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
