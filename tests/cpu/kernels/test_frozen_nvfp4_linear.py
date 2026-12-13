"""NVFP4 quantization, SWIZZLE_32_4_4 layout and Blackwell code generation."""

import pytest
import torch
import torch.nn.functional as F

from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import frozen_nvfp4_linear as nv
from halo.kernels.frozen_nvfp4_linear import quantize_nvfp4_swizzled as quantize
from tests.common.numerics import fro_rel_err
from tests.common.triton_inspection import assert_bytes, assert_no_spills, compile_ptx

BF16, FP8, U8 = torch.bfloat16, torch.float8_e4m3fn, torch.uint8
_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _canonical_blocked(scales: torch.Tensor) -> torch.Tensor:
    rows, blocks = scales.shape
    mt, kt = (rows + 127) // 128, (blocks + 3) // 4
    padded = F.pad(scales, (0, kt * 4 - blocks, 0, mt * 128 - rows))
    tiles = padded.reshape(mt, 128, kt, 4).transpose(1, 2)
    return tiles.reshape(mt, kt, 4, 32, 4).transpose(2, 3).flatten()


def _oracle_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vals = x.float().reshape(x.shape[0], -1, 16)
    gs = (vals.abs().amax() / 2688.0).clamp(min=torch.finfo(torch.float32).tiny)
    sc = (vals.abs().amax(dim=-1) / 6.0 / gs).clamp(max=448.0).to(FP8)
    div = sc.float().unsqueeze(-1) * gs
    norm = torch.where(div == 0, 0.0, vals / div)
    prio = torch.tensor((0, 2, 4, 6, 1, 3, 5, 7))
    near = (norm.abs().unsqueeze(-1) - torch.tensor(_LEVELS)[prio]).abs().argmin(dim=-1)
    codes = (prio[near].to(U8) | (torch.signbit(norm).to(U8) << 3)).reshape_as(x)
    return codes[:, ::2] | (codes[:, 1::2] << 4), sc, gs


@pytest.mark.parametrize("rows,blocks", [(1, 1), (33, 5), (127, 7), (128, 8), (257, 13)])
def test_swizzle_matches_canonical_blocked_layout(rows, blocks):
    raw = (torch.arange(rows * blocks).reshape(rows, blocks) % 127).to(U8)
    actual = nv.swizzle_nvfp4_scales(raw.view(FP8))
    assert actual.dtype == FP8 and actual.is_contiguous() and actual.ndim == 1
    assert torch.equal(actual.view(U8), _canonical_blocked(raw))
    assert torch.equal(nv.unswizzle_nvfp4_scales(actual, rows, blocks).view(U8), raw)


@pytest.mark.parametrize("dtype", [BF16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("rows,cols", [(1, 16), (127, 80), (129, 128)])
def test_quantization_oracle(dtype, rows, cols):
    x = torch.randn(rows, cols, generator=torch.Generator().manual_seed(109), dtype=dtype)
    x[0, :16] = 0
    (q, scales, gs), (rq, rsc, rgs) = quantize(x), _oracle_quantize(x)
    assert q.shape == (rows, cols // 2) and q.dtype == torch.float4_e2m1fn_x2 and not q.view(U8)[0, :8].count_nonzero()
    assert_bytes((q.view(U8), scales.view(U8), gs), (rq, _canonical_blocked(rsc.view(U8)), rgs))


def test_midpoints_edges_nonfinite_validation_and_guards(monkeypatch):
    pairs = [v for a in (0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5) for v in (a, -a)]
    q, scales, gs = quantize(torch.tensor([[*pairs, 5.0, 6.0, 2688.0, *([0.0] * 15)]], dtype=BF16))
    exp = torch.tensor((0, 8, 0, 8, 2, 10, 2, 10, 4, 12, 4, 12, 6, 14, 6, 7), dtype=U8)
    assert torch.equal(q.view(U8)[0, :8], exp[::2] | (exp[1::2] << 4))
    assert gs == 1 and nv.unswizzle_nvfp4_scales(scales, 1, 2).float()[0, 0] == 1
    s = torch.randn(7, 256, generator=torch.Generator().manual_seed(113), dtype=BF16)[:, ::2]
    assert_bytes(quantize(s), quantize(s.contiguous()))
    qe, se, gse = quantize(torch.empty(0, 128, dtype=BF16))
    assert qe.shape == (0, 64) and se.numel() == 0 and torch.isfinite(gse) and gse > 0
    nf = torch.ones(3, 128, dtype=BF16)
    for val in (torch.nan, torch.inf, -torch.inf):
        nf[1, 19] = val
        assert not torch.isfinite(quantize(nf)[2])
    for shape in ((128,), (2, 0), (2, 15)):
        with pytest.raises(ValueError, match="2D matrix with positive K divisible by 16"):
            quantize(torch.zeros(shape, dtype=BF16))
    with pytest.raises(ValueError, match="bfloat16, float16 or float32"):
        quantize(torch.zeros(3, 128, dtype=torch.float64))
    assert not nv.supports_frozen_nvfp4_device(torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for cap, ok in (((9, 0), False), ((10, 0), True), ((10, 3), True), ((12, 0), True)):
        monkeypatch.setattr(nv, "_device_capability", lambda _i, c=cap: c)
        assert nv.supports_frozen_nvfp4_device(torch.device("cuda")) is ok
    monkeypatch.delattr(F, "scaled_mm")
    assert not nv.supports_frozen_nvfp4_device(torch.device("cuda:0"))


@pytest.mark.parametrize("arch", [100, 103, 120])
def test_triton_kernels_compile_and_sm120_zero_spills(tmp_path, arch):
    floor = torch.finfo(torch.float32).tiny
    for div in (2688.0, 6.0):
        compile_ptx(nv._global_scale_kernel, arch, ("*fp32",) * 2, {"FLOOR": floor, "DIVISOR": div}, num_warps=1)
    forward = {"BLOCKS": 128, "FLOOR": floor, "DIVISOR": 2688.0}
    bwd = {"BK": nv._BWD_FP8_BK, "BN": nv._BWD_FP8_BN}
    for kernel, dtype, ce, warps in (
        (nv._quantize_nvfp4_kernel, "*bf16", forward, 4),
        (nv._quantize_bwd_from_fp8_kernel, "*fp8e4nv", bwd, nv._BWD_FP8_NUM_WARPS),
    ):
        ptrs = (dtype, "*fp32", "*fp32", "*u8", "*fp8e4nv")
        ptx = compile_ptx(kernel, arch, ptrs, ce, num_warps=warps, enable_fp_fusion=False)
        assert "cvt.rn.satfinite.e2m1x2.f32" in ptx and "div.rn.f32" in ptx
        if arch == 120:
            assert_no_spills(ptx, tmp_path)


def test_quantize_bwd_from_fp8_streaming_and_prequant_mm(monkeypatch):
    gen = torch.Generator().manual_seed(173)
    w, dy = torch.randn(256, 128, generator=gen, dtype=BF16) * 0.25, torch.randn(19, 256, generator=gen, dtype=BF16)
    fw = fl.FrozenFP8Weight.from_tensor(w)
    gs, amax = fw.nvfp4_bwd_global_scale, dy.abs().amax().float()
    torch.testing.assert_close(gs, nv.nvfp4_bwd_global_scale_from_fp8_scale(fw.w_scale), rtol=0, atol=0)
    payload = nv.quantize_bwd_from_fp8(fw.w_fp8, fw.w_scale, global_scale=gs)
    assert sum(t.nbytes for t in payload) == nv.nvfp4_quantized_nbytes(128, 256)
    dx = nv.nvfp4_mm_prequant(*quantize(dy, amax=amax), *payload, dy.dtype)
    assert torch.equal(dx, nv.nvfp4_mm(dy, *payload, amax=amax)) and fro_rel_err(dx, dy @ w) < 0.16
    monkeypatch.setattr(fl, "supports_frozen_nvfp4_device", lambda _d: True)
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        for n, k, ok in ((202048, 6656, True), (202048, 64, False), (96, 128, False)):
            assert fl.supports_frozen_fp8_bwd_nvfp4(w.device, n, k) is ok
        assert torch.equal(fl.fp8_rowwise_backward_dx(dy, fw), dx)
        assert fw.w_nvfp4_bwd_cache is None and fw.w_col_cache is None
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "0"):
        dx_fp8 = fl.fp8_rowwise_backward_dx(dy, fw)
        assert not torch.equal(dx_fp8, dx) and fro_rel_err(dx_fp8, dy @ w) < 0.05


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
