"""LoRA dropout validation, deterministic seeds, launch specialization and PTX budgets."""

import re
from itertools import product
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
import triton

from halo.kernels import lora_dropout_linear as ld
from tests.common.triton_inspection import assert_no_spills, compile_ptx

BF16, FP16, FP32, FP8 = torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn
_FWD, _DWA, _DX = ld._lora_dropout_fwd_kernel, ld._lora_dropout_dwa_kernel, ld._lora_dropout_dx_kernel
_SOURCES = (ld.X_SRC_CENTERED_RMSNORM, ld.X_SRC_PACKED_SILU_MUL, ld.X_SRC_SIGMOID_MUL, ld.X_SRC_PACKED_SILU_MUL_FP8)


class _ReportsCuda(torch.Tensor):
    is_cuda = True


def _cuda(*shape, dt=BF16):
    return torch.empty(shape, dtype=dt).as_subclass(_ReportsCuda)


def test_support_dx_boundaries_and_fp8_sources(monkeypatch):
    sup, x, w = ld.supports_fused_lora_dropout_linear, _cuda(8, 64), _cuda(16, 64)
    assert not sup(x.as_subclass(torch.Tensor), [w.as_subclass(torch.Tensor)], 0.05) and not sup(x, [w], 0.05)
    monkeypatch.setattr(ld, "is_plain_tensor", torch.is_tensor)
    for dt, n, p in product((BF16, FP16, FP32), (1, 2, 3), (0.0, 0.05)):
        assert sup(_cuda(8, 64, dt=dt), [_cuda(64, 64, dt=dt) for _ in range(n)], p)
    assert not sup(x, [w.float()]) and sup(x, [w.float()], allow_fp32_weights=True)
    invalid = (([], 0.05), ([w] * 4, 0.05), ([_cuda(129, 64)], 0.0), ([w], -0.01), ([w], 1.0))
    assert not any(sup(x, ws, p) for ws, p in invalid)
    assert not sup(_cuda(2, 4, 64), [w]) and not sup(_cuda(64, 8).t(), [w])
    with pytest.raises(ValueError, match="dx_base: expected non-overlapping rows"):
        ld.fused_add_dropout_lora_a_dx_(x[:1].expand_as(x), [_cuda(8, 16)], [w], 0.05, [1])
    with pytest.raises(ValueError, match="dx_base must not alias"):
        ld.fused_add_dropout_lora_a_dx_(x, [x[:, :16]], [w], 0.05, [1])
    for shape in ((2, 3, 0), (0, 3, 0), (0,)):
        z = torch.empty(shape)
        assert ld.try_view_2d_row_major(z).shape == ld.as_2d_row_major(z).shape == (z.shape[:-1].numel(), 0)
    assert not ld.fused_dropout_lora_a_fwd(_cuda(8, 0), [_cuda(16, 0)], 0.05, [1])[0].count_nonzero()
    gu, sc, kind = _cuda(8, 128, dt=FP8), _cuda(8, 2, dt=FP32), ld.X_SRC_PACKED_SILU_MUL_FP8
    for scale in (sc, sc[:, :1], _cuda(8, 1), _cuda(7, 1, dt=FP32)):
        with pytest.raises(ValueError, match="x_scale"):
            ld.fused_dropout_lora_a_fwd(gu[:, :64], [w], 0.05, [1], x_scale=scale)
    rms = (ld.X_SRC_CENTERED_RMSNORM, _cuda(8, 64, dt=FP8), _cuda(64), _cuda(8, dt=FP32))
    for src in (rms, (kind, gu, sc)):
        transform, saved = ld.prepare_x_source_for_save(x, src, True)
        resolved = ld._resolve_dwa_x_source(None, src, x.device, BF16, 8)
        assert transform == src[0] and resolved[:2] == (transform, 64)
        for tensors in (saved, resolved[2 : 1 + len(src)]):
            assert tensors[0] is src[1] and tensors[1] is src[2]
            assert tensors[-1].shape == src[-1].shape and tensors[-1].data_ptr() == src[-1].data_ptr()
        assert ld.prepare_x_source_for_save(x, src, False) == (ld.X_SRC_IDENTITY, ())
    invalid = (gu.to(BF16), gu[:, :-1], _cuda(8, 256, dt=FP8)[:, ::2], torch.empty(8, 128, dtype=FP8), None)
    bad_scales = (sc.to(BF16), sc[:, 0], _cuda(2, 8, dt=FP32).t())
    for bad in ((gu,), *((v, sc) for v in invalid), *((gu, s) for s in bad_scales)):
        assert ld.prepare_x_source_for_save(x, (kind, *bad), True) == (ld.X_SRC_IDENTITY, ())
        with pytest.raises(ValueError, match="x_source"):
            ld._resolve_dwa_x_source(None, (kind, *bad), x.device, BF16, 8)


def test_seeds_and_splits():
    draw = ld.sample_lora_dropout_seeds
    assert len({draw(3, generator=torch.Generator().manual_seed(12345)) for _ in range(2)}) == 1
    torch.manual_seed(77)
    first, state, second = draw(2), torch.get_rng_state(), draw(3)
    torch.set_rng_state(state)
    assert draw(3) == second
    torch.manual_seed(77)
    assert draw(2) == first and all(0 <= s < 1 << 63 for s in first)
    assert list(map(ld._normalize_seed, (0, 1 << 63, (1 << 64) - 1))) == [0, -(1 << 63), -1]
    assert list(map(ld._dropout_thresh_u16, (0.0, 1.0, 0.05))) == [0, 65536, round(0.05 * 65536)]
    for k in (4096, 6656, 19968):
        sk, kt = ld._resolve_fwd_split_k(4096, k, 64, 64)
        assert sk >= 2 and (sk - 1) * kt < triton.cdiv(k, 64) <= sk * kt
    for k, bk, expected in ((6656, 32, 5), (6656, 64, 6), (19968, 64, 3), (4096, 64, 8)):
        assert ld._resolve_dwa_split_m(1024, k, 64, bk) == (1, 16)
        assert ld._resolve_dwa_split_m(2048, k, 64, bk)[0] == (expected if k == 6656 else 1)
        sm, mt = ld._resolve_dwa_split_m(4096, k, 64, bk)
        assert sm == expected and (sm - 1) * mt < 64 <= sm * mt
    assert ld._resolve_dwa_split_m(192, 19968, 64, 64) == (1, 3)
    for m in (1024, 2048, 4096):
        assert ld._resolve_fwd_split_k(m, 4096, 32, 128) == (1, 32)
    for k, bm, bk, long in ((6656, 64, 32, 8192), (19968, 32, 128, 10240)):
        assert [ld._resolve_fwd_split_k(m, k, bm, bk)[0] for m in (4096, long)] == [4, 1]
    tile = ld._resolve_tile_config
    assert tile(64, 1, BF16) == (32, 128, 64, 4, 2) and tile(64, 3, BF16) == (64, 32, 64, 4, 3)
    assert tile(64, 1, BF16, is_dx=True) == (32, 128, 64, 8, 2)
    assert tile(64, 3, BF16, is_dx=True, large_m=False) == (64, 64, 64, 4, 1)
    assert tile(64, 3, BF16, is_dx=True, large_m=True) == (32, 128, 64, 8, 1)


def test_eager_fallback():
    x = torch.randn(12, 32, requires_grad=True)
    ws = [torch.randn(r, 32, requires_grad=True) for r in (8, 16)]
    outs = ld.fused_dropout_lora_a_group(x, ws, p=0.5, training=False)
    torch.testing.assert_close(outs, tuple(F.linear(x, w) for w in ws), atol=1e-6, rtol=1e-6)
    sum(o.sum() for o in outs).backward()
    assert all(t.grad is not None for t in (x, *ws))
    with pytest.raises(ValueError, match="dropout probability"):
        ld.fused_dropout_lora_a_group(x, ws, p=1.0)
    with pytest.raises(ValueError, match="CUDA tensor"):
        ld.fused_dropout_lora_a_fwd(x, ws, 0.05, [1, 2])


def _compile(
    fn, arch, n, dt=BF16, *, drop=True, flag=True, xt=0, large=False, i64=False, aligned=False, fp8=False, rank=64
):
    opts = {"is_dx": fn is _DX, "is_dwa": fn is _DWA, "x_transform": xt, "large_m": large}
    if fn is _DWA:
        opts.update(has_split_m=flag, has_dropout=drop)
    if fn is _FWD:
        opts["unsplit_fp8_fwd"] = fp8 and not flag
    bm, bk, br, warps, stages = ld._resolve_tile_config(rank, n, dt, **opts)
    ce = {"NUM_BRANCHES": n, "HAS_DROPOUT": drop, "EVEN_R": True, "USE_I64_OFFSET": i64}
    split = {_DWA: "HAS_SPLIT_M", _FWD: "HAS_SPLIT_K", _DX: "ACCUMULATE_DX"}[fn]
    ce.update({split: flag}, BM=bm, BK=bk, BLOCK_R=br)
    ty = {BF16: "*bf16", FP16: "*fp16", FP32: "*fp32"}[dt]
    out = ("*fp32" if flag else ty,) * 3
    ptrs = (ty,) * 4 + ((ty,) * 3 if fn is _DX else out)
    if fn is _FWD:
        ce["X_IS_FP8"] = fp8
        ptrs = ("*fp8e4nv" if fp8 else ty, *ptrs[1:], "*fp32")
    if fn is _DWA:
        ce["X_TRANSFORM"] = xt
        src = (ty, ty, "*fp32" if xt == ld.X_SRC_CENTERED_RMSNORM else ty)
        if xt == ld.X_SRC_PACKED_SILU_MUL_FP8:
            src = ("*fp8e4nv", "*fp32", "*fp8e4nv")
        ptrs = src + (ty,) * 3 + out
    ce["HAS_SEED_SALT"] = False
    return compile_ptx(fn, arch, (*ptrs, "*i64"), ce, aligned=aligned, num_warps=warps, num_stages=stages)


@pytest.mark.parametrize("arch", [90, 100, 103, 120])
def test_compile_supported_architectures(arch):
    for fn, (dt, n) in product((_FWD, _DX, _DWA), ((BF16, 1), (BF16, 2), (BF16, 3), (FP16, 3), (FP32, 3))):
        _compile(fn, arch, n, dt, drop=n > 1, flag=n > 1)
    for xt in _SOURCES:
        _compile(_DWA, arch, 3 if xt == ld.X_SRC_CENTERED_RMSNORM else 1, xt=xt)
    _compile(_FWD, arch, 1, flag=False, i64=True)
    _compile(_DX, arch, 3, large=True)


@pytest.mark.parametrize("n", (1, 2, 3))
@pytest.mark.parametrize(
    "fn,xt,large", [(_FWD, 0, False), (_DX, 0, False), (_DX, 0, True), *((_DWA, x, False) for x in (0, *_SOURCES))]
)
def test_sm120_vectorization_and_spills(tmp_path, fn, xt, large, n):
    ptx = _compile(fn, 120, n, xt=xt, aligned=True, large=large)
    assert re.search(r"ld\.global(?:\.[a-z]+)*\.v4\.", ptx) or re.search(
        r"cp\.async\.(?:ca|cg)\.shared\.global\s+\[[^]]+\],\s*\[[^]]+\],\s*(?:16|0x10)[,;]", ptx
    )
    assert re.search(r"st\.global(?:\.[a-z]+)*\.v4\.", ptx)
    assert_no_spills(ptx, tmp_path)


def test_sm120_unsplit_fp8_dwa_spills(tmp_path):
    ptx = _compile(_DWA, 120, 1, flag=False, xt=ld.X_SRC_PACKED_SILU_MUL_FP8, aligned=True)
    assert_no_spills(ptx, tmp_path)


@pytest.mark.parametrize("n", (1, 2, 3))
def test_sm120_fp8_forward_spills(tmp_path, n):
    for dt, split, drop in product((BF16, FP16), (False, True), (False, True)):
        ptx = _compile(_FWD, 120, n, dt, flag=split, drop=drop, aligned=True, fp8=True)
        assert_no_spills(ptx, tmp_path)


def test_sm120_unsplit_register_pressure(tmp_path):
    for n, rank, drop in ((3, 16, False), (1, 32, True)):
        ptx = _compile(_FWD, 120, n, rank=rank, drop=drop, aligned=True, fp8=True, flag=False)
        assert_no_spills(ptx, tmp_path)
    for n, dt, xt in ((2, BF16, ld.X_SRC_CENTERED_RMSNORM), (1, FP16, ld.X_SRC_SIGMOID_MUL)):
        ptx = _compile(_DWA, 120, n, dt, xt=xt, drop=False, aligned=True, flag=False)
        assert_no_spills(ptx, tmp_path)


def test_specialization_and_warmup(monkeypatch):
    common = {"M", "oct_stride", "r0", "r1", "r2", "seed0", "seed1", "seed2", "row_offset", "thresh_u16"}
    scales, fwd = {"scale0", "scale1", "scale2"}, {"inv_keep", "k_tiles_per_split"}
    for fn, extra in ((_FWD, fwd), (_DWA, scales | {"m_tiles_per_split"}), (_DX, scales)):
        no_spec = {p.name for p in fn.params if p.do_not_specialize}
        assert common | extra <= no_spec and "K" not in no_spec

    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    norm, proj = torch.nn.LayerNorm(64), torch.nn.Linear(64, 64, bias=False, dtype=BF16)
    model, spy = torch.nn.ModuleDict({"input_layernorm": norm, "proj": proj}), Mock()
    monkeypatch.setattr(ld, "warm_lora_dropout_linear", spy)
    ld.warm_lora_dropout_kernels(model)
    assert spy.call_count == 1 and spy.call_args.args[1] == BF16
    assert spy.call_args.kwargs["norm_weight_dtypes"] == (BF16, FP32)
    proj.lora_A = torch.nn.ModuleDict({str(r): torch.nn.Linear(64, r, bias=False) for r in (48, 64)})
    proj.lora_dropout = torch.nn.ModuleDict({str(r): torch.nn.Identity() for r in (48, 64)})
    ld.warm_lora_dropout_kernels(model)
    kw = spy.call_args.kwargs
    assert spy.call_count == 2 and spy.call_args.args[1] == BF16 and kw["ranks"] == (48, 64)
    assert kw["branch_counts"] == (1, 2) and kw["_mixed_ranks"] == ((48, 64),) and kw["dropout_modes"] == (False,)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
