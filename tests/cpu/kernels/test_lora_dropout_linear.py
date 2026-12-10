#!/usr/bin/env python
"""CPU tests for ``halo/kernels/lora_dropout_linear.py``: support predicates, seeds, validation, eager fallback,
``x_source`` contracts, AOT compilation for sm_90..120, SM120 zero-spill PTX checks, and warmup."""

from __future__ import annotations

import re
import subprocess

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import lora_dropout_linear as kernels

BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103, 120))


class _ReportsCuda(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _fc(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_ReportsCuda)


def _fe(*shape: int, dt: torch.dtype = BF16) -> torch.Tensor:
    return _fc(torch.empty(shape, dtype=dt))


def _plain_cuda_mock(monkeypatch) -> None:
    monkeypatch.setattr(kernels, "is_plain_tensor", lambda t: isinstance(t, (_ReportsCuda, torch.Tensor)))


def test_supports_predicate_seeds_splits_and_validation(monkeypatch):
    sup = kernels.supports_fused_lora_dropout_linear
    x_cpu, w_cpu = torch.empty((8, 64), dtype=BF16), torch.empty((16, 64), dtype=BF16)
    assert not sup(x_cpu, [w_cpu], p=0.05) and not sup(_fc(x_cpu), [_fc(w_cpu)], p=0.05)

    _plain_cuda_mock(monkeypatch)
    for dt in (BF16, FP16, FP32):
        for nb in (1, 2, 3):
            x, ws = _fe(8, 64, dt=dt), [_fe(64, 64, dt=dt) for _ in range(nb)]
            assert sup(x, ws, p=0.0) and sup(x, ws, p=0.05)
    x, w = _fc(x_cpu), _fc(w_cpu)
    assert not sup(x, [_fe(16, 64, dt=FP32)], p=0.0) and sup(x, [_fe(16, 64, dt=FP32)], p=0.0, allow_fp32_weights=True)
    for bx, bws, bp in (
        (x, [], 0.05),
        (x, [w] * 4, 0.05),
        (x, [w], -0.01),
        (x, [w], 1.0),
        (x, [_fe(129, 64)], 0.0),
        (_fe(2, 4, 64), [w], 0.0),
        (_fc(torch.empty((64, 8), dtype=BF16).t()), [w], 0.0),
    ):
        assert not sup(bx, bws, p=bp)

    g1, g2 = torch.Generator().manual_seed(12345), torch.Generator().manual_seed(12345)
    assert kernels.sample_lora_dropout_seeds(3, generator=g1) == kernels.sample_lora_dropout_seeds(3, generator=g2)
    torch.manual_seed(77)
    s_a = kernels.sample_lora_dropout_seeds(2)
    rng_state = torch.get_rng_state()
    s_b = kernels.sample_lora_dropout_seeds(3)
    torch.set_rng_state(rng_state)
    assert kernels.sample_lora_dropout_seeds(3) == s_b
    torch.manual_seed(77)
    assert kernels.sample_lora_dropout_seeds(2) == s_a and all(0 <= v < (1 << 63) for v in s_a)
    for raw, norm in ((0, 0), (1 << 63, -(1 << 63)), ((1 << 64) - 1, -1)):
        assert kernels._normalize_seed(raw) == norm
    for p, th in ((0.0, 0), (1.0, 65536), (0.05, round(0.05 * 65536))):
        assert kernels._dropout_thresh_u16(p) == th
    for k in (4096, 6656, 19968):
        sk, ktps = kernels._resolve_fwd_split_k(4096, k, 64, 64)
        sm, mtps = kernels._resolve_dwa_split_m(4096, k, 64, 64)
        assert sk >= 2 and (sk - 1) * ktps < triton.cdiv(k, 64) <= sk * ktps
        assert (sm == 1 if k == 19968 else sm >= 2) and (sm - 1) * mtps < triton.cdiv(4096, 64) <= sm * mtps
    assert kernels._resolve_fwd_split_k(4096, 6656, 64, 32)[0] == 4
    assert kernels._resolve_fwd_split_k(4096, 19968, 32, 128)[0] == 4
    assert kernels._resolve_fwd_split_k(8192, 6656, 64, 32)[0] == 1
    assert kernels._resolve_fwd_split_k(10240, 19968, 32, 128)[0] == 1
    assert kernels._resolve_tile_config(64, 1, BF16) == (32, 128, 64, 4, 2)
    assert kernels._resolve_tile_config(64, 3, BF16) == (64, 32, 64, 4, 3)
    assert kernels._resolve_tile_config(64, 1, BF16, is_dx=True) == (32, 128, 64, 8, 2)
    assert kernels._resolve_tile_config(64, 3, BF16, is_dx=True, large_m=False) == (64, 64, 64, 4, 1)
    assert kernels._resolve_tile_config(64, 3, BF16, is_dx=True, large_m=True) == (32, 128, 64, 8, 1)

    xe, wse = torch.randn(12, 32, requires_grad=True), [torch.randn(r, 32, requires_grad=True) for r in (8, 16)]
    outs = kernels.fused_dropout_lora_a_group(xe, wse, p=0.5, training=False)
    for o, wi in zip(outs, wse, strict=True):
        torch.testing.assert_close(o, F.linear(xe, wi), atol=1e-6, rtol=1e-6)
    sum(o.sum() for o in outs).backward()
    assert xe.grad is not None and all(wi.grad is not None for wi in wse)
    with pytest.raises(ValueError, match="dropout probability"):
        kernels.fused_dropout_lora_a_group(xe, wse, p=1.0, training=True)
    with pytest.raises(ValueError, match="CUDA tensor"):
        kernels.fused_dropout_lora_a_fwd(xe.detach(), [wi.detach() for wi in wse], 0.05, [1, 2])


def test_fp8_gate_up_x_source_contract_and_prepare(monkeypatch):
    _plain_cuda_mock(monkeypatch)
    m, k, kind = 8, 64, kernels.X_SRC_PACKED_SILU_MUL_FP8
    x = _fe(m, k)
    gu, scales = _fe(m, 2 * k, dt=torch.float8_e4m3fn), _fe(m, 2, dt=FP32)
    source = (kind, gu, scales)
    resolved = kernels._resolve_dwa_x_source(None, source, gu.device, BF16, m)
    assert resolved[:2] == (kind, k) and resolved[2] is gu and resolved[3] is scales
    # X_SRC_CENTERED_RMSNORM also accepts CUDA row-major float8_e4m3fn x_hat_fp8 with fp32 scale.
    xh_fp8, w_norm, xh_sc = _fe(m, k, dt=torch.float8_e4m3fn), _fe(k, dt=BF16), _fe(m, dt=FP32)
    rms_src = (kernels.X_SRC_CENTERED_RMSNORM, xh_fp8, w_norm, xh_sc)
    rms_kind, rms_saved = kernels.prepare_x_source_for_save(x, rms_src, True)
    assert rms_kind == kernels.X_SRC_CENTERED_RMSNORM and rms_saved[0] is xh_fp8 and rms_saved[1] is w_norm
    assert rms_saved[2].shape == (m,) and rms_saved[2].data_ptr() == xh_sc.data_ptr()
    r_rms = kernels._resolve_dwa_x_source(None, rms_src, xh_fp8.device, BF16, m)
    assert r_rms[:2] == (kernels.X_SRC_CENTERED_RMSNORM, k) and r_rms[2] is xh_fp8
    assert r_rms[4].shape == (m,) and r_rms[4].data_ptr() == xh_sc.data_ptr()
    saved_kind, tensors = kernels.prepare_x_source_for_save(x, source, True)
    assert saved_kind == kind and tensors == (gu, scales)
    assert kernels.prepare_x_source_for_save(x, source, False) == (kernels.X_SRC_IDENTITY, ())
    for bad in (
        (kind, gu),
        (kind, gu.to(BF16), scales),
        (kind, gu[:, :-1], scales),
        (kind, _fe(m, 4 * k, dt=gu.dtype)[:, ::2], scales),
        (kind, gu, scales.to(BF16)),
        (kind, gu, scales[:, 0]),
        (kind, gu, _fe(2, m, dt=FP32).t()),
        (kind, torch.empty((m, 2 * k), dtype=gu.dtype), scales),
        (kind, None, scales),
    ):
        assert kernels.prepare_x_source_for_save(x, bad, True) == (kernels.X_SRC_IDENTITY, ())
        with pytest.raises(ValueError):
            kernels._resolve_dwa_x_source(None, bad, gu.device, BF16, m)


def _compile_kernel(target, kernel, dt, pty, nb, has_drop, flag, *, xt=0, i64=False, aligned=False, large_m=False):
    bm, bk, br, warps, stages = kernels._resolve_tile_config(
        64,
        nb,
        dt,
        is_dx=kernel is kernels._lora_dropout_dx_kernel,
        is_dwa=kernel is kernels._lora_dropout_dwa_kernel,
        x_transform=xt,
        large_m=large_m,
    )
    ce = {
        "NUM_BRANCHES": nb,
        "HAS_DROPOUT": has_drop,
        "EVEN_R": True,
        "USE_I64_OFFSET": i64,
        "BM": bm,
        "BK": bk,
        "BLOCK_R": br,
    }
    if kernel is kernels._lora_dropout_fwd_kernel:
        ce["HAS_SPLIT_K"], out_ty = flag, ("*fp32" if flag else pty)
    elif kernel is kernels._lora_dropout_dwa_kernel:
        ce["HAS_SPLIT_M"], ce["X_TRANSFORM"], out_ty = flag, xt, ("*fp32" if flag else pty)
    else:
        ce["ACCUMULATE_DX"], out_ty = flag, None
    sig = {}
    for p in kernel.params:
        if p.name in ce:
            sig[p.name] = "constexpr"
        elif p.name.endswith("_ptr"):
            is_out = out_ty and (p.name.startswith("h") or p.name.startswith("dwa"))
            sig[p.name] = "*fp32" if (p.name == "src2_ptr" and xt == 1) else (out_ty if is_out else pty)
            if xt == kernels.X_SRC_PACKED_SILU_MUL_FP8:
                sig[p.name] = (
                    "*fp8e4nv"
                    if p.name in ("x_ptr", "src2_ptr")
                    else ("*fp32" if p.name == "src1_ptr" else sig[p.name])
                )
        else:
            sig[p.name] = p.annotation_type or "i32"
    attrs = {
        (kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in sig
        if aligned and (name.endswith("_ptr") or name.startswith("stride_") or name == "K")
    }
    compiled = triton.compile(
        ASTSource(fn=kernel, signature=sig, constexprs=ce, attrs=attrs),
        target=target,
        options={"num_warps": warps, "num_stages": stages},
    )
    assert f'ttg.target = "cuda:{target.arch}"' in compiled.asm["ttgir"] and compiled.metadata.shared <= 98304
    return compiled


@pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm_{t.arch}")
def test_kernels_compile_for_supported_architectures(target):
    for dt, pty, variants in (
        (BF16, "*bf16", ((1, False, False), (2, True, True), (3, True, True))),
        (FP16, "*fp16", ((3, True, True),)),
        (FP32, "*fp32", ((3, True, True),)),
    ):
        for nb, drop, flag in variants:
            for k in (
                kernels._lora_dropout_fwd_kernel,
                kernels._lora_dropout_dwa_kernel,
                kernels._lora_dropout_dx_kernel,
            ):
                _compile_kernel(target, k, dt, pty, nb, drop, flag)
    for xt in (
        kernels.X_SRC_CENTERED_RMSNORM,
        kernels.X_SRC_PACKED_SILU_MUL,
        kernels.X_SRC_SIGMOID_MUL,
        kernels.X_SRC_PACKED_SILU_MUL_FP8,
    ):
        _compile_kernel(
            target, kernels._lora_dropout_dwa_kernel, BF16, "*bf16", 3 if xt == 1 else 1, True, True, xt=xt
        )
    _compile_kernel(target, kernels._lora_dropout_fwd_kernel, BF16, "*bf16", 1, True, False, i64=True)
    _compile_kernel(target, kernels._lora_dropout_dx_kernel, BF16, "*bf16", 3, True, True, large_m=True)


@pytest.mark.parametrize("num_branches", (1, 2, 3))
@pytest.mark.parametrize(
    ("kernel", "x_transform", "large_m"),
    (
        (kernels._lora_dropout_fwd_kernel, kernels.X_SRC_IDENTITY, False),
        (kernels._lora_dropout_dx_kernel, kernels.X_SRC_IDENTITY, False),
        (kernels._lora_dropout_dx_kernel, kernels.X_SRC_IDENTITY, True),
        (kernels._lora_dropout_dwa_kernel, kernels.X_SRC_IDENTITY, False),
        (kernels._lora_dropout_dwa_kernel, kernels.X_SRC_CENTERED_RMSNORM, False),
        (kernels._lora_dropout_dwa_kernel, kernels.X_SRC_PACKED_SILU_MUL, False),
        (kernels._lora_dropout_dwa_kernel, kernels.X_SRC_SIGMOID_MUL, False),
        (kernels._lora_dropout_dwa_kernel, kernels.X_SRC_PACKED_SILU_MUL_FP8, False),
    ),
    ids=("fwd", "dx", "dx-large-m", "dwa", "dwa-rmsnorm", "dwa-silu", "dwa-sigmoid", "dwa-silu-fp8"),
)
def test_sm120_aligned_kernels_vectorize_without_spills(tmp_path, kernel, x_transform, large_m, num_branches):
    compiled = _compile_kernel(
        GPUTarget("cuda", 120, 32),
        kernel,
        BF16,
        "*bf16",
        num_branches,
        True,
        True,
        xt=x_transform,
        aligned=True,
        large_m=large_m,
    )
    ptx = compiled.asm["ptx"]
    assert re.search(r"ld\.global(?:\.[a-z]+)*\.v4\.", ptx) or re.search(
        r"cp\.async\.(?:ca|cg)\.shared\.global\s+\[[^]]+\],\s*\[[^]]+\],\s*(?:16|0x10)[,;]", ptx
    )
    assert re.search(r"st\.global(?:\.[a-z]+)*\.v4\.", ptx)
    ptx_path = tmp_path / "kernel.ptx"
    ptx_path.write_text(ptx)
    res = subprocess.run(
        [
            triton.knobs.nvidia.ptxas.path,
            "-v",
            "--regAllocOptLevel=2",
            "--gpu-name=sm_120a",
            str(ptx_path),
            "-o",
            str(tmp_path / "kernel.cubin"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", res.stderr)
    assert spills and all(s == l == "0" for s, l in spills), res.stderr


def test_do_not_specialize_and_warmup_norm_dtype(monkeypatch):
    common = {"M", "oct_stride", "r0", "r1", "r2", "seed0", "seed1", "seed2", "row_offset", "thresh_u16"}
    for kernel, req in (
        (kernels._lora_dropout_fwd_kernel, common | {"inv_keep", "k_tiles_per_split"}),
        (kernels._lora_dropout_dwa_kernel, common | {"scale0", "scale1", "scale2", "m_tiles_per_split"}),
        (kernels._lora_dropout_dx_kernel, common | {"scale0", "scale1", "scale2"}),
    ):
        no_spec = {p.name for p in kernel.params if p.do_not_specialize}
        assert req <= no_spec and "K" not in no_spec

    _plain_cuda_mock(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fm = torch.nn.Module()
    fm.input_layernorm = torch.nn.Module()
    fm.input_layernorm.weight = torch.nn.Parameter(_fc(torch.zeros(64, dtype=FP32)))
    fm.proj = torch.nn.Linear(64, 64, bias=False)
    fm.proj.weight = torch.nn.Parameter(_fc(torch.zeros((64, 64), dtype=BF16)))
    rec: list[dict] = []
    monkeypatch.setattr(kernels, "warm_lora_dropout_linear", lambda dev, dt, **kw: rec.append({"dtype": dt, **kw}))
    kernels.warm_lora_dropout_kernels(fm)
    assert len(rec) == 1 and rec[0]["dtype"] == BF16 and rec[0]["norm_weight_dtypes"] == (BF16, FP32)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
