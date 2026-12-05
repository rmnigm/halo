#!/usr/bin/env python
"""CPU eager fallback, gradcheck, dense packing parity, warmup, patches, and env toggles for Muse Glimmer kernels."""

from __future__ import annotations

import copy
import functools
import inspect
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save
from torch.distributed.fsdp import FSDPModule
from transformers.integrations import flash_attention as fa_mod
from transformers.models.muse_glimmer import modeling_muse_glimmer

import halo.env as _env
from halo.kernels import frozen_lora_linear as _fl
from halo.kernels import fused_glu as _fg
from halo.kernels import muse_glimmer as _mk
from halo.kernels.frozen_lora_linear import PackedLinearWithLoRA
from halo.kernels.lora_dropout_linear import (
    X_SRC_CENTERED_RMSNORM,
    X_SRC_PACKED_SILU_MUL,
    X_SRC_PACKED_SILU_MUL_FP8,
    X_SRC_SIGMOID_MUL,
)
from halo.kernels.muse_glimmer_head import _SPARSE_COMPACTION_MIN_TOKENS
from halo.models import packed_lora as _pl
from halo.models.families import muse_glimmer as _mg
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_close, _gc = torch.testing.assert_close, torch.autograd.gradcheck
_P_MLP, _P_ATTN = _mg._PACKED_MLP_ATTR, _mg._PACKED_ATTN_ATTR
_res, _fwd = _pl.resolve_packable_projections, _pl.forward_packed_projections


def _f64(*shape: int, grad: bool = True, scale: float = 1.0) -> torch.Tensor:
    return (torch.randn(*shape, dtype=torch.float64) * scale).requires_grad_(grad)


def _ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    wd = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(wd)
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * (1.0 + w.to(wd))).to(x.dtype)


def _ref_qk(q, k, cos, sin, eps, scale, *, head_first=True):
    wd = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf, kf = q.to(wd), k.to(wd)
    uq = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * scale
    uk = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if cos is not None and sin is not None:
        cf, sf, h = cos.to(wd).unsqueeze(2), sin.to(wd).unsqueeze(2), q.shape[-1] // 2
        uq = uq * cf + torch.cat((-uq[..., h:], uq[..., :h]), dim=-1) * sf
        uk = uk * cf + torch.cat((-uk[..., h:], uk[..., :h]), dim=-1) * sf
    out = (uq.transpose(1, 2), uk.transpose(1, 2)) if head_first else (uq, uk)
    return out[0].to(q.dtype), out[1].to(k.dtype)


def _unique_bytes(module: torch.nn.Module, extra: tuple[torch.Tensor, ...] = ()) -> int:
    seen = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in (*module.parameters(), *extra)}
    return sum(seen.values())


def _fp8_producer(kind, values, *, fused: bool, interpreter: bool = False):
    if kind == "norm":
        x, w = values
        if fused:
            y, rstd, q, scale = _mk.centered_rms_norm_with_fp8(x, w, 1e-5)
        else:
            y, rstd = _mk._centered_rms_norm_with_rstd(x, w, 1e-5)
        outputs, source = (y,), (X_SRC_CENTERED_RMSNORM, x, w, rstd)
    elif kind == "sandwich":
        x, residual, w, w_pre = values
        if fused:
            h, y, rstd, q, scale = _mk.fused_post_norm_add_pre_norm_with_fp8(x, residual, w, 1e-8, w_pre, 1e-5)
        else:
            h, y, rstd = _mk._fused_post_norm_add_pre_norm_with_rstd(x, residual, w, 1e-8, w_pre, 1e-5)
        outputs, source = (h, y), (X_SRC_CENTERED_RMSNORM, h, w_pre, rstd)
    elif kind == "sigmoid":
        x, gate = values
        if fused:
            y, q, scale = _mk.sigmoid_mul_with_fp8(x, gate)
        else:
            y = _mk.sigmoid_mul(x, gate)
        outputs, source = (y,), (X_SRC_SIGMOID_MUL, x, gate)
    else:
        (packed,) = values
        if fused:
            y, q, scale = _mk.packed_silu_mul_with_fp8(packed)
        elif interpreter:
            y = _fg._FusedPackedGLU.apply(packed, _fg.GluCombine.silu())
        else:
            y = _fg.GluCombine.silu().packed(packed)
        outputs, source = (y,), (X_SRC_PACKED_SILU_MUL, packed)
    return outputs, (q, scale) if fused else None, source


def _fp8_inputs(kind: str, width: int, *, nonfinite: bool) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(83)
    x = torch.randn(6, width, generator=gen, dtype=torch.bfloat16)
    other = torch.randn(6, width, generator=gen, dtype=torch.bfloat16)
    w = torch.randn(width, generator=gen, dtype=torch.bfloat16) * 0.1
    x[1].zero_()
    if nonfinite:
        x[2, -1], x[3, 0], x[4, -1] = float("nan"), float("inf"), -float("inf")
    if kind == "norm":
        return x, w
    if kind == "sandwich":
        other[1].zero_()
        return x, other, w, w.clone()
    if kind == "sigmoid":
        return x, other
    return (torch.cat((other, x), dim=-1),)


def _assert_fp8_bytes(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().reshape(-1).view(torch.uint8), expected.contiguous().reshape(-1).view(torch.uint8)
    )


@pytest.mark.parametrize("kind", ["norm", "sandwich", "sigmoid", "silu"])
def test_fp8_producer_cpu_fallback(kind):
    values = tuple(t.requires_grad_(True) for t in _fp8_inputs(kind, 31, nonfinite=False))
    refs = tuple(t.detach().clone().requires_grad_(True) for t in values)
    outputs, pair, _ = _fp8_producer(kind, values, fused=True)
    expected, _, _ = _fp8_producer(kind, refs, fused=False)
    for out, ref in zip(outputs, expected, strict=True):
        _assert_fp8_bytes(out, ref)
    q, scale = _fl.quantize_rowwise_fp8(expected[-1])
    _assert_fp8_bytes(pair[0], q)
    _assert_fp8_bytes(pair[1], scale)
    assert not pair[0].requires_grad and not pair[1].requires_grad
    grads = tuple(torch.ones_like(out) for out in outputs)
    torch.autograd.backward(outputs, grads)
    torch.autograd.backward(expected, grads)
    for value, ref in zip(values, refs, strict=True):
        _assert_fp8_bytes(value.grad, ref.grad)


@pytest.mark.parametrize("kind", ["norm", "sandwich", "sigmoid", "silu"])
def test_fp8_producer_cpu_nonfinite(kind):
    values = _fp8_inputs(kind, 31, nonfinite=True)
    outputs, pair, _ = _fp8_producer(kind, values, fused=True)
    expected, _, _ = _fp8_producer(kind, values, fused=False)
    for actual, ref in zip(outputs, expected, strict=True):
        _assert_fp8_bytes(actual, ref)
    for actual, ref in zip(pair, _fl.quantize_rowwise_fp8(expected[-1]), strict=True):
        _assert_fp8_bytes(actual, ref)
    assert torch.isnan(pair[0][2].float()).all() and torch.isnan(pair[1][2]).all()


def _check_fp8_epilogues_interpreter() -> None:
    with patch.object(_mk, "_can_run_triton", return_value=True):
        for kind in ("norm", "sandwich", "sigmoid", "silu"):
            widths = (1, 31, 4096, 6656, 8192) if kind != "silu" else (1, 31, 2049, 8192, 8193, 19968)
            for width in widths:
                values = _fp8_inputs(kind, width, nonfinite=True)
                outputs, pair, _ = _fp8_producer(kind, values, fused=True, interpreter=True)
                expected, _, _ = _fp8_producer(kind, values, fused=False, interpreter=True)
                for out, ref in zip(outputs, expected, strict=True):
                    _assert_fp8_bytes(out, ref)
                y = expected[-1]
                q, scale = torch.empty_like(y, dtype=torch.float8_e4m3fn), torch.empty((y.shape[0], 1))
                block, single_pass, warps = _fl._row_quant_launch_config(width)
                _fl._quantize_rowwise_fp8_kernel[(y.shape[0],)](
                    y,
                    q,
                    scale,
                    width,
                    y.stride(0),
                    q.stride(0),
                    BLOCK_K=block,
                    SINGLE_PASS=single_pass,
                    num_warps=warps,
                )
                _assert_fp8_bytes(pair[0], q)
                _assert_fp8_bytes(pair[1], scale)
                assert torch.count_nonzero(pair[0][1].float()) == 0
                assert pair[1][1].item() == torch.tensor(_fl.FP8_SCALE_EPS).item()
                # Triton's interpreter maps E4M3 NaN to byte 124; the GPU test checks its native NaN encoding.
                assert torch.isnan(outputs[-1][2, -1]) and torch.isnan(pair[1][2]).all()
                assert not pair[0].requires_grad and not pair[1].requires_grad


def _check_fp8_epilogue_lora_backward_interpreter() -> None:
    torch.manual_seed(89)
    weight = _fl.FrozenFP8Weight.from_tensor(torch.randn(32, 64, dtype=torch.float16) * 0.1)
    wa_base, wb_base = torch.randn(8, 64, dtype=torch.float16), torch.randn(32, 8, dtype=torch.float16)
    cot = torch.randn(6, 32, dtype=torch.float16)
    with patch.object(_mk, "_can_run_triton", return_value=True):
        for kind in ("norm", "sandwich", "sigmoid", "silu"):
            base = tuple(t.to(torch.float16) for t in _fp8_inputs(kind, 64, nonfinite=False))
            for dropout in (0.0, 0.05):
                runs = []
                for fused in (False, True):
                    values = tuple(t.clone().requires_grad_(True) for t in base)
                    wa, wb = wa_base.clone().requires_grad_(), wb_base.clone().requires_grad_()
                    outputs, pair, source = _fp8_producer(kind, values, fused=fused, interpreter=True)
                    x = outputs[-1]
                    torch.manual_seed(97)
                    out = _fl.FrozenFP8LinearWithFusedLoRA.apply(
                        x, weight, "bf16_bwd", ((0, 32, 0.5),), dropout, wa, wb, source
                    )
                    saved = {t.data_ptr() for t in out.grad_fn.saved_tensors}
                    assert x.data_ptr() not in saved and source[1].data_ptr() in saved
                    if pair is not None:
                        assert all(t.data_ptr() not in saved for t in pair)
                    out.backward(cot)
                    runs.append((out, *(v.grad for v in values), wa.grad, wb.grad))
                for actual, expected in zip(*runs, strict=True):
                    _assert_fp8_bytes(actual, expected)


def test_fp8_epilogues_interpreter_parity_and_lora_backward():
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPO_ROOT)}
    code = (
        "from tests.cpu.kernels.test_muse_glimmer_kernels_cpu import "
        "_check_fp8_epilogues_interpreter, _check_fp8_epilogue_lora_backward_interpreter; "
        "_check_fp8_epilogues_interpreter(); _check_fp8_epilogue_lora_backward_interpreter()"
    )
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_prequant_fp8_rejects_cpu_inputs():
    x = torch.zeros(2, 16, dtype=torch.bfloat16)
    weight = _fl.FrozenFP8Weight.from_tensor(torch.zeros(16, 16, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="CUDA"):
        _fl.fp8_rowwise_forward(x, weight, prequant_fp8=_fl.quantize_rowwise_fp8(x))


@pytest.mark.parametrize("kind", ["norm", "sandwich", "sigmoid", "silu"])
def test_fp8_producer_empty_rows(kind):
    values = tuple(t[:0] if t.ndim == 2 else t for t in _fp8_inputs(kind, 31, nonfinite=False))
    outputs, pair, _ = _fp8_producer(kind, values, fused=True)
    assert all(out.shape == (0, 31) for out in outputs)
    assert pair[0].shape == (0, 31) and pair[1].shape == (0, 1)


@pytest.mark.parametrize("case", ["flag_off", "cpu", "owner_hook", "projection_hook", "trainable", "bf16"])
def test_fp8_consumer_guards(case):
    owner = torch.nn.Module()
    owner.proj = torch.nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    owner.proj.weight.requires_grad_(case == "trainable")
    x = torch.zeros(2, 64, dtype=torch.bfloat16)
    hook = None
    if case in ("owner_hook", "projection_hook"):
        module = owner if case == "owner_hook" else owner.proj
        hook = module.register_forward_hook(lambda *_args: None)
    try:
        with (
            patch.object(torch.Tensor, "is_cuda", case != "cpu"),
            _env.env_pinned("HALO_MUSE_GLIMMER_FUSED_FP8_ACT", "0" if case == "flag_off" else "1"),
            _env.env_pinned("HALO_FROZEN_FP8_BASE", "off" if case == "bf16" else "fp8_bwd"),
            patch.object(
                _mg, "resolve_packable_projections", wraps=functools.partial(_res, require_cuda=False)
            ) as resolve,
        ):
            assert _mg._resolve_fp8_consumer(owner, "_halo_test_fp8", (owner.proj,), x) is None
            if case in ("flag_off", "cpu", "owner_hook", "bf16"):
                resolve.assert_not_called()
            else:
                resolve.assert_called_once()
    finally:
        if hook is not None:
            hook.remove()


def test_mlp_ineligible_consumer_emits_no_fp8():
    cls = _mg._resolve_mlp_class()
    original = cls.forward
    try:
        _mg._patch_mlp()
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
        mlp = model.model.language_model.layers[0].mlp
        x = torch.randn(2, 3, model.config.text_config.hidden_size)
        gate_up = torch.cat((mlp.gate_proj(x), mlp.up_proj(x)), dim=-1)
        with (
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(_mg, "_resolve_fp8_consumer", return_value=None),
            patch.object(_mg, "run_packed_projection", side_effect=(gate_up, None)),
            patch.object(_mg, "packed_silu_mul_with_fp8", side_effect=AssertionError("ineligible FP8 producer")),
            patch.object(_mg, "packed_silu_mul_with_fp8_saved", side_effect=AssertionError("ineligible FP8 save")),
            patch.object(
                _fg.GluCombine, "packed", return_value=torch.zeros_like(gate_up[..., : gate_up.shape[-1] // 2])
            ),
        ):
            assert mlp(x).shape == x.shape
    finally:
        cls.forward = original


@pytest.mark.parametrize("shape", [(), (3,), (2, 0), (2, 65538), (2, 16)])
def test_fp8_saved_gate_up_rejects_cpu(shape):
    with pytest.raises(ValueError, match="even last dimension|CUDA BF16/FP16"):
        _mk.packed_silu_mul_with_fp8_saved(torch.zeros(shape, dtype=torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fp8_saved_gate_up_rejects_dtype(dtype):
    with patch.object(_mk, "_can_run_triton", return_value=True):
        with pytest.raises(ValueError, match="CUDA BF16/FP16"):
            _mk.packed_silu_mul_with_fp8_saved(torch.zeros(2, 16, dtype=dtype))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_mlp_fp8_saved_gate_up_dispatch(enabled, dtype):
    cls = _mg._resolve_mlp_class()
    original = cls.forward
    try:
        _mg._patch_mlp()
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(dtype=dtype)
        mlp = model.model.language_model.layers[0].mlp
        x = torch.zeros(2, 3, model.config.text_config.hidden_size, dtype=dtype)
        width = model.config.text_config.intermediate_size
        gate_up, y = torch.zeros(6, 2 * width, dtype=dtype), torch.zeros(6, width, dtype=dtype)
        q, scale = torch.empty_like(y, dtype=torch.float8_e4m3fn), torch.ones(6, 1)
        gu_fp8, gu_scale = torch.empty_like(gate_up, dtype=torch.float8_e4m3fn), torch.ones(6, 2)
        use_saved = enabled and dtype != torch.float32
        with (
            _env.env_pinned("HALO_MUSE_GLIMMER_FP8_SAVED_GATE_UP", "1" if enabled else "0"),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(_mg, "fused_glu_enabled", return_value=True),
            patch.object(_mg, "_resolve_fp8_consumer", return_value=object()),
            patch.object(_mg, "run_packed_projection", side_effect=(gate_up, x)) as project,
            patch.object(_mg, "packed_silu_mul_with_fp8", return_value=(y, q, scale)) as full,
            patch.object(_mg, "packed_silu_mul_with_fp8_saved", return_value=(y, q, scale, gu_fp8, gu_scale)) as saved,
        ):
            assert mlp(x) is x
        assert saved.call_count == int(use_saved) and full.call_count == int(not use_saved)
        source = project.call_args.kwargs["x_source"]
        assert source[0] == (X_SRC_PACKED_SILU_MUL_FP8 if use_saved else X_SRC_PACKED_SILU_MUL)
        assert source[1] is (gu_fp8 if use_saved else gate_up)
        if use_saved:
            assert source[2] is gu_scale
        assert project.call_args.kwargs["prequant_fp8"][0] is q
        assert project.call_args.kwargs["prequant_fp8"][1] is scale
    finally:
        cls.forward = original


@pytest.mark.parametrize("width", [0, 1, 127, 19968, 32768, 32769])
def test_fp8_saved_gate_up_width_eligibility(width):
    gu = torch.empty(0, 2 * width, dtype=torch.bfloat16)
    assert not _mk.supports_fp8_saved_gate_up(gu)
    with patch.object(_mk, "_can_run_triton", return_value=True):
        assert _mk.supports_fp8_saved_gate_up(gu) == (0 < width <= 32768)


@pytest.mark.parametrize("train_w", [False, True], ids=["frozen", "trainable"])
@pytest.mark.parametrize("shape", [(2, 7, 13), (3, 16)], ids=["3d_odd", "2d_even"])
def test_centered_rms_norm_forward_and_gradcheck(shape, train_w):
    torch.manual_seed(0)
    x, w = _f64(*shape), _f64(shape[-1], grad=train_w, scale=0.2)
    out = _mk.centered_rms_norm(x, w, 1e-5)
    _close(out, _ref_rms(x, w, 1e-5), atol=1e-12, rtol=1e-12)
    if train_w:
        assert _gc(lambda a, b: _mk.centered_rms_norm(a, b, 1e-5), (x, w))
    else:
        assert _gc(lambda a: _mk.centered_rms_norm(a, w, 1e-5), (x,))
        out.sum().backward()
        assert w.grad is None


@pytest.mark.parametrize("train_w", [False, True], ids=["frozen", "trainable"])
def test_fused_post_norm_and_sandwich_gradcheck(train_w):
    torch.manual_seed(2)
    s, r = _f64(2, 4, 15), _f64(2, 4, 15)
    wp, wpr = _f64(15, grad=train_w, scale=0.2), _f64(15, grad=train_w, scale=0.2)
    out, ref_h = _mk.fused_post_norm_add(s, r, wp, 1e-8), r + _ref_rms(s, wp, 1e-8)
    _close(out, ref_h, atol=1e-12, rtol=1e-12)
    h_mid, pre = _mk.fused_post_norm_add_pre_norm(s, r, wp, 1e-8, wpr, 1e-5)
    _close(h_mid, ref_h, atol=1e-12, rtol=1e-12)
    _close(pre, _ref_rms(ref_h, wpr, 1e-5), atol=1e-12, rtol=1e-12)
    if train_w:
        assert _gc(lambda a, b, c: _mk.fused_post_norm_add(a, b, c, 1e-8), (s, r, wp))
        assert _gc(lambda a, b, c, d: _mk.fused_post_norm_add_pre_norm(a, b, c, 1e-8, d, 1e-5), (s, r, wp, wpr))
    else:
        assert _gc(lambda a, b: _mk.fused_post_norm_add(a, b, wp, 1e-8), (s, r))
        assert _gc(lambda a, b: _mk.fused_post_norm_add_pre_norm(a, b, wp, 1e-8, wpr, 1e-5), (s, r))
        (h_mid.sum() + pre.sum()).backward()
        assert wp.grad is None and wpr.grad is None


@pytest.mark.parametrize("head_first", [True, False], ids=["bhsd", "bshd"])
@pytest.mark.parametrize("has_rope", [True, False], ids=["rope", "nope"])
@pytest.mark.parametrize("bcast", [False, True], ids=["batched_cos", "broadcast_cos"])
def test_qk_norm_rope_forward_and_gradcheck(head_first, has_rope, bcast):
    torch.manual_seed(4)
    B, S, Hq, Hk, D = 2, 5, 4, 2, 8
    q, k = _f64(B, S, Hq, D), _f64(B, S, Hk, D)
    if has_rope:
        ang = torch.randn(1 if bcast else B, S, D // 2, dtype=torch.float64)
        cos, sin = torch.cat([ang.cos(), ang.cos()], dim=-1), torch.cat([ang.sin(), ang.sin()], dim=-1)
    else:
        cos = sin = None
    oq, ok = _mk.qk_norm_rope(q, k, cos, sin, 1e-5, 3.87, head_first=head_first)
    rq, rk = _ref_qk(q, k, cos, sin, 1e-5, 3.87, head_first=head_first)
    assert oq.shape == ((B, Hq, S, D) if head_first else (B, S, Hq, D))
    assert ok.shape == ((B, Hk, S, D) if head_first else (B, S, Hk, D))
    _close(oq, rq, atol=1e-12, rtol=1e-12)
    _close(ok, rk, atol=1e-12, rtol=1e-12)
    assert _gc(lambda a, b: _mk.qk_norm_rope(a, b, cos, sin, 1e-5, 3.87, head_first=head_first), (q, k))


def test_non_clobbering_sigmoid_mul_non_contiguous_empty_and_validation():
    torch.manual_seed(5)
    res, sub, cot = _f64(2, 5, 19), _f64(2, 5, 19), _f64(2, 5, 19, grad=False)
    snap = cot.clone()
    (res + _mk.centered_rms_norm(sub, _f64(19, grad=False, scale=0.1), 1e-8)).backward(cot)
    assert torch.equal(cot, snap) and torch.allclose(res.grad, snap, atol=1e-12, rtol=1e-12)

    a = _f64(2, 5, 13)
    for g in (_f64(2, 5, 13), _f64(2, 5, 32, grad=False)[..., 19:].requires_grad_(True)):
        _close(_mk.sigmoid_mul(a, g), a * torch.sigmoid(g), atol=1e-12, rtol=1e-12)
        assert _gc(_mk.sigmoid_mul, (a, g))

    bf = torch.bfloat16
    x = torch.randn(2, 10, 34, dtype=bf)[:, ::2, ::2].requires_grad_(True)
    r = torch.randn(2, 10, 34, dtype=bf)[:, ::2, ::2].requires_grad_(True)
    w17 = torch.randn(17, dtype=bf) * 0.1
    hm, pr = _mk.fused_post_norm_add_pre_norm(x, r, w17, 1e-8, w17, 1e-5)
    (hm.float().sum() + pr.float().sum()).backward()
    assert x.grad is not None and r.grad is not None

    ex = torch.empty(2, 0, 16, dtype=bf, requires_grad=True)
    er = torch.empty(2, 0, 16, dtype=bf, requires_grad=True)
    w16 = torch.zeros(16, dtype=bf, requires_grad=True)
    assert _mk.centered_rms_norm(ex, w16, 1e-5).shape == _mk.fused_post_norm_add(ex, er, w16, 1e-8).shape == (2, 0, 16)
    assert (
        _mk.sigmoid_mul(ex, er).shape
        == _mk.fused_post_norm_add_pre_norm(ex, er, w16, 1e-8, w16, 1e-5)[0].shape
        == (2, 0, 16)
    )
    e4, e2, e8 = torch.empty(2, 0, 4, 8, dtype=bf), torch.empty(2, 0, 2, 8, dtype=bf), torch.empty(2, 0, 8, dtype=bf)
    eq, ek = _mk.qk_norm_rope(e4, e2, e8, e8, 1e-5, 3.87)
    assert eq.shape == (2, 4, 0, 8) and ek.shape == (2, 2, 0, 8)

    for pat, fn in (
        ("weight shape", lambda: _mk.centered_rms_norm(torch.randn(2, 16), torch.randn(15), 1e-5)),
        (
            "does not match",
            lambda: _mk.fused_post_norm_add(torch.randn(2, 16), torch.randn(3, 16), torch.randn(16), 1e-8),
        ),
        (
            "both cos and sin",
            lambda: _mk.qk_norm_rope(
                torch.randn(1, 2, 4, 8), torch.randn(1, 2, 2, 8), torch.ones(1, 2, 8), None, 1e-5, 3.87
            ),
        ),
        (
            "even head_dim",
            lambda: _mk.qk_norm_rope(
                torch.randn(1, 2, 4, 7), torch.randn(1, 2, 2, 7), torch.ones(1, 2, 7), torch.zeros(1, 2, 7), 1e-5, 3.87
            ),
        ),
        ("does not match", lambda: _mk.sigmoid_mul(torch.randn(2, 4, 8), torch.randn(2, 4, 16))),
    ):
        with pytest.raises(ValueError, match=pat):
            fn()


def test_packed_linear_with_lora_gradcheck_and_edge_shapes():
    torch.manual_seed(7)
    x, pw = _f64(2, 3, 6), _f64(9, 6, grad=False)
    a0, wb0, a1, wb1 = _f64(2, 3, 2), _f64(4, 2), _f64(2, 3, 3), _f64(5, 3)
    specs = ((0, 4, 2.0), (4, 5, 0.75))
    out = PackedLinearWithLoRA.apply(x, pw, specs, a0, wb0, a1, wb1)
    ref = torch.nn.functional.linear(x, pw) + torch.cat([2.0 * (a0 @ wb0.t()), 0.75 * (a1 @ wb1.t())], dim=-1)
    _close(out, ref, atol=1e-12, rtol=1e-12)
    assert _gc(
        lambda x_, a0_, b0_, a1_, b1_: PackedLinearWithLoRA.apply(x_, pw, specs, a0_, b0_, a1_, b1_),
        (x, a0, wb0, a1, wb1),
    )

    x1d, a1d = _f64(6), _f64(2)
    o1d = PackedLinearWithLoRA.apply(x1d, pw, ((0, 4, 1.5),), a1d, wb0.detach())
    o1d.sum().backward()
    assert o1d.shape == (9,) and x1d.grad.shape == (6,) and a1d.grad.shape == (2,)
    wb_e = _f64(4, 2)
    ex, ea = (
        torch.empty(2, 0, 6, dtype=torch.float64, requires_grad=True),
        torch.empty(2, 0, 2, dtype=torch.float64, requires_grad=True),
    )
    o0 = PackedLinearWithLoRA.apply(ex, pw, ((0, 4, 1.5),), ea, wb_e)
    o0.sum().backward()
    assert o0.shape == (2, 0, 9) and torch.equal(wb_e.grad, torch.zeros_like(wb_e))


@pytest.mark.parametrize("lora_dropout", [0.0, 0.05], ids=["no_dropout", "dropout_0.05"])
def test_zero_copy_packing_plain_lora_safetensors_guards_and_mixed_adapters(tmp_path, lora_dropout):
    torch.manual_seed(11)
    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    for p in base.parameters():
        p.requires_grad_(False)
    layer0 = base.model.language_model.layers[0]
    x = torch.randn(2, 6, base.config.text_config.hidden_size, requires_grad=True)

    # 1. Plain frozen MLP & Attention packing: zero extra bytes, state_dict parity, safetensors & save_pretrained.
    mlp_p, attn_p = copy.deepcopy(layer0.mlp), copy.deepcopy(layer0.self_attn)
    for mod, rmod, attr, names in (
        (mlp_p, layer0.mlp, _P_MLP, ("gate_proj", "up_proj")),
        (attn_p, layer0.self_attn, _P_ATTN, ("q_proj", "k_proj", "v_proj", "gate_proj")),
    ):
        projs, rprojs = tuple(getattr(mod, k) for k in names), tuple(getattr(rmod, k) for k in names)
        before, sd_before = _unique_bytes(mod), {k: v.clone() for k, v in mod.state_dict().items()}
        pw, dims, flags = _res(mod, attr, projs, x, require_cuda=False)
        assert _unique_bytes(mod, (pw,)) == before and all(
            torch.equal(v, sd_before[k]) for k, v in mod.state_dict().items()
        )
        _close(_fwd(x, pw, projs, dims, flags), torch.cat([p(x) for p in rprojs], dim=-1), atol=1e-5, rtol=1e-5)

    save_m = copy.deepcopy(base)
    sm = save_m.model.language_model.layers[0].mlp
    pw_s, _, _ = _res(sm, _P_MLP, (sm.gate_proj, sm.up_proj), x, require_cuda=False)
    sd = save_m.state_dict()
    gk, uk = "model.language_model.layers.0.mlp.gate_proj.weight", "model.language_model.layers.0.mlp.up_proj.weight"
    ptrs = {sd[k].untyped_storage().data_ptr() for k in (gk, uk)}
    assert len(ptrs) == 2 and pw_s.untyped_storage().data_ptr() not in ptrs
    st_path = str(tmp_path / "plain.safetensors")
    st_save(sd, st_path)
    assert torch.equal(st_load(st_path)[gk], sm.gate_proj.weight)
    save_m.save_pretrained(tmp_path / "hf")
    assert torch.equal(
        type(save_m).from_pretrained(tmp_path / "hf").model.language_model.layers[0].mlp.gate_proj.weight,
        sm.gate_proj.weight,
    )
    save_m.cpu()
    assert not hasattr(sm, _P_MLP) and sm.gate_proj.weight.storage_offset() == 0

    # 2. PEFT LoRA parity (including unadapted attn gate_proj), guards, merge_and_unload.
    pat = (
        r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    )
    peft_m = get_peft_model(
        copy.deepcopy(base), LoraConfig(r=4, lora_alpha=12, lora_dropout=lora_dropout, target_modules=pat)
    ).train()
    with torch.no_grad():
        for n, p in peft_m.named_parameters():
            if "lora_B" in n:
                p.normal_(std=0.05)
    ref_peft = copy.deepcopy(peft_m)

    for mname, attr, pnames in (
        ("mlp", _P_MLP, ("gate_proj", "up_proj")),
        ("self_attn", _P_ATTN, ("q_proj", "k_proj", "v_proj", "gate_proj")),
    ):
        mod = getattr(peft_m.base_model.model.model.language_model.layers[0], mname)
        rmod = getattr(ref_peft.base_model.model.model.language_model.layers[0], mname)
        projs, rprojs = tuple(getattr(mod, k) for k in pnames), tuple(getattr(rmod, k) for k in pnames)
        xr, xp = x.detach().clone().requires_grad_(True), x.detach().clone().requires_grad_(True)
        cot = torch.randn(2, 6, sum(p.out_features for p in rprojs))
        torch.manual_seed(1234)
        ro = torch.cat([p(xr) for p in rprojs], dim=-1)
        ro.backward(cot)
        torch.manual_seed(1234)
        pw, dims, flags = _res(mod, attr, projs, xp, require_cuda=False)
        po = _fwd(xp, pw, projs, dims, flags)
        po.backward(cot)
        _close(po, ro, atol=1e-5, rtol=1e-5)
        _close(xp.grad, xr.grad, atol=1e-5, rtol=1e-5)
        rparams = dict(rmod.named_parameters())
        assert any(rparams[n].grad is not None and rparams[n].grad.norm() > 0 for n, _ in mod.named_parameters())
        for n, p in mod.named_parameters():
            _close(p.grad, rparams[n].grad, atol=1e-5, rtol=1e-5, msg=n) if rparams[
                n
            ].grad is not None else _assert_none(p.grad)

    if lora_dropout == 0.0:
        mlp = peft_m.base_model.model.model.language_model.layers[0].mlp
        projs, gp = (mlp.gate_proj, mlp.up_proj), mlp.gate_proj
        guards = (
            (lambda: gp.base_layer.weight.requires_grad_(True), lambda: gp.base_layer.weight.requires_grad_(False)),
            (gp.merge, gp.unmerge),
            (lambda: gp.enable_adapters(False), lambda: gp.enable_adapters(True)),
        )
        for setup, teardown in guards:
            setup()
            try:
                assert _res(mlp, _P_MLP, projs, x, require_cuda=False) is None
            finally:
                teardown()
        hk = gp.register_forward_hook(lambda *_a: None)
        try:
            assert _res(mlp, _P_MLP, projs, x, require_cuda=False) is None
        finally:
            hk.remove()
        fsdp_m = copy.deepcopy(layer0.mlp)
        fsdp_m.gate_proj.__class__ = type("FSDPLinear", (FSDPModule, type(fsdp_m.gate_proj)), {})
        assert (
            _pl.is_fsdp_module(fsdp_m.gate_proj)
            and _res(fsdp_m, _P_MLP, (fsdp_m.gate_proj, fsdp_m.up_proj), x, require_cuda=False) is None
        )
        st_save(copy.deepcopy(peft_m).merge_and_unload().state_dict(), str(tmp_path / "merged.safetensors"))


def _assert_none(x) -> None:
    assert x is None


def test_packed_multi_adapter_preserves_input_dtype_parity():
    torch.manual_seed(37)
    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(torch.bfloat16)
    for p in base.parameters():
        p.requires_grad_(False)
    pat = r".*language_model\.layers\.0\.mlp\.(gate_proj|up_proj)"
    pm = get_peft_model(copy.deepcopy(base), LoraConfig(r=4, lora_alpha=8, target_modules=pat), adapter_name="a_bf16")
    pm.add_adapter("a_fp32", LoraConfig(r=4, lora_alpha=12, target_modules=pat))
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_" in n:
                p.normal_(std=0.1)
                p.data = p.data.to(torch.bfloat16 if "a_bf16" in n else torch.float32)

    mlp, hdim = pm.base_model.model.model.language_model.layers[0].mlp, base.config.text_config.hidden_size
    for order in (["a_bf16", "a_fp32"], ["a_fp32", "a_bf16"]):
        for pr in (mlp.gate_proj, mlp.up_proj):
            pr.set_adapter(order)
        pm.train()
        pm.zero_grad(set_to_none=True)
        ref_mlp = copy.deepcopy(mlp)
        xr = torch.randn(2, 5, hdim, dtype=torch.bfloat16, requires_grad=True)
        xp = xr.detach().clone().requires_grad_(True)
        cot = torch.randn(2, 5, mlp.gate_proj.out_features + mlp.up_proj.out_features, dtype=torch.bfloat16)
        ro = torch.cat([ref_mlp.gate_proj(xr), ref_mlp.up_proj(xr)], dim=-1)
        ro.backward(cot)
        pw, dims, flags = _res(mlp, _P_MLP, (mlp.gate_proj, mlp.up_proj), xp, require_cuda=False, fp8_mode="off")
        po = _fwd(xp, pw, (mlp.gate_proj, mlp.up_proj), dims, flags)
        po.backward(cot)
        _close(po, ro, atol=5e-2, rtol=2e-2)
        _close(xp.grad, xr.grad, atol=5e-2, rtol=2e-2)

    # On fp32 base, ["a_bf16", "a_fp32"] must NOT truncate fp32 x to bf16 before reaching a_fp32.
    m32 = copy.deepcopy(mlp).float()
    for n, p in m32.named_parameters():
        if "a_bf16" in n:
            p.data = p.data.to(torch.bfloat16)
    projs32 = (m32.gate_proj, m32.up_proj)
    for pr in projs32:
        pr.set_adapter(["a_bf16", "a_fp32"])
    x32 = torch.randn(2, 5, hdim, requires_grad=True)
    pw32, d32, f32 = _res(m32, _P_MLP, projs32, x32, require_cuda=False)

    def _ref_pr(pr):
        y = pr.base_layer(x32)
        for a in pr.active_adapters:
            y = y + pr.lora_B[a](pr.lora_A[a](pr._cast_input_dtype(x32, pr.lora_A[a].weight.dtype))) * float(
                pr.scaling[a]
            )
        return y

    _close(
        _fwd(x32, pw32, projs32, d32, f32), torch.cat([_ref_pr(pr) for pr in projs32], dim=-1), atol=1e-5, rtol=1e-5
    )


def test_warmup_layer0_frozen_and_fp32_bf16_dtypes():
    s, res_fr, w = _f64(2, 16), _f64(2, 16, grad=False), _f64(16, grad=False, scale=0.1)
    hm, pr = _mk.fused_post_norm_add_pre_norm(s, res_fr, w, 1e-8, w, 1e-5)
    assert torch.autograd.grad((hm, pr), (s,), (torch.ones_like(hm), torch.ones_like(pr)))[0].shape == s.shape
    a, gf = _f64(2, 16), _f64(2, 16, grad=False)
    _close(
        torch.autograd.grad(_mk.sigmoid_mul(a, gf), (a,), torch.ones_like(a))[0],
        torch.sigmoid(gf),
        atol=1e-12,
        rtol=1e-12,
    )

    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    seen_res, seen_gate, seen_dts = [], [], set()
    orig_sw, orig_sg = _mk.fused_post_norm_add_pre_norm, _mk.sigmoid_mul
    with (
        _env.env_pinned("HALO_MUSE_GLIMMER_FP8_SAVED_GATE_UP", "0"),
        patch.object(_mk, "_HAS_TRITON", True),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(_mk, "_device_supports_bf16", return_value=True),
        patch.object(_mk, "_model_cuda_dtypes", return_value=(torch.device("cpu"), torch.float32, torch.float32)),
        patch.object(
            _mk, "centered_rms_norm", side_effect=lambda x, w, e: (seen_dts.add(x.dtype), x * (1.0 + w.to(x.dtype)))[1]
        ),
        patch.object(
            _mk,
            "fused_post_norm_add_pre_norm",
            side_effect=lambda s, r, *a, **kw: (seen_res.append(r.requires_grad), orig_sw(s, r, *a, **kw))[1],
        ),
        patch.object(
            _mk, "sigmoid_mul", side_effect=lambda a, g: (seen_gate.append(g.requires_grad), orig_sg(a, g))[1]
        ),
    ):
        _mk.warm_muse_glimmer_kernels(model)
    assert (
        {False, True} <= set(seen_res)
        and {False, True} <= set(seen_gate)
        and seen_dts == {torch.float32, torch.bfloat16}
    )


def test_decoder_attention_patches_bshd_kwargs_and_env_helpers():
    # 1. Decoder layer preserves signature & falls back on output_attentions=True.
    dcls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    orig_d, orig_p = dcls.forward, tuple(inspect.signature(dcls.forward).parameters)
    called_o, called_s = [], []

    def spy_d(
        self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
    ):
        called_o.append(kwargs)
        return hidden_states

    try:
        dcls.forward = spy_d
        _mg._patch_decoder_layer()
        inner = dcls.forward.__wrapped__.__wrapped__.__wrapped__
        assert tuple(inspect.signature(dcls.forward).parameters) == orig_p
        assert tuple(inspect.signature(inner, follow_wrapped=False).parameters) == orig_p
        layer = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().eval().model.language_model.layers[0]
        fx = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, device=torch.device("cpu"), data=torch.empty(0))
        with (
            patch.object(_mg, "_can_fuse_sandwich_norm", return_value=True),
            patch.object(_mg, "run_sandwich_decoder_block", side_effect=lambda *a, **kw: called_s.append(1) or fx),
        ):
            assert layer(fx, None, None, None, None, output_attentions=False) is fx
            assert len(called_s) == 1 and not called_o
            assert layer(fx, None, None, None, None, output_attentions=True) is fx
            assert len(called_s) == 1 and called_o[0]["output_attentions"] is True
    finally:
        dcls.forward = orig_d

    # 2. Attention patch falls back when qk_norm has hooks.
    acls = modeling_muse_glimmer.MuseGlimmerTextAttention
    orig_a, a_orig, a_qk = acls.forward, [], []

    def _a_spy(self, hidden_states, position_embeddings=None, attention_mask=None, **kw):
        a_orig.append(1)
        return hidden_states, None

    try:
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).train().float()
        attn = model.model.language_model.layers[0].self_attn
        acls.forward = _a_spy
        _mg._patch_attention()
        cfg = model.config.text_config
        x = torch.randn(1, 4, cfg.hidden_size)
        cos, sin = torch.ones(1, 4, cfg.head_dim), torch.zeros(1, 4, cfg.head_dim)
        with (
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(
                _mg,
                "qk_norm_rope",
                side_effect=lambda q, k, *a, **kw: (a_qk.append(1), (q.transpose(1, 2), k.transpose(1, 2)))[1],
            ),
            patch.object(_mg, "sigmoid_mul", side_effect=lambda a, g: a),
            patch.object(_mg, "resolve_packable_projections", return_value=None),
            patch.object(_mg, "run_packed_projection", return_value=None),
        ):
            attn(x, position_embeddings=(cos, sin), attention_mask=None)
            assert len(a_qk) == 1 and not a_orig
            hk = attn.qk_norm.register_forward_hook(lambda *_a: None)
            try:
                attn(x, position_embeddings=(cos, sin), attention_mask=None)
            finally:
                hk.remove()
            assert len(a_qk) == 1 and len(a_orig) == 1
    finally:
        acls.forward = orig_a

    # 3. BSHD flash attention preserves kwargs.
    da = torch.nn.Module().train()
    da.q_proj = torch.nn.Linear(8, 32, bias=False, dtype=torch.bfloat16)
    da.is_causal, da.attention_dropout, da.scaling, da.layer_idx = True, 0.1, 0.25, 3
    da.config = SimpleNamespace(_attn_implementation="flash_attention_4")
    q, k, v = torch.randn(2, 5, 4, 8), torch.randn(2, 5, 2, 8), torch.randn(2, 5, 2, 8)
    pos, cap = torch.arange(5).unsqueeze(0).expand(2, -1), {}

    def _fa_spy(q_, k_, v_, m, **kw):
        cap.update(shapes=(q_.shape, k_.shape, v_.shape), kw=kw)
        return torch.zeros_like(q_)

    with patch.object(fa_mod, "_flash_attention_forward", side_effect=_fa_spy):
        out = _mg._run_bshd_flash_attention(da, q, k, v, None, {"sliding_window": 128, "position_ids": pos})
    kw = cap["kw"]
    assert out.shape == q.shape and cap["shapes"] == ((2, 5, 4, 8), (2, 5, 2, 8), (2, 5, 2, 8))
    assert kw["query_length"] == 5 and kw["is_causal"] is True and kw["dropout"] == 0.1
    assert kw["softmax_scale"] == 0.25 and kw["sliding_window"] == 128 and kw["target_dtype"] == torch.bfloat16
    assert kw["attn_implementation"] == "flash_attention_4" and kw["layer_idx"] == 3
    assert torch.equal(kw["position_ids"], pos)

    # 4. Env helpers default on and toggle.
    for var, fn in (
        ("HALO_MUSE_GLIMMER_FUSED_NORMS", _env.muse_glimmer_fused_norms_enabled),
        ("HALO_MUSE_GLIMMER_FUSED_MLP", _env.muse_glimmer_fused_mlp_enabled),
        ("HALO_MUSE_GLIMMER_FUSED_ATTN", _env.muse_glimmer_fused_attn_enabled),
        ("HALO_MUSE_GLIMMER_FUSED_FP8_ACT", _env.muse_glimmer_fused_fp8_act_enabled),
        ("HALO_MUSE_GLIMMER_FP8_SAVED_GATE_UP", _env.muse_glimmer_fp8_saved_gate_up_enabled),
        ("HALO_MUSE_GLIMMER_SPARSE_HEAD", _env.muse_glimmer_sparse_head_enabled),
    ):
        for raw, exp in (("", True), ("0", False), ("1", True)):
            with _env.env_pinned(var, raw):
                assert fn() is exp
    assert _env.DEFAULT_SELECTIVE_GC_BUDGET_FRACTION == 0.90 and _SPARSE_COMPACTION_MIN_TOKENS == 128
    for raw, exp in (("", 0.90), ("0.85", 0.85), ("1.5", 0.90), ("0", 0.90)):
        with _env.env_pinned("HALO_SELECTIVE_GC_BUDGET_FRACTION", raw):
            assert _env.selective_gc_budget_fraction() == exp


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
