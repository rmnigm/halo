#!/usr/bin/env python
"""CPU unit tests for frozen row-wise FP8 base linear and packed/standalone LoRA: env parsing, FP8 quantization and
adjoint-scaling primitives, Triton CPU-interpreter verification, forward/backward parity, VRAM release, lifecycle
restoration (state_dict, safetensors, load_state_dict, merge_and_unload, _apply, deepcopy, fallback calls) and guards."""

from __future__ import annotations

import copy
import logging
import os
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from safetensors.torch import save_model as safetensors_save_model
from torch.distributed.fsdp import FSDPModule
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

import halo.env as env_mod
from halo.checkpoint.parallel.writing import saveable_items
from halo.distributed import fsdp as fsdp_mod
from halo.env import DEFAULT_FROZEN_FP8_BASE_MODE, env_pinned, frozen_fp8_base_mode
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import lora_dropout_linear as ldl
from halo.kernels.frozen_lora_linear import (
    FP8_SCALE_EPS,
    FrozenFP8LinearWithFusedLoRA,
    FrozenFP8LinearWithLoRA,
    FrozenFP8Weight,
    PackedLinearWithFusedLoRA,
    PackedLinearWithLoRA,
    dequantize_rowwise_fp8,
    fp8_rowwise_backward_dx,
    quantize_rowwise_fp8,
    scale_and_quantize_rowwise_fp8,
    supports_frozen_fp8_device,
    transpose_fp8_col_major,
    warm_frozen_fp8_kernels,
)
from halo.kernels.lora_dropout_linear import warm_lora_dropout_kernels
from halo.models import packed_lora
from halo.models.packed_lora import (
    FSDP_WRAPPED_ATTR,
    FrozenFP8PackedBase,
    forward_packed_projections,
    is_fsdp_module,
    iter_frozen_fp8_weights,
    resolve_packable_projections,
    restore_all_packed_base_weights,
    restore_packed_base_weights,
    run_packed_projection,
)
from halo.trainers.grpo.rollout.weight_push import _dense_params
from tests.common.numerics import fro_rel_err
from tests.common.repo import REPO_ROOT


class _TinyBlock(nn.Module):
    """Minimal MLP + Attention projection block with release-aligned (multiple of 16) dimensions."""

    def __init__(self, hidden: int = 64, intermediate: int = 128, attn_out: int = 64, kv: int = 32):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.mlp.down_proj = nn.Linear(intermediate, hidden, bias=False)

        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, attn_out, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, kv, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, kv, bias=False)
        self.self_attn.gate_proj = nn.Linear(hidden, attn_out, bias=False)
        self.self_attn.o_proj = nn.Linear(attn_out, hidden, bias=False)


def _build_peft_block(
    *,
    hidden: int = 64,
    intermediate: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    lora_dropout: float = 0.0,
    lora_bias: bool = False,
    seed: int = 17,
) -> nn.Module:
    torch.manual_seed(seed)
    base = _TinyBlock(hidden=hidden, intermediate=intermediate, attn_out=hidden, kv=hidden // 2).to(dtype)
    for param in base.parameters():
        param.requires_grad_(False)
    pattern = r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    peft_model = get_peft_model(
        base,
        LoraConfig(r=8, lora_alpha=16, lora_dropout=lora_dropout, lora_bias=lora_bias, target_modules=pattern),
    ).train()
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)
    return peft_model


def _base_weight_bytes(module: nn.Module) -> int:
    seen: dict[int, int] = {}
    for name, param in module.named_parameters():
        if "lora_" in name:
            continue
        st = param.untyped_storage()
        seen[st.data_ptr()] = st.nbytes()
    fp8_bytes = 0
    for mod in module.modules():
        for attr in getattr(mod, "_halo_packed_cache_attrs", ()):
            cached = getattr(mod, attr, None)
            if isinstance(cached, FrozenFP8PackedBase):
                fp8_bytes += cached.fp8_weight.nbytes
            elif isinstance(cached, torch.Tensor):
                st = cached.untyped_storage()
                seen[st.data_ptr()] = st.nbytes()
    return sum(seen.values()) + fp8_bytes


def test_frozen_fp8_base_mode_env_parsing(monkeypatch, caplog):
    monkeypatch.setattr(env_mod, "_warned_flags", set())
    assert DEFAULT_FROZEN_FP8_BASE_MODE == "fp8_bwd"
    with env_pinned("HALO_FROZEN_FP8_BASE", ""):
        assert frozen_fp8_base_mode() == "fp8_bwd"
    for raw, expected in (
        ("off", "off"),
        ("bf16_bwd", "bf16_bwd"),
        ("FP8_BWD", "fp8_bwd"),
        (" bf16_bwd ", "bf16_bwd"),
    ):
        with env_pinned("HALO_FROZEN_FP8_BASE", raw):
            assert frozen_fp8_base_mode() == expected

    with caplog.at_level(logging.WARNING, logger=env_mod.__name__):
        with env_pinned("HALO_FROZEN_FP8_BASE", "bogus_mode"):
            assert frozen_fp8_base_mode() == "fp8_bwd"
            assert frozen_fp8_base_mode() == "fp8_bwd"
    warnings = [rec.getMessage() for rec in caplog.records if "HALO_FROZEN_FP8_BASE" in rec.getMessage()]
    assert len(warnings) == 1, warnings


def test_fp8_quantize_dequantize_scale_and_transpose_primitives():
    torch.manual_seed(3)
    w = torch.randn(48, 64, dtype=torch.bfloat16) * 1.5
    w[7].zero_()
    w_fp8, w_scale = quantize_rowwise_fp8(w)
    assert w_fp8.dtype == torch.float8_e4m3fn and w_fp8.shape == (48, 64)
    assert w_scale.dtype == torch.float32 and w_scale.shape == (48, 1)
    assert float(w_scale[7, 0].item()) == pytest.approx(FP8_SCALE_EPS)
    assert w_fp8[7].float().abs().max().item() == 0.0

    w_deq = dequantize_rowwise_fp8(w_fp8, w_scale, torch.bfloat16)
    assert w_deq.dtype == torch.bfloat16 and w_deq.shape == w.shape
    assert fro_rel_err(w_deq, w) < 0.03

    # Non-contiguous strided input matches contiguous quantization.
    big = torch.randn(48, 128, dtype=torch.bfloat16)
    strided = big[:, ::2]
    assert not strided.is_contiguous()
    q_s, s_s = quantize_rowwise_fp8(strided)
    q_c, s_c = quantize_rowwise_fp8(strided.contiguous())
    assert torch.equal(q_s.view(torch.uint8), q_c.view(torch.uint8))
    assert torch.equal(s_s, s_c)

    # Transpose yields col-major [N, K] with stride (1, N) and identical bytes.
    w_col = transpose_fp8_col_major(w_fp8)
    assert w_col.shape == (48, 64) and w_col.stride() == (1, 48)
    assert torch.equal(w_col.view(torch.uint8), w_fp8.view(torch.uint8))

    # from_slices matches from_tensor(torch.cat(...)) bit-for-bit.
    w0 = torch.randn(32, 64, dtype=torch.bfloat16)
    w1 = torch.randn(48, 64, dtype=torch.bfloat16)
    from_slices = FrozenFP8Weight.from_slices((w0, w1))
    from_cat = FrozenFP8Weight.from_tensor(torch.cat([w0, w1], dim=0))
    assert torch.equal(from_slices.w_fp8.view(torch.uint8), from_cat.w_fp8.view(torch.uint8))
    assert torch.equal(from_slices.w_scale, from_cat.w_scale)
    assert torch.equal(from_slices.w_scale_norm, from_cat.w_scale_norm)
    assert torch.equal(from_slices.s_median_1xK, from_cat.s_median_1xK)
    assert from_slices.s_median_1xK.is_contiguous() and from_slices.s_median_1xK.shape == (1, 64)

    # scale_and_quantize_rowwise_fp8 matches explicit row scaling + quantization.
    dy = torch.randn(16, 80, dtype=torch.bfloat16)
    dq, ds = scale_and_quantize_rowwise_fp8(dy, from_slices.w_scale_norm)
    ref_dq, ref_ds = quantize_rowwise_fp8(dy.float() * from_slices.w_scale_norm.unsqueeze(0))
    assert torch.equal(dq.view(torch.uint8), ref_dq.view(torch.uint8))
    assert torch.equal(ds, ref_ds)


def test_triton_kernels_under_cpu_interpreter():
    """Run all four Triton kernels through Triton's CPU interpreter (single-pass and looped) to pin indexing, masking,
    scales, dequantization, and byte-exact transpose without touching a GPU."""
    script = """
import torch, triton
from halo.kernels import frozen_lora_linear as fl

torch.manual_seed(5)
for n_cols, single_pass in [(64, True), (96, True), (128, False)]:
    x = torch.randn(5, n_cols, dtype=torch.bfloat16) * 2.0
    x[2].zero_()
    ref_q, ref_s = fl.quantize_rowwise_fp8(x)
    out_q = torch.empty((5, n_cols), dtype=torch.float8_e4m3fn)
    out_s = torch.empty((5, 1), dtype=torch.float32)
    block = 64 if not single_pass else triton.next_power_of_2(n_cols)
    fl._quantize_rowwise_fp8_kernel[(5,)](
        x, out_q, out_s, n_cols, x.stride(0), out_q.stride(0), BLOCK_K=block, SINGLE_PASS=single_pass
    )
    torch.testing.assert_close(out_s, ref_s, atol=1e-6, rtol=1e-5)
    assert out_q[2].float().abs().max().item() == 0.0

    ws = torch.rand(n_cols, dtype=torch.float32) * 2.0 + 0.1
    ref_dq, ref_ds = fl.scale_and_quantize_rowwise_fp8(x, ws)
    out_dq = torch.empty((5, n_cols), dtype=torch.float8_e4m3fn)
    out_ds = torch.empty((5, 1), dtype=torch.float32)
    fl._scale_and_quantize_rowwise_fp8_kernel[(5,)](
        x, ws, out_dq, out_ds, n_cols, x.stride(0), out_dq.stride(0), BLOCK_N=block, SINGLE_PASS=single_pass
    )
    torch.testing.assert_close(out_ds, ref_ds, atol=1e-6, rtol=1e-5)
    assert out_dq[2].float().abs().max().item() == 0.0

    ref_deq = fl.dequantize_rowwise_fp8(ref_q, ref_s, torch.bfloat16)
    out_deq = torch.empty((5, n_cols), dtype=torch.bfloat16)
    fl._dequant_rowwise_fp8_kernel[(5, triton.cdiv(n_cols, 32))](
        ref_q, ref_s.view(-1), out_deq, n_cols, ref_q.stride(0), out_deq.stride(0), BLOCK_K=32
    )
    # Triton CPU interpreter truncates fp32->bf16 (1 ULP = 2^-7); hardware PTX uses cvt.rn.
    torch.testing.assert_close(out_deq, ref_deq, atol=1e-2, rtol=1e-2)

for rows, cols, block in ((80, 96, 64), (144, 160, 128)):
    w = torch.randn(rows, cols, dtype=torch.bfloat16)
    w_fp8, _ = fl.quantize_rowwise_fp8(w)
    w_u8 = w_fp8.view(torch.uint8)
    w_t = torch.empty((cols, rows), dtype=torch.uint8)
    fl._transpose_fp8_kernel[(triton.cdiv(rows, block), triton.cdiv(cols, block))](
        w_u8, w_t, rows, cols, w_u8.stride(0), w_t.stride(0), BLOCK_M=block, BLOCK_N=block
    )
    w_col = w_t.view(torch.float8_e4m3fn).t()
    assert w_col.stride() == (1, rows)
    assert torch.equal(w_col.view(torch.uint8), w_fp8.view(torch.uint8))
"""
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


@pytest.mark.parametrize("bwd_mode", ["bf16_bwd", "fp8_bwd"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_frozen_fp8_linear_with_lora_parity_and_edge_shapes(bwd_mode, dtype):
    torch.manual_seed(9)
    x_ref = torch.randn(2, 12, 64, dtype=dtype, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    w = torch.randn(128, 64, dtype=dtype) * 0.1
    fp8_w = FrozenFP8Weight.from_tensor(w)

    a0_ref = torch.randn(2, 12, 8, dtype=dtype, requires_grad=True)
    wb0_ref = (torch.randn(48, 8, dtype=dtype) * 0.1).requires_grad_(True)
    a1_ref = torch.randn(2, 12, 8, dtype=dtype, requires_grad=True)
    wb1_ref = (torch.randn(80, 8, dtype=dtype) * 0.1).requires_grad_(True)
    a0_fp8, wb0_fp8, a1_fp8, wb1_fp8 = (
        t.detach().clone().requires_grad_(True) for t in (a0_ref, wb0_ref, a1_ref, wb1_ref)
    )
    specs = ((0, 48, 2.0), (48, 80, 0.5))
    cot = torch.randn(2, 12, 128, dtype=dtype)

    out_ref = PackedLinearWithLoRA.apply(x_ref, w, specs, a0_ref, wb0_ref, a1_ref, wb1_ref)
    out_ref.backward(cot)

    out_fp8 = FrozenFP8LinearWithLoRA.apply(x_fp8, fp8_w, bwd_mode, specs, a0_fp8, wb0_fp8, a1_fp8, wb1_fp8)
    out_fp8.backward(cot)

    assert fro_rel_err(out_fp8, out_ref) < 0.04
    assert fro_rel_err(x_fp8.grad, x_ref.grad) < 0.05
    # LoRA gradients receive the exact same cotangent, so they are bit-identical to PackedLinearWithLoRA.
    assert torch.equal(a0_fp8.grad, a0_ref.grad)
    assert torch.equal(wb0_fp8.grad, wb0_ref.grad)
    assert torch.equal(a1_fp8.grad, a1_ref.grad)
    assert torch.equal(wb1_fp8.grad, wb1_ref.grad)

    # 1D input and 0-token input.
    x1d = torch.randn(64, dtype=dtype, requires_grad=True)
    a1d = torch.randn(8, dtype=dtype, requires_grad=True)
    out1d = FrozenFP8LinearWithLoRA.apply(x1d, fp8_w, bwd_mode, ((0, 48, 1.5),), a1d, wb0_ref.detach())
    assert out1d.shape == (128,)
    out1d.sum().backward()
    assert x1d.grad.shape == (64,) and a1d.grad.shape == (8,)

    x0 = torch.empty(2, 0, 64, dtype=dtype, requires_grad=True)
    a0_e = torch.empty(2, 0, 8, dtype=dtype, requires_grad=True)
    wb0_e = torch.randn(48, 8, dtype=dtype, requires_grad=True)
    out0 = FrozenFP8LinearWithLoRA.apply(x0, fp8_w, bwd_mode, ((0, 48, 1.5),), a0_e, wb0_e)
    assert out0.shape == (2, 0, 128)
    out0.sum().backward()
    assert x0.grad.shape == (2, 0, 64)
    assert torch.equal(wb0_e.grad, torch.zeros_like(wb0_e))


@pytest.mark.parametrize("mode", ["bf16_bwd", "fp8_bwd"])
@pytest.mark.parametrize("lora_dropout", [0.0, 0.05], ids=["no_dropout", "dropout_0.05"])
def test_standalone_and_packed_fp8_memory_savings_and_parity(mode, lora_dropout):
    peft_model = _build_peft_block(hidden=256, intermediate=512, lora_dropout=lora_dropout, seed=23)
    ref_model = copy.deepcopy(peft_model)
    base_bytes_before = _base_weight_bytes(peft_model)

    block = peft_model.base_model.model
    ref_block = ref_model.base_model.model

    groups = (
        (
            block.mlp,
            ref_block.mlp,
            "_halo_packed_gate_up_w",
            (block.mlp.gate_proj, block.mlp.up_proj),
            (ref_block.mlp.gate_proj, ref_block.mlp.up_proj),
            256,
        ),
        (block.mlp, ref_block.mlp, "_halo_packed_down_w", (block.mlp.down_proj,), (ref_block.mlp.down_proj,), 512),
        (
            block.self_attn,
            ref_block.self_attn,
            "_halo_packed_qkvg_w",
            (block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj, block.self_attn.gate_proj),
            (
                ref_block.self_attn.q_proj,
                ref_block.self_attn.k_proj,
                ref_block.self_attn.v_proj,
                ref_block.self_attn.gate_proj,
            ),
            256,
        ),
        (
            block.self_attn,
            ref_block.self_attn,
            "_halo_packed_o_w",
            (block.self_attn.o_proj,),
            (ref_block.self_attn.o_proj,),
            256,
        ),
    )

    for owner, _ref_owner, attr, projs, ref_projs, in_dim in groups:
        torch.manual_seed(91)
        x_ref = torch.randn(2, 10, in_dim, dtype=torch.bfloat16, requires_grad=True)
        x_fp8 = x_ref.detach().clone().requires_grad_(True)
        cot = torch.randn(2, 10, sum(p.out_features for p in ref_projs), dtype=torch.bfloat16)

        torch.manual_seed(777)
        ref_out = torch.cat([p(x_ref) for p in ref_projs], dim=-1)
        ref_out.backward(cot)

        torch.manual_seed(777)
        info = resolve_packable_projections(owner, attr, projs, x_fp8, require_cuda=False, fp8_mode=mode)
        assert info is not None
        packed_base, out_dims, is_lora_flags = info
        assert isinstance(packed_base, FrozenFP8PackedBase)
        assert packed_base.mode == mode
        for base in packed_base.bases:
            assert base.weight.numel() == 0 and base.weight.dtype == torch.bfloat16 and not base.weight.requires_grad

        fp8_out = forward_packed_projections(x_fp8, packed_base, projs, out_dims, is_lora_flags)
        fp8_out.backward(cot)

        assert fro_rel_err(fp8_out, ref_out) < 0.04
        assert fro_rel_err(x_fp8.grad, x_ref.grad) < 0.06
        for proj, ref_proj in zip(projs, ref_projs, strict=True):
            if not isinstance(proj, nn.Linear):
                for pname, param in proj.named_parameters():
                    if "lora_" in pname:
                        ref_p = dict(ref_proj.named_parameters())[pname]
                        assert param.grad is not None and ref_p.grad is not None
                        assert fro_rel_err(param.grad, ref_p.grad) < 0.02, (attr, pname)

    # Total base weight storage dropped by ~50% (1B FP8 + tiny scales vs 2B BF16).
    base_bytes_after = _base_weight_bytes(peft_model)
    assert base_bytes_after < 0.56 * base_bytes_before, (base_bytes_after, base_bytes_before)

    # Switching between fp8_bwd and bf16_bwd reuses the cached FrozenFP8PackedBase in place.
    other_mode = "bf16_bwd" if mode == "fp8_bwd" else "fp8_bwd"
    cached_before = block.mlp._halo_packed_down_w
    info2 = resolve_packable_projections(
        block.mlp,
        "_halo_packed_down_w",
        (block.mlp.down_proj,),
        torch.randn(1, 4, 512, dtype=torch.bfloat16),
        require_cuda=False,
        fp8_mode=other_mode,
    )
    assert info2 is not None and info2[0] is cached_before and cached_before.mode == other_mode


def test_fp8_lifecycle_state_dict_merge_apply_deepcopy_load_and_fallback(tmp_path):
    peft_model = _build_peft_block(seed=31)
    ref_sd = {k: v.clone() for k, v in peft_model.state_dict().items()}
    block = peft_model.base_model.model
    x = torch.randn(2, 6, 64, dtype=torch.bfloat16)
    x_down = torch.randn(2, 6, 128, dtype=torch.bfloat16)

    mlp_projs = (block.mlp.gate_proj, block.mlp.up_proj)
    assert (
        run_packed_projection(
            block.mlp, "_halo_packed_gate_up_w", mlp_projs, x, require_cuda=False, fp8_mode="fp8_bwd"
        )
        is not None
    )
    assert (
        run_packed_projection(
            block.mlp, "_halo_packed_down_w", (block.mlp.down_proj,), x_down, require_cuda=False, fp8_mode="fp8_bwd"
        )
        is not None
    )
    assert block.mlp.gate_proj.base_layer.weight.numel() == 0
    assert block.mlp.down_proj.base_layer.weight.numel() == 0

    # 1. state_dict() on model, proj, and base all return full dequantized BF16 tensors with disjoint storages.
    sd = peft_model.state_dict()
    gate_key = "base_model.model.mlp.gate_proj.base_layer.weight"
    up_key = "base_model.model.mlp.up_proj.base_layer.weight"
    down_key = "base_model.model.mlp.down_proj.base_layer.weight"
    assert sd[gate_key].shape == (128, 64) and sd[gate_key].dtype == torch.bfloat16
    assert sd[up_key].shape == (128, 64) and sd[down_key].shape == (64, 128)
    assert fro_rel_err(sd[gate_key], ref_sd[gate_key]) < 0.03
    assert fro_rel_err(sd[down_key], ref_sd[down_key]) < 0.03
    assert block.mlp.gate_proj.state_dict()["base_layer.weight"].shape == (128, 64)
    assert block.mlp.gate_proj.base_layer.state_dict()["weight"].shape == (128, 64)
    st_path = tmp_path / "fp8_restored.safetensors"
    safetensors_save_file(sd, str(st_path))
    loaded_st = safetensors_load_file(str(st_path))
    assert torch.equal(loaded_st[gate_key], sd[gate_key])

    # 2. Direct fallback call (e.g. disable_adapters=True or hook) computes cleanly via base.forward override.
    block.mlp.gate_proj.enable_adapters(False)
    try:
        assert (
            resolve_packable_projections(
                block.mlp, "_halo_packed_gate_up_w", mlp_projs, x, require_cuda=False, fp8_mode="fp8_bwd"
            )
            is None
        )
        fallback_out = block.mlp.gate_proj(x)
        expected_fallback = torch.nn.functional.linear(x, sd[gate_key])
        torch.testing.assert_close(fallback_out, expected_fallback, atol=1e-3, rtol=1e-3)
    finally:
        block.mlp.gate_proj.enable_adapters(True)

    # 3. copy.deepcopy stays independent; merge_and_unload on copy restores BF16 and saves cleanly.
    copied = copy.deepcopy(peft_model)
    merged = copied.merge_and_unload()
    assert merged.mlp.gate_proj.weight.shape == (128, 64)
    assert merged.mlp.down_proj.weight.shape == (64, 128)
    safetensors_save_file(merged.state_dict(), str(tmp_path / "merged.safetensors"))
    # Original remains FP8-backed.
    assert block.mlp.gate_proj.base_layer.weight.numel() == 0

    # 4. Direct child .cpu() / .to() restores all siblings in the pack and removes FP8 cache cleanly.
    copied2 = copy.deepcopy(peft_model)
    copied2.base_model.model.mlp.gate_proj.to(dtype=torch.float32)
    assert copied2.base_model.model.mlp.gate_proj.base_layer.weight.shape == (128, 64)
    assert copied2.base_model.model.mlp.gate_proj.base_layer.weight.dtype == torch.float32
    assert copied2.base_model.model.mlp.up_proj.base_layer.weight.shape == (128, 64)
    assert not hasattr(copied2.base_model.model.mlp, "_halo_packed_gate_up_w")

    # 5. Model-level .to(dtype=torch.float32) restores every FP8 cache cleanly.
    copied3 = copy.deepcopy(peft_model)
    copied3.to(dtype=torch.float32)
    assert copied3.base_model.model.mlp.gate_proj.base_layer.weight.shape == (128, 64)
    assert copied3.base_model.model.mlp.down_proj.base_layer.weight.shape == (64, 128)
    assert not hasattr(copied3.base_model.model.mlp, "_halo_packed_gate_up_w")
    assert not hasattr(copied3.base_model.model.mlp, "_halo_packed_down_w")

    # 6. load_state_dict on an FP8-backed model restores weights first and loads exact reference weights.
    copied4 = copy.deepcopy(peft_model)
    copied4.load_state_dict(ref_sd)
    assert torch.equal(copied4.base_model.model.mlp.gate_proj.base_layer.weight, ref_sd[gate_key])
    assert not hasattr(copied4.base_model.model.mlp, "_halo_packed_gate_up_w")

    # 7. Toggling fp8_mode="off" restores BF16 weights and falls back to dense packing.
    copied5 = copy.deepcopy(peft_model)
    c5_mlp = copied5.base_model.model.mlp
    dense_info = resolve_packable_projections(
        c5_mlp, "_halo_packed_gate_up_w", (c5_mlp.gate_proj, c5_mlp.up_proj), x, require_cuda=False, fp8_mode="off"
    )
    assert dense_info is not None and type(dense_info[0]) is torch.Tensor
    assert c5_mlp.gate_proj.base_layer.weight.shape == (128, 64)

    # 8. Flipping base.weight.requires_grad_(True) restores BF16 weight and rejects packing so base gets grads.
    copied6 = copy.deepcopy(peft_model)
    c6_mlp = copied6.base_model.model.mlp
    c6_mlp.gate_proj.base_layer.weight.requires_grad_(True)
    assert (
        resolve_packable_projections(
            c6_mlp,
            "_halo_packed_gate_up_w",
            (c6_mlp.gate_proj, c6_mlp.up_proj),
            x,
            require_cuda=False,
            fp8_mode="fp8_bwd",
        )
        is None
    )
    assert c6_mlp.gate_proj.base_layer.weight.shape == (128, 64)
    c6_mlp.gate_proj(x).sum().backward()
    assert c6_mlp.gate_proj.base_layer.weight.grad is not None

    # 9. Explicit restore_packed_base_weights restores clean state.
    restore_packed_base_weights(block.mlp)
    assert block.mlp.gate_proj.base_layer.weight.shape == (128, 64)
    assert block.mlp.down_proj.base_layer.weight.shape == (64, 128)


def test_fp8_eligibility_guards_and_extra_deltas():
    torch.manual_seed(41)
    # 1. fp32 falls back to dense packing (never FP8).
    peft_fp32 = _build_peft_block(dtype=torch.float32, seed=41)
    mlp32 = peft_fp32.base_model.model.mlp
    x32 = torch.randn(1, 4, 64, dtype=torch.float32)
    info32 = resolve_packable_projections(
        mlp32, "_halo_packed_gate_up_w", (mlp32.gate_proj, mlp32.up_proj), x32, require_cuda=False, fp8_mode="fp8_bwd"
    )
    assert info32 is not None and type(info32[0]) is torch.Tensor

    # 2. Non-multiple-of-16 dimensions fall back to dense packing (never FP8).
    peft_odd = _build_peft_block(hidden=20, intermediate=36, dtype=torch.bfloat16, seed=42)
    mlp_odd = peft_odd.base_model.model.mlp
    x_odd = torch.randn(1, 4, 20, dtype=torch.bfloat16)
    info_odd = resolve_packable_projections(
        mlp_odd,
        "_halo_packed_gate_up_w",
        (mlp_odd.gate_proj, mlp_odd.up_proj),
        x_odd,
        require_cuda=False,
        fp8_mode="fp8_bwd",
    )
    assert info_odd is not None and type(info_odd[0]) is torch.Tensor

    # 3. Compute capability < (9, 0) disables FP8 device support.
    fl._capability_cache.clear()
    with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)):
        assert not supports_frozen_fp8_device(torch.device("cuda:0"))
    fl._capability_cache.clear()
    with patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
        assert supports_frozen_fp8_device(torch.device("cuda:0"))
    fl._capability_cache.clear()

    # 4. Bias, FSDP2, and Tensor subclasses (like DTensor) are refused.
    owner = nn.Module()
    owner.lin_bias = nn.Linear(64, 64, bias=True, dtype=torch.bfloat16)
    owner.lin_bias.weight.requires_grad_(False)
    owner.lin_bias.bias.requires_grad_(False)
    assert (
        resolve_packable_projections(
            owner,
            "_halo_packed_b",
            (owner.lin_bias,),
            torch.randn(1, 4, 64, dtype=torch.bfloat16),
            require_cuda=False,
            fp8_mode="fp8_bwd",
        )
        is None
    )

    fsdp_owner = copy.deepcopy(peft_fp32.base_model.model.mlp).to(torch.bfloat16)
    fsdp_owner.__class__ = type("FSDPMlp", (FSDPModule, type(fsdp_owner)), {})
    assert (
        resolve_packable_projections(
            fsdp_owner,
            "_halo_packed_gate_up_w",
            (fsdp_owner.gate_proj, fsdp_owner.up_proj),
            torch.randn(1, 4, 64, dtype=torch.bfloat16),
            require_cuda=False,
            fp8_mode="fp8_bwd",
        )
        is None
    )

    class _FakeDTensor(torch.Tensor):
        pass

    sub_owner = nn.Module()
    sub_owner.lin = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    sub_owner.lin.weight = nn.Parameter(
        torch.Tensor._make_subclass(_FakeDTensor, torch.randn(64, 64, dtype=torch.bfloat16)),
        requires_grad=False,
    )
    assert (
        resolve_packable_projections(
            sub_owner,
            "_halo_packed_sub",
            (sub_owner.lin,),
            torch.randn(1, 4, 64, dtype=torch.bfloat16),
            require_cuda=False,
            fp8_mode="fp8_bwd",
        )
        is None
    )

    # 5. lora_bias=True and multi-adapter mixed dtype work via extra_deltas on top of FP8 base.
    peft_bias = _build_peft_block(dtype=torch.bfloat16, lora_bias=True, seed=45)
    peft_bias.add_adapter(
        "adapter_fp32",
        LoraConfig(r=4, lora_alpha=8, target_modules=r"mlp\.(gate_proj|up_proj|down_proj)"),
    )
    with torch.no_grad():
        for name, param in peft_bias.named_parameters():
            if "adapter_fp32" in name:
                param.data = param.data.normal_(std=0.05).to(torch.float32)
    mlp_b = peft_bias.base_model.model.mlp
    for proj in (mlp_b.gate_proj, mlp_b.up_proj):
        proj.set_adapter(["default", "adapter_fp32"])
    ref_mlp_b = copy.deepcopy(mlp_b)
    x_b = torch.randn(2, 6, 64, dtype=torch.bfloat16)
    ref_out = torch.cat([ref_mlp_b.gate_proj(x_b), ref_mlp_b.up_proj(x_b)], dim=-1)
    fp8_out = run_packed_projection(
        mlp_b, "_halo_packed_gate_up_w", (mlp_b.gate_proj, mlp_b.up_proj), x_b, require_cuda=False, fp8_mode="fp8_bwd"
    )
    assert fp8_out is not None
    assert isinstance(mlp_b._halo_packed_gate_up_w, FrozenFP8PackedBase)
    assert fro_rel_err(fp8_out, ref_out) < 0.04
    assert packed_lora.packed_storage_ptrs(mlp_b) == set()


def test_fused_lora_autograd_p0_gradcheck_layer0_and_edge_shapes():
    torch.manual_seed(53)
    # 1. Float64 finite-difference gradcheck on PackedLinearWithFusedLoRA at p=0 (including non-contiguous x).
    x_buf = torch.randn(2, 6, 8, dtype=torch.float64)
    x = torch.empty_strided((2, 3, 8), (48, 16, 1), dtype=torch.float64)
    x.copy_(x_buf[:, ::2, :])
    x.requires_grad_(True)
    assert not x.is_contiguous()
    w_packed = torch.randn(14, 8, dtype=torch.float64)
    wa0 = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
    wb0 = torch.randn(6, 2, dtype=torch.float64, requires_grad=True)
    wa1 = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    wb1 = torch.randn(8, 3, dtype=torch.float64, requires_grad=True)
    specs = ((0, 6, 2.0), (6, 8, 0.5))

    out = PackedLinearWithFusedLoRA.apply(x, w_packed, specs, 0.0, wa0, wb0, wa1, wb1)
    ref = torch.nn.functional.linear(x, w_packed) + torch.cat(
        [2.0 * ((x @ wa0.t()) @ wb0.t()), 0.5 * ((x @ wa1.t()) @ wb1.t())], dim=-1
    )
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(
        lambda x_, a0_, b0_, a1_, b1_: PackedLinearWithFusedLoRA.apply(x_, w_packed, specs, 0.0, a0_, b0_, a1_, b1_),
        (x, wa0, wb0, wa1, wb1),
    )

    # 2. Layer-0 frozen input (x.requires_grad=False) and mixed requires_grad on w_a / w_b.
    x_frozen = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=False)
    for wa0_rg, wb0_rg, wa1_rg, wb1_rg in (
        (True, True, True, True),
        (True, False, False, True),
        (False, True, False, False),
    ):
        a0 = wa0.detach().clone().requires_grad_(wa0_rg)
        b0 = wb0.detach().clone().requires_grad_(wb0_rg)
        a1 = wa1.detach().clone().requires_grad_(wa1_rg)
        b1 = wb1.detach().clone().requires_grad_(wb1_rg)
        ra0 = wa0.detach().clone().requires_grad_(wa0_rg)
        rb0 = wb0.detach().clone().requires_grad_(wb0_rg)
        ra1 = wa1.detach().clone().requires_grad_(wa1_rg)
        rb1 = wb1.detach().clone().requires_grad_(wb1_rg)
        cot = torch.randn(2, 4, 14, dtype=torch.float64)

        y = PackedLinearWithFusedLoRA.apply(x_frozen, w_packed, specs, 0.0, a0, b0, a1, b1)
        y.backward(cot)
        ry = torch.nn.functional.linear(x_frozen, w_packed) + torch.cat(
            [2.0 * ((x_frozen @ ra0.t()) @ rb0.t()), 0.5 * ((x_frozen @ ra1.t()) @ rb1.t())], dim=-1
        )
        ry.backward(cot)

        assert x_frozen.grad is None
        for got, exp in ((a0, ra0), (b0, rb0), (a1, ra1), (b1, rb1)):
            if exp.requires_grad:
                torch.testing.assert_close(got.grad, exp.grad, atol=1e-12, rtol=1e-12)
            else:
                assert got.grad is None

    # 3. FrozenFP8LinearWithFusedLoRA 1D and 0-token inputs + error when p > 0 on plain CPU.
    w_bf16 = torch.randn(64, 32, dtype=torch.bfloat16) * 0.1
    fp8_w = FrozenFP8Weight.from_tensor(w_bf16)
    wa_bf16 = torch.randn(8, 32, dtype=torch.bfloat16, requires_grad=True)
    wb_bf16 = torch.randn(64, 8, dtype=torch.bfloat16, requires_grad=True)

    x1d = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    y1d = FrozenFP8LinearWithFusedLoRA.apply(x1d, fp8_w, "fp8_bwd", ((0, 64, 1.5),), 0.0, wa_bf16, wb_bf16)
    assert y1d.shape == (64,)
    y1d.sum().backward()
    assert x1d.grad.shape == (32,) and wa_bf16.grad.shape == (8, 32) and wb_bf16.grad.shape == (64, 8)

    wa_bf16.grad = wb_bf16.grad = None
    x0 = torch.empty(2, 0, 32, dtype=torch.bfloat16, requires_grad=True)
    y0 = FrozenFP8LinearWithFusedLoRA.apply(x0, fp8_w, "fp8_bwd", ((0, 64, 1.5),), 0.0, wa_bf16, wb_bf16)
    assert y0.shape == (2, 0, 64)
    y0.sum().backward()
    assert x0.grad.shape == (2, 0, 32)
    assert torch.equal(wa_bf16.grad, torch.zeros_like(wa_bf16))
    assert torch.equal(wb_bf16.grad, torch.zeros_like(wb_bf16))

    with pytest.raises(ValueError, match="Fused LoRA dropout"):
        FrozenFP8LinearWithFusedLoRA.apply(x1d.detach(), fp8_w, "fp8_bwd", ((0, 64, 1.5),), 0.05, wa_bf16, wb_bf16)


def test_fused_philox_lora_integration_under_triton_interpreter():
    """Verify end-to-end ``forward_packed_projections`` -> ``PackedLinearWithFusedLoRA`` /
    ``FrozenFP8LinearWithFusedLoRA`` under ``TRITON_INTERPRET=1``: dropout=0.05, dropout=0.0, eval(), layer-0
    ``x.requires_grad=False``, activation checkpointing (both reentrant modes), and fallbacks (>3 branches, mixed p,
    bias, hooks, R>128)."""
    script = """
import copy
from unittest.mock import patch
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint

from halo.kernels import frozen_lora_linear as fl
from halo.models import packed_lora as pl

class _Block(nn.Module):
    def __init__(self, hidden=64, intermediate=96):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.mlp.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, hidden // 2, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden // 2, bias=False)
        self.self_attn.gate_proj = nn.Linear(hidden, hidden, bias=False)

def _make_peft(lora_dropout=0.05, lora_bias=False, r=16, dtype=torch.float32, seed=7, *, cast_adapters=True):
    torch.manual_seed(seed)
    base = _Block().to(dtype)
    for p in base.parameters():
        p.requires_grad_(False)
    pattern = r"(self_attn\\.(q_proj|k_proj|v_proj)|mlp\\.(gate_proj|up_proj|down_proj))"
    peft_model = get_peft_model(
        base, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=lora_dropout, lora_bias=lora_bias, target_modules=pattern)
    ).train()
    if cast_adapters:
        peft_model = peft_model.to(dtype)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)
    return peft_model

# 1. PackedLinearWithFusedLoRA (fp32) & FrozenFP8LinearWithFusedLoRA (bf16, fp8_bwd):
#    dropout=0.05 & 0.0, eval(), and layer-0 x.requires_grad=False.
for use_fp8, dtype, fp8_mode in ((False, torch.float32, "off"), (True, torch.bfloat16, "fp8_bwd")):
    target_cls = fl.FrozenFP8LinearWithFusedLoRA if use_fp8 else fl.PackedLinearWithFusedLoRA
    fallback_cls = fl.FrozenFP8LinearWithLoRA if use_fp8 else fl.PackedLinearWithLoRA
    for p_drop in (0.0, 0.05):
        peft_m = _make_peft(lora_dropout=p_drop, dtype=dtype, seed=11)
        blk = peft_m.base_model.model
        attn = blk.self_attn
        projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
        x = torch.randn(2, 8, 64, dtype=dtype, requires_grad=True)
        cot = torch.randn(2, 8, sum(p.out_features for p in projs), dtype=dtype)

        fused_calls = []
        fallback_calls = []
        triton_fwd_calls = []
        triton_dwa_calls = []
        triton_dx_calls = []
        orig_fused = target_cls.apply
        orig_fb = fallback_cls.apply
        orig_triton_fwd = fl.fused_dropout_lora_a_fwd
        orig_triton_dwa = fl.fused_dropout_lora_a_dwa
        orig_triton_dx = fl.fused_add_dropout_lora_a_dx_
        with (
            patch.object(target_cls, "apply", side_effect=lambda *a, **kw: fused_calls.append(1) or orig_fused(*a, **kw)),
            patch.object(fallback_cls, "apply", side_effect=lambda *a, **kw: fallback_calls.append(1) or orig_fb(*a, **kw)),
            patch.object(fl, "fused_dropout_lora_a_fwd", side_effect=lambda *a, **kw: triton_fwd_calls.append(1) or orig_triton_fwd(*a, **kw)),
            patch.object(fl, "fused_dropout_lora_a_dwa", side_effect=lambda *a, **kw: triton_dwa_calls.append(1) or orig_triton_dwa(*a, **kw)),
            patch.object(fl, "fused_add_dropout_lora_a_dx_", side_effect=lambda *a, **kw: triton_dx_calls.append(1) or orig_triton_dx(*a, **kw)),
        ):
            torch.manual_seed(99)
            out1 = pl.run_packed_projection(attn, "_halo_packed_qkvg_w", projs, x, require_cuda=False, fp8_mode=fp8_mode)
            out1.backward(cot)
            grads1 = {n: p.grad.clone() for n, p in attn.named_parameters() if p.grad is not None}
            dx1 = x.grad.clone()
            assert len(fused_calls) == 1 and len(fallback_calls) == 0, (use_fp8, p_drop, fused_calls, fallback_calls)
            if p_drop == 0.0:
                # p == 0.0 dispatches fwd/dwa to cuBLAS torch.mm while keeping multi-branch dx fused.
                assert len(triton_fwd_calls) == 0 and len(triton_dwa_calls) == 0, (use_fp8, triton_fwd_calls, triton_dwa_calls)
                assert len(triton_dx_calls) == 1, (use_fp8, triton_dx_calls)
            else:
                assert len(triton_fwd_calls) == 1 and len(triton_dwa_calls) == 1 and len(triton_dx_calls) == 1

            # Deterministic replay with same manual seed.
            attn.zero_grad(set_to_none=True)
            x.grad = None
            torch.manual_seed(99)
            out2 = pl.run_packed_projection(attn, "_halo_packed_qkvg_w", projs, x, require_cuda=False, fp8_mode=fp8_mode)
            out2.backward(cot)
            assert torch.equal(out1, out2), (use_fp8, p_drop)
            assert torch.equal(dx1, x.grad), (use_fp8, p_drop)
            for n, g in grads1.items():
                assert torch.equal(g, dict(attn.named_parameters())[n].grad), (use_fp8, p_drop, n)

            # p == 0.0 exact match against eager (for fp32 dense).
            if not use_fp8 and p_drop == 0.0:
                ref_attn = copy.deepcopy(attn)
                ref_attn.zero_grad(set_to_none=True)
                rx = x.detach().clone().requires_grad_(True)
                ref_out = torch.cat([ref_attn.q_proj(rx), ref_attn.k_proj(rx), ref_attn.v_proj(rx), ref_attn.gate_proj(rx)], dim=-1)
                ref_out.backward(cot)
                torch.testing.assert_close(out1, ref_out, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(dx1, rx.grad, atol=1e-4, rtol=1e-4)
                for n, g in grads1.items():
                    torch.testing.assert_close(g, dict(ref_attn.named_parameters())[n].grad, atol=1e-4, rtol=1e-4)

            # eval() disables dropout: fused eval matches eager eval on fp32 (and is deterministic on bf16).
            attn.eval()
            with torch.no_grad():
                torch.manual_seed(1)
                ev1 = pl.run_packed_projection(attn, "_halo_packed_qkvg_w", projs, x.detach(), require_cuda=False, fp8_mode=fp8_mode)
                torch.manual_seed(2)
                ev2 = pl.run_packed_projection(attn, "_halo_packed_qkvg_w", projs, x.detach(), require_cuda=False, fp8_mode=fp8_mode)
            assert torch.equal(ev1, ev2), "eval() unexpectedly depended on RNG"
            if not use_fp8:
                ref_ev = torch.cat([p(x.detach()) for p in projs], dim=-1)
                torch.testing.assert_close(ev1, ref_ev, atol=1e-4, rtol=1e-4)
            attn.train()

            # Layer-0 frozen input (x.requires_grad=False): dx stays None, LoRA grads match x.requires_grad=True.
            attn.zero_grad(set_to_none=True)
            x_frozen = x.detach().clone().requires_grad_(False)
            torch.manual_seed(99)
            out_fr = pl.run_packed_projection(attn, "_halo_packed_qkvg_w", projs, x_frozen, require_cuda=False, fp8_mode=fp8_mode)
            out_fr.backward(cot)
            assert x_frozen.grad is None
            assert torch.equal(out_fr, out1)
            for n, g in grads1.items():
                assert torch.equal(dict(attn.named_parameters())[n].grad, g), (use_fp8, p_drop, n)

# 2. Activation checkpointing RNG preservation (use_reentrant=False AND use_reentrant=True) at p=0.05!
for use_fp8, dtype, fp8_mode in ((False, torch.float32, "off"), (True, torch.bfloat16, "fp8_bwd")):
    for use_reentrant in (False, True):
        peft_m = _make_peft(lora_dropout=0.05, dtype=dtype, seed=29)
        mlp = peft_m.base_model.model.mlp
        projs = (mlp.gate_proj, mlp.up_proj)
        x_base = torch.randn(2, 8, 64, dtype=dtype)
        cot = torch.randn(2, 8, 192, dtype=dtype)

        # Prime packing cache before comparing checkpoint vs non-checkpoint.
        with torch.no_grad():
            pl.resolve_packable_projections(mlp, "_halo_packed_gate_up_w", projs, x_base, require_cuda=False, fp8_mode=fp8_mode)

        x_ref = x_base.clone().requires_grad_(True)
        torch.manual_seed(555)
        y_ref = pl.run_packed_projection(mlp, "_halo_packed_gate_up_w", projs, x_ref, require_cuda=False, fp8_mode=fp8_mode)
        y_ref.backward(cot)
        ref_dx = x_ref.grad.clone()
        ref_grads = {n: p.grad.clone() for n, p in mlp.named_parameters() if p.grad is not None}

        mlp.zero_grad(set_to_none=True)
        x_ckpt = x_base.clone().requires_grad_(True)
        torch.manual_seed(555)
        y_ckpt = checkpoint(
            lambda inp: pl.run_packed_projection(mlp, "_halo_packed_gate_up_w", projs, inp, require_cuda=False, fp8_mode=fp8_mode),
            x_ckpt,
            use_reentrant=use_reentrant,
            preserve_rng_state=True,
        )
        y_ckpt.backward(cot)
        assert torch.equal(y_ckpt, y_ref), (use_fp8, use_reentrant)
        assert torch.equal(x_ckpt.grad, ref_dx), (use_fp8, use_reentrant)
        for n, g in ref_grads.items():
            assert torch.equal(dict(mlp.named_parameters())[n].grad, g), (use_fp8, use_reentrant, n)

# 2b. Production SFTTrainer case: default PEFT fp32 adapters on bf16 FP8 base under bf16 autocast.
peft_ac = _make_peft(lora_dropout=0.05, dtype=torch.bfloat16, seed=27, cast_adapters=False)
mlp_ac = peft_ac.base_model.model.mlp
assert mlp_ac.gate_proj.lora_A["default"].weight.dtype == torch.float32
assert mlp_ac.gate_proj.base_layer.weight.dtype == torch.bfloat16
x_ac = torch.randn(2, 8, 64, dtype=torch.bfloat16, requires_grad=True)
cot_ac = torch.randn(2, 8, 192, dtype=torch.bfloat16)
ac_fused_calls = []
orig_fp8_fused = fl.FrozenFP8LinearWithFusedLoRA.apply
with (
    patch.object(fl.FrozenFP8LinearWithFusedLoRA, "apply", side_effect=lambda *a, **kw: ac_fused_calls.append(1) or orig_fp8_fused(*a, **kw)),
    torch.amp.autocast("cpu", dtype=torch.bfloat16),
):
    out_ac = pl.run_packed_projection(
        mlp_ac, "_halo_packed_gate_up_w", (mlp_ac.gate_proj, mlp_ac.up_proj), x_ac, require_cuda=False, fp8_mode="fp8_bwd"
    )
    out_ac.backward(cot_ac)
assert len(ac_fused_calls) == 1
assert out_ac.dtype == torch.bfloat16
assert x_ac.grad.dtype == torch.bfloat16
assert mlp_ac.gate_proj.lora_A["default"].weight.grad.dtype == torch.float32
assert mlp_ac.gate_proj.lora_B["default"].weight.grad.dtype == torch.float32

# 3. Chunked >3 branches & fallbacks: mixed dropout p, lora_bias=True, hook, R > 128.
# 3a. >3 branches (2 adapters on gate_proj + 2 on up_proj = 4 branches) chunks into 3 + 1 fused groups.
peft_4b = _make_peft(lora_dropout=0.05, dtype=torch.float32, seed=31)
peft_4b.add_adapter("second", LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=r"mlp\\.(gate_proj|up_proj)"))
mlp_4b = peft_4b.base_model.model.mlp
for pr in (mlp_4b.gate_proj, mlp_4b.up_proj):
    pr.set_adapter(["default", "second"])
x_4b = torch.randn(2, 4, 64, dtype=torch.float32, requires_grad=True)
fused_4b = []
orig_fused_4b = fl.PackedLinearWithFusedLoRA.apply
with patch.object(
    fl.PackedLinearWithFusedLoRA,
    "apply",
    side_effect=lambda *a, **kw: fused_4b.append(len(a[2])) or orig_fused_4b(*a, **kw),
):
    out_4b = pl.run_packed_projection(mlp_4b, "_halo_packed_gate_up_w", (mlp_4b.gate_proj, mlp_4b.up_proj), x_4b, require_cuda=False, fp8_mode="off")
assert fused_4b == [3] and out_4b.shape == (2, 4, 192)
out_4b.sum().backward()
assert x_4b.grad is not None and torch.isfinite(x_4b.grad).all()

# 3b. Mixed dropout p across slices
peft_mix = _make_peft(lora_dropout=0.05, dtype=torch.float32, seed=33)
mlp_mix = peft_mix.base_model.model.mlp
mlp_mix.up_proj.lora_dropout["default"] = nn.Dropout(p=0.1)
fused_mix = []
with patch.object(fl.PackedLinearWithFusedLoRA, "apply", side_effect=lambda *a, **kw: fused_mix.append(1)):
    out_mix = pl.run_packed_projection(mlp_mix, "_halo_packed_gate_up_w", (mlp_mix.gate_proj, mlp_mix.up_proj), x_4b, require_cuda=False, fp8_mode="off")
assert not fused_mix and out_mix.shape == (2, 4, 192)

# 3c. lora_bias=True falls back cleanly
peft_bias = _make_peft(lora_dropout=0.0, lora_bias=True, dtype=torch.float32, seed=35)
mlp_bias = peft_bias.base_model.model.mlp
fused_bias = []
with patch.object(fl.PackedLinearWithFusedLoRA, "apply", side_effect=lambda *a, **kw: fused_bias.append(1)):
    out_bias = pl.run_packed_projection(mlp_bias, "_halo_packed_gate_up_w", (mlp_bias.gate_proj, mlp_bias.up_proj), x_4b, require_cuda=False, fp8_mode="off")
assert not fused_bias
torch.testing.assert_close(out_bias, torch.cat([mlp_bias.gate_proj(x_4b), mlp_bias.up_proj(x_4b)], dim=-1), atol=1e-5, rtol=1e-5)

# 3d. Hook on lora_dropout falls back and fires hook
peft_hk = _make_peft(lora_dropout=0.05, dtype=torch.float32, seed=37)
mlp_hk = peft_hk.base_model.model.mlp
hook_hits = []
h_drop = mlp_hk.gate_proj.lora_dropout["default"].register_forward_hook(lambda *_a: hook_hits.append(1))
try:
    out_hk = pl.run_packed_projection(mlp_hk, "_halo_packed_gate_up_w", (mlp_hk.gate_proj, mlp_hk.up_proj), x_4b, require_cuda=False, fp8_mode="off")
finally:
    h_drop.remove()
assert len(hook_hits) == 1 and out_hk.shape == (2, 4, 192)

# 3e. Unsupported rank R > 128 falls back cleanly
peft_big = _make_peft(lora_dropout=0.05, r=132, dtype=torch.float32, seed=39)
mlp_big = peft_big.base_model.model.mlp
fused_big = []
with patch.object(fl.PackedLinearWithFusedLoRA, "apply", side_effect=lambda *a, **kw: fused_big.append(1)):
    out_big = pl.run_packed_projection(mlp_big, "_halo_packed_gate_up_w", (mlp_big.gate_proj, mlp_big.up_proj), x_4b, require_cuda=False, fp8_mode="off")
assert not fused_big and out_big.shape == (2, 4, 192)
"""
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_warm_lora_dropout_kernels_inspects_model_geometry(monkeypatch):
    # Without CUDA, warm_lora_dropout_kernels is a clean no-op.
    peft_model = _build_peft_block(lora_dropout=0.05, seed=61)
    warm_lora_dropout_kernels(peft_model)

    # With mocked CUDA + warm_lora_dropout_linear spy, verify it extracts exact LoRA ranks & dropout modes.
    captured: list[dict] = []

    def spy_warm(device, dtype, *, branch_counts, ranks, dropout_modes, k_values):
        captured.append(
            {
                "device": device,
                "dtype": dtype,
                "branch_counts": tuple(branch_counts),
                "ranks": tuple(ranks),
                "dropout_modes": tuple(dropout_modes),
                "k_values": tuple(k_values),
            }
        )

    class _FakeCudaParam(torch.nn.Parameter):
        @property
        def is_cuda(self) -> bool:
            return True

    for mod in peft_model.modules():
        if type(mod) is nn.Linear:
            mod.weight.__class__ = _FakeCudaParam

    monkeypatch.setattr(ldl, "_HAS_TRITON", True)
    monkeypatch.setattr(ldl, "_is_plain_tensor", lambda _t: True)
    monkeypatch.setattr(ldl, "warm_lora_dropout_linear", spy_warm)
    with patch.object(torch.cuda, "is_available", return_value=True):
        warm_lora_dropout_kernels(peft_model)
    assert len(captured) == 1
    assert captured[0]["dtype"] == torch.bfloat16
    assert captured[0]["branch_counts"] == (1, 2, 3)
    assert captured[0]["ranks"] == (8,)
    assert captured[0]["dropout_modes"] == (False, True)
    assert captured[0]["k_values"] == (64,)

    # Base model without PEFT attached yet warms standard release ranks (8, 16, 32, 64).
    captured.clear()
    base = _TinyBlock().to(torch.bfloat16)
    for mod in base.modules():
        if type(mod) is nn.Linear:
            mod.weight.__class__ = _FakeCudaParam
    with patch.object(torch.cuda, "is_available", return_value=True):
        warm_lora_dropout_kernels(base)
    assert len(captured) == 1
    assert captured[0]["ranks"] == (8, 16, 32, 64)
    assert captured[0]["dropout_modes"] == (False, True)


def test_fp8_col_major_cache_lifecycle_and_iter_order():
    torch.manual_seed(71)
    w = torch.randn(64, 48, dtype=torch.bfloat16) * 0.2
    fp8_w = FrozenFP8Weight.from_tensor(w)
    base_bytes = fp8_w.nbytes
    assert fp8_w.w_col_cache is None

    grad_2d = torch.randn(10, 64, dtype=torch.bfloat16)
    dx_uncached = fp8_rowwise_backward_dx(grad_2d, fp8_w, "fp8_bwd")

    added = fp8_w.cache_col_major()
    assert added == fp8_w.w_fp8.numel() * fp8_w.w_fp8.element_size()
    assert fp8_w.nbytes == base_bytes + added
    assert fp8_w.w_col_cache is not None and fp8_w.w_col_cache.stride() == (1, 64)
    # Idempotent: second call allocates zero additional bytes.
    assert fp8_w.cache_col_major() == 0

    with patch.object(fl, "transpose_fp8_col_major", side_effect=AssertionError("should use cached w_col")):
        dx_cached = fp8_rowwise_backward_dx(grad_2d, fp8_w, "fp8_bwd")
    assert torch.equal(dx_cached, dx_uncached)

    fp8_w.clear_col_major_cache()
    assert fp8_w.w_col_cache is None and fp8_w.nbytes == base_bytes

    # Model-level iter_frozen_fp8_weights ordering, mode filtering, and cleanup on restore / _apply / mode switch.
    peft_model = _build_peft_block(seed=73)
    block = peft_model.base_model.model
    x = torch.randn(1, 4, 64, dtype=torch.bfloat16)
    x_down = torch.randn(1, 4, 128, dtype=torch.bfloat16)
    assert (
        run_packed_projection(
            block.mlp,
            "_halo_packed_gate_up_w",
            (block.mlp.gate_proj, block.mlp.up_proj),
            x,
            require_cuda=False,
            fp8_mode="fp8_bwd",
        )
        is not None
    )
    assert (
        run_packed_projection(
            block.mlp, "_halo_packed_down_w", (block.mlp.down_proj,), x_down, require_cuda=False, fp8_mode="bf16_bwd"
        )
        is not None
    )
    assert (
        run_packed_projection(
            block.self_attn, "_halo_packed_o_w", (block.self_attn.o_proj,), x, require_cuda=False, fp8_mode="fp8_bwd"
        )
        is not None
    )

    all_entries = list(iter_frozen_fp8_weights(peft_model))
    keys = [k for k, _ in all_entries]
    assert keys == [
        "base_model.model.mlp._halo_packed_down_w",
        "base_model.model.mlp._halo_packed_gate_up_w",
        "base_model.model.self_attn._halo_packed_o_w",
    ]
    fp8_bwd_entries = list(iter_frozen_fp8_weights(peft_model, mode="fp8_bwd"))
    assert [k for k, _ in fp8_bwd_entries] == [
        "base_model.model.mlp._halo_packed_gate_up_w",
        "base_model.model.self_attn._halo_packed_o_w",
    ]

    for _, fw in fp8_bwd_entries:
        assert fw.cache_col_major() > 0

    # Switching fp8_bwd -> bf16_bwd clears w_col_cache.
    gate_up_fw = block.mlp._halo_packed_gate_up_w.fp8_weight
    assert gate_up_fw.w_col_cache is not None
    resolve_packable_projections(
        block.mlp,
        "_halo_packed_gate_up_w",
        (block.mlp.gate_proj, block.mlp.up_proj),
        x,
        require_cuda=False,
        fp8_mode="bf16_bwd",
    )
    assert gate_up_fw.w_col_cache is None

    # restore_packed_base_weights clears w_col_cache and drops from iterator.
    o_fw = block.self_attn._halo_packed_o_w.fp8_weight
    assert o_fw.w_col_cache is not None
    restore_packed_base_weights(block.self_attn)
    assert o_fw.w_col_cache is None
    assert all(k != "base_model.model.self_attn._halo_packed_o_w" for k, _ in iter_frozen_fp8_weights(peft_model))

    # _apply (.to()) clears w_col_cache on all remaining FP8 weights.
    gate_up_fw.cache_col_major()
    assert gate_up_fw.w_col_cache is not None
    peft_model.to(dtype=torch.float32)
    assert gate_up_fw.w_col_cache is None
    assert list(iter_frozen_fp8_weights(peft_model)) == []


def test_peft_unload_and_sibling_replacement_restore_emptied_fp8_weights():
    peft_m = _build_peft_block(seed=81)
    block = peft_m.base_model.model
    x = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    projs = (block.mlp.gate_proj, block.mlp.up_proj)

    out_fp8 = run_packed_projection(
        block.mlp, "_halo_packed_gate_up_w", projs, x, require_cuda=False, fp8_mode="fp8_bwd"
    )
    assert out_fp8 is not None
    cached = block.mlp._halo_packed_gate_up_w
    assert isinstance(cached, FrozenFP8PackedBase)
    expected_gate = cached.fp8_weight.dequantize(0, 128, out_dtype=torch.bfloat16)
    expected_up = cached.fp8_weight.dequantize(128, 128, out_dtype=torch.bfloat16)
    assert block.mlp.gate_proj.base_layer.weight.shape == (0,)
    assert block.mlp.up_proj.base_layer.weight.shape == (0,)

    # peft_model.unload() replaces LoraLinear children with their emptied base_layer nn.Linears.
    unloaded = peft_m.unload()
    assert type(unloaded.mlp.gate_proj) is nn.Linear and unloaded.mlp.gate_proj.weight.shape == (0,)
    unloaded_projs = (unloaded.mlp.gate_proj, unloaded.mlp.up_proj)

    # Next packed projection triggers cached.projs != projs and MUST restore emptied weights before repacking/running.
    out_unloaded = run_packed_projection(
        unloaded.mlp, "_halo_packed_gate_up_w", unloaded_projs, x, require_cuda=False, fp8_mode="off"
    )
    assert out_unloaded is not None
    assert unloaded.mlp.gate_proj.weight.shape == (128, 64)
    assert unloaded.mlp.up_proj.weight.shape == (128, 64)
    assert torch.equal(unloaded.mlp.gate_proj.weight.data, expected_gate)
    assert torch.equal(unloaded.mlp.up_proj.weight.data, expected_up)
    expected_out = torch.cat([unloaded.mlp.gate_proj(x), unloaded.mlp.up_proj(x)], dim=-1)
    torch.testing.assert_close(out_unloaded, expected_out, atol=1e-3, rtol=1e-3)

    # Replacing ONE sibling's weight tensor while FP8-backed restores remaining emptied siblings without overwriting it.
    peft_m2 = _build_peft_block(seed=82)
    block2 = peft_m2.base_model.model
    projs2 = (block2.mlp.gate_proj, block2.mlp.up_proj)
    assert (
        run_packed_projection(block2.mlp, "_halo_packed_gate_up_w", projs2, x, require_cuda=False, fp8_mode="fp8_bwd")
        is not None
    )
    expected_up2 = block2.mlp._halo_packed_gate_up_w.fp8_weight.dequantize(128, 128, out_dtype=torch.bfloat16)
    replacement_gate = torch.randn(128, 64, dtype=torch.bfloat16)
    block2.mlp.gate_proj.base_layer.weight = nn.Parameter(replacement_gate.clone(), requires_grad=False)
    assert (
        run_packed_projection(block2.mlp, "_halo_packed_gate_up_w", projs2, x, require_cuda=False, fp8_mode="off")
        is not None
    )
    assert torch.equal(block2.mlp.gate_proj.base_layer.weight.data, replacement_gate)
    assert torch.equal(block2.mlp.up_proj.base_layer.weight.data, expected_up2)


def test_restore_all_packed_base_weights_saveable_items_and_weight_push():
    peft_m = _build_peft_block(seed=83)
    block = peft_m.base_model.model
    x = torch.randn(1, 4, 64, dtype=torch.bfloat16)
    projs_mlp = (block.mlp.gate_proj, block.mlp.up_proj)
    projs_attn = (
        block.self_attn.q_proj,
        block.self_attn.k_proj,
        block.self_attn.v_proj,
        block.self_attn.gate_proj,
    )

    assert (
        run_packed_projection(
            block.mlp, "_halo_packed_gate_up_w", projs_mlp, x, require_cuda=False, fp8_mode="fp8_bwd"
        )
        is not None
    )
    assert (
        run_packed_projection(
            block.self_attn, "_halo_packed_qkvg_w", projs_attn, x, require_cuda=False, fp8_mode="fp8_bwd"
        )
        is not None
    )
    assert block.mlp.gate_proj.base_layer.weight.numel() == 0
    assert block.self_attn.q_proj.base_layer.weight.numel() == 0

    # Checkpoint saver's saveable_items() restores every emptied FP8 weight before walking named_parameters().
    saved = dict(saveable_items(peft_m))
    assert all(t.numel() > 0 for t in saved.values())
    assert block.mlp.gate_proj.base_layer.weight.shape == (128, 64)
    assert block.self_attn.q_proj.base_layer.weight.shape == (64, 64)
    assert restore_all_packed_base_weights(peft_m) == 0

    # Re-pack into FP8 and verify RL weight push's _dense_params() restores every emptied FP8 weight too.
    assert (
        run_packed_projection(
            block.mlp, "_halo_packed_gate_up_w", projs_mlp, x, require_cuda=False, fp8_mode="fp8_bwd"
        )
        is not None
    )
    assert block.mlp.gate_proj.base_layer.weight.numel() == 0
    pushed = dict(_dense_params(peft_m, {}))
    assert all(p.numel() > 0 for p in pushed.values())
    assert block.mlp.gate_proj.base_layer.weight.shape == (128, 64)


def test_fsdp_wrapped_ancestor_guard_and_stamp():
    peft_m = _build_peft_block(seed=84)
    block = peft_m.base_model.model
    x = torch.randn(1, 4, 64, dtype=torch.bfloat16)

    # Stamp FSDP_WRAPPED_ATTR on descendants (as apply_fsdp2_per_layer._shard does when wrapping a parent layer).
    for descendant in block.modules():
        setattr(descendant, FSDP_WRAPPED_ATTR, True)
    assert is_fsdp_module(block.mlp)
    assert is_fsdp_module(block.mlp.gate_proj)
    assert (
        resolve_packable_projections(
            block.mlp,
            "_halo_packed_gate_up_w",
            (block.mlp.gate_proj, block.mlp.up_proj),
            x,
            require_cuda=False,
            fp8_mode="fp8_bwd",
        )
        is None
    )
    assert not hasattr(block.mlp, "_halo_packed_gate_up_w")
    assert block.mlp.gate_proj.base_layer.weight.shape == (128, 64)

    # Verify apply_fsdp2_per_layer stamps FSDP_WRAPPED_ATTR on every descendant of every fully_shard-wrapped module.
    class _FakeLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(16, 16, bias=False)

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer()])

    fake_model = _FakeModel()
    with (
        patch.object(fsdp_mod, "fully_shard", side_effect=lambda *a, **kw: None),
        patch.object(fsdp_mod, "backbone_with_layers", return_value=fake_model),
        patch.object(fsdp_mod, "input_embedding_backbone", return_value=fake_model),
        patch.object(fsdp_mod, "decoder_layers", return_value=fake_model.layers),
        patch.object(fsdp_mod, "find_mtp_head", return_value=None),
        patch.object(fsdp_mod, "module_calls", return_value={}),
        patch.object(fsdp_mod, "_warn_fp32_pins_cast_by_policy", return_value=None),
    ):
        fsdp_mod.apply_fsdp2_per_layer(
            fake_model,
            dp_mesh=None,
            mp_policy=None,
            reshard_after_forward=True,
            ignored_params=fsdp_mod.IdentityParamSet(),
            layers_per_unit=1,
        )
    assert getattr(fake_model.layers[0].mlp, FSDP_WRAPPED_ATTR, False) is True
    assert getattr(fake_model.layers[0].mlp.gate_proj, FSDP_WRAPPED_ATTR, False) is True
    assert is_fsdp_module(fake_model.layers[0].mlp)


@pytest.mark.parametrize("fp8_mode", ["off", "fp8_bwd"], ids=["dense", "fp8_bwd"])
def test_inference_mode_packing_then_training_backward_succeeds(fp8_mode):
    peft_m = _build_peft_block(seed=85)
    block = peft_m.base_model.model
    projs = (block.mlp.gate_proj, block.mlp.up_proj)

    # First call inside torch.inference_mode(): cache and base weights must NOT become inference tensors.
    with torch.inference_mode():
        x_inf = torch.randn(1, 4, 64, dtype=torch.bfloat16)
        out_inf = run_packed_projection(
            block.mlp, "_halo_packed_gate_up_w", projs, x_inf, require_cuda=False, fp8_mode=fp8_mode
        )
        assert out_inf is not None

    assert not block.mlp.gate_proj.base_layer.weight.is_inference()
    assert not block.mlp.up_proj.base_layer.weight.is_inference()
    if fp8_mode == "off":
        assert not block.mlp._halo_packed_gate_up_w.is_inference()
    else:
        fw = block.mlp._halo_packed_gate_up_w.fp8_weight
        assert not fw.w_fp8.is_inference() and not fw.w_scale.is_inference()

    # Subsequent training forward + backward outside inference_mode() must succeed with finite non-zero gradients.
    x_train = torch.randn(2, 5, 64, dtype=torch.bfloat16, requires_grad=True)
    out_train = run_packed_projection(
        block.mlp, "_halo_packed_gate_up_w", projs, x_train, require_cuda=False, fp8_mode=fp8_mode
    )
    assert out_train is not None
    out_train.float().square().mean().backward()
    assert x_train.grad is not None and torch.isfinite(x_train.grad).all() and x_train.grad.norm() > 0
    assert block.mlp.gate_proj.lora_A["default"].weight.grad is not None
    assert block.mlp.gate_proj.lora_B["default"].weight.grad is not None

    # Pre-existing inference base.weight must bail out cleanly.
    with torch.inference_mode():
        inf_linear = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
        inf_linear.weight.requires_grad_(False)
    owner = nn.Module()
    owner.proj = inf_linear
    assert inf_linear.weight.is_inference()
    assert (
        resolve_packable_projections(
            owner,
            "_halo_packed_test",
            (inf_linear,),
            torch.randn(1, 4, 64, dtype=torch.bfloat16),
            require_cuda=False,
            fp8_mode=fp8_mode,
        )
        is None
    )


def test_triton_fp8_quantize_preserves_nan_in_interpreter_and_sm120_ptx():
    # 1. Verify Triton interpreter propagates NaN in BOTH single-pass (K=64) and looped (K=8208) kernels.
    script = """
import torch
from halo.kernels.frozen_lora_linear import (
    _quantize_rowwise_fp8_kernel,
    _row_quant_launch_config,
    _scale_and_quantize_rowwise_fp8_kernel,
    dequantize_rowwise_fp8,
)

for n_cols in (64, 8208):
    block, single_pass, num_warps = _row_quant_launch_config(n_cols)
    assert single_pass == (n_cols <= 8192)
    x = torch.randn(2, n_cols, dtype=torch.bfloat16)
    x[1, n_cols - 3] = float("nan")
    fp8 = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((2, 1), dtype=torch.float32)
    _quantize_rowwise_fp8_kernel[(2,)](
        x, fp8, scale, n_cols, x.stride(0), fp8.stride(0),
        BLOCK_K=block, SINGLE_PASS=single_pass, num_warps=num_warps,
    )
    assert torch.isfinite(scale[0]).all()
    assert torch.isnan(scale[1]).all(), f"quantize dropped NaN at n_cols={n_cols}: scale={scale[1]}"
    deq = dequantize_rowwise_fp8(fp8, scale, torch.bfloat16)
    assert torch.isfinite(deq[0]).all()
    assert torch.isnan(deq[1]).all(), f"dequantized row should be NaN at n_cols={n_cols}"

    ws = torch.ones((n_cols,), dtype=torch.float32)
    fp8_b = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale_b = torch.empty((2, 1), dtype=torch.float32)
    _scale_and_quantize_rowwise_fp8_kernel[(2,)](
        x, ws, fp8_b, scale_b, n_cols, x.stride(0), fp8_b.stride(0),
        BLOCK_N=block, SINGLE_PASS=single_pass, num_warps=num_warps,
    )
    assert torch.isfinite(scale_b[0]).all()
    assert torch.isnan(scale_b[1]).all(), f"scale_and_quantize dropped NaN at n_cols={n_cols}: scale={scale_b[1]}"
"""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"TRITON_INTERPRET=1 NaN check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    # 2. Verify SM120 AOT compilation emits NaN-propagating max.NaN.f32 for both kernels (single-pass & looped).
    target = GPUTarget("cuda", 120, 32)
    for single_pass, block in ((True, 256), (False, 2048)):
        q_src = ASTSource(
            fn=fl._quantize_rowwise_fp8_kernel,
            signature={
                "x_ptr": "*bf16",
                "out_ptr": "*fp8e4nv",
                "scale_ptr": "*fp32",
                "n_cols": "i32",
                "stride_x": "i32",
                "stride_out": "i32",
            },
            constexprs={"BLOCK_K": block, "SINGLE_PASS": single_pass},
        )
        q_ptx = triton_compile(q_src, target=target).asm["ptx"]
        assert "max.NaN" in q_ptx

        sq_src = ASTSource(
            fn=fl._scale_and_quantize_rowwise_fp8_kernel,
            signature={
                "dy_ptr": "*bf16",
                "w_scale_ptr": "*fp32",
                "out_ptr": "*fp8e4nv",
                "scale_ptr": "*fp32",
                "n_cols": "i32",
                "stride_dy": "i32",
                "stride_out": "i32",
            },
            constexprs={"BLOCK_N": block, "SINGLE_PASS": single_pass},
        )
        sq_ptx = triton_compile(sq_src, target=target).asm["ptx"]
        assert "max.NaN" in sq_ptx


def test_warm_frozen_fp8_kernels_collects_packed_sibling_widths(monkeypatch):
    # Choose widths whose summed sibling outputs fall in distinct power-of-two BLOCK buckets:
    # hidden=64 (BLOCK=64), intermediate=128 (BLOCK=128) -> gate+up=256 (BLOCK=256);
    # q=128, k=64, v=64, gate=128 -> q+k+v+gate=384 (BLOCK=512).
    block = _TinyBlock(hidden=64, intermediate=128, attn_out=128, kv=64).to(torch.bfloat16)

    class _FakeCudaParam(torch.nn.Parameter):
        @property
        def is_cuda(self) -> bool:
            return True

    for mod in block.modules():
        if type(mod) is nn.Linear:
            mod.weight.__class__ = _FakeCudaParam

    warmed_cols: list[int] = []

    def spy_quant(x, **_kwargs):
        warmed_cols.append(int(x.shape[1]))
        return torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.ones((x.shape[0], 1))

    monkeypatch.setattr(fl, "_HAS_TRITON", True)
    monkeypatch.setattr(fl, "supports_frozen_fp8_device", lambda _dev: True)
    monkeypatch.setattr(fl, "quantize_rowwise_fp8", spy_quant)
    monkeypatch.setattr(fl, "scale_and_quantize_rowwise_fp8", lambda dy, _ws: (dy, torch.ones((dy.shape[0], 1))))
    monkeypatch.setattr(fl, "dequantize_rowwise_fp8", lambda w, _s, dt: w.to(dt))
    monkeypatch.setattr(fl, "transpose_fp8_col_major", lambda w: w)
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        env_pinned("HALO_FROZEN_FP8_BASE", "fp8_bwd"),
    ):
        warm_frozen_fp8_kernels(block)

    warmed_blocks = {fl._row_quant_launch_config(cols)[:2] for cols in warmed_cols}
    # Must include BLOCK=256 (gate+up=256) and BLOCK=512 (q+k+v+gate=384) as well as looped (>8192).
    assert (256, True) in warmed_blocks, warmed_blocks
    assert (512, True) in warmed_blocks, warmed_blocks
    assert (fl._LOOP_BLOCK_COLS, False) in warmed_blocks, warmed_blocks


@pytest.mark.parametrize("lora_dropout", [0.0, 0.05], ids=["p0", "p0.05"])
def test_four_branch_all_linear_lora_chunks_fused_groups(lora_dropout):
    torch.manual_seed(86)
    base = _TinyBlock(hidden=64, intermediate=128, attn_out=64, kv=32).to(torch.bfloat16)
    for param in base.parameters():
        param.requires_grad_(False)
    # Adapt ALL 4 attention input projections (q_proj, k_proj, v_proj, gate_proj) as under all-linear!
    peft_m = (
        get_peft_model(
            base,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=lora_dropout,
                target_modules=r"self_attn\.(q_proj|k_proj|v_proj|gate_proj)",
            ),
        )
        .to(torch.bfloat16)
        .train()
    )
    with torch.no_grad():
        for name, param in peft_m.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)

    attn = peft_m.base_model.model.self_attn
    projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
    x = torch.randn(2, 5, 64, dtype=torch.bfloat16, requires_grad=True)

    # Verify chunking routes 3 branches through PackedLinearWithFusedLoRA and the 4th through overflow chunking
    # (never falling back to unfused PackedLinearWithLoRA!).
    overflow_calls: list[int] = []
    orig_group = packed_lora.fused_dropout_lora_a_group

    def spy_overflow(x_2d, w_a_list, **kwargs):
        overflow_calls.append(len(w_a_list))
        return tuple(torch.nn.functional.linear(x_2d, w_a) for w_a in w_a_list)

    orig_fused_apply = packed_lora.PackedLinearWithFusedLoRA.apply
    fused_branch_counts: list[int] = []

    def spy_fused_apply(x_in, packed_w, specs, p, *weights):
        fused_branch_counts.append(len(specs))
        if p > 0.0:
            # CPU unit test without TRITON_INTERPRET: delegate math with p=0.0 after verifying fused dispatch.
            return orig_fused_apply(x_in, packed_w, specs, 0.0, *weights)
        return orig_fused_apply(x_in, packed_w, specs, p, *weights)

    with (
        patch.object(packed_lora, "supports_fused_lora_dropout_linear", return_value=True),
        patch.object(packed_lora, "fused_dropout_lora_a_group", side_effect=spy_overflow),
        patch.object(
            packed_lora.PackedLinearWithLoRA,
            "apply",
            side_effect=AssertionError("4-branch all-linear must NOT fall back to unfused PackedLinearWithLoRA"),
        ),
        patch.object(packed_lora.PackedLinearWithFusedLoRA, "apply", side_effect=spy_fused_apply),
    ):
        out = run_packed_projection(attn, "_halo_packed_qkvg_w", projs, x, require_cuda=False, fp8_mode="off")
        assert out is not None
        out.float().square().mean().backward()

    assert fused_branch_counts == [3]
    if lora_dropout > 0.0:
        assert overflow_calls == [1]
    else:
        assert overflow_calls == [] and orig_group is not None

    # All 4 branches (including the 4th overflow branch gate_proj) received finite non-zero gradients!
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.norm() > 0
    for proj in projs:
        assert proj.lora_A["default"].weight.grad is not None and proj.lora_A["default"].weight.grad.norm() > 0
        assert proj.lora_B["default"].weight.grad is not None and proj.lora_B["default"].weight.grad.norm() > 0


def test_scaled_mm_rowwise_native_fp16_on_sm90_and_bf16_cast_on_sm100_plus(monkeypatch):
    seen_out_dtypes: list[torch.dtype] = []

    def fake_scaled_mm(mat_a, mat_b, *, scale_a, scale_b, out_dtype, use_fast_accum):
        seen_out_dtypes.append(out_dtype)
        return torch.zeros((mat_a.shape[0], mat_b.shape[1]), dtype=out_dtype)

    monkeypatch.setattr(torch, "_scaled_mm", fake_scaled_mm)
    a = torch.zeros((4, 16), dtype=torch.float8_e4m3fn)
    b = torch.zeros((16, 8), dtype=torch.float8_e4m3fn)
    sa = torch.ones((4, 1), dtype=torch.float32)
    sb = torch.ones((1, 8), dtype=torch.float32)

    # SM90 Hopper: native float16 output without bf16 cast.
    monkeypatch.setattr(fl, "_device_capability", lambda _dev: (9, 0))
    out_sm90 = fl._scaled_mm_rowwise(a, b, sa, sb, torch.float16)
    assert out_sm90.dtype == torch.float16
    assert seen_out_dtypes[-1] == torch.float16

    # SM100 / SM120 Blackwell: bf16 matmul cast back to float16.
    for cap in ((10, 0), (12, 0)):
        monkeypatch.setattr(fl, "_device_capability", lambda _dev, c=cap: c)
        out_bw = fl._scaled_mm_rowwise(a, b, sa, sb, torch.float16)
        assert out_bw.dtype == torch.float16
        assert seen_out_dtypes[-1] == torch.bfloat16

    # bfloat16 output stays bfloat16 on all SM90+.
    monkeypatch.setattr(fl, "_device_capability", lambda _dev: (9, 0))
    assert fl._scaled_mm_rowwise(a, b, sa, sb, torch.bfloat16).dtype == torch.bfloat16
    assert seen_out_dtypes[-1] == torch.bfloat16


def test_dense_cache_invalidation_unshares_siblings_for_safetensors(tmp_path):
    block = _TinyBlock(hidden=64, intermediate=128, attn_out=64, kv=32).to(torch.bfloat16)
    for param in block.parameters():
        param.requires_grad_(False)
    attn = block.self_attn
    projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
    x = torch.randn(1, 4, 64, dtype=torch.bfloat16)

    # Dense pack all 4 attention projections into one shared storage.
    assert run_packed_projection(attn, "_halo_packed_qkvg_w", projs, x, require_cuda=False, fp8_mode="off") is not None
    stale_ptr = attn._halo_packed_qkvg_w.untyped_storage().data_ptr()
    assert attn.q_proj.weight.untyped_storage().data_ptr() == stale_ptr
    assert attn.k_proj.weight.untyped_storage().data_ptr() == stale_ptr

    # Replace gate_proj.weight with a contiguous slice carrying non-zero storage_offset so cache invalidation runs
    # and repacking bails out: remaining siblings q/k/v MUST be cloned to disjoint storages before dropping the cache!
    oversized = torch.randn(128, 64, dtype=torch.bfloat16)
    attn.gate_proj.weight = nn.Parameter(oversized[64:], requires_grad=False)
    assert (
        resolve_packable_projections(attn, "_halo_packed_qkvg_w", projs, x, require_cuda=False, fp8_mode="off") is None
    )
    assert not hasattr(attn, "_halo_packed_qkvg_w")
    remaining_ptrs = [p.weight.untyped_storage().data_ptr() for p in (attn.q_proj, attn.k_proj, attn.v_proj)]
    assert len(set(remaining_ptrs)) == 3
    assert stale_ptr not in remaining_ptrs

    # Restore standalone gate_proj and verify safetensors.save_model succeeds with zero shared-storage errors.
    attn.gate_proj.weight = nn.Parameter(attn.gate_proj.weight.data.clone(), requires_grad=False)
    safetensors_save_model(attn, str(tmp_path / "attn.safetensors"))

    # Also verify replacing one sibling with a fresh standalone tensor cleanly unshares & repacks all 4.
    assert run_packed_projection(attn, "_halo_packed_qkvg_w", projs, x, require_cuda=False, fp8_mode="off") is not None
    stale_ptr2 = attn._halo_packed_qkvg_w.untyped_storage().data_ptr()
    fresh_gate = torch.randn(64, 64, dtype=torch.bfloat16)
    attn.gate_proj.weight = nn.Parameter(fresh_gate.clone(), requires_grad=False)
    repacked = resolve_packable_projections(attn, "_halo_packed_qkvg_w", projs, x, require_cuda=False, fp8_mode="off")
    assert repacked is not None
    assert attn._halo_packed_qkvg_w.untyped_storage().data_ptr() != stale_ptr2
    assert torch.equal(attn.gate_proj.weight.data, fresh_gate)


def test_x_source_activation_pruning_under_triton_interpreter():
    """Verify ``PackedLinearWithFusedLoRA`` and ``FrozenFP8LinearWithFusedLoRA`` prune ``x_2d`` from
    ``saved_tensors`` across all 3 ``x_source`` modes for both ``p=0.0`` and ``p=0.05`` while matching ``x_source=None``
    gradients, and fall back safely when ``x_source`` is invalid or no ``lora_A`` requires grad."""
    script = """
import torch
from halo.kernels import frozen_lora_linear as fl
from halo.kernels.lora_dropout_linear import (
    X_SRC_CENTERED_RMSNORM,
    X_SRC_PACKED_SILU_MUL,
    X_SRC_SIGMOID_MUL,
)

torch.manual_seed(17)
m, k, n_out, rank = 19, 64, 64, 16
w_base = torch.randn(n_out, k, dtype=torch.float32) * 0.1
w_fp16 = w_base.half()
fp8_w = fl.FrozenFP8Weight.from_tensor(w_fp16)
specs = ((0, 32, 2.0), (32, 32, 0.5))

h_f32 = torch.randn(m, k, dtype=torch.float32) * 0.5
w_norm = torch.randn(k, dtype=torch.float32) * 0.2
rstd = torch.rsqrt(h_f32.pow(2).mean(dim=-1) + 1e-5)
x_rms = (h_f32 * rstd[:, None]) * (1.0 + w_norm[None, :])

gate_up = torch.randn(m, 2 * k, dtype=torch.float32) * 0.5
x_glu = gate_up[:, :k] * torch.sigmoid(gate_up[:, :k]) * gate_up[:, k:]

attn_out = torch.randn(m, k, dtype=torch.float32) * 0.5
qkvg = torch.randn(m, 2 * k + 16, dtype=torch.float32) * 0.5
gate_strided = qkvg[:, k + 16 :]
x_sig = attn_out * torch.sigmoid(gate_strided)

# Use fp32 (PackedLinearWithFusedLoRA) and fp16 (FrozenFP8LinearWithFusedLoRA): Triton's CPU interpreter performs
# real floating-point tl.dot on fp32/fp16 (it treats bf16 tl.dot operands as uint16).
for use_fp8, dtype, tol in ((False, torch.float32, 1e-4), (True, torch.float16, 2e-2)):
    for label, x_f32, x_src_f32 in (
        ("rms", x_rms, (X_SRC_CENTERED_RMSNORM, h_f32, w_norm, rstd)),
        ("glu", x_glu, (X_SRC_PACKED_SILU_MUL, gate_up)),
        ("sig", x_sig, (X_SRC_SIGMOID_MUL, attn_out, gate_strided)),
    ):
        x_val = x_f32.to(dtype)
        if label == "rms":
            h_d = h_f32.to(dtype)
            rstd_d = torch.rsqrt(h_d.float().pow(2).mean(dim=-1) + 1e-5)
            x_val = ((h_d.float() * rstd_d[:, None]) * (1.0 + w_norm[None, :])).to(dtype)
            x_src = (X_SRC_CENTERED_RMSNORM, h_d, w_norm, rstd_d)
        elif label == "glu":
            gu_d = gate_up.to(dtype)
            x_val = (gu_d[:, :k].float() * torch.sigmoid(gu_d[:, :k].float()) * gu_d[:, k:].float()).to(dtype)
            x_src = (X_SRC_PACKED_SILU_MUL, gu_d)
        else:
            a_d = attn_out.to(dtype)
            g_d = qkvg.to(dtype)[:, k + 16 :]
            x_val = (a_d.float() * torch.sigmoid(g_d.float())).to(dtype)
            x_src = (X_SRC_SIGMOID_MUL, a_d, g_d)

        wa0 = torch.randn(rank, k, dtype=dtype) * 0.1
        wb0 = torch.randn(32, rank, dtype=dtype) * 0.1
        wa1 = torch.randn(rank, k, dtype=dtype) * 0.1
        wb1 = torch.randn(32, rank, dtype=dtype) * 0.1
        cot = torch.randn(m, n_out, dtype=dtype)

        for p in (0.0, 0.05):
            def run_once(src):
                x_in = x_val.clone().requires_grad_(True)
                ws = [t.clone().requires_grad_(True) for t in (wa0, wb0, wa1, wb1)]
                torch.manual_seed(321)
                if use_fp8:
                    args = (x_in, fp8_w, "fp8_bwd", specs, p, *ws) if src is None else (x_in, fp8_w, "fp8_bwd", specs, p, *ws, src)
                    out = fl.FrozenFP8LinearWithFusedLoRA.apply(*args)
                else:
                    args = (x_in, w_base, specs, p, *ws) if src is None else (x_in, w_base, specs, p, *ws, src)
                    out = fl.PackedLinearWithFusedLoRA.apply(*args)
                saved_ptrs = {t.data_ptr() for t in out.grad_fn.saved_tensors}
                out.backward(cot)
                return out, x_in.data_ptr() in saved_ptrs, x_in.grad, [w.grad for w in ws]

            out_ref, saved_ref, dx_ref, grads_ref = run_once(None)
            out_src, saved_src, dx_src, grads_src = run_once(x_src)
            assert saved_ref, f"{label} reference should save x_2d"
            assert not saved_src, f"{label} x_source path unexpectedly saved x_2d!"
            assert torch.equal(out_src, out_ref)
            assert torch.equal(dx_src, dx_ref)
            for idx, (g_s, g_r) in enumerate(zip(grads_src, grads_ref, strict=True)):
                torch.testing.assert_close(g_s, g_r, atol=tol, rtol=tol)

# Frozen lora_A saves neither x_2d nor x_source; invalid x_source shape falls back to saving x_2d.
x_in = x_rms.clone().requires_grad_(True)
wa_fr = torch.randn(rank, k, dtype=torch.float32, requires_grad=False)
wb_tr = torch.randn(64, rank, dtype=torch.float32, requires_grad=True)
out_fr = fl.PackedLinearWithFusedLoRA.apply(x_in, w_base, ((0, 64, 1.0),), 0.05, wa_fr, wb_tr, (X_SRC_CENTERED_RMSNORM, h_f32, w_norm, rstd))
saved_ptrs_fr = {t.data_ptr() for t in out_fr.grad_fn.saved_tensors}
assert x_in.data_ptr() not in saved_ptrs_fr and h_f32.data_ptr() not in saved_ptrs_fr

wa_tr = torch.randn(rank, k, dtype=torch.float32, requires_grad=True)
out_bad = fl.PackedLinearWithFusedLoRA.apply(x_in, w_base, ((0, 64, 1.0),), 0.05, wa_tr, wb_tr, (X_SRC_PACKED_SILU_MUL, h_f32))
assert x_in.data_ptr() in {t.data_ptr() for t in out_bad.grad_fn.saved_tensors}
out_bad.sum().backward()
assert wa_tr.grad is not None
"""
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
