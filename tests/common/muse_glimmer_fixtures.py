"""Independent normalization references, FP8 producers and small Muse Glimmer models for CPU and CUDA tests."""

from copy import deepcopy
from functools import partial
from operator import attrgetter

import torch
from peft import LoraConfig, get_peft_model

from halo.kernels import lora_dropout_linear as lora
from halo.kernels import muse_glimmer as mk
from halo.kernels.fused_glu import GluCombine
from halo.models import packed_lora as pl
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

gate_up = attrgetter("gate_proj", "up_proj")
qkvg = attrgetter("q_proj", "k_proj", "v_proj", "gate_proj")
LORA_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.([qkvo]_proj)|mlp\.((gate|up|down)_proj))"


def tiny_muse(dtype=torch.float32, device="cpu", seed=0):
    torch.manual_seed(seed)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device=device, dtype=dtype).train()
    model.config._attn_implementation = model.config.text_config._attn_implementation = "sdpa"
    return model


def muse_lora(base, dropout, alpha=8, *, rank=4, targets=LORA_TARGETS):
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=targets)
    model = get_peft_model(deepcopy(base), cfg).train()
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.detach().normal_(std=0.05)
    return model


def unique_bytes(module, extra=()):
    storages = (t.untyped_storage() for t in (*module.parameters(), *extra))
    return sum({s.data_ptr(): s.nbytes() for s in storages}.values())


def check_packed(module, attr, select, x, *, fp8=False):
    ref, ps = deepcopy(module), select(module)
    xr, x.grad = x.detach().clone().requires_grad_(), None
    cot = torch.randn(*x.shape[:-1], sum(p.out_features for p in ps), dtype=x.dtype)
    torch.manual_seed(777 if fp8 else 1234)
    expected = torch.cat([p(xr) for p in select(ref)], -1)
    expected.backward(cot)
    torch.manual_seed(777 if fp8 else 1234)
    base, dims, flags = pl.resolve_packable_projections(module, attr, ps, x, require_cuda=False, use_fp8=fp8)
    actual = pl.forward_packed_projections(x, base, ps, dims, flags)
    actual.backward(cot)
    if fp8:
        assert isinstance(base, pl.FrozenQuantizedPackedBase) and all(not b.weight.numel() for b in base.bases)
        assert fro_rel_err(actual, expected) < 0.04 and fro_rel_err(x.grad, xr.grad) < 0.06
    else:
        assert unique_bytes(module, (base,)) == unique_bytes(ref)
        torch.testing.assert_close(module.state_dict(), ref.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close((actual, x.grad), (expected, xr.grad), atol=1e-5, rtol=1e-5)
        for n, p in module.named_parameters():
            torch.testing.assert_close(p.grad, ref.get_parameter(n).grad, atol=1e-5, rtol=1e-5)


def ref_rms(x, w, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + w)


def ref_qk(q, k, cos, sin, eps, scale, *, head_first=True):
    def rotate(x, factor):
        y = ref_rms(x, 0, eps) * factor
        if cos is not None:
            a, b = y.chunk(2, dim=-1)
            y = y * cos.unsqueeze(2) + torch.cat((-b, a), dim=-1) * sin.unsqueeze(2)
        return y.transpose(1, 2) if head_first else y

    return rotate(q, scale), rotate(k, 1)


def fp8_producer(kind, values, *, fused):
    x, *args = values
    if kind in ("norm", "sandwich"):
        if kind == "norm":
            fn = mk.centered_rms_norm_with_fp8 if fused else mk.centered_rms_norm_with_rstd
            y, rstd, *pair = fn(x, args[0], 1e-5)
        else:
            fn = mk.fused_post_norm_add_pre_norm_with_fp8 if fused else mk.fused_post_norm_add_pre_norm_with_rstd
            x, y, rstd, *pair = fn(x, *args[:2], 1e-8, args[2], 1e-5)
        src = lora.X_SRC_CENTERED_RMSNORM, x, args[-1], rstd
    elif kind == "sigmoid":
        y, *pair = mk.sigmoid_mul_with_fp8(*values) if fused else (mk.sigmoid_mul(*values),)
        src = lora.X_SRC_SIGMOID_MUL, *values
    else:
        y, *pair = mk.packed_silu_mul_with_fp8(x) if fused else (GluCombine.silu().packed(x),)
        src = lora.X_SRC_PACKED_SILU_MUL, x
    return ((x, y) if kind == "sandwich" else (y,)), tuple(pair) or None, src


def fp8_inputs(kind, width, *, nonfinite, device="cpu"):
    rand = partial(torch.randn, generator=torch.Generator(device).manual_seed(83), device=device, dtype=torch.bfloat16)
    x, other = (rand(6, width + 16)[:, 8:-8] if device == "cuda" else rand(6, width) for _ in range(2))
    w = rand(width) * 0.1
    x[1].zero_()
    if nonfinite:
        x[2, -1], x[3, 0], x[4, -1] = torch.nan, torch.inf, -torch.inf
    if kind == "sandwich":
        other[1].zero_()
        return x, other, w, w.clone()
    return (torch.cat((other, x), -1),) if kind == "silu" else (x, w if kind == "norm" else other)
