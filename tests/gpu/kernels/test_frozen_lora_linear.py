#!/usr/bin/env python
"""CUDA FP8 projection accuracy, adapter gradients, memory savings and warm-up at Muse Glimmer sizes."""

from copy import deepcopy
from functools import partial
from itertools import accumulate, product

import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import lora_dropout_linear as lora
from halo.models.packed_lora import FrozenQuantizedPackedBase, run_packed_projection
from tests.common.adapters import randomize_adapters
from tests.common.harness import gpu_test_main, record_check
from tests.common.lora_dropout_reference import LORA_KERNELS, activation_cases, ref_mask
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.triton_inspection import after_warmup, cuda_randn

BF16, FP16 = torch.bfloat16, torch.float16
_QUANT = (fl._quantize_rowwise_fp8_kernel, fl._scale_and_quantize_rowwise_fp8_kernel)
_KERNELS = (*_QUANT, fl._transpose_fp8_kernel, fl._dequant_rowwise_fp8_kernel, *LORA_KERNELS)


def test_triton_fp8_primitives_parity():
    gen = torch.Generator(device="cuda").manual_seed(11)
    for m, n, dt in product((1, 15, 256), (64, 4096, 6656, 19968), (BF16, FP16)):
        x = cuda_randn(m, n, gen=gen, dtype=dt, scale=2.0)
        if m > 1:
            x[0].zero_()
        q, s = fl.quantize_rowwise_fp8(x)
        ws = torch.rand(n, generator=gen, device="cuda") * 3 + 0.1
        for (quant, scale), z in (((q, s), x.float()), (fl.scale_and_quantize_rowwise_fp8(x, ws), x.float() * ws)):
            ref = (z.abs().amax(-1, keepdim=True) / 448).clamp(min=1e-12)
            rq = (z / ref).clamp(-448, 448).to(torch.float8_e4m3fn)
            torch.testing.assert_close(scale, ref, atol=1e-6, rtol=1e-5)
            assert fro_rel_err(quant.float(), rq.float()) < 1e-3
        assert torch.equal(fl.dequantize_rowwise_fp8(q, s, dt), (q.float() * s).to(dt))
        wc = fl.transpose_fp8_col_major(q)
        assert wc.stride() == (1, m) and torch.equal(wc.view(torch.uint8), q.view(torch.uint8))


def _release_case(rand, m, k, widths, rank=16, dropout=0.0):
    n = sum(widths)
    w, x, cot = rand(n, k, scale=k**-0.5), rand(m, k, grad=True), rand(m, n)
    # With rank 64 only Q/K/V have adapters. The attention gate remains a frozen slice.
    sizes = widths[:-1] if dropout else widths
    specs = tuple((end - d, d, 2.0) for d, end in zip(sizes, accumulate(sizes), strict=True))
    weights = tuple(rand(*s, scale=0.02, grad=True) for d in sizes for s in ((rank, k), (d, rank)))
    fw = fl.FrozenFP8Weight.from_tensor(w)
    for mode, tol in (("0", 0.05), ("1", 0.16)):
        with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", mode):
            if dropout:
                out = fl.FrozenLinearWithFusedLoRA.apply(x, fw, specs, dropout, *weights)
                masks = (ref_mask(m, k, dropout, seed).to(x.dtype) for seed in out.grad_fn.seeds)
            else:
                pairs = [t for a, b in zip(weights[::2], weights[1::2], strict=True) for t in (x @ a.T, b)]
                out = fl.FrozenLinearWithLoRA.apply(x, fw, specs, *pairs)
            chunks = list((x @ w.T).split(widths, dim=1))
            for i, (a, b) in enumerate(zip(weights[::2], weights[1::2], strict=True)):
                h = ((x * next(masks)) @ a.T) / (1 - dropout) if dropout else x @ a.T
                chunks[i] = torch.addmm(chunks[i], h, b.T, alpha=2.0)
            ref = torch.cat(chunks, -1)
            assert fro_rel_err(out, ref) < 0.04
            grad = partial(torch.autograd.grad, inputs=(x, *weights), grad_outputs=cot)
            (dx, *dw), (rx, *rw) = grad(out), grad(ref)
            assert fro_rel_err(dx, rx) < tol
            assert max(fro_rel_err(a, b) for a, b in zip(dw, rw, strict=True)) < (0.025 if dropout else 1e-4)


def test_release_shapes_accuracy_and_lora_grads():
    torch.manual_seed(29)
    qkv = (4096, 256, 256, 4096)
    for dt in (BF16, FP16):
        rand = partial(cuda_randn, gen=torch.Generator(device="cuda").manual_seed(29), dtype=dt)
        for k in (19968, 4096):
            _release_case(rand, 4096, k, (6656,))
        if dt == BF16:
            _release_case(rand, 4096, 6656, (19968, 19968))
            _release_case(rand, 4096, 6656, qkv)
            _release_case(rand, 4097, 6656, (6656,))
            _release_case(rand, 1, 4096, (6656,))
            _release_case(rand, 4096, 6656, qkv, rank=64, dropout=0.05)


def test_packed_peft_vram_savings_and_warmup():
    torch.cuda.empty_cache()
    torch.manual_seed(3)
    base = nn.ModuleDict({"mlp": nn.Module()})
    linear = partial(nn.Linear, bias=False, dtype=BF16, device="cuda")
    base.mlp.gate_proj, base.mlp.up_proj = linear(6656, 19968), linear(6656, 19968)
    base.mlp.down_proj = linear(19968, 6656)
    cfg = LoraConfig(r=16, lora_alpha=32, target_modules=r"mlp\.(gate_proj|up_proj|down_proj)")
    pm = get_peft_model(base.requires_grad_(False), cfg).train()
    randomize_adapters(pm, lora_b_only=True, std=0.05)
    mlp, gu_key, dn_key = pm.base_model.model.mlp, "_halo_packed_gate_up_w", "_halo_packed_down_w"

    def warm():
        fl.warm_frozen_fp8_kernels(pm)
        lora.warm_lora_dropout_kernels(pm)

    with env_pinned("HALO_FROZEN_FP8_BASE", "1"), after_warmup(_KERNELS, warm):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        for seq in (15, 512, 1024):
            x = cuda_randn(1, seq, 6656, grad=True)
            gu = run_packed_projection(mlp, gu_key, (mlp.gate_proj, mlp.up_proj), x, use_fp8=True)
            out = run_packed_projection(mlp, dn_key, (mlp.down_proj,), gu[..., :19968], use_fp8=True)
            assert all(isinstance(getattr(mlp, key), FrozenQuantizedPackedBase) for key in (gu_key, dn_key))
            out.sum().backward()
            pm.zero_grad(set_to_none=True)
            del x, gu, out
    torch.cuda.synchronize()
    assert before - torch.cuda.memory_allocated() > 350 * 1024**2
    assert pm.state_dict()["base_model.model.mlp.gate_proj.base_layer.weight"].shape == (19968, 6656)
    merged = deepcopy(pm).merge_and_unload().mlp
    assert merged.gate_proj.weight.shape == (19968, 6656) and merged.down_proj.weight.shape == (6656, 19968)


def test_x_source_activation_pruning_parity():
    rand = partial(cuda_randn, gen=torch.Generator(device="cuda").manual_seed(79))
    m, k = 1024, 4096
    w = rand(k, k, scale=k**-0.5)
    a, b, cot = rand(32, k, scale=0.02, grad=True), rand(k, 32, scale=0.02, grad=True), rand(m, k)
    cases = activation_cases(rand, m, k)
    for (value, source), p, weight in product(cases, (0.0, 0.05), (w, fl.FrozenFP8Weight.from_tensor(w))):
        x = value.to(BF16).requires_grad_()

        def run_once(*tail):
            torch.manual_seed(1234)
            out = fl.FrozenLinearWithFusedLoRA.apply(x, weight, ((0, k, 2.0),), p, a, b, *tail)
            if tail:
                assert all(t.data_ptr() != x.data_ptr() for t in out.grad_fn.saved_tensors)
            return out, *torch.autograd.grad(out, (x, a, b), cot)

        (ref, rx, ra, rb), (out, dx, da, db) = run_once(), run_once(source)
        assert torch.equal(out, ref) and torch.equal(dx, rx) and torch.equal(db, rb)
        assert fro_rel_err(da, ra) < 0.025, (source[0], p)


@gpu_test_main(exact_world_size=1, prefix="frozen_lora_linear", partial_state=False)
def run(ctx):
    checks = {}
    record_check(checks, "triton_fp8_primitives_parity", test_triton_fp8_primitives_parity)
    if fl.supports_frozen_fp8_device(torch.device("cuda")):
        record_check(checks, "release_shapes_accuracy_and_lora_grads", test_release_shapes_accuracy_and_lora_grads)
        record_check(checks, "x_source_activation_pruning_parity", test_x_source_activation_pruning_parity)
        record_check(checks, "packed_peft_vram_savings_and_warmup", test_packed_peft_vram_savings_and_warmup)
    else:
        log("release/fp8 checks not run: GPU compute capability < (9, 0)")
    return {"checks": checks}


if __name__ == "__main__":
    run()
