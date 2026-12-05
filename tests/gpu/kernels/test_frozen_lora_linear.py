#!/usr/bin/env python
"""CUDA parity, accuracy, VRAM savings, warm-up and microbenchmark suite for frozen row-wise FP8 E4M3 base linears
with packed/standalone PEFT LoRA at Muse Glimmer 30B release shapes."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import lora_dropout_linear as ldl
from halo.kernels.frozen_lora_linear import (
    FrozenFP8LinearWithFusedLoRA,
    FrozenFP8LinearWithLoRA,
    FrozenFP8Weight,
    PackedLinearWithFusedLoRA,
    PackedLinearWithLoRA,
    dequantize_rowwise_fp8,
    quantize_rowwise_fp8,
    scale_and_quantize_rowwise_fp8,
    supports_frozen_fp8_device,
    transpose_fp8_col_major,
    warm_frozen_fp8_kernels,
)
from halo.kernels.lora_dropout_linear import (
    X_SRC_CENTERED_RMSNORM,
    X_SRC_PACKED_SILU_MUL,
    X_SRC_SIGMOID_MUL,
    warm_lora_dropout_kernels,
)
from halo.models.packed_lora import FrozenQuantizedPackedBase, run_packed_projection
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

BF16, FP16 = torch.bfloat16, torch.float16
_close = torch.testing.assert_close
_KERNEL_FUNCTIONS = (
    fl._quantize_rowwise_fp8_kernel,
    fl._scale_and_quantize_rowwise_fp8_kernel,
    fl._transpose_fp8_kernel,
    fl._dequant_rowwise_fp8_kernel,
    ldl._lora_dropout_fwd_kernel,
    ldl._lora_dropout_dwa_kernel,
    ldl._lora_dropout_dx_kernel,
    ldl._grouped_split_reduce_cast_kernel,
)
_RELEASE_SHAPES = (
    ("mlp_gate_up", 4096, 6656, 39936, (19968, 19968)),
    ("mlp_down", 4096, 19968, 6656, (6656,)),
    ("attn_qkvg", 4096, 6656, 8704, (4096, 256, 256, 4096)),
    ("attn_o", 4096, 4096, 6656, (6656,)),
    ("odd_m_single_pass", 4097, 6656, 6656, (6656,)),
    ("tiny_m_15", 15, 6656, 8704, (4096, 256, 256, 4096)),
    ("tiny_m_1", 1, 4096, 6656, (6656,)),
)


def _cr(*shape: int, gen=None, dtype: torch.dtype = BF16, scale: float = 1.0, grad: bool = False) -> torch.Tensor:
    t = torch.randn(*shape, generator=gen, device="cuda", dtype=dtype)
    return (t * scale if scale != 1.0 else t).requires_grad_(grad)


def _compiled_binaries() -> int:
    dev = torch.cuda.current_device()
    return sum(len(fn.device_caches[dev][0]) for fn in _KERNEL_FUNCTIONS)


def _skip_if_no_fp8() -> bool:
    if supports_frozen_fp8_device(torch.device("cuda")):
        return False
    print("SKIP: GPU compute capability < (9, 0)")
    return True


def test_triton_fp8_primitives_parity() -> None:
    gen = torch.Generator(device="cuda").manual_seed(11)
    for nr in (1, 15, 256):
        for nc in (64, 4096, 6656, 8704, 19968):
            for dt in (BF16, FP16):
                x = _cr(nr, nc, gen=gen, dtype=dt, scale=2.0)
                if nr > 1:
                    x[0].zero_()
                q, s = quantize_rowwise_fp8(x)
                xf = x.float()
                rs = (xf.abs().amax(dim=-1, keepdim=True) / fl.FP8_E4M3_MAX).clamp(min=fl.FP8_SCALE_EPS)
                rq = (xf / rs).clamp(-fl.FP8_E4M3_MAX, fl.FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                _close(s, rs, atol=1e-6, rtol=1e-5)
                assert fro_rel_err(q.float(), rq.float()) < 1e-3

                ws = torch.rand((nc,), generator=gen, device="cuda") * 3.0 + 0.1
                dq, ds = scale_and_quantize_rowwise_fp8(x, ws)
                zf = xf * ws.unsqueeze(0)
                rds = (zf.abs().amax(dim=-1, keepdim=True) / fl.FP8_E4M3_MAX).clamp(min=fl.FP8_SCALE_EPS)
                rdq = (zf / rds).clamp(-fl.FP8_E4M3_MAX, fl.FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                _close(ds, rds, atol=1e-6, rtol=1e-5)
                assert fro_rel_err(dq.float(), rdq.float()) < 1e-3
                _close(dequantize_rowwise_fp8(q, s, dt), (q.float() * s).to(dt), atol=0.0, rtol=0.0)
                wc = transpose_fp8_col_major(q)
                assert wc.shape == (nr, nc) and wc.stride() == (1, nr)
                assert torch.equal(wc.view(torch.uint8), q.view(torch.uint8))


def test_release_shapes_accuracy_and_lora_grads() -> None:
    if _skip_if_no_fp8():
        return
    for dt in (BF16, FP16):
        gen = torch.Generator(device="cuda").manual_seed(29)
        for label, m, k, n, slices in _RELEASE_SHAPES:
            if dt == FP16 and label not in ("mlp_down", "attn_o"):
                continue
            w, xb = _cr(n, k, gen=gen, dtype=dt, scale=k**-0.5), _cr(m, k, gen=gen, dtype=dt)
            cot = _cr(m, n, gen=gen, dtype=dt)
            specs, was, wbs, off = [], [], [], 0
            for ln in slices:
                specs.append((off, ln, 2.0))
                was.append(_cr(16, k, gen=gen, dtype=dt, scale=0.02))
                wbs.append(_cr(ln, 16, gen=gen, dtype=dt, scale=0.02))
                off += ln
            xr = xb.clone().requires_grad_(True)
            war = [t.clone().requires_grad_(True) for t in was]
            wbr = [t.clone().requires_grad_(True) for t in wbs]
            pr = [v for wa, wb in zip(war, wbr, strict=True) for v in (torch.nn.functional.linear(xr, wa), wb)]
            or_ = PackedLinearWithLoRA.apply(xr, w, tuple(specs), *pr)
            or_.backward(cot)
            fp8_w = FrozenFP8Weight.from_tensor(w)
            for mode, streaming, dx_tol in (
                ("bf16_bwd", "0", 0.05),
                ("fp8_bwd", "0", 0.05),
                ("fp8_bwd", "1", 0.16),
            ):
                with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4_STREAMING", streaming):
                    xf = xb.clone().requires_grad_(True)
                    waf = [t.clone().requires_grad_(True) for t in was]
                    wbf = [t.clone().requires_grad_(True) for t in wbs]
                    pf = [v for wa, wb in zip(waf, wbf, strict=True) for v in (torch.nn.functional.linear(xf, wa), wb)]
                    of = FrozenFP8LinearWithLoRA.apply(xf, fp8_w, mode, tuple(specs), *pf)
                    of.backward(cot)
                    assert fro_rel_err(of, or_) < 0.04 and fro_rel_err(xf.grad, xr.grad) < dx_tol
                    assert max(fro_rel_err(a.grad, r.grad) for a, r in zip(waf, war, strict=True)) < 1e-4
                    assert max(fro_rel_err(b.grad, r.grad) for b, r in zip(wbf, wbr, strict=True)) < 1e-4


def test_packed_peft_vram_savings_and_warmup() -> None:
    if _skip_if_no_fp8():
        return
    base = nn.Module()
    base.mlp = nn.Module()
    base.mlp.gate_proj, base.mlp.up_proj = nn.Linear(6656, 19968, bias=False), nn.Linear(6656, 19968, bias=False)
    base.mlp.down_proj = nn.Linear(19968, 6656, bias=False)
    torch.cuda.empty_cache()
    torch.manual_seed(3)
    base = base.to(device="cuda", dtype=BF16)
    for p in base.parameters():
        p.requires_grad_(False)
    pm = get_peft_model(
        base, LoraConfig(r=16, lora_alpha=32, target_modules=r"mlp\.(gate_proj|up_proj|down_proj)")
    ).train()
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    with env_pinned("HALO_FROZEN_FP8_BASE", "fp8_bwd"):
        warm_frozen_fp8_kernels(pm)
        warm_lora_dropout_kernels(pm)
    wc = _compiled_binaries()
    assert wc > 0
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated()
    mlp = pm.base_model.model.mlp
    for seq in (15, 512, 1024):
        x = _cr(1, seq, 6656, grad=True)
        gu = run_packed_projection(mlp, "_halo_packed_gate_up_w", (mlp.gate_proj, mlp.up_proj), x, fp8_mode="fp8_bwd")
        out = run_packed_projection(mlp, "_halo_packed_down_w", (mlp.down_proj,), gu[..., :19968], fp8_mode="fp8_bwd")
        assert isinstance(mlp._halo_packed_gate_up_w, FrozenQuantizedPackedBase)
        assert isinstance(mlp._halo_packed_down_w, FrozenQuantizedPackedBase)
        out.sum().backward()
        pm.zero_grad(set_to_none=True)
        del x, gu, out
    assert _compiled_binaries() == wc
    torch.cuda.synchronize()
    assert (alloc_before - torch.cuda.memory_allocated()) / (1024**2) > 350.0
    sd = pm.state_dict()
    assert sd["base_model.model.mlp.gate_proj.base_layer.weight"].shape == (19968, 6656)
    assert sd["base_model.model.mlp.down_proj.base_layer.weight"].shape == (6656, 19968)
    merged = copy.deepcopy(pm).merge_and_unload()
    assert merged.mlp.gate_proj.weight.shape == (19968, 6656) and merged.mlp.down_proj.weight.shape == (6656, 19968)


def test_microbenchmark_speedup() -> None:
    if _skip_if_no_fp8():
        return

    def _time_ms(fn) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(20):
            fn()
        en.record()
        torch.cuda.synchronize()
        return st.elapsed_time(en) / 20

    for label, m, k, n, slices in (
        ("mlp_gate_up", 4096, 6656, 39936, (19968, 19968)),
        ("mlp_down", 4096, 19968, 6656, (6656,)),
    ):
        w = _cr(n, k, scale=k**-0.5)
        fp8_w, x, cot = FrozenFP8Weight.from_tensor(w), _cr(m, k, grad=True), _cr(m, n)
        specs, pairs, off = [], [], 0
        for ln in slices:
            specs.append((off, ln, 2.0))
            pairs.extend((_cr(m, 16, grad=True), _cr(ln, 16, grad=True)))
            off += ln

        def _step(mode=None, specs_t=tuple(specs), w=w, fp8_w=fp8_w, x=x, cot=cot, pairs=pairs):
            y = (
                PackedLinearWithLoRA.apply(x, w, specs_t, *pairs)
                if mode is None
                else FrozenFP8LinearWithLoRA.apply(x, fp8_w, mode, specs_t, *pairs)
            )
            y.backward(cot)
            x.grad = None
            for p in pairs:
                p.grad = None

        tb, t_b16, t_f8 = _time_ms(_step), _time_ms(lambda: _step("bf16_bwd")), _time_ms(lambda: _step("fp8_bwd"))
        print(
            f"[bench] {label}: bf16={tb:.3f} ms | bf16_bwd={t_b16:.3f} ms ({tb / t_b16:.2f}x) | fp8_bwd={t_f8:.3f} ms ({tb / t_f8:.2f}x)"
        )


def test_x_source_activation_pruning_parity() -> None:
    if _skip_if_no_fp8():
        return
    gen, m, k, n, rank = torch.Generator(device="cuda").manual_seed(79), 1024, 4096, 4096, 32
    wb_base = _cr(n, k, gen=gen, scale=k**-0.5)
    fp8_w = FrozenFP8Weight.from_tensor(wb_base)
    wa0, wb0 = _cr(rank, k, gen=gen, scale=0.02), _cr(n, rank, gen=gen, scale=0.02)
    cot, specs = _cr(m, n, gen=gen), ((0, n, 2.0),)
    h, wn = _cr(m, k, gen=gen, scale=0.5), _cr(k, gen=gen, scale=0.2)
    rstd = torch.rsqrt(h.float().pow(2).mean(dim=-1) + 1e-5)
    x_rms = ((h.float() * rstd[:, None]) * (1.0 + wn.float()[None, :])).to(BF16)
    gu = _cr(m, 2 * k, gen=gen, scale=0.5)
    x_glu = (gu[:, :k].float() * torch.sigmoid(gu[:, :k].float()) * gu[:, k:].float()).to(BF16)
    ao, gate = _cr(m, k, gen=gen, scale=0.5), _cr(m, 2 * k + 512, gen=gen, scale=0.5)[:, k + 512 :]
    x_sig = (ao.float() * torch.sigmoid(gate.float())).to(BF16)
    cases = (
        ("rms", x_rms, (X_SRC_CENTERED_RMSNORM, h, wn, rstd)),
        ("glu", x_glu, (X_SRC_PACKED_SILU_MUL, gu)),
        ("sig", x_sig, (X_SRC_SIGMOID_MUL, ao, gate)),
    )
    for label, xv, xsrc in cases:
        for p in (0.0, 0.05):
            for use_fp8 in (False, True):

                def _run(src, xv=xv, p=p, use_fp8=use_fp8):
                    xi, wa, wb = (
                        xv.clone().requires_grad_(True),
                        wa0.clone().requires_grad_(True),
                        wb0.clone().requires_grad_(True),
                    )
                    torch.manual_seed(1234)
                    tail = (wa, wb, src) if src is not None else (wa, wb)
                    out = (
                        FrozenFP8LinearWithFusedLoRA.apply(xi, fp8_w, "fp8_bwd", specs, p, *tail)
                        if use_fp8
                        else PackedLinearWithFusedLoRA.apply(xi, wb_base, specs, p, *tail)
                    )
                    saved = xi.data_ptr() in {t.data_ptr() for t in out.grad_fn.saved_tensors}
                    out.backward(cot)
                    return out, saved, xi.grad, wa.grad, wb.grad

                or_, _, dxr, gwar, gwbr = _run(None)
                op, saved_p, dxp, gwap, gwbp = _run(xsrc)
                assert not saved_p and torch.equal(op, or_) and torch.equal(dxp, dxr) and torch.equal(gwbp, gwbr)
                assert fro_rel_err(gwap, gwar) < 2.5e-2, f"{label} p={p} fp8={use_fp8}"


@gpu_test_main(exact_world_size=1, prefix="frozen_lora_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "triton_fp8_primitives_parity", test_triton_fp8_primitives_parity)
    record_check(checks, "release_shapes_accuracy_and_lora_grads", test_release_shapes_accuracy_and_lora_grads)
    record_check(checks, "x_source_activation_pruning_parity", test_x_source_activation_pruning_parity)
    record_check(checks, "packed_peft_vram_savings_and_warmup", test_packed_peft_vram_savings_and_warmup)
    record_check(checks, "microbenchmark_speedup", test_microbenchmark_speedup)
    return {"checks": checks}


if __name__ == "__main__":
    run()
