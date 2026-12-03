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
from halo.models.packed_lora import FrozenFP8PackedBase, run_packed_projection
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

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

# Shape tuples: label, M, K, N, and per-slice LoRA output widths.
_RELEASE_SHAPES = (
    ("mlp_gate_up", 4096, 6656, 39936, (19968, 19968)),
    ("mlp_down", 4096, 19968, 6656, (6656,)),
    ("attn_qkvg", 4096, 6656, 8704, (4096, 256, 256, 4096)),
    ("attn_o", 4096, 4096, 6656, (6656,)),
    ("odd_m_single_pass", 4097, 6656, 6656, (6656,)),
    ("tiny_m_15", 15, 6656, 8704, (4096, 256, 256, 4096)),
    ("tiny_m_1", 1, 4096, 6656, (6656,)),
)


def _mean_rel_err(actual: torch.Tensor, reference: torch.Tensor) -> float:
    diff = (actual.float() - reference.float()).abs()
    denom = reference.float().abs().clamp(min=1e-6)
    return float((diff / denom).mean().item())


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def test_triton_fp8_primitives_parity() -> None:
    gen = torch.Generator(device="cuda").manual_seed(11)
    for n_rows in (1, 15, 256):
        for n_cols in (64, 4096, 6656, 8704, 19968):
            for dtype in (torch.bfloat16, torch.float16):
                x = torch.randn((n_rows, n_cols), generator=gen, device="cuda", dtype=dtype) * 2.0
                if n_rows > 1:
                    x[0].zero_()

                q, s = quantize_rowwise_fp8(x)
                xf = x.float()
                ref_s = (xf.abs().amax(dim=-1, keepdim=True) * (1.0 / fl.FP8_E4M3_MAX)).clamp(min=fl.FP8_SCALE_EPS)
                ref_q = (xf / ref_s).clamp(-fl.FP8_E4M3_MAX, fl.FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                torch.testing.assert_close(s, ref_s, atol=1e-6, rtol=1e-5)
                assert fro_rel_err(q.float(), ref_q.float()) < 1e-3

                ws = torch.rand((n_cols,), generator=gen, device="cuda", dtype=torch.float32) * 3.0 + 0.1
                dq, ds = scale_and_quantize_rowwise_fp8(x, ws)
                zf = xf * ws.unsqueeze(0)
                ref_ds = (zf.abs().amax(dim=-1, keepdim=True) * (1.0 / fl.FP8_E4M3_MAX)).clamp(min=fl.FP8_SCALE_EPS)
                ref_dq = (zf / ref_ds).clamp(-fl.FP8_E4M3_MAX, fl.FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                torch.testing.assert_close(ds, ref_ds, atol=1e-6, rtol=1e-5)
                assert fro_rel_err(dq.float(), ref_dq.float()) < 1e-3

                deq = dequantize_rowwise_fp8(q, s, dtype)
                ref_deq = (q.float() * s).to(dtype)
                torch.testing.assert_close(deq, ref_deq, atol=0.0, rtol=0.0)

                w_col = transpose_fp8_col_major(q)
                assert w_col.shape == (n_rows, n_cols) and w_col.stride() == (1, n_rows)
                assert torch.equal(w_col.view(torch.uint8), q.view(torch.uint8))


def test_release_shapes_accuracy_and_lora_grads() -> None:
    if not supports_frozen_fp8_device(torch.device("cuda")):
        print("SKIP: GPU compute capability < (9, 0)")
        return

    rank = 16
    scaling = 2.0
    for dtype in (torch.bfloat16, torch.float16):
        gen = torch.Generator(device="cuda").manual_seed(29)
        for label, m_dim, k_dim, n_dim, slice_dims in _RELEASE_SHAPES:
            if dtype == torch.float16 and label not in ("mlp_down", "attn_o"):
                continue
            w = torch.randn((n_dim, k_dim), generator=gen, device="cuda", dtype=dtype) * (k_dim**-0.5)
            x_base = torch.randn((m_dim, k_dim), generator=gen, device="cuda", dtype=dtype)
            cot = torch.randn((m_dim, n_dim), generator=gen, device="cuda", dtype=dtype)

            lora_specs = []
            wa_list = []
            wb_list = []
            offset = 0
            for length in slice_dims:
                lora_specs.append((offset, length, scaling))
                wa_list.append(torch.randn((rank, k_dim), generator=gen, device="cuda", dtype=dtype) * 0.02)
                wb_list.append(torch.randn((length, rank), generator=gen, device="cuda", dtype=dtype) * 0.02)
                offset += length

            # BF16/FP16 reference via PackedLinearWithLoRA.
            x_ref = x_base.clone().requires_grad_(True)
            wa_ref = [t.clone().requires_grad_(True) for t in wa_list]
            wb_ref = [t.clone().requires_grad_(True) for t in wb_list]
            pairs_ref = []
            for wa, wb in zip(wa_ref, wb_ref, strict=True):
                pairs_ref.extend([torch.nn.functional.linear(x_ref, wa), wb])
            out_ref = PackedLinearWithLoRA.apply(x_ref, w, tuple(lora_specs), *pairs_ref)
            out_ref.backward(cot)

            fp8_w = FrozenFP8Weight.from_tensor(w)
            for mode in ("bf16_bwd", "fp8_bwd"):
                x_f = x_base.clone().requires_grad_(True)
                wa_f = [t.clone().requires_grad_(True) for t in wa_list]
                wb_f = [t.clone().requires_grad_(True) for t in wb_list]
                pairs_f = []
                for wa, wb in zip(wa_f, wb_f, strict=True):
                    pairs_f.extend([torch.nn.functional.linear(x_f, wa), wb])
                out_f = FrozenFP8LinearWithLoRA.apply(x_f, fp8_w, mode, tuple(lora_specs), *pairs_f)
                out_f.backward(cot)

                fwd_fro = fro_rel_err(out_f, out_ref)
                dx_fro = fro_rel_err(x_f.grad, x_ref.grad)
                dwa_fro = max(fro_rel_err(a.grad, r.grad) for a, r in zip(wa_f, wa_ref, strict=True))
                dwb_fro = max(fro_rel_err(b.grad, r.grad) for b, r in zip(wb_f, wb_ref, strict=True))
                fwd_mean = _mean_rel_err(out_f, out_ref)
                dx_mean = _mean_rel_err(x_f.grad, x_ref.grad)
                print(
                    f"[accuracy] {label} {dtype} {mode}: "
                    f"fwd_fro={fwd_fro:.4f} (mean={fwd_mean:.4f}) "
                    f"dx_fro={dx_fro:.4f} (mean={dx_mean:.4f}) "
                    f"dwa_fro={dwa_fro:.2e} dwb_fro={dwb_fro:.2e}"
                )
                assert fwd_fro < 0.04, f"{label} {dtype} {mode} fwd_fro={fwd_fro:.4f}"
                assert dx_fro < 0.05, f"{label} {dtype} {mode} dx_fro={dx_fro:.4f}"
                assert dwa_fro < 1e-4, f"{label} {dtype} {mode} dwa_fro={dwa_fro:.4e}"
                assert dwb_fro < 1e-4, f"{label} {dtype} {mode} dwb_fro={dwb_fro:.4e}"


def test_packed_peft_vram_savings_and_warmup() -> None:
    if not supports_frozen_fp8_device(torch.device("cuda")):
        print("SKIP: GPU compute capability < (9, 0)")
        return

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(6656, 19968, bias=False)
            self.mlp.up_proj = nn.Linear(6656, 19968, bias=False)
            self.mlp.down_proj = nn.Linear(19968, 6656, bias=False)

    torch.cuda.empty_cache()
    torch.manual_seed(3)
    base = _Block().to(device="cuda", dtype=torch.bfloat16)
    for p in base.parameters():
        p.requires_grad_(False)
    peft_model = get_peft_model(
        base,
        LoraConfig(r=16, lora_alpha=32, target_modules=r"mlp\.(gate_proj|up_proj|down_proj)"),
    ).train()

    # Verify warm_frozen_fp8_kernels + warm_lora_dropout_kernels prevent mid-step Triton recompilation.
    _clear_kernel_caches()
    with env_pinned("HALO_FROZEN_FP8_BASE", "fp8_bwd"):
        warm_frozen_fp8_kernels(peft_model)
        warm_lora_dropout_kernels(peft_model)
    warm_count = _compiled_binaries()
    assert warm_count > 0, "warm_frozen_fp8_kernels compiled nothing"

    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated()

    mlp = peft_model.base_model.model.mlp
    for seq in (15, 512, 1024):
        x = torch.randn((1, seq, 6656), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        gate_up = run_packed_projection(
            mlp, "_halo_packed_gate_up_w", (mlp.gate_proj, mlp.up_proj), x, fp8_mode="fp8_bwd"
        )
        assert gate_up is not None and isinstance(mlp._halo_packed_gate_up_w, FrozenFP8PackedBase)
        h = gate_up[..., :19968]
        out = run_packed_projection(mlp, "_halo_packed_down_w", (mlp.down_proj,), h, fp8_mode="fp8_bwd")
        assert out is not None and isinstance(mlp._halo_packed_down_w, FrozenFP8PackedBase)
        out.sum().backward()
        peft_model.zero_grad(set_to_none=True)
        del x, gate_up, h, out

    assert _compiled_binaries() == warm_count, (
        f"recompiled {_compiled_binaries() - warm_count} FP8 Triton binaries after warm-up"
    )

    torch.cuda.synchronize()
    alloc_after = torch.cuda.memory_allocated()
    saved_mib = (alloc_before - alloc_after) / (1024**2)
    print(
        f"[vram] 1-layer MLP BF16={alloc_before / 1024**2:.1f} MiB -> FP8={alloc_after / 1024**2:.1f} MiB (saved {saved_mib:.1f} MiB)"
    )
    assert saved_mib > 350.0, f"expected >350 MiB saved on 1-layer MLP, got {saved_mib:.1f} MiB"

    # state_dict and merge_and_unload restore full BF16 weights cleanly.
    sd = peft_model.state_dict()
    assert sd["base_model.model.mlp.gate_proj.base_layer.weight"].shape == (19968, 6656)
    assert sd["base_model.model.mlp.down_proj.base_layer.weight"].shape == (6656, 19968)
    merged = copy.deepcopy(peft_model).merge_and_unload()
    assert merged.mlp.gate_proj.weight.shape == (19968, 6656)
    assert merged.mlp.down_proj.weight.shape == (6656, 19968)


def test_microbenchmark_speedup() -> None:
    if not supports_frozen_fp8_device(torch.device("cuda")):
        print("SKIP: GPU compute capability < (9, 0)")
        return

    rank = 16
    warmup_iters = 5
    bench_iters = 20

    def _time_ms(fn) -> float:
        for _ in range(warmup_iters):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(bench_iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / bench_iters

    for label, m_dim, k_dim, n_dim, slice_dims in (
        ("mlp_gate_up [4096x6656->39936]", 4096, 6656, 39936, (19968, 19968)),
        ("mlp_down    [4096x19968->6656]", 4096, 19968, 6656, (6656,)),
    ):
        w = torch.randn((n_dim, k_dim), device="cuda", dtype=torch.bfloat16) * (k_dim**-0.5)
        fp8_w = FrozenFP8Weight.from_tensor(w)
        x = torch.randn((m_dim, k_dim), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        cot = torch.randn((m_dim, n_dim), device="cuda", dtype=torch.bfloat16)
        specs = []
        pairs = []
        offset = 0
        for length in slice_dims:
            specs.append((offset, length, 2.0))
            pairs.append(torch.randn((m_dim, rank), device="cuda", dtype=torch.bfloat16, requires_grad=True))
            pairs.append(torch.randn((length, rank), device="cuda", dtype=torch.bfloat16, requires_grad=True))
            offset += length
        specs_t = tuple(specs)

        def _run_bf16():
            y = PackedLinearWithLoRA.apply(x, w, specs_t, *pairs)
            y.backward(cot)
            x.grad = None
            for p in pairs:
                p.grad = None

        def _run_fp8(mode):
            y = FrozenFP8LinearWithLoRA.apply(x, fp8_w, mode, specs_t, *pairs)
            y.backward(cot)
            x.grad = None
            for p in pairs:
                p.grad = None

        t_bf16 = _time_ms(_run_bf16)
        t_bf16_bwd = _time_ms(lambda: _run_fp8("bf16_bwd"))
        t_fp8_bwd = _time_ms(lambda: _run_fp8("fp8_bwd"))
        print(
            f"[bench] {label}: bf16={t_bf16:.3f} ms | "
            f"bf16_bwd={t_bf16_bwd:.3f} ms ({t_bf16 / t_bf16_bwd:.2f}x) | "
            f"fp8_bwd={t_fp8_bwd:.3f} ms ({t_bf16 / t_fp8_bwd:.2f}x)"
        )


def test_x_source_activation_pruning_parity() -> None:
    if not supports_frozen_fp8_device(torch.device("cuda")):
        print("SKIP: GPU compute capability < (9, 0)")
        return

    gen = torch.Generator(device="cuda").manual_seed(79)
    m, k, n_out, rank = 1024, 4096, 4096, 32
    dtype = torch.bfloat16
    w_base = torch.randn((n_out, k), generator=gen, device="cuda", dtype=dtype) * (k**-0.5)
    fp8_w = FrozenFP8Weight.from_tensor(w_base)
    wa_init = torch.randn((rank, k), generator=gen, device="cuda", dtype=dtype) * 0.02
    wb_init = torch.randn((n_out, rank), generator=gen, device="cuda", dtype=dtype) * 0.02
    cot = torch.randn((m, n_out), generator=gen, device="cuda", dtype=dtype)
    specs = ((0, n_out, 2.0),)

    h = torch.randn((m, k), generator=gen, device="cuda", dtype=dtype) * 0.5
    w_norm = torch.randn((k,), generator=gen, device="cuda", dtype=dtype) * 0.2
    rstd = torch.rsqrt(h.float().pow(2).mean(dim=-1) + 1e-5)
    x_rms = ((h.float() * rstd[:, None]) * (1.0 + w_norm.float()[None, :])).to(dtype)

    gate_up = torch.randn((m, 2 * k), generator=gen, device="cuda", dtype=dtype) * 0.5
    g_h, u_h = gate_up[:, :k].float(), gate_up[:, k:].float()
    x_glu = (g_h * torch.sigmoid(g_h) * u_h).to(dtype)

    attn_out = torch.randn((m, k), generator=gen, device="cuda", dtype=dtype) * 0.5
    qkvg = torch.randn((m, 2 * k + 512), generator=gen, device="cuda", dtype=dtype) * 0.5
    gate = qkvg[:, k + 512 :]
    x_sig = (attn_out.float() * torch.sigmoid(gate.float())).to(dtype)

    for label, x_val, x_src in (
        ("centered_rms", x_rms, (X_SRC_CENTERED_RMSNORM, h, w_norm, rstd)),
        ("packed_silu", x_glu, (X_SRC_PACKED_SILU_MUL, gate_up)),
        ("sigmoid_mul", x_sig, (X_SRC_SIGMOID_MUL, attn_out, gate)),
    ):
        for p in (0.0, 0.05):
            for use_fp8 in (False, True):
                x_ref = x_val.clone().requires_grad_(True)
                wa_ref = wa_init.clone().requires_grad_(True)
                wb_ref = wb_init.clone().requires_grad_(True)
                torch.manual_seed(1234)
                if use_fp8:
                    out_ref = FrozenFP8LinearWithFusedLoRA.apply(x_ref, fp8_w, "fp8_bwd", specs, p, wa_ref, wb_ref)
                else:
                    out_ref = PackedLinearWithFusedLoRA.apply(x_ref, w_base, specs, p, wa_ref, wb_ref)
                out_ref.backward(cot)

                x_pruned = x_val.clone().requires_grad_(True)
                wa_pruned = wa_init.clone().requires_grad_(True)
                wb_pruned = wb_init.clone().requires_grad_(True)
                torch.manual_seed(1234)
                if use_fp8:
                    out_p = FrozenFP8LinearWithFusedLoRA.apply(
                        x_pruned, fp8_w, "fp8_bwd", specs, p, wa_pruned, wb_pruned, x_src
                    )
                else:
                    out_p = PackedLinearWithFusedLoRA.apply(x_pruned, w_base, specs, p, wa_pruned, wb_pruned, x_src)
                saved_ptrs = {t.data_ptr() for t in out_p.grad_fn.saved_tensors}
                assert x_pruned.data_ptr() not in saved_ptrs, f"{label} unexpectedly saved x_2d!"
                out_p.backward(cot)

                assert torch.equal(out_p, out_ref), f"{label} p={p} fp8={use_fp8} fwd mismatch"
                assert torch.equal(x_pruned.grad, x_ref.grad), f"{label} p={p} fp8={use_fp8} dx mismatch"
                assert torch.equal(wb_pruned.grad, wb_ref.grad), f"{label} p={p} fp8={use_fp8} dwb mismatch"
                dwa_err = fro_rel_err(wa_pruned.grad, wa_ref.grad)
                assert dwa_err < 2.5e-2, f"{label} p={p} fp8={use_fp8} dwa_err={dwa_err:.4e}"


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
