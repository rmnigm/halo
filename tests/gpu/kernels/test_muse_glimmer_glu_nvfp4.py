"""GLU NVFP4 backward parity, delayed amax scaling, warmup, synchronization, and live register budgets."""

from functools import partial
from unittest.mock import patch

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo.env import env_pinned
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import frozen_nvfp4_linear as nv
from halo.kernels import muse_glimmer as mk
from halo.kernels import muse_glimmer_glu_nvfp4 as glu
from halo.kernels.muse_glimmer_glu_nvfp4 import packed_silu_mul_bwd_nvfp4 as backward
from tests.common.harness import cuda_syncs_are_errors, gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.triton_inspection import assert_bytes, cuda_randn
from tests.gpu.kernels.test_frozen_nvfp4_linear import warm_nvfp4

BF16, FP16, FP8, U8 = torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.uint8
_QUANT_TOL = 0.14


def _backward_ema():
    gen = torch.Generator(device="cuda").manual_seed(601)
    cases = ((0, 128, BF16), (17, 128, BF16), (128, 256, BF16), (17, 128, FP16))
    for fp8 in (False, True):
        for m, k, dt in cases if fp8 else (*cases, (4096, 19968, BF16)):
            rand = partial(cuda_randn, gen=gen, dtype=dt)
            fw, ema = fl.FrozenFP8Weight.from_tensor(rand(2 * k, 128)), 0.0
            for step, scale in enumerate((1.0, 2.5, 0.4, 3.0)):
                gu, dy = rand(m, 2 * k, scale=0.5), rand(m, k, scale=scale)
                scales = None
                if fp8:
                    halves = [fl.quantize_rowwise_fp8(t) for t in gu.chunk(2, 1)]
                    gu, scales = (torch.cat(pair, 1).contiguous() for pair in zip(*halves, strict=True))
                dgu, payload, amax = backward(gu, dy, fw, gu_scale=scales, out_dtype=dt)
                assert dgu.shape == (m, 2 * k) and dgu.dtype == dt
                if not m:
                    assert payload is amax is fw.dgu_amax_ema is None
                    continue
                gate, up = gu.float().chunk(2, 1)
                if fp8:
                    gate, up = gate * scales[:, :1], up * scales[:, 1:]
                sig, d = gate.sigmoid(), dy.float()
                act = gate * sig
                ref = torch.cat((d * up * (sig + act * (1 - sig)), d * act), 1).to(dt)
                torch.testing.assert_close(dgu, ref, rtol=0.01, atol=0.02)
                actual, state = dgu.abs().amax().float().item(), fw.dgu_amax_ema
                assert state.shape == (3,) and state[2].item() == 0
                if step == 0:
                    assert payload is None and abs(amax.item() - actual) <= 1e-6
                else:
                    q, s, gs = payload
                    assert amax is None and q.dtype == torch.float4_e2m1fn_x2 and q.shape == (m, k) and s.dtype == FP8
                    assert gs.ndim == 0 and gs.dtype == torch.float32 and torch.isfinite(gs) and gs > 0
                    logical = nv.unswizzle_nvfp4_scales(s, m, k // 8)
                    assert torch.equal(s.view(U8), nv.swizzle_nvfp4_scales(logical).view(U8))
                    assert fro_rel_err(nv._dequantize_eager(*payload), dgu) < _QUANT_TOL
                ema = max(actual, 0.5 * ema)
                assert abs(state[0].item() - ema) <= (1e-5 * max(1.0, ema) if step else 1e-6)
    rand = partial(cuda_randn, gen=gen)
    gu, dy = (rand(32, n, scale=0.5) for n in (256, 128))
    nan, inf = dy.clone(), dy.clone()
    nan[3, 7], inf[3, 7] = torch.nan, torch.inf
    for x, grad in ((torch.zeros_like(gu), torch.zeros_like(dy)), (gu, nan)):
        fw = fl.FrozenFP8Weight.from_tensor(rand(256, 128))
        _, pq, amax = backward(x, grad, fw)
        assert pq is None and fw.dgu_amax_ema[0].item() == 0
        assert torch.isnan(amax) if grad is nan else amax.item() == 0
        for step in range(2):
            dgu, pq, _ = backward(gu, dy, fw)
            rebuilt = nv._dequantize_eager(*pq)
            assert torch.isfinite(rebuilt).all() and fro_rel_err(rebuilt, dgu) < _QUANT_TOL
            if not step:
                before = fw.dgu_amax_ema[0].item()
                for x, g, check in ((gu, nan, torch.isnan), (torch.ones_like(gu), inf, torch.isposinf)):
                    assert check(backward(x, g, fw)[1][2]) and fw.dgu_amax_ema[0].item() == before


def _autograd():
    rand = partial(cuda_randn, gen=torch.Generator(device="cuda").manual_seed(607))
    with env_pinned("HALO_FROZEN_FP8_BASE", "1"), env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        fw = fl.FrozenFP8Weight.from_tensor(rand(512, 256, scale=0.0625))
        fw.cache_col_major()
        for m in (1024, 2048):
            y, out, saved = mk.packed_silu_mul_fused(rand(m, 512, grad=True), save_fp8_gu=True, nvfp4_weight=fw)
            assert out is not None and saved is not None
            y.backward(torch.randn_like(y) if m == 1024 else y.new_ones(()).expand_as(y))
            assert (fw.dgu_amax_ema is not None) == (m == 2048)
        tiny = ((17, True, True, False), (17, True, True, True), (128, False, True, False), (64, True, False, False))
        large = ((4096, 6656, 19968, True, True, False), (128, 6656, 19968, False, True, True))
        for m, h, k, cache, emit, save in (*((n, 256, 256, *f) for n, *f in tiny), *large):
            w = rand(2 * k, h, scale=h**-0.5)
            fw, ref = (fl.FrozenFP8Weight.from_tensor(w) for _ in range(2))
            if cache:
                fw.cache_col_major()
                ref.cache_col_major()
            lora = [rand(*shape, scale=0.02) for shape in ((16, h), (k, 16)) * 2]
            specs = ((0, k, 1.5), (k, k, 1.5))
            with patch.object(glu, "GLU_NVFP4_MIN_TOKENS", 1 if m < 2048 else glu.GLU_NVFP4_MIN_TOKENS):
                for step in range(2 if k == 19968 else 4):
                    x, cot = rand(m, h), rand(m, k, scale=0.5 + 0.3 * step)

                    def project(weight):
                        inputs = [t.clone().requires_grad_() for t in (x, *lora)]
                        return fl.FrozenLinearWithFusedLoRA.apply(inputs[0], weight, specs, 0.0, *inputs[1:]), inputs

                    gu, inputs = project(fw)
                    y, out, saved = mk.packed_silu_mul_fused(gu, emit_fp8=emit, save_fp8_gu=save, nvfp4_weight=fw)
                    assert (saved is not None) == save
                    y.backward(cot)
                    gu, refs = project(ref)
                    if emit:
                        fn = mk.packed_silu_mul_with_fp8_saved if save else mk.packed_silu_mul_with_fp8
                        expected, *pair = fn(gu)
                        assert_bytes(out, pair[:2])
                    else:
                        expected = (nn.functional.silu(gu[:, :k].float()) * gu[:, k:].float()).to(gu.dtype)
                        assert out is None
                    expected.backward(cot)
                    assert torch.equal(y, expected) and fw.dgu_amax_ema is not None, (m, k, step)
                    for i, (a, b) in enumerate(zip(inputs, refs, strict=True)):
                        assert fro_rel_err(a.grad, b.grad) < (1e-3 if i else 0.09), (m, k, step, i)
                    assert not fl._precomputed_grad_nvfp4._entries
            del fw, ref, w


def _fused_lora_tiles():
    gen = torch.Generator(device="cuda").manual_seed(613)
    for dt in (BF16, FP16):
        rand = partial(cuda_randn, gen=gen, dtype=dt)
        for m, k, rank in ((17, 64, 1), (129, 192, 23), (257, 128, 32), (1031, 256, 48), (2048, 256, 64)):
            gu, dy = rand(m, 2 * k), rand(m, k)
            ha, wb = [rand(m, rank) for _ in range(2)], [rand(k, rank) for _ in range(2)]
            handoff = (*ha, *wb, 1.5, 0.25, dt, torch.float32)
            for fp8 in (False, True):
                x, sc = (gu.to(FP8), rand(m, 2).float()) if fp8 else (gu, None)
                fw = fl.FrozenFP8Weight.from_tensor(rand(2 * k, 128))
                backward(x, dy, fw, gu_scale=sc)
                initial = fw.dgu_amax_ema.clone()
                dgu, expected, _ = backward(x, dy, fw, gu_scale=sc)
                expected_state, fw.dgu_amax_ema = fw.dgu_amax_ema, initial
                payload, *grads = glu.packed_silu_mul_bwd_nvfp4_lora(x, dy, fw, handoff, gu_scale=sc)
                assert_bytes(payload, expected)
                assert_bytes(fw.dgu_amax_ema, expected_state)
                for i, ((dha, dwb), g) in enumerate(zip(grads, dgu.chunk(2, 1), strict=True)):
                    assert dha.dtype == dt and dwb.dtype == handoff[6 + i]
                    ref_ha = (g.float() @ wb[i].float()).to(dt)
                    ref_wb = ((g.float().T @ ha[i].float()) * handoff[4 + i]).to(dwb.dtype)
                    assert fro_rel_err(dha, ref_ha) < 1e-3 and fro_rel_err(dwb, ref_wb) < 1e-3
    if torch.cuda.get_device_capability() == (12, 0):
        compiled = glu._packed_silu_mul_bwd_nvfp4_lora_kernel.device_caches[torch.cuda.current_device()][0].values()
        assert compiled and all(c.n_spills == 0 for c in compiled)


def _fused_lora_autograd():
    rand = partial(cuda_randn, gen=torch.Generator(device="cuda").manual_seed(619))
    specs = ((0, 256, 1.5), (256, 256, 0.5))
    inputs = [rand(1, 2049, 128, grad=True)]
    inputs += [rand(*shape, scale=0.02, grad=True) for shape in ((64, 128), (256, 64)) * 2]
    w = rand(512, 128, scale=0.0625)

    def project(x, *pairs, fw, fuse, save):
        box = []
        with fl.capture_lora_b_handoff(box):
            gu = fl.FrozenLinearWithFusedLoRA.apply(x, fw, specs, 0.05, *pairs)
        assert len(box) == 1
        return mk.packed_silu_mul_fused(
            gu, save_fp8_gu=save, nvfp4_weight=fw, lora_b_handoff=box[0] if fuse else None
        )[0]

    with env_pinned("HALO_FROZEN_FP8_BASE", "1"), env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        for replay in (None, False, True):
            weights = [fl.FrozenFP8Weight.from_tensor(w) for _ in range(2)]
            for step in range(2):
                cot, results = rand(1, 2049, 256), []
                for i, fw in enumerate(weights):
                    torch.manual_seed(631 + step)
                    for t in inputs:
                        t.grad = None
                    fn = partial(project, fw=fw, fuse=bool(i), save=replay is not None)
                    y = fn(*inputs) if replay is None else checkpoint(fn, *inputs, use_reentrant=replay)
                    with patch.object(
                        mk, "register_precomputed_grad_fused_glu", wraps=fl.register_precomputed_grad_fused_glu
                    ) as reg:
                        y.backward(cot)
                    results.append(tuple(t.grad for t in inputs))
                    assert reg.call_count == int(i and step)
                    if reg.called:
                        dummy = reg.call_args.args[0]
                        assert dummy.stride() == (0, 0, 0) and dummy.untyped_storage().nbytes() == 2
                        assert fl.pop_precomputed_grad_fused_glu(dummy) is None
                for actual, expected in zip(*results, strict=True):
                    assert fro_rel_err(actual, expected) < 1e-3


def _warmup_and_spills():
    kernels = (
        glu._advance_amax_ema_kernel,
        glu._packed_silu_mul_bwd_nvfp4_kernel,
        glu._packed_silu_mul_bwd_nvfp4_lora_kernel,
    )
    with env_pinned("HALO_MUSE_GLIMMER_KERNELS", "1"), warm_nvfp4(kernels, glu.warm_muse_glimmer_glu_nvfp4_kernels):
        for dt in (BF16, FP16):
            ones = partial(torch.ones, device="cuda", dtype=dt)
            for m, k in ((1, 128), (17, 256), (128, 19968)):
                fw = fl.FrozenFP8Weight.from_tensor(ones(2 * k, 128))
                gu, dy = ones(m, 2 * k), ones(m, k)
                with cuda_syncs_are_errors():
                    for _ in range(2):
                        backward(gu, dy, fw)
            for m in (17, 129, 2049):
                gu, dy = ones(m, 512), ones(m, 256)
                fw = fl.FrozenFP8Weight.from_tensor(ones(512, 128))
                backward(gu, dy, fw)
                handoff = (ones(m, 64), ones(m, 64), ones(256, 64), ones(256, 64), 1.5, 0.5, dt, dt)
                for x, sc in ((gu, None), (gu.to(FP8), ones(m, 2, dtype=torch.float32))):
                    with cuda_syncs_are_errors():
                        glu.packed_silu_mul_bwd_nvfp4_lora(x, dy, fw, handoff, gu_scale=sc)
    if torch.cuda.get_device_capability() == (12, 0):
        compiled = kernels[2].device_caches[torch.cuda.current_device()][0].values()
        assert len(compiled) >= 8 and all(c.n_spills == 0 for c in compiled)
    zeros = partial(torch.zeros, device="cuda")
    dy, gs, dgu = zeros(128, 128, dtype=BF16), torch.ones((), device="cuda"), zeros(128, 256, dtype=BF16)
    q, sc, amax = zeros(128, 128, dtype=U8), zeros(2048, dtype=FP8), zeros((), dtype=torch.int32)
    for fp8 in (False, True):
        gu, scales = zeros(128, 256, dtype=FP8 if fp8 else BF16), torch.ones(128, 2, device="cuda") if fp8 else None
        args = (gu, scales, dy, gs, dgu, q, sc, amax, 128, 128, 256, 2 if fp8 else 0, 128, 4)
        opts = {"num_warps": glu.GLU_NVFP4_NUM_WARPS, "num_stages": 2, "enable_fp_fusion": False}
        c = kernels[1][(4, 2)](*args, glu.GLU_NVFP4_BM, glu.GLU_NVFP4_BN, True, fp8, **opts)
        assert c.n_spills == 0 and c.n_regs <= 64


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_glu_nvfp4", partial_state=False)
def run(ctx):
    torch.set_float32_matmul_precision("highest")
    checks = {}
    for fn in (_backward_ema, _autograd, _fused_lora_tiles, _fused_lora_autograd, _warmup_and_spills):
        record_check(checks, fn.__name__.lstrip("_"), fn)
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    if not nv.supports_frozen_nvfp4_device(torch.device("cuda")):
        print("SKIP: Muse Glimmer GLU-NVFP4 requires Blackwell SM100+ and float4_e2m1fn_x2 support")
    else:
        run()
