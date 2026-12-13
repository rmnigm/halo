"""Blackwell NVFP4 byte encoding, streaming and cached GEMMs, warmup, and spill checks."""

from functools import partial
from itertools import product

import torch
import torch.nn as nn

from halo.env import env_pinned
from halo.kernels import frozen_nvfp4_linear as nv
from halo.kernels.frozen_lora_linear import FrozenFP8Weight, fp8_rowwise_backward_dx
from halo.kernels.frozen_nvfp4_linear import quantize_nvfp4_swizzled as quantize
from tests.common.harness import cuda_syncs_are_errors, gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.triton_inspection import after_warmup, assert_bytes, cuda_randn

BF16, FP8, U8 = torch.bfloat16, torch.float8_e4m3fn, torch.uint8
_TYPES = (BF16, torch.float16)


def _quantization():
    gen = torch.Generator().manual_seed(211)
    for dt, (m, k) in product(_TYPES, ((1, 16), (127, 80), (257, 6656))):
        x = torch.randn(m, 2 * k, generator=gen, dtype=dt)[:, ::2]
        x[0, :16] = 0
        assert_bytes(quantize(x.cuda(memory_format=torch.preserve_format)), quantize(x))
    pairs = [v for a in (0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5) for v in (a, -a)]
    q, _, gs = quantize(torch.tensor([[*pairs, 5.0, 6.0, 2688.0, *([0.0] * 15)]], dtype=BF16, device="cuda"))
    assert q.view(U8)[0, :8].tolist() == [0x80, 0x80, 0xA2, 0xA2, 0xC4, 0xC4, 0xE6, 0x76] and gs == 1


def _streaming_and_spills():
    rand = partial(cuda_randn, gen=torch.Generator(device="cuda").manual_seed(241))
    for dt in _TYPES:
        x = rand(131, 512, dtype=dt)
        for v in (x, x[:, ::2]):
            exp = v.abs().amax().float()
            assert torch.equal(nv.nvfp4_abs_amax(v), exp)
            with cuda_syncs_are_errors():
                actual = nv.nvfp4_abs_amax(v)
            assert torch.equal(actual, exp)
            assert_bytes(quantize(v), quantize(v, amax=exp))
    for sp in (0.0, torch.inf, -torch.inf, torch.nan):
        x = torch.full((4, 32), float(sp != 0), device="cuda", dtype=BF16)
        x[2, 7] = sp
        torch.testing.assert_close(nv.nvfp4_abs_amax(x).item(), abs(sp), equal_nan=True, rtol=0, atol=0)
    for n, k in ((48, 17), (128, 128), (192, 128), (1280, 128), (8704, 6656), (6656, 19968), (39936, 6656)):
        w = rand(n, k, scale=0.1)
        if n >= 128:
            w[0].zero_()
        fw = FrozenFP8Weight.from_tensor(w)
        gs = nv.nvfp4_bwd_global_scale_from_fp8_scale(fw.w_scale)
        payload = nv.quantize_bwd_from_fp8(fw.w_fp8, fw.w_scale, global_scale=gs)
        assert torch.equal(payload[2], gs)
        if n <= 1280:
            assert_bytes(payload, nv.quantize_bwd_from_fp8(fw.w_fp8.cpu(), fw.w_scale.cpu(), global_scale=gs.cpu()))

    cache = nv._quantize_bwd_from_fp8_kernel.device_caches[torch.cuda.current_device()][0]
    assert cache and all(c.n_spills == 0 for c in cache.values())
    w, dy = rand(512, 256, scale=0.15), rand(129, 512)
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        fw = FrozenFP8Weight.from_tensor(w)
        dx = fp8_rowwise_backward_dx(dy, fw)
        for cached in (False, True):
            if cached:
                assert fw.cache_col_major() == nv.nvfp4_quantized_nbytes(256, 512)
            with cuda_syncs_are_errors():
                out = fp8_rowwise_backward_dx(dy, fw)
            assert torch.equal(dx, out) and (fw.w_nvfp4_bwd_cache is not None) == cached
        assert fro_rel_err(dx, dy @ w) < 0.16
        assert torch.equal(nv.nvfp4_mm_prequant(*quantize(dy), *fw.w_nvfp4_bwd_cache, dy.dtype), dx)
        assert torch.equal(nv.nvfp4_mm(dy, *fw.w_nvfp4_bwd_cache, amax=nv.nvfp4_abs_amax(dy)), dx)
        fw.clear_col_major_cache()
        assert fw.w_nvfp4_bwd_cache is None


def warm_nvfp4(kernels, warm):
    def prepare():
        with env_pinned("HALO_FROZEN_FP8_BASE", "1"), env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
            warm(nn.ModuleList(nn.Linear(128, 128, bias=False, device="cuda", dtype=dt) for dt in _TYPES))

    return after_warmup(kernels, prepare)


def _warmup():
    kernels = (nv._global_scale_kernel, nv._quantize_nvfp4_kernel, nv._quantize_bwd_from_fp8_kernel)
    with warm_nvfp4(kernels, nv.warm_frozen_nvfp4_kernels):
        for dt, (m, k, n) in product(_TYPES, ((1, 128, 256), (17, 256, 128), (129, 384, 512))):
            w = torch.zeros(n, k, device="cuda", dtype=FP8)
            payload = nv.quantize_bwd_from_fp8(w, torch.ones(n, device="cuda"), out_dtype=dt)
            nv.nvfp4_mm(torch.ones(m, n, device="cuda", dtype=dt), *payload)


@gpu_test_main(exact_world_size=1, prefix="frozen_nvfp4_linear", partial_state=False)
def run(ctx):
    torch.set_float32_matmul_precision("highest")
    checks = {}
    for fn in (_quantization, _streaming_and_spills, _warmup):
        record_check(checks, fn.__name__.lstrip("_"), fn)
    return {"checks": checks}


if __name__ == "__main__":
    if nv.supports_frozen_nvfp4_device(torch.device("cuda")):
        run()
    else:
        print("SKIP: frozen NVFP4 requires Blackwell SM100+ and float4_e2m1fn_x2 support")
