"""CUDA LoRA parity, independent Philox mapping, transform reconstruction, spill and warmup checks."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial
from itertools import product
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels import lora_dropout_linear as ld
from halo.kernels.frozen_lora_linear import FrozenLinearWithFusedLoRA
from halo.kernels.lora_dropout_linear import fused_add_dropout_lora_a_dx_ as add_dx
from halo.kernels.lora_dropout_linear import fused_dropout_lora_a_dwa as dwa
from halo.kernels.lora_dropout_linear import fused_dropout_lora_a_fwd as fwd
from halo.kernels.muse_glimmer import packed_silu_mul_fused, packed_silu_mul_with_fp8_saved
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.triton_inspection import after_warmup, assert_bytes, cuda_randn

BF16, FP16, FP32, FP8 = torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn
DTYPE_TOLS = ((FP32, 1e-5), (FP16, 2e-2), (BF16, 2.5e-2))
_GROUPED = ld._lora_dropout_fwd_kernel, ld._lora_dropout_dwa_kernel, ld._lora_dropout_dx_kernel
LORA_KERNELS = (*_GROUPED, ld._grouped_split_reduce_cast_kernel)


@triton.jit
def _ref_philox_mask_kernel(out, m: tl.int32, k: tl.int32, seed: tl.int64, offset: tl.int64, threshold: tl.int32):
    rows, cols = tl.program_id(0) * 64 + tl.arange(0, 64), tl.program_id(1) * 64 + tl.arange(0, 64)
    octet = (rows[:, None].to(tl.int64) + offset) * tl.cdiv(k, 8) + (cols[None, :] // 8).to(tl.int64)
    a, b, c, d = tl.randint4x(seed, octet, n_rounds=7)
    pair = (cols[None, :] % 8) // 2
    word = tl.where(pair == 0, a, tl.where(pair == 1, b, tl.where(pair == 2, c, d))).to(tl.uint32, bitcast=True)
    lane = tl.where(cols[None, :] % 2 == 0, word & 0xFFFF, word >> 16).to(tl.int32)
    dest = out + rows[:, None].to(tl.int64) * k + cols[None, :]
    tl.store(dest, (lane >= threshold).to(tl.float32), mask=(rows[:, None] < m) & (cols[None, :] < k))


def ref_mask(m, k, p, seed, *, row_offset=0):
    if not p:
        return torch.ones((m, k), device="cuda", dtype=FP32)
    out = torch.empty((m, k), device="cuda", dtype=FP32)
    signed = (seed + (1 << 63)) % (1 << 64) - (1 << 63)
    _ref_philox_mask_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 64))](out, m, k, signed, row_offset, round(p * 65536))
    return out


@triton.jit
def _probe(x, out, m, k, seed: tl.int64, offset: tl.int64, th, wide: tl.constexpr, bm: tl.constexpr, bk: tl.constexpr):
    rows, cols = tl.program_id(0) * bm + tl.arange(0, bm), tl.program_id(1) * bk + tl.arange(0, bk)
    idx = rows[:, None].to(tl.int64) * k + cols[None, :]
    mask = (rows[:, None] < m) & (cols[None, :] < k)
    val = tl.load(x + idx, mask=mask, other=0.0)
    kept = ld._philox_drop_8x(val, 0.0, seed, rows, tl.program_id(1), tl.cdiv(k, 8), offset, th, True, wide, bm, bk)
    tl.store(out + idx, kept, mask=mask)


def _tiles_and_empty():
    m, k = 67, 137
    x = torch.arange(1, m * k + 1, device="cuda", dtype=FP32).reshape(m, k)
    x[:, 1::8], x[:, 2::8], x[:, 3::8] = torch.nan, torch.inf, -torch.inf
    for seed, ro in ((0, 0), (-1, -7), ((1 << 63) + 17, 600_000_000)):
        expected = torch.where(ref_mask(m, k, 0.3, seed, row_offset=ro).bool(), x, 0.0)
        for bm, bk in ((32, 32), (32, 64), (64, 64), (64, 128)):
            actual, wide = torch.empty_like(x), ld._use_i64_philox_offset(m, k, bm, bk, ro)
            args = ld._normalize_seed(seed), ro, ld._dropout_thresh_u16(0.3)
            _probe[(triton.cdiv(m, bm), triton.cdiv(k, bk))](x, actual, m, k, *args, wide, bm, bk)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    for m, k in ((0, 65), (33, 0)):
        x = cuda_randn(m, k)
        ws, gs = tuple(cuda_randn(64, k) for _ in range(3)), tuple(cuda_randn(m, 64) for _ in range(3))
        args = 0.05, (1, 2, 3)
        for outputs, shape in ((fwd(x, ws, *args), (m, 64)), (dwa(x, gs, *args), (64, k))):
            assert len(outputs) == 3 and all(o.shape == shape and not o.count_nonzero() for o in outputs)
        assert add_dx(x, gs, ws, *args) is x


def _close(actual, expected, tol, label):
    assert (err := fro_rel_err(actual, expected)) < tol, (label, err, tol)


def _parity(dtype, tol):
    rand = partial(cuda_randn, gen=torch.Generator(device="cuda").manual_seed(23), dtype=dtype, scale=0.5)
    no_drop = ((1, 19968, 2048, 0.0), (2, 6656, 4096, 0.0), (3, 6656, 2048, 0.0))
    for n, k, m, p in (*no_drop, *((i, 2304, 1029, 0.05) for i in (1, 2, 3))):
        x, dx0 = rand(m, k, grad=True), rand(m, k)
        ws = tuple(rand(64, k, scale=0.2, grad=True) for _ in range(n))
        gs, gen = tuple(rand(m, 64) for _ in range(n)), torch.Generator().manual_seed(100 + n)
        seeds = ld.sample_lora_dropout_seeds(n, generator=gen) if p else (0,) * n
        assert ld.supports_fused_lora_dropout_linear(x, ws, p)
        outs = ld.fused_dropout_lora_a_group(x, ws, p, seeds=seeds)
        torch.autograd.backward(outs, gs)
        dx = dx0.clone()
        assert add_dx(dx, gs, ws, p, seeds) is dx
        rx, *rws = (t.detach().float().requires_grad_() for t in (x, *ws))
        refs = [F.linear(rx * ref_mask(m, k, p, s) * (1 / (1 - p)), w) for s, w in zip(seeds, rws, strict=True)]
        torch.autograd.backward(refs, [g.float() for g in gs])
        for i in range(n):
            _close(outs[i], refs[i], tol, ("fwd", n, p, i))
            _close(ws[i].grad, rws[i].grad, tol, ("dwa", n, p, i))
        _close(x.grad, rx.grad, tol, ("dx", n, p))
        _close(dx, dx0.float() + rx.grad, tol, ("dx_ip", n, p))
        if dtype == BF16 and n >= 2 and p:
            dx.copy_(dx0)
            ld._launch_dx(dx, gs, ws, p, seeds, 0, accumulate=True, large_m_override=True)
            _close(dx, dx0.float() + rx.grad, tol, ("dx_large_m", n, p))


def _determinism_distribution_and_overflow():
    rand = partial(cuda_randn, gen=torch.Generator(device="cuda").manual_seed(31))
    x, ws, gs = rand(4096, 6656), [rand(64, 6656) for _ in range(3)], [rand(4096, 64) for _ in range(3)]
    dx0, seeds = rand(4096, 6656), (123456789012345, 987654321098765, (1 << 62) + 77)

    def run_once():
        return *fwd(x, ws, 0.05, seeds), *dwa(x, gs, 0.05, seeds), add_dx(dx0.clone(), gs, ws, 0.05, seeds)

    assert all(torch.equal(a, b) for a, b in zip(run_once(), run_once(), strict=True))
    rand = partial(rand, dtype=FP32, scale=0.25)
    x, w = rand(2048, 4096), rand(64, 4096)
    mean, var = F.linear(x, w), F.linear(x.square(), w.square()).mean().item()
    for p in (0.05, 0.3):
        q = 1 - p
        a, b = (ref_mask(*x.shape, p, s) for s in (10001, 20002))
        assert abs(a.mean().item() - q) < 2e-3 and abs((a * b).mean().item() - q * q) < 3e-3
        diffs = (fwd(x, [w], p, [10_000_000 + t * 997])[0] - mean for t in range(16))
        assert abs(sum(d.square().mean().item() for d in diffs) / 16 / (p / q * var) - 1) < 0.03

    seed, ro = (1 << 62) + 987654321, 2_000_000
    mask = ref_mask(128, 19968, 0.3, seed, row_offset=ro)
    assert not torch.equal(mask, ref_mask(128, 19968, 0.3, seed, row_offset=ro - ((1 << 32) // 2496)))
    x, w, g = (rand(*shape, scale=0.2) for shape in ((128, 19968), (64, 19968), (128, 64)))
    xe = x * mask / 0.7
    _close(fwd(x, [w], 0.3, [seed], row_offset=ro)[0], F.linear(xe, w), 1e-4, "i64 fwd")
    _close(dwa(x, [g], 0.3, [seed], row_offset=ro)[0], g.T @ xe, 1e-4, "i64 dwa")
    _close(ld.fused_dropout_lora_a_dx([g], [w], 0.3, [seed], row_offset=ro), (g @ w) * mask / 0.7, 1e-4, "i64 dx")


def activation_cases(rand, m, k):
    """FP32 references for LoRA activation reconstruction, including a strided attention gate."""
    h, wn = rand(m, k, scale=0.5), rand(k, scale=0.2)
    rstd = torch.rsqrt(h.float().square().mean(-1) + 1e-5)
    gu = rand(m, 2 * k, scale=0.5)
    g, u = gu.float().chunk(2, -1)
    ao, gate = rand(m, k, scale=0.5), rand(m, 2 * k + 512, scale=0.5)[:, k + 512 :]
    return (
        (h.float() * rstd[:, None] * (1 + wn.float()), (ld.X_SRC_CENTERED_RMSNORM, h, wn, rstd)),
        (g * g.sigmoid() * u, (ld.X_SRC_PACKED_SILU_MUL, gu)),
        (ao.float() * gate.float().sigmoid(), (ld.X_SRC_SIGMOID_MUL, ao, gate)),
    )


def _transforms():
    gen, m, k = torch.Generator(device="cuda").manual_seed(67), 1029, 4096
    for dt, tol in DTYPE_TOLS:
        rand = partial(cuda_randn, gen=gen, dtype=dt, scale=0.5)
        gs = [rand(m, 64, scale=0.3) for _ in range(2)]
        project = partial(dwa, d_ha_list=gs, p=0.05, seeds=(70001, 70002), scalings=(2.0, 0.5))
        for expected, source in activation_cases(rand, m, k):
            for a, b in zip(project(None, x_source=source), project(expected.to(dt)), strict=True):
                _close(a, b, tol, (source[0], dt))

    m, k, n = 513, 19968, 128
    for dt in (BF16, FP16):
        rand = partial(cuda_randn, gen=gen, dtype=dt, scale=0.01)
        gu = rand(m, 2 * k, scale=0.5, grad=True)
        y, _, _, values, scale = packed_silu_mul_with_fp8_saved(gu)
        base, wa, wb = rand(n, k), rand(64, k, grad=True), rand(n, 64, grad=True)
        source = (ld.X_SRC_PACKED_SILU_MUL_FP8, values, scale)
        out = FrozenLinearWithFusedLoRA.apply(y, base, ((0, n, 1.0),), 0.05, wa, wb, source)
        saved = {t.untyped_storage().data_ptr() for t in out.grad_fn.saved_tensors}
        for t in (values, scale, gu, y):
            assert (t.untyped_storage().data_ptr() in saved) == (t is values or t is scale)
        grad = torch.ones_like(out)
        (actual,) = torch.autograd.grad(out, (wa,), grad)
        ref = dwa(None, (grad @ wb.detach(),), 0.05, out.grad_fn.seeds, x_source=(ld.X_SRC_PACKED_SILU_MUL, gu))
        _close(actual, ref[0], 0.05, ("fp8 gate_up", dt))
    if torch.cuda.get_device_capability() == (12, 0):
        _runtime_spills(m, k)


def _runtime_spills(m, k):
    ones = partial(torch.ones, device="cuda", dtype=BF16)
    x, w, g = ones(m, 6656), ones(64, 6656), ones(m, 64)
    packed = (ld.X_SRC_PACKED_SILU_MUL_FP8, x.new_zeros((m, 2 * k), dtype=FP8), ones(m, 2, dtype=FP32))
    q, scale = x.to(FP8), ones(m, 1, dtype=FP32)
    rms = (ld.X_SRC_CENTERED_RMSNORM, q, ones(6656), scale[:, 0])
    compiled = []

    def capture(original, *args, **kwargs):
        compiled.append(c := original(*args, **kwargs))
        return c

    with ExitStack() as stack:
        for kernel in _GROUPED:
            stack.enter_context(patch.object(kernel, "run", partial(capture, kernel.run)))
        seeds = (70001, 70002, 70003)
        for p, split in product((0.0, 0.05), (1, 2)):
            ld._launch_dwa(None, (g,), p, seeds[:1], 0, x_source=packed, split_m_override=split)
            assert compiled[-1].metadata.num_stages == (2 if split > 1 else 1)
        ld._launch_dwa(None, (g,) * 3, 0.05, seeds, 0, x_source=rms, split_m_override=2)
        for split in (1, 2):
            ld._launch_dwa(None, (g, g), 0.0, seeds[:2], 0, x_source=rms, split_m_override=split)
        for n in (1, 2, 3):
            for split in (1, 2):
                ld._launch_fwd(x, (w,) * n, 0.05, seeds[:n], 0, split_k_override=split)
                for p in (0.0, 0.05):
                    ld._launch_fwd(q, (w,) * n, p, seeds[:n], 0, split_k_override=split, x_scale=scale)
            dx_args = (g,) * n, (w,) * n, 0.05, seeds[:n], 0
            for large in (False, True) if n > 1 else (False,):
                ld._launch_dx(x.clone(), *dx_args, accumulate=True, large_m_override=large)
    assert len(compiled) == 30 and all(c.n_spills == 0 for c in compiled), [(c.n_regs, c.n_spills) for c in compiled]


def _salted_spills():
    salt = torch.ones(1, device="cuda", dtype=torch.int64)
    compiled = []

    def inspect(original, *args, **kwargs):
        assert kwargs["HAS_SEED_SALT"] and kwargs["seed_salt_ptr"] is salt
        kernel = original(*args, **kwargs)
        compiled.append((kernel, kwargs))
        return kernel

    with ExitStack() as stack, ld.lora_dropout_seed_salt(salt):
        for kernel in _GROUPED:
            stack.enter_context(patch.object(kernel, "run", partial(inspect, kernel.run)))
        ld.warm_lora_dropout_linear(salt.device, BF16, dropout_modes=(True,))
    # Three group sizes, both splits, two forward formats and six dW sources, plus ten dX modes.
    assert len(compiled) == 3 * 2 * (2 + 6) + 10
    spills = [(c.name, c.n_regs, c.n_spills, kw) for c, kw in compiled if c.n_spills]
    assert not spills, spills


def _salted_replay():
    # With an identity projection each output exposes the entire branch's dropout mask.
    x = torch.ones((128, 64), device="cuda", dtype=BF16, requires_grad=True)
    ws = tuple(torch.eye(64, device="cuda", dtype=BF16, requires_grad=True) for _ in range(3))
    gen = torch.Generator(device="cuda").manual_seed(718)
    gs = tuple(cuda_randn(*x.shape, gen=gen) for _ in ws)
    seeds = (70001, 80003, 90007)
    salt = torch.zeros(1, device="cuda", dtype=torch.int64)
    stream, pool = torch.cuda.Stream(), torch.cuda.graph_pool_handle()
    fwd_graph, bwd_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    project = partial(ld.fused_dropout_lora_a_group, x, ws, p=0.5)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), ld.lora_dropout_seed_salt(salt):
        torch.autograd.grad(project(seeds=seeds), (x, *ws), gs)
        with torch.cuda.graph(fwd_graph, pool=pool, stream=stream):
            outputs = project(seeds=seeds)
        with torch.cuda.graph(bwd_graph, pool=pool, stream=stream):
            grads = torch.autograd.grad(outputs, (x, *ws), gs)
    torch.cuda.current_stream().wait_stream(stream)
    previous = None
    for value in (17, (1 << 60) + 17):
        salt.fill_(value)
        fwd_graph.replay()
        bwd_graph.replay()
        eager = project(seeds=tuple(seed ^ value for seed in seeds))
        assert_bytes(outputs, eager)
        assert_bytes(grads, torch.autograd.grad(eager, (x, *ws), gs))
        if previous is not None:
            assert all(not torch.equal(a, b) for a, b in zip(previous, outputs, strict=True))
        previous = tuple(t.detach().clone() for t in outputs)


def _fp8_forward(dtype):
    rand = partial(cuda_randn, gen=torch.Generator(device="cuda").manual_seed(91), dtype=dtype)
    for k in (192, 19968):
        gu = rand(37, 2 * k)
        _, (q, scale), _ = packed_silu_mul_fused(gu, emit_bf16=False, save_fp8_gu=True)
        decoded = (q.float() * scale).to(dtype)
        if k == 192:
            identity = torch.eye(k, dtype=dtype, device="cuda").chunk(3)
            recovered = fwd(q, identity, 0.0, (0, 0, 0), x_scale=scale)
            assert torch.equal(torch.cat(recovered, dim=1), decoded)
        else:
            gate, up = gu.float().chunk(2, dim=1)
            y = F.silu(gate) * up
            torch.testing.assert_close(scale, y.abs().amax(1, keepdim=True) / 448, rtol=1e-6, atol=0)
            _close(decoded, y, 0.03, ("FP8 SiLU", dtype))
        ws = [rand(64, k) for _ in range(3)]
        for n, p in product((1, 2, 3), (0.0, 0.05)):
            project = partial(fwd, w_a_list=ws[:n], p=p, seeds=(17, 31, 43)[:n], row_offset=11)
            actual, ref = project(q, x_scale=scale), project(decoded)
            for a, b in zip(actual, ref, strict=True):
                _close(a, b, 1e-4, ("FP8 forward", dtype, k, n, p))


def _warmup():
    warm = partial(ld.warm_lora_dropout_linear, torch.device("cuda"), BF16, branch_counts=(1, 2, 3), ranks=(48, 64))
    short = ((1, 2304, 1), (37, 4096, 2), (512, 6656, 3), (4097, 6656, 3))
    with after_warmup(LORA_KERNELS, warm):
        _fp8_forward(BF16)
        for m, k, n in (*short, (8192, 19968, 1), (8192, 6656, 2), (8192, 6656, 3)):
            x = cuda_randn(m, k)
            ranks = (48, 64, 48) if m == 4097 else (64,) * n
            ws, gs = [cuda_randn(r, k) for r in ranks], [cuda_randn(m, r) for r in ranks]
            dx, z, s = torch.zeros_like(x), x.new_zeros((k,)), torch.ones(m, device="cuda")
            sources = [(ld.X_SRC_CENTERED_RMSNORM, h, z, s) for h in (x, x.to(FP8))]
            if n == 1:
                gu = x.new_zeros((m, 2 * k))
                sources += [(ld.X_SRC_PACKED_SILU_MUL, gu), (ld.X_SRC_SIGMOID_MUL, x, x)]
                sources.append((ld.X_SRC_PACKED_SILU_MUL_FP8, gu.to(FP8), s.new_ones((m, 2))))
            for p in (0.0, 0.05):
                seeds = tuple((1 << 50) + 17 * i + m % 13 for i in range(n)) if p else (0,) * n
                fwd(x, ws, p, seeds)
                dwa(x, gs, p, seeds)
                for source in sources:
                    dwa(None, gs, p, seeds, x_source=source)
                add_dx(dx, gs, ws, p, seeds)


@gpu_test_main(exact_world_size=1, prefix="lora_dropout_linear", partial_state=False)
def run(ctx):
    checks = {}
    torch.set_float32_matmul_precision("highest")
    for dt, tol in DTYPE_TOLS:
        record_check(checks, f"p0_and_dropout_parity[{dt}]", partial(_parity, dt, tol))
    record_check(checks, "fp8_forward_fp16", partial(_fp8_forward, FP16))
    if torch.cuda.get_device_capability() == (12, 0):
        record_check(checks, "salted_spills", _salted_spills)
    record_check(checks, "salted_replay", _salted_replay)
    for fn in (_tiles_and_empty, _determinism_distribution_and_overflow, _transforms, _warmup):
        record_check(checks, fn.__name__.lstrip("_"), fn)
    return {"checks": checks}


if __name__ == "__main__":
    run()
