"""Triton offline compilation, register budgets, and CUDA runtime cache checks."""

import re
import subprocess
from contextlib import contextmanager

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def compile_ptx(kernel, arch, pointers, constants, *, aligned=False, **options):
    """Compile using ordered pointer types and the kernel's scalar annotations (untyped indices are i32)."""
    ptrs = dict(zip((n for n in kernel.arg_names if n.endswith("_ptr")), pointers, strict=True))
    types = ptrs | dict.fromkeys(constants, "constexpr")
    sig = {p.name: types.get(p.name) or p.annotation_type or "i32" for p in kernel.params}
    vec = {n for n in kernel.arg_names if n in ptrs or n.startswith("stride_") or n == "K"}
    attrs = {(i,): [["tt.divisibility", 16]] for i, n in enumerate(kernel.arg_names) if aligned and n in vec}
    src = ASTSource(kernel, signature=sig, constexprs=constants, attrs=attrs)
    c = triton.compile(src, target=GPUTarget("cuda", arch, 32), options=options)
    assert f'ttg.target = "cuda:{arch}"' in c.asm["ttgir"] and c.metadata.shared <= 98304
    return c.asm["ptx"]


def assert_no_spills(ptx, tmp_path, max_regs=None):
    src, ptxas = tmp_path / "kernel.ptx", triton.knobs.nvidia.ptxas.path
    src.write_text(ptx)
    cmd = [ptxas, "-v", "--regAllocOptLevel=2", "--gpu-name=sm_120a", src, "-o", src.with_suffix(".cubin")]
    log = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    assert spills and all(a == b == "0" for a, b in spills), log
    if max_regs is not None:
        regs = re.findall(r"Used (\d+) registers", log)
        assert regs and max(map(int, regs)) <= max_regs, log


def assert_bytes(actual, expected):
    """Match shape, dtype and every bit, including signed zeros and NaN payloads."""
    pairs = ((actual, expected),) if isinstance(actual, torch.Tensor) else zip(actual, expected, strict=True)
    for a, b in pairs:
        assert a is not None and b is not None and a.shape == b.shape and a.dtype == b.dtype
        x, y = (t.contiguous().view(-1).view(torch.uint8) for t in (a, b))
        assert torch.equal(x.to(y.device), y)


def cuda_randn(*shape, gen=None, dtype=torch.bfloat16, scale=1.0, grad=False):
    x = torch.randn(*shape, generator=gen, device="cuda", dtype=dtype)
    return (x if scale == 1.0 else x * scale).requires_grad_(grad)


@contextmanager
def after_warmup(kernels, warm, *, check_spills=False):
    """Start cold and ensure runtime launches use only the binaries compiled by warm()."""
    dev = torch.cuda.current_device()
    for fn in kernels:
        fn.device_caches.clear()
    warm()
    warmed = {fn: set(fn.device_caches[dev][0]) for fn in kernels}
    assert any(warmed.values())
    yield
    for fn, keys in warmed.items():
        cache = fn.device_caches[dev][0]
        assert keys == cache.keys(), fn.__name__
        if check_spills:
            spills = [c.n_spills for c in cache.values()]
            assert spills and all(n == 0 for n in spills), (fn.__name__, spills)
