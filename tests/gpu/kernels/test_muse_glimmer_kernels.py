#!/usr/bin/env python
"""CUDA Triton parity, determinism, warm-up, zero-spill and tiny-model checks for Muse Glimmer's fused kernels."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.env import env_pinned, muse_glimmer_fused_head_enabled
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import frozen_nvfp4_linear as nvfp4
from halo.kernels import muse_glimmer as mk
from halo.kernels.frozen_lora_linear import FrozenFP8Weight, supports_frozen_fp8_device
from halo.kernels.fused_glu import GluCombine
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_dropout_linear import X_SRC_CENTERED_RMSNORM, X_SRC_PACKED_SILU_MUL, X_SRC_SIGMOID_MUL
from halo.kernels.muse_glimmer_head import _SPARSE_COMPACTION_MIN_TOKENS, fused_muse_head_loss
from halo.models.attention.selection import flash_kernel, preferred_flash_impl
from halo.models.families import muse_glimmer as _mg
from halo.models.families import muse_glimmer_head as _mghf
from halo.models.head_transform import MuseHeadTransform
from halo.models.packed_lora import FrozenQuantizedPackedBase, restore_all_packed_base_weights
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

BF16, FP32 = torch.bfloat16, torch.float32
_H, _HQ, _HK, _D = 6656, 32, 2, 128
_QK_SCALE, _RMS_EPS, _POST_EPS = 3.87, 1e-5, 1e-8
_SEQS, _DTYPE_TOLS = (1024, 4097), ((FP32, 1e-5), (BF16, 2e-2))
_PAT = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
_KERNELS = (
    mk._centered_rms_norm_fwd_kernel,
    mk._centered_rms_norm_bwd_kernel,
    mk._fused_post_norm_add_pre_norm_fwd_kernel,
    mk._fused_post_norm_add_pre_norm_bwd_kernel,
    mk._qk_norm_rope_fwd_kernel,
    mk._qk_norm_rope_bwd_kernel,
    mk._qkvg_split_norm_rope_bwd_kernel,
    mk._sigmoid_mul_fwd_kernel,
    mk._sigmoid_mul_bwd_kernel,
    mk._packed_silu_mul_fp8_fwd_kernel,
    mk._packed_silu_mul_bwd_kernel,
)


def _cr(*shape: int, gen=None, dtype: torch.dtype = BF16, scale: float = 1.0, grad: bool = False) -> torch.Tensor:
    t = torch.randn(*shape, generator=gen, device="cuda", dtype=dtype)
    return (t * scale if scale != 1.0 else t).requires_grad_(grad)


def _ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * (1.0 + w.float())


def _ref_qk(q, k, cos, sin, eps, scale, *, head_first=True):
    qf, kf = q.float(), k.float()
    uq = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * scale
    uk = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if cos is not None and sin is not None:
        cf, sf, h = cos.float().unsqueeze(2), sin.float().unsqueeze(2), q.shape[-1] // 2
        uq = uq * cf + torch.cat((-uq[..., h:], uq[..., :h]), dim=-1) * sf
        uk = uk * cf + torch.cat((-uk[..., h:], uk[..., :h]), dim=-1) * sf
    return (uq.transpose(1, 2), uk.transpose(1, 2)) if head_first else (uq, uk)


def _close_rel(actual: torch.Tensor, ref: torch.Tensor, tol: float, label: str) -> None:
    err = fro_rel_err(actual, ref)
    assert err < tol, f"{label}: fro_rel_err={err:.3e} >= {tol:.3e}"


def _grads_close(got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor], tol: float, tag: str) -> None:
    for n, rg in ref.items():
        if rg.norm() > 0:
            _close_rel(got[n], rg, tol, f"{tag} {n}")


def _assert_bitwise(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


@contextmanager
def _muse_env(flag: str, *, head: str = "0", fp8: str = "0"):
    with (
        env_pinned("HALO_MUSE_GLIMMER_KERNELS", flag),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_HEAD", head),
        env_pinned("HALO_FROZEN_FP8_BASE", fp8),
    ):
        yield


def _check_rms_mode(mode: str, dtype: torch.dtype, tol: float, hidden: int = _H) -> None:
    gen = torch.Generator(device="cuda").manual_seed({"rms": 11, "post": 13, "sw": 17}[mode])
    for seq in _SEQS:
        for tw in (False, True):
            bs = _cr(1, seq, hidden, gen=gen, dtype=dtype)
            bw, ch = _cr(hidden, gen=gen, dtype=dtype, scale=0.2), _cr(1, seq, hidden, gen=gen, dtype=dtype)
            ch_s = ch.clone()
            s, w = bs.clone().requires_grad_(True), bw.clone().requires_grad_(tw)
            rs, rw = bs.float().clone().requires_grad_(True), bw.float().clone().requires_grad_(tw)
            tag = f"{mode}[{dtype},S={seq},H={hidden},tw={tw}]"
            if mode == "rms":
                y, ry = mk.centered_rms_norm(s, w, _RMS_EPS), _ref_rms(rs, rw, _RMS_EPS)
                y.backward(ch)
                ry.backward(ch.float())
                assert torch.equal(ch, ch_s) and (tw or w.grad is None)
                _close_rel(y, ry, tol, f"{tag} fwd")
                _close_rel(s.grad, rs.grad, tol, f"{tag} dx")
                if tw:
                    _close_rel(w.grad, rw.grad, tol, f"{tag} dw")
            elif mode == "post":
                br = _cr(1, seq, hidden, gen=gen, dtype=dtype)
                r, rr = br.clone().requires_grad_(True), br.float().clone().requires_grad_(True)
                out, rout = mk.fused_post_norm_add(s, r, w, _POST_EPS), rr + _ref_rms(rs, rw, _POST_EPS)
                out.backward(ch)
                rout.backward(ch.float())
                assert torch.equal(ch, ch_s) and (tw or w.grad is None)
                for lbl, a, b in (("fwd", out, rout), ("ds", s.grad, rs.grad), ("dr", r.grad, rr.grad)):
                    _close_rel(a, b, tol, f"{tag} {lbl}")
                if tw:
                    _close_rel(w.grad, rw.grad, tol, f"{tag} dw")
            else:
                br = _cr(1, seq, hidden, gen=gen, dtype=dtype)
                bwpr, cp = _cr(hidden, gen=gen, dtype=dtype, scale=0.2), _cr(1, seq, hidden, gen=gen, dtype=dtype)
                cp_s = cp.clone()
                r, wpr = br.clone().requires_grad_(True), bwpr.clone().requires_grad_(tw)
                rr, rwpr = br.float().clone().requires_grad_(True), bwpr.float().clone().requires_grad_(tw)
                hm, pr = mk.fused_post_norm_add_pre_norm(s, r, w, _POST_EPS, wpr, _RMS_EPS)
                torch.autograd.backward((hm, pr), (ch, cp))
                rh = rr + _ref_rms(rs, rw, _POST_EPS)
                rp = _ref_rms(rh, rwpr, _RMS_EPS)
                torch.autograd.backward((rh, rp), (ch.float(), cp.float()))
                assert torch.equal(ch, ch_s) and torch.equal(cp, cp_s)
                for lbl, a, b in (("h", hm, rh), ("p", pr, rp), ("ds", s.grad, rs.grad), ("dr", r.grad, rr.grad)):
                    _close_rel(a, b, tol, f"{tag} {lbl}")
                if tw:
                    _close_rel(w.grad, rw.grad, tol, f"{tag} dwp")
                    _close_rel(wpr.grad, rwpr.grad, tol, f"{tag} dwpr")
                else:
                    assert w.grad is None and wpr.grad is None


def _check_qk_norm_rope_parity(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(19)
    for seq in _SEQS:
        for hf in (True, False):
            for has_rope in (True, False):
                bq, bk = _cr(1, seq, _HQ, _D, gen=gen, dtype=dtype), _cr(1, seq, _HK, _D, gen=gen, dtype=dtype)
                ang = _cr(1, seq, _D // 2, gen=gen, dtype=FP32) if has_rope else None
                cos = torch.cat([ang.cos(), ang.cos()], dim=-1).to(dtype) if has_rope else None
                sin = torch.cat([ang.sin(), ang.sin()], dim=-1).to(dtype) if has_rope else None
                q_sh, k_sh = ((1, _HQ, seq, _D), (1, _HK, seq, _D)) if hf else ((1, seq, _HQ, _D), (1, seq, _HK, _D))
                cq, ck = _cr(*q_sh, gen=gen, dtype=dtype), _cr(*k_sh, gen=gen, dtype=dtype)
                q, k = bq.clone().requires_grad_(True), bk.clone().requires_grad_(True)
                oq, ok = mk.qk_norm_rope(q, k, cos, sin, _RMS_EPS, _QK_SCALE, head_first=hf)
                torch.autograd.backward((oq, ok), (cq, ck))
                rq, rk = bq.float().requires_grad_(True), bk.float().requires_grad_(True)
                roq, rok = _ref_qk(rq, rk, cos, sin, _RMS_EPS, _QK_SCALE, head_first=hf)
                torch.autograd.backward((roq, rok), (cq.float(), ck.float()))
                assert oq.shape == q_sh and ok.shape == k_sh
                for lbl, a, b in (("oq", oq, roq), ("ok", ok, rok), ("dq", q.grad, rq.grad), ("dk", k.grad, rk.grad)):
                    _close_rel(a, b, tol, f"qk[{dtype},S={seq},hf={hf},rope={has_rope}] {lbl}")


def _check_sigmoid_mul_parity(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(23)
    w, tot = _HQ * _D, 2 * _HQ * _D + 2 * _HK * _D
    for seq in _SEQS:
        for strided in (False, True):
            ba, bg = _cr(1, seq, w, gen=gen, dtype=dtype), _cr(1, seq, w, gen=gen, dtype=dtype)
            cot, a = _cr(1, seq, w, gen=gen, dtype=dtype), ba.clone().requires_grad_(True)
            if strided:
                buf = _cr(1, seq, tot, gen=gen, dtype=dtype)
                buf[..., tot - w :].copy_(bg)
                g = buf[..., tot - w :].detach().requires_grad_(True)
            else:
                g = bg.clone().requires_grad_(True)
            out = mk.sigmoid_mul(a, g)
            out.backward(cot)
            ra, rg = ba.float().requires_grad_(True), bg.float().requires_grad_(True)
            rout = ra * torch.sigmoid(rg)
            rout.backward(cot.float())
            for lbl, x, r in (("fwd", out, rout), ("da", a.grad, ra.grad), ("dg", g.grad, rg.grad)):
                _close_rel(x, r, tol, f"sig[{dtype},S={seq},str={strided}] {lbl}")


def _check_bitwise_determinism() -> None:
    gen = torch.Generator(device="cuda").manual_seed(29)
    s, r = _cr(1, 1024, _H, gen=gen), _cr(1, 1024, _H, gen=gen)
    wp, wpr = _cr(_H, gen=gen, scale=0.2), _cr(_H, gen=gen, scale=0.2)
    ch, cp = torch.randn_like(s), torch.randn_like(s)

    def run_once():
        s_, r_, wp_, wpr_ = (t.clone().requires_grad_(True) for t in (s, r, wp, wpr))
        h, p = mk.fused_post_norm_add_pre_norm(s_, r_, wp_, _POST_EPS, wpr_, _RMS_EPS)
        torch.autograd.backward((h, p), (ch, cp))
        return h, p, s_.grad, r_.grad, wp_.grad, wpr_.grad

    assert all(torch.equal(a, b) for a, b in zip(run_once(), run_once(), strict=True))


def _compiled_binaries() -> int:
    dev = torch.cuda.current_device()
    return sum(len(fn.device_caches[dev][0]) for fn in _KERNELS)


def _check_warmup_prevents_mid_step_recompilation() -> None:
    class _Cfg:
        model_type, hidden_size, head_dim, num_attention_heads, num_key_value_heads = (
            "muse_glimmer_text",
            _H,
            _D,
            _HQ,
            _HK,
        )
        intermediate_size, rms_norm_eps, post_norm_eps, qk_scale_factor = 19968, _RMS_EPS, _POST_EPS, _QK_SCALE

    dummy = torch.nn.Module()
    dummy.config = _Cfg()
    dummy.norm_w = torch.nn.Parameter(torch.zeros(_H, device="cuda", dtype=BF16))
    for fn in _KERNELS:
        fn.device_caches.clear()
    mk.warm_muse_glimmer_kernels(dummy)
    wc = _compiled_binaries()
    assert wc > 0

    for seq in (1, 37, 512, 1024, 4097):
        for tw in (False, True):
            x, res = _cr(1, seq, _H, grad=True), _cr(1, seq, _H, grad=True)
            wp, wpr = (
                torch.zeros(_H, device="cuda", dtype=BF16, requires_grad=tw),
                torch.zeros(_H, device="cuda", dtype=BF16, requires_grad=tw),
            )
            mk.centered_rms_norm(x, wp, _RMS_EPS).sum().backward()
            mk.fused_post_norm_add(
                x.detach().requires_grad_(), res.detach().requires_grad_(), wp, _POST_EPS
            ).sum().backward()
            hm, pr = mk.fused_post_norm_add_pre_norm(
                x.detach().requires_grad_(), res.detach().requires_grad_(), wp, _POST_EPS, wpr, _RMS_EPS
            )
            (hm.sum() + pr.sum()).backward()
            mk.centered_rms_norm_with_fp8(x, wp, _RMS_EPS)[0].sum().backward()
            hm8, pr8, *_ = mk.fused_post_norm_add_pre_norm_with_fp8(
                x.detach().requires_grad_(), res.detach().requires_grad_(), wp, _POST_EPS, wpr, _RMS_EPS
            )
            (hm8.sum() + pr8.sum()).backward()
        q, k = _cr(1, seq, _HQ, _D, grad=True), _cr(1, seq, _HK, _D, grad=True)
        cos, sin = (
            torch.ones(1, seq, _D, device="cuda", dtype=BF16),
            torch.zeros(1, seq, _D, device="cuda", dtype=BF16),
        )
        for hf in (True, False):
            for c, s in ((cos, sin), (None, None)):
                oq, ok = mk.qk_norm_rope(q, k, c, s, _RMS_EPS, _QK_SCALE, head_first=hf)
                (oq.sum() + ok.sum()).backward()
        qkvg_dims = (_HQ * _D, _HK * _D, _HK * _D, _HQ * _D)
        for c, s in ((cos, sin), (None, None)):
            for emit_amax in (False, True):
                qkvg = _cr(1, seq, sum(qkvg_dims), grad=True)
                outs = mk.qkvg_split_norm_rope_inplace(
                    qkvg, c, s, _RMS_EPS, _QK_SCALE, qkvg_dims=qkvg_dims, head_dim=_D, emit_grad_amax=emit_amax
                )
                sum(o.sum() for o in outs).backward()
                fl.pop_precomputed_grad_amax(qkvg.grad)
        if seq >= 2048 and nvfp4.supports_frozen_nvfp4_device(torch.device("cuda")):
            wp_fr = torch.zeros(_H, device="cuda", dtype=BF16, requires_grad=False)
            for sw in (False, True):
                fw = FrozenFP8Weight.from_tensor(torch.zeros((_H, 128), device="cuda", dtype=BF16))
                for _ in range(2):
                    xn, rn = _cr(1, seq, _H, grad=True), _cr(1, seq, _H, grad=True)
                    if sw:
                        hm_n, pr_n = mk.fused_post_norm_add_pre_norm(
                            xn, rn, wp_fr, _POST_EPS, wp_fr, _RMS_EPS, emit_grad_amax=True, nvfp4_weight=fw
                        )
                        (hm_n.sum() + pr_n.sum()).backward()
                    else:
                        mk.fused_post_norm_add(
                            xn, rn, wp_fr, _POST_EPS, emit_grad_amax=True, nvfp4_weight=fw
                        ).sum().backward()
                    fl.pop_precomputed_grad_amax(xn.grad)
                    fl.pop_precomputed_grad_nvfp4(xn.grad)
        a = _cr(1, seq, _HQ * _D, grad=True)
        mk.sigmoid_mul(a, torch.randn_like(a, requires_grad=True)).sum().backward()
        mk.sigmoid_mul(a, _cr(1, seq, 8704)[..., 4608:].detach().requires_grad_(True)).sum().backward()
        GluCombine.silu().packed(_cr(seq, 2 * 19968, grad=True)).sum().backward()
        mk.sigmoid_mul_with_fp8(a, _cr(1, seq, 8704)[..., 4608:].detach().requires_grad_(True))[0].sum().backward()
        mk.packed_silu_mul_with_fp8(_cr(seq, 2 * 19968, grad=True))[0].sum().backward()
        mk.packed_silu_mul_with_fp8_saved(_cr(seq, 2 * 19968, grad=True))[0].sum().backward()
    assert _compiled_binaries() == wc
    dev = torch.cuda.current_device()
    for fn in _KERNELS:
        for compiled in fn.device_caches[dev][0].values():
            assert compiled.n_spills == 0, f"{fn.__name__} spilled {compiled.n_spills} registers"


def _unique_cuda_bytes(model: torch.nn.Module) -> int:
    seen = {p.untyped_storage().data_ptr(): p.untyped_storage().nbytes() for p in model.parameters()}
    for mod in model.modules():
        for attr in (_mg._PACKED_MLP_ATTR, _mg._PACKED_ATTN_ATTR):
            if isinstance(t := getattr(mod, attr, None), torch.Tensor):
                seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
    return sum(seen.values())


def _make_peft(frozen: torch.nn.Module, drop: float, seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    m = get_peft_model(
        copy.deepcopy(frozen).float(), LoraConfig(r=4, lora_alpha=8, lora_dropout=drop, target_modules=_PAT)
    ).float()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(std=0.05)
    return m


def _check_tiny_muse_glimmer_model_and_lora_parity() -> None:
    _mg.apply_muse_glimmer_patches()
    torch.manual_seed(0)
    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).cuda().float().train()
    base.config._attn_implementation = base.config.text_config._attn_implementation = "sdpa"
    ids = torch.randint(0, base.config.text_config.vocab_size, (2, 16), device="cuda")

    def run_step(m, flag: str, seed: int = 1234):
        m.zero_grad()
        torch.manual_seed(seed)
        with _muse_env(flag):
            loss = m(input_ids=ids, labels=ids, use_cache=False).loss
            loss.backward()
        return loss.item(), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}

    el, eg = run_step(copy.deepcopy(base), "0")
    fl_, fg = run_step(copy.deepcopy(base), "1")
    assert abs(fl_ - el) <= 1e-4 * abs(el) and fg.keys() == eg.keys()
    _grads_close(fg, eg, 1e-4, "tiny grad")

    frozen = copy.deepcopy(base)
    for p in frozen.parameters():
        p.requires_grad_(False)
    pf = copy.deepcopy(frozen)
    pb0, sd0 = _unique_cuda_bytes(pf), {k: v.detach().clone() for k, v in pf.state_dict().items()}
    with _muse_env("1"):
        po = pf(input_ids=ids, labels=ids, use_cache=False).loss.item()
    with _muse_env("0"):
        rpo = copy.deepcopy(frozen)(input_ids=ids, labels=ids, use_cache=False).loss.item()
    assert abs(po - rpo) <= 1e-4 * max(abs(rpo), 1.0) and _unique_cuda_bytes(pf) == pb0
    assert all(torch.equal(v, sd0[k]) for k, v in pf.state_dict().items())

    def _bf16_bound(fg_, eg_, r32, tag):
        for n, ref in r32.items():
            if ref.norm() > 0:
                assert fro_rel_err(fg_[n], ref) <= max(2e-2, 1.6 * fro_rel_err(eg_[n], ref)), f"{tag} {n}"

    def _check_packed(m, b0, s0):
        assert _unique_cuda_bytes(m) == b0 and all(torch.equal(v, s0[k]) for k, v in m.state_dict().items())
        for layer in m.base_model.model.model.language_model.layers:
            mp, ap = getattr(layer.mlp, _mg._PACKED_MLP_ATTR), getattr(layer.self_attn, _mg._PACKED_ATTN_ATTR)
            assert layer.mlp.gate_proj.base_layer.weight.data.data_ptr() == mp.data_ptr()
            assert layer.self_attn.q_proj.base_layer.weight.data.data_ptr() == ap.data_ptr()

    for drop in (0.0, 0.05):
        p32 = _make_peft(frozen, drop, seed=7)
        e32_l, e32_g = run_step(copy.deepcopy(p32), "0", seed=77)
        p32_p = copy.deepcopy(p32)
        b0, s0 = _unique_cuda_bytes(p32_p), {k: v.detach().clone() for k, v in p32_p.state_dict().items()}
        f32_l, f32_g = run_step(p32_p, "1", seed=77)
        _check_packed(p32_p, b0, s0)
        ln = [n for n in f32_g if "lora_" in n]
        assert ln and any("lora_A" in n and f32_g[n].norm() > 0 for n in ln)
        if drop == 0.0:
            assert abs(f32_l - e32_l) <= 1e-4 * max(abs(e32_l), 1.0)
            _grads_close(f32_g, {n: e32_g[n] for n in ln}, 1e-4, "lora32")
        else:
            rl, rg = run_step(p32_p, "1", seed=77)
            assert rl == f32_l and all(torch.equal(rg[n], f32_g[n]) for n in ln)
            gc_m = copy.deepcopy(p32)
            gc_m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            gcl, gcg = run_step(gc_m, "1", seed=77)
            assert abs(gcl - f32_l) <= 1e-4 * max(abs(f32_l), 1.0)
            _grads_close(gcg, {n: f32_g[n] for n in ln}, 1e-4, "gc philox")

        p16 = copy.deepcopy(p32).bfloat16()
        e16_l, e16_g = run_step(copy.deepcopy(p16), "0", seed=77)
        b16, s16 = _unique_cuda_bytes(p16), {k: v.detach().clone() for k, v in p16.state_dict().items()}
        f16_l, f16_g = run_step(p16, "1", seed=77)
        _check_packed(p16, b16, s16)
        if drop == 0.0:
            assert abs(f16_l - e16_l) <= 2e-2 * max(abs(e16_l), 1.0)
            _bf16_bound({n: f16_g[n] for n in ln}, {n: e16_g[n] for n in ln}, {n: e32_g[n] for n in ln}, "lora16")
        else:
            rl16, rg16 = run_step(p16, "1", seed=77)
            assert rl16 == f16_l and all(torch.equal(rg16[n], f16_g[n]) for n in ln)

    flash_impl = preferred_flash_impl()
    try:
        flash_kernel(flash_impl)
        has_flash = True
    except ImportError:
        has_flash = False
    if has_flash:
        fr32 = _make_peft(frozen, 0.0, seed=9)
        _, ref_fg = run_step(copy.deepcopy(fr32), "0", seed=99)
        fp = copy.deepcopy(fr32).bfloat16()
        fp.base_model.model.config._attn_implementation = (
            fp.base_model.model.config.text_config._attn_implementation
        ) = flash_impl
        ef_l, ef_g = run_step(copy.deepcopy(fp), "0", seed=99)
        ff_l, ff_g = run_step(fp, "1", seed=99)
        assert abs(ff_l - ef_l) <= 2e-2 * max(abs(ef_l), 1.0)
        _bf16_bound(ff_g, ef_g, ref_fg, "flash lora")


def _head_ref(bh, bw, labels, tr, *, tw: bool, denom: float):
    vocab, hidden = bw.shape
    st = labels[:, 1:].reshape(-1)
    vm = st != LABEL_IGNORE_INDEX
    rh = torch.nn.Linear(hidden, vocab, bias=False, device="cuda", dtype=FP32)
    rh.weight.data.copy_(bw.float())
    rh.weight.requires_grad_(tw)
    rx = bh.float().clone().requires_grad_(True)
    rl = tr.project(rh, rx[:, :-1, :]).reshape(-1, vocab)
    ref_loss = F.cross_entropy(rl, st, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / denom
    ref_loss.backward()
    ref_acc = ((rl.detach().argmax(dim=-1) == st) & vm).sum().float() / float(int(vm.sum().item()))
    return rx, rh, ref_loss, ref_acc


def _check_fused_muse_head_loss_parity(dtype: torch.dtype, tol: float) -> None:
    assert _SPARSE_COMPACTION_MIN_TOKENS == 2048 and muse_glimmer_fused_head_enabled()
    seq, hidden, vocab = _SPARSE_COMPACTION_MIN_TOKENS + 1, 256, 512
    cfg = MuseGlimmerTextConfig(
        hidden_size=hidden, vocab_size=vocab, output_multiplier=0.19611613513818404, final_logit_softcapping=5.0
    )
    tr, gen = MuseHeadTransform.transform(cfg), torch.Generator(device="cuda").manual_seed(31)
    bh, bw = _cr(1, seq, hidden, gen=gen, dtype=dtype, scale=2.5), _cr(vocab, hidden, gen=gen, dtype=dtype, scale=0.5)
    labels = torch.randint(0, vocab, (1, seq), generator=gen, device="cuda", dtype=torch.long)
    pos = torch.arange(seq - 1, device="cuda")
    labels[:, 1:] = torch.where(pos % 3 == 0, (bh[:, :-1, :].float() @ bw.float().T).argmax(dim=-1), labels[:, 1:])
    labels[:, 1:] = torch.where(pos % 2 == 0, torch.full_like(labels[:, 1:], LABEL_IGNORE_INDEX), labels[:, 1:])
    vc = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item())

    for tw in (False, True):
        for sp in (False, True):
            exp_it = torch.tensor(vc + 512, device="cuda", dtype=torch.long) if sp else (vc + 512)
            for nib in (None, exp_it):
                h, w = bh.clone().requires_grad_(True), bw.clone().requires_grad_(tw)
                loss, acc = fused_muse_head_loss(
                    h,
                    w,
                    labels,
                    output_multiplier=tr.logit_scale,
                    softcap=tr.softcap,
                    num_items_in_batch=nib,
                    sparse_compaction=sp,
                )
                loss.backward()
                denom = float(nib.item() if isinstance(nib, torch.Tensor) else nib) if nib is not None else float(vc)
                rx, rh, ref_loss, ref_acc = _head_ref(bh, bw, labels, tr, tw=tw, denom=denom)
                assert 0.2 < ref_acc.item() < 0.5 and abs(loss.item() - ref_loss.item()) <= tol * max(
                    abs(ref_loss.item()), 1.0
                )
                assert abs(acc.item() - ref_acc.item()) <= (1e-4 if dtype == FP32 else 2e-2)
                assert torch.count_nonzero(h.grad[:, -1, :]) == 0 and (tw or w.grad is None)
                _close_rel(h.grad[:, :-1, :], rx.grad[:, :-1, :], tol, "head dh")
                if tw:
                    _close_rel(w.grad, rh.weight.grad, tol, "head dw")


def _check_tiny_muse_glimmer_head_and_sandwich_parity() -> None:
    _mg.apply_muse_glimmer_patches()
    _mghf.apply_muse_glimmer_head_patch()
    torch.manual_seed(101)
    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).cuda().float().train()
    base.config._attn_implementation = base.config.text_config._attn_implementation = "sdpa"
    vocab, n_layers = base.config.text_config.vocab_size, base.config.text_config.num_hidden_layers
    ids = torch.randint(0, vocab, (2, 16), device="cuda")
    labels = ids.clone()
    labels[:, :6] = LABEL_IGNORE_INDEX

    def run_step(m, flag: str):
        m.zero_grad()
        with (
            _muse_env(flag, head=flag),
            patch.object(_mg, "run_sandwich_decoder_block", wraps=_mg.run_sandwich_decoder_block) as spy,
        ):
            out = m(input_ids=ids, labels=labels, use_cache=False)
            out.loss.backward()
        return out, {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}, spy.call_count

    eo, eg, ec = run_step(copy.deepcopy(base), "0")
    assert ec == 0 and eo.logits is not None
    st = labels[:, 1:].reshape(-1)
    vm = st != LABEL_IGNORE_INDEX
    e_acc = (
        (eo.logits[:, :-1, :].detach().reshape(-1, vocab).argmax(dim=-1) == st) & vm
    ).sum().float() / vm.sum().clamp(min=1).float()

    fo, fg, fc = run_step(copy.deepcopy(base), "1")
    assert fc == n_layers and fo.logits is None and fo.token_accuracy is not None
    assert (
        abs(fo.loss.item() - eo.loss.item()) <= 1e-4 * max(abs(eo.loss.item()), 1.0)
        and abs(fo.token_accuracy.item() - e_acc.item()) <= 1e-4
    )
    _grads_close(fg, eg, 1e-4, "head_sw")

    hm, hits = copy.deepcopy(base), [0]
    h = hm.model.language_model.layers[0].post_attention_layernorm.register_forward_hook(
        lambda *_a: hits.__setitem__(0, hits[0] + 1)
    )
    try:
        ho, hg, hc = run_step(hm, "1")
    finally:
        h.remove()
    assert (
        hits[0] == 1
        and hc == n_layers - 1
        and abs(ho.loss.item() - eo.loss.item()) <= 1e-4 * max(abs(eo.loss.item()), 1.0)
    )
    _grads_close(hg, eg, 1e-4, "hook_sw")

    gm = copy.deepcopy(base)
    gm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    go, gg, gc = run_step(gm, "1")
    assert gc == 2 * n_layers and abs(go.loss.item() - eo.loss.item()) <= 1e-4 * max(abs(eo.loss.item()), 1.0)
    _grads_close(gg, eg, 1e-4, "gc_sw")


def _check_frozen_fp8_muse_head_loss_and_restoration() -> None:
    if not supports_frozen_fp8_device(torch.device("cuda")):
        return
    _mghf.apply_muse_glimmer_head_patch()
    seq, hidden, vocab = _SPARSE_COMPACTION_MIN_TOKENS + 33, 256, 512
    cfg = MuseGlimmerTextConfig(
        hidden_size=hidden, vocab_size=vocab, output_multiplier=0.19611613513818404, final_logit_softcapping=5.0
    )
    tr, gen = MuseHeadTransform.transform(cfg), torch.Generator(device="cuda").manual_seed(41)
    bh, bw = _cr(1, seq, hidden, gen=gen, scale=2.0), _cr(vocab, hidden, gen=gen, scale=0.4)
    labels = torch.randint(0, vocab, (1, seq), generator=gen, device="cuda", dtype=torch.long)
    labels[:, 1::2] = LABEL_IGNORE_INDEX
    rx, _, ref_loss, ref_acc = _head_ref(
        bh, bw, labels, tr, tw=False, denom=float(int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item()))
    )

    fp8_w, empty_w = FrozenFP8Weight.from_tensor(bw), torch.empty((0,), device="cuda", dtype=BF16)
    modes = [("0", 8e-2), *((("1", 0.16),) if nvfp4.supports_frozen_nvfp4_device(torch.device("cuda")) else ())]
    for nvfp4_flag, dx_tol in modes:
        with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", nvfp4_flag):
            for sp in (False, True):
                h = bh.clone().requires_grad_(True)
                loss, acc = fused_muse_head_loss(
                    h,
                    empty_w,
                    labels,
                    output_multiplier=tr.logit_scale,
                    softcap=tr.softcap,
                    sparse_compaction=sp,
                    quantized_weight=fp8_w,
                )
                loss.backward()
                assert abs(loss.item() - ref_loss.item()) <= 5e-2 * max(abs(ref_loss.item()), 1.0)
                assert abs(acc.item() - ref_acc.item()) <= 5e-2 and torch.count_nonzero(h.grad[:, -1, :]) == 0
                _close_rel(h.grad[:, :-1, :], rx.grad[:, :-1, :], dx_tol, f"fp8_head[nvfp4={nvfp4_flag},{sp}] dx")

    torch.manual_seed(43)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).cuda().bfloat16().train()
    model.config._attn_implementation = model.config.text_config._attn_implementation = "sdpa"
    model.lm_head.weight.requires_grad_(False)
    orig_w = model.lm_head.weight.detach().clone()
    ids = torch.randint(0, model.config.text_config.vocab_size, (2, 16), device="cuda")
    with env_pinned("HALO_MUSE_GLIMMER_FUSED_HEAD", "1"), env_pinned("HALO_FROZEN_FP8_BASE", "1"):
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert isinstance(getattr(model, _mghf._PACKED_LM_HEAD_ATTR, None), FrozenQuantizedPackedBase)
    assert model.lm_head.weight.numel() == 0 and model.state_dict()["lm_head.weight"].shape == orig_w.shape
    assert restore_all_packed_base_weights(model) >= 1 and model.lm_head.weight.shape == orig_w.shape
    _close_rel(model.lm_head.weight, orig_w, 5e-2, "restored lm_head")


def _cuda_fp8_producer(kind: str, values, *, fused: bool):
    if kind == "norm":
        x, w = values
        y, rstd, *rest = (
            mk.centered_rms_norm_with_fp8(x, w, _RMS_EPS) if fused else mk.centered_rms_norm_with_rstd(x, w, _RMS_EPS)
        )
        return (y,), tuple(rest) or None, (X_SRC_CENTERED_RMSNORM, x, w, rstd)
    if kind == "sandwich":
        x, residual, w, w_pre = values
        fn = mk.fused_post_norm_add_pre_norm_with_fp8 if fused else mk.fused_post_norm_add_pre_norm_with_rstd
        h, y, rstd, *rest = fn(x, residual, w, _POST_EPS, w_pre, _RMS_EPS)
        return (h, y), tuple(rest) or None, (X_SRC_CENTERED_RMSNORM, h, w_pre, rstd)
    if kind == "sigmoid":
        x, gate = values
        y, *rest = mk.sigmoid_mul_with_fp8(x, gate) if fused else (mk.sigmoid_mul(x, gate),)
        return (y,), tuple(rest) or None, (X_SRC_SIGMOID_MUL, x, gate)
    (packed,) = values
    y, *rest = mk.packed_silu_mul_with_fp8(packed) if fused else (GluCombine.silu().packed(packed),)
    return (y,), tuple(rest) or None, (X_SRC_PACKED_SILU_MUL, packed)


def _cuda_fp8_inputs(kind: str, width: int, *, nonfinite: bool):
    gen = torch.Generator(device="cuda").manual_seed(83)
    x, other = _cr(6, width + 16, gen=gen)[:, 8:-8], _cr(6, width + 16, gen=gen)[:, 8:-8]
    w = _cr(width, gen=gen, scale=0.1)
    x[1].zero_()
    if nonfinite:
        x[2, -1], x[3, 0], x[4, -1] = float("nan"), float("inf"), -float("inf")
    if kind == "norm":
        return x, w
    if kind == "sandwich":
        other[1].zero_()
        return x, other, w, w.clone()
    return (x, other) if kind == "sigmoid" else (torch.cat((other, x), dim=-1),)


def _check_fused_fp8_producer_bitwise_parity() -> None:
    for kind in ("norm", "sandwich", "sigmoid", "silu"):
        for width in (1, 127, 4096, 6656, 8192) if kind != "silu" else (1, 127, 8192, 8193, 19968):
            values = _cuda_fp8_inputs(kind, width, nonfinite=True)
            outputs, pair, _ = _cuda_fp8_producer(kind, values, fused=True)
            expected, _, _ = _cuda_fp8_producer(kind, values, fused=False)
            for actual, ref in zip(
                (*outputs, *pair), (*expected, *fl.quantize_rowwise_fp8(expected[-1])), strict=True
            ):
                _assert_bitwise(actual, ref)
            assert torch.count_nonzero(pair[0][1].float()) == 0 and torch.isnan(pair[0][2].float()).all()


def _check_fused_fp8_lora_backward_and_activation_pruning() -> None:
    if not supports_frozen_fp8_device(torch.device("cuda")):
        return
    gen = torch.Generator(device="cuda").manual_seed(89)
    weight = FrozenFP8Weight.from_tensor(_cr(32, 64, gen=gen, scale=0.1))
    wa_base, wb_base, cot = _cr(8, 64, gen=gen), _cr(32, 8, gen=gen), _cr(6, 32, gen=gen)
    for kind in ("norm", "sandwich", "sigmoid", "silu"):
        values_base = _cuda_fp8_inputs(kind, 64, nonfinite=False)
        for dropout in (0.0, 0.05):
            runs = []
            for fused in (False, True):
                values = tuple(t.clone().requires_grad_(True) for t in values_base)
                wa, wb = wa_base.clone().requires_grad_(), wb_base.clone().requires_grad_()
                outputs, pair, source = _cuda_fp8_producer(kind, values, fused=fused)
                x = outputs[-1]
                torch.manual_seed(97)
                args = (x, weight, ((0, 32, 0.5),), dropout, wa, wb, source)
                if fused:
                    with patch.object(fl, "quantize_rowwise_fp8", side_effect=AssertionError("duplicate quantize")):
                        out = fl.FrozenLinearWithFusedLoRA.apply(*args, pair)
                else:
                    out = fl.FrozenLinearWithFusedLoRA.apply(*args)
                saved = {t.data_ptr() for t in out.grad_fn.saved_tensors}
                assert x.data_ptr() not in saved and source[1].data_ptr() in saved
                out.backward(cot)
                runs.append((out, *(v.grad for v in values), wa.grad, wb.grad))
            for actual, expected in zip(*runs, strict=True):
                _assert_bitwise(actual, expected)


def _check_prequant_fp8_validation_and_plain_lora() -> None:
    if not supports_frozen_fp8_device(torch.device("cuda")):
        return
    gen = torch.Generator(device="cuda").manual_seed(99)
    x_base, a_base, wb_base, cot = _cr(16, 64, gen=gen), _cr(16, 8, gen=gen), _cr(32, 8, gen=gen), _cr(16, 32, gen=gen)
    weight = FrozenFP8Weight.from_tensor(_cr(32, 64, gen=gen))
    pair = fl.quantize_rowwise_fp8(x_base)
    runs = []
    for fused in (False, True):
        x, a, wb = (t.clone().requires_grad_() for t in (x_base, a_base, wb_base))
        if fused:
            with patch.object(fl, "quantize_rowwise_fp8", side_effect=AssertionError("duplicate quantize")):
                out = fl.FrozenLinearWithLoRA.apply(x, weight, ((0, 32, 0.5),), a, wb, pair)
        else:
            out = fl.FrozenLinearWithLoRA.apply(x, weight, ((0, 32, 0.5),), a, wb)
        out.backward(cot)
        runs.append((out, x.grad, a.grad, wb.grad))
    for actual, expected in zip(*runs, strict=True):
        _assert_bitwise(actual, expected)
    q, scale = pair
    for invalid in (
        (q.float(), scale),
        (q[:, :-1], scale),
        (q.t().contiguous().t(), scale),
        (q[:1].expand_as(q), scale),
        (q.cpu(), scale),
        (q, scale.bfloat16()),
        (q, scale.flatten()),
        (q, scale.cpu()),
    ):
        with pytest.raises(ValueError, match="prequant_fp8"):
            fl.fp8_rowwise_forward(x_base, weight, prequant_fp8=invalid)


def _check_fp8_saved_gate_up_forward_backward_and_storage() -> None:
    gen = torch.Generator(device="cuda").manual_seed(239)
    for dtype in (BF16, torch.float16):
        for width in (1, 127, 1024, 8193, 19968):
            gu = _cr(2, 3, 2 * width + 16, gen=gen, dtype=dtype)[..., 8:-8].detach().requires_grad_()
            ref = gu.detach().clone().requires_grad_()
            y, q, scale, gu_fp8, gu_scale = mk.packed_silu_mul_with_fp8_saved(gu)
            ref_y, ref_q, ref_scale = mk.packed_silu_mul_with_fp8(ref)
            for actual, expected in ((y, ref_y), (q, ref_q), (scale, ref_scale)):
                _assert_bitwise(actual, expected)
            for half in range(2):
                q_half, scale_half = fl.quantize_rowwise_fp8(
                    gu.detach().view(6, 2 * width)[:, half * width : (half + 1) * width]
                )
                _assert_bitwise(gu_fp8[:, half * width : (half + 1) * width], q_half)
                _assert_bitwise(gu_scale[:, half], scale_half.flatten())
            saved = y.grad_fn.saved_tensors
            assert (
                len(saved) == 2
                and saved[0] is gu_fp8
                and all(t.untyped_storage().data_ptr() != gu.untyped_storage().data_ptr() for t in saved)
            )
            cot = torch.randn_like(y)
            y.backward(cot)
            ref_y.backward(cot)
            _close_rel(gu.grad, ref.grad, 0.04, f"FP8 saved gate/up dgu[{dtype},{width}]")

        gu_nf = _cuda_fp8_inputs("silu", 127, nonfinite=True)[0].to(dtype)
        gu_nf[1].zero_()
        actual = mk.packed_silu_mul_with_fp8_saved(gu_nf)
        for value, ref in zip(actual[:3], mk.packed_silu_mul_with_fp8(gu_nf), strict=True):
            _assert_bitwise(value, ref)
        empty = torch.empty((2, 0, 254), device="cuda", dtype=dtype, requires_grad=True)
        ye, qe, se, gfe, gse = mk.packed_silu_mul_with_fp8_saved(empty)
        assert ye.shape == (2, 0, 127) and qe.shape == (0, 127) and gfe.shape == (0, 254) and gse.shape == (0, 2)
        ye.sum().backward()
        assert empty.grad.shape == empty.shape


def _check_packed_silu_fp8_register_spills() -> None:
    gu, y = _cr(1, 39936), torch.empty((1, 19968), device="cuda", dtype=BF16)
    q, scale = torch.empty_like(y, dtype=torch.float8_e4m3fn), torch.empty((1, 1), device="cuda")
    gu_fp8, gu_scale = torch.empty_like(gu, dtype=torch.float8_e4m3fn), torch.empty((1, 2), device="cuda")
    for save_gu in (False, True):
        compiled = mk._packed_silu_mul_fp8_fwd_kernel[(1,)](
            gu,
            y,
            q,
            scale,
            19968,
            gu.stride(0),
            BLOCK_N=mk._LOOPED_FP8_GLU_BLOCK if save_gu else 32768,
            gu_fp8_ptr=gu_fp8 if save_gu else None,
            gu_scale_ptr=gu_scale if save_gu else None,
            SAVE_FP8_GU=save_gu,
            LOOPED=save_gu,
            num_warps=16,
        )
        assert compiled.n_spills == 0


def _check_tiny_model_fused_fp8_activation_parity() -> None:
    if not supports_frozen_fp8_device(torch.device("cuda")):
        return
    _mg.apply_muse_glimmer_patches()
    torch.manual_seed(103)
    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).cuda().bfloat16().train()
    base.config._attn_implementation = base.config.text_config._attn_implementation = "sdpa"
    for p in base.parameters():
        p.requires_grad_(False)
    model = _make_peft(base, 0.05, seed=107).bfloat16()
    ids = torch.randint(0, base.config.text_config.vocab_size, (2, 16), device="cuda")
    with _muse_env("1", fp8="1"):
        with torch.no_grad():
            model(input_ids=ids, labels=ids, use_cache=False)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(101)
        with patch.object(fl, "quantize_rowwise_fp8", wraps=fl.quantize_rowwise_fp8) as quantize:
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        assert quantize.call_count == 0
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert torch.isfinite(loss) and grads and all(torch.isfinite(g).all() for g in grads)


def _check_norm_backward_amax_handoff_and_nvfp4() -> None:
    gen = torch.Generator(device="cuda").manual_seed(227)
    for mode in ("post", "sandwich", "fp8"):
        for train_norm in (False, True):
            for enabled in (False, True):
                s, residual = _cr(1, 17, _H, gen=gen, grad=True), _cr(1, 17, _H, gen=gen, grad=True)
                w_post, w_pre = (
                    _cr(_H, gen=gen, dtype=FP32, scale=0.1, grad=train_norm),
                    _cr(_H, gen=gen, dtype=FP32, scale=0.1, grad=train_norm),
                )
                if mode == "post":
                    outputs = (mk.fused_post_norm_add(s, residual, w_post, _POST_EPS, emit_grad_amax=enabled),)
                elif mode == "sandwich":
                    outputs = mk.fused_post_norm_add_pre_norm(
                        s, residual, w_post, _POST_EPS, w_pre, _RMS_EPS, emit_grad_amax=enabled
                    )
                else:
                    outputs = mk.fused_post_norm_add_pre_norm_with_fp8(
                        s, residual, w_post, _POST_EPS, w_pre, _RMS_EPS, emit_grad_amax=enabled
                    )[:2]
                ds = torch.autograd.grad(outputs, s, tuple(torch.randn_like(o) for o in outputs))[0]
                amax = fl.pop_precomputed_grad_amax(ds)
                assert (
                    amax is None
                    if not enabled
                    else (_assert_bitwise(amax, ds.abs().amax().float()) or fl.pop_precomputed_grad_amax(ds) is None)
                )

    if nvfp4.supports_frozen_nvfp4_device(torch.device("cuda")):
        records: list[tuple] = []
        with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
            weight = FrozenFP8Weight.from_tensor(_cr(256, 128, gen=gen, scale=0.1))
            weight.cache_col_major()
            x, w_a, w_b = (
                _cr(1, 17, 128, gen=gen, grad=True),
                _cr(16, 128, gen=gen, grad=True),
                _cr(256, 16, gen=gen, grad=True),
            )
            s = fl.FrozenLinearWithFusedLoRA.apply(x, weight, ((0, 256, 0.37),), 0.0, w_a, w_b)
            y = mk.fused_post_norm_add(
                s, _cr(1, 17, 256, gen=gen), _cr(256, gen=gen, scale=0.1), _POST_EPS, emit_grad_amax=True
            )
            spy_q = partial(
                lambda recs, orig, x_in, **kw: (res := orig(x_in, **kw), recs.append((x_in, kw, res)))[0],
                records,
                nvfp4.quantize_nvfp4_swizzled,
            )
            with (
                patch.object(fl, "fp8_rowwise_backward_dx", wraps=fl.fp8_rowwise_backward_dx) as bwd_dx,
                patch.object(nvfp4, "quantize_nvfp4_swizzled", side_effect=spy_q),
            ):
                y.backward(torch.randn_like(y))
            grad, kwargs, actual = records[0]
            _assert_bitwise(bwd_dx.call_args.kwargs["amax"], grad.abs().amax().float())
            assert kwargs["amax"].data_ptr() == bwd_dx.call_args.kwargs["amax"].data_ptr()
            for v, r in zip(actual, nvfp4.quantize_nvfp4_swizzled(grad), strict=True):
                _assert_bitwise(v, r)


def _check_norm_backward_amax_special_values() -> None:
    rows, groups = 19, 3
    for hidden in (127, _H):
        for case in ("finite", "zero", "inf", "nan"):
            x = torch.zeros((rows, hidden), device="cuda", dtype=BF16)
            dy = torch.full((rows, hidden), 1.003, device="cuda", dtype=FP32)
            rstd, weight = torch.ones(rows, device="cuda"), torch.zeros(hidden, device="cuda")
            if case == "zero":
                dy.zero_()
            elif case == "inf":
                dy.fill_(1e20)
                rstd.fill_(1e20)
            elif case == "nan":
                dy[-1, -1] = float("nan")
            block, warps = mk._norm_launch_config(hidden)
            for sw in (False, True):
                dx, pdw = torch.empty_like(x), torch.empty((groups, hidden), device="cuda")
                amax_i32 = torch.zeros((), device="cuda", dtype=torch.int32)
                if sw:
                    ptrs = (
                        dy,
                        torch.zeros_like(dy),
                        x,
                        x,
                        weight,
                        weight,
                        rstd,
                        torch.ones_like(rstd),
                        dx,
                        torch.empty_like(x),
                        pdw,
                        torch.empty_like(pdw),
                    )
                    dims = (rows, hidden, groups, hidden, hidden, hidden)
                    kw = {
                        "BLOCK_N": block,
                        "COMPUTE_DS": True,
                        "COMPUTE_DR": True,
                        "NEED_DW_POST": True,
                        "NEED_DW_PRE": True,
                        "amax_u32_ptr": amax_i32,
                        "EMIT_DS_AMAX": True,
                        "num_warps": warps,
                    }
                    mk._fused_post_norm_add_pre_norm_bwd_kernel[(groups,)](*ptrs, *dims, **kw)
                else:
                    ptrs = (dy, x, weight, rstd, dx, pdw)
                    dims = (rows, hidden, groups, hidden, hidden)
                    kw = {
                        "BLOCK_N": block,
                        "COMPUTE_DX": True,
                        "COMPUTE_DW": True,
                        "amax_u32_ptr": amax_i32,
                        "EMIT_DX_AMAX": True,
                        "num_warps": warps,
                    }
                    mk._centered_rms_norm_bwd_kernel[(groups,)](*ptrs, *dims, **kw)
                expected = dx.abs().amax().float()
                if case == "nan":
                    assert torch.isnan(expected) and amax_i32.item() == 0x7FC00000
                else:
                    _assert_bitwise(amax_i32.view(FP32), expected)
                    if case == "inf":
                        assert torch.isposinf(expected)
                    else:
                        assert expected.item() == 1.0 if case == "finite" else torch.isfinite(expected)


def _check_fp8_saved_post_norm_hat_parity_and_storage() -> None:
    if not supports_frozen_fp8_device(torch.device("cuda")):
        return
    gen = torch.Generator(device="cuda").manual_seed(311)
    bs, br = _cr(1, 2049, _H, gen=gen), _cr(1, 2049, _H, gen=gen)
    wp, wpr = _cr(_H, gen=gen, scale=0.2), _cr(_H, gen=gen, scale=0.2)
    ch, cp = _cr(1, 2049, _H, gen=gen), _cr(1, 2049, _H, gen=gen)

    with env_pinned("HALO_FROZEN_FP8_BASE", "1"):
        y_short = mk.centered_rms_norm_with_fp8(bs[:, :1024].clone().requires_grad_(True), wp, _RMS_EPS)[0]
        assert y_short.grad_fn.saved_tensors[0].dtype == BF16
        s_in = bs.clone().requires_grad_(True)
        y_in, _, q_in, sc_in, src_in = mk.centered_rms_norm_with_fp8(s_in, wp, _RMS_EPS, return_x_source=True)
        saved_in = y_in.grad_fn.saved_tensors
        assert (
            saved_in[0].dtype == torch.float8_e4m3fn
            and src_in is not None
            and src_in[0] == X_SRC_CENTERED_RMSNORM
            and src_in[1] is saved_in[0]
        )
        assert all(t.untyped_storage().data_ptr() != s_in.untyped_storage().data_ptr() for t in saved_in)
        y_in.backward(ch)

        s1, r1 = bs.clone().requires_grad_(True), br.clone().requires_grad_(True)
        y1 = mk.fused_post_norm_add(s1, r1, wp, _POST_EPS, emit_grad_amax=True)
        assert y1.grad_fn.saved_tensors[0].dtype == torch.float8_e4m3fn
        y1.backward(ch)
        amax1 = fl.pop_precomputed_grad_amax(s1.grad)

        s2, r2 = bs.clone().requires_grad_(True), br.clone().requires_grad_(True)
        hm, pr, _, q, sc, src_sw = mk.fused_post_norm_add_pre_norm_with_fp8(
            s2, r2, wp, _POST_EPS, wpr, _RMS_EPS, emit_grad_amax=True, return_x_source=True
        )
        saved2 = hm.grad_fn.saved_tensors
        assert (
            saved2[0].dtype == torch.float8_e4m3fn
            and saved2[2].dtype == torch.float8_e4m3fn
            and src_sw[1] is saved2[2]
        )
        assert all(
            t.untyped_storage().data_ptr() not in {s2.untyped_storage().data_ptr(), hm.untyped_storage().data_ptr()}
            for t in saved2
        )
        torch.autograd.backward((hm, pr), (ch, cp))
        amax2 = fl.pop_precomputed_grad_amax(s2.grad)

    with env_pinned("HALO_FROZEN_FP8_BASE", "0"):
        y_in_b, _, q_in_b, sc_in_b = mk.centered_rms_norm_with_fp8(bs.clone().requires_grad_(True), wp, _RMS_EPS)
        y1_bf16 = mk.fused_post_norm_add(bs.clone().requires_grad_(True), br.clone(), wp, _POST_EPS)
        hm_b, pr_b, _, q_b, sc_b = mk.fused_post_norm_add_pre_norm_with_fp8(
            bs.clone().requires_grad_(True), br.clone(), wp, _POST_EPS, wpr, _RMS_EPS
        )
    for lbl, actual, expected in (
        ("in_y", y_in, y_in_b),
        ("post_y", y1, y1_bf16),
        ("sw_h", hm, hm_b),
        ("sw_p", pr, pr_b),
    ):
        torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=2e-2)
        _close_rel(actual, expected, 1e-4, f"fp8_hat {lbl}")
    _close_rel(q.float() * sc, q_b.float() * sc_b, 2e-3, "fp8_hat sw fp8_out")
    _close_rel(q_in.float() * sc_in, q_in_b.float() * sc_in_b, 2e-3, "fp8_hat in fp8_parity")
    _close_rel(q_in.float() * sc_in, y_in_b.view(-1, _H).float(), 3.5e-2, "fp8_hat in fp8_out")

    rs_in = bs.float().requires_grad_(True)
    _ref_rms(rs_in, wp.float(), _RMS_EPS).backward(ch.float())
    _close_rel(s_in.grad, rs_in.grad, 1.5e-2, "fp8_hat in dx")
    rs1, rr1 = bs.float().requires_grad_(True), br.float().requires_grad_(True)
    (rr1 + _ref_rms(rs1, wp.float(), _POST_EPS)).backward(ch.float())
    _assert_bitwise(r1.grad, ch)
    _close_rel(s1.grad, rs1.grad, 1.5e-2, "fp8_hat post ds")
    _assert_bitwise(amax1, s1.grad.abs().amax().float())
    rs2, rr2 = bs.float().requires_grad_(True), br.float().requires_grad_(True)
    rh = rr2 + _ref_rms(rs2, wp.float(), _POST_EPS)
    torch.autograd.backward((rh, _ref_rms(rh, wpr.float(), _RMS_EPS)), (ch.float(), cp.float()))
    _close_rel(s2.grad, rs2.grad, 1.5e-2, "fp8_hat sw ds")
    _close_rel(r2.grad, rr2.grad, 1e-2, "fp8_hat sw dr")
    _assert_bitwise(amax2, s2.grad.abs().amax().float())


def _check_qkvg_norm_rope_inplace_parity_and_amax() -> None:
    gen = torch.Generator(device="cuda").manual_seed(317)
    q_dim, k_dim = _HQ * _D, _HK * _D
    dims, tot = (q_dim, k_dim, k_dim, q_dim), 2 * (q_dim + k_dim)
    for bsz, seq in ((1, 257), (2, 128)):
        ang = _cr(bsz, seq, _D // 2, gen=gen, dtype=FP32)
        cos_full, sin_full = (
            torch.cat([ang.cos(), ang.cos()], dim=-1).to(BF16),
            torch.cat([ang.sin(), ang.sin()], dim=-1).to(BF16),
        )
        base_init, cot = _cr(bsz, seq, tot, gen=gen), _cr(bsz, seq, tot, gen=gen)
        cq, ck, cv, cg = cot.split(dims, dim=-1)
        for has_rope in (True, False):
            cos, sin = (cos_full, sin_full) if has_rope else (None, None)
            rq_in, rk_in, rv_in, rg_in = base_init.detach().split(dims, dim=-1)
            rq, rk = (
                rq_in.clone().view(bsz, seq, _HQ, _D).requires_grad_(True),
                rk_in.clone().view(bsz, seq, _HK, _D).requires_grad_(True),
            )
            roq, rok = mk.qk_norm_rope(rq, rk, cos, sin, _RMS_EPS, _QK_SCALE, head_first=False)
            torch.autograd.backward((roq, rok), (cq.view_as(roq), ck.view_as(rok)))
            for emit_amax in (False, True):
                src = base_init.clone().requires_grad_(True)
                qkvg = src.clone()
                st_before = qkvg.untyped_storage().data_ptr()
                oq, ok, ov, og = mk.qkvg_split_norm_rope_inplace(
                    qkvg, cos, sin, _RMS_EPS, _QK_SCALE, qkvg_dims=dims, head_dim=_D, emit_grad_amax=emit_amax
                )
                assert all(t._base is None and t.untyped_storage().data_ptr() == st_before for t in (oq, ok, ov, og))
                for a, b in ((oq, roq), (ok, rok), (ov.reshape(bsz, seq, k_dim), rv_in), (og, rg_in)):
                    _assert_bitwise(a, b)
                torch.autograd.backward((oq, ok, ov, og), (cq.view_as(oq), ck.view_as(ok), cv.view_as(ov), cg))
                dq, dk, dv, dg = src.grad.split(dims, dim=-1)
                _close_rel(dq.view_as(rq.grad), rq.grad, 1.5e-2, "qkvg dq")
                _close_rel(dk.view_as(rk.grad), rk.grad, 1.5e-2, "qkvg dk")
                _assert_bitwise(dv, cv)
                _assert_bitwise(dg, cg)
                amax = fl.pop_precomputed_grad_amax(src.grad)
                assert (
                    amax is None if not emit_amax else (_assert_bitwise(amax, src.grad.abs().amax().float()) or True)
                )

    leaf = _cr(1, 16, tot, gen=gen, grad=True)
    sum(
        o.sum()
        for o in mk.qkvg_split_norm_rope_inplace(leaf, None, None, _RMS_EPS, _QK_SCALE, qkvg_dims=dims, head_dim=_D)
    ).backward()
    assert leaf.grad is not None and leaf.grad.shape == leaf.shape

    if nvfp4.supports_frozen_nvfp4_device(torch.device("cuda")):
        with env_pinned("HALO_FROZEN_FP8_BASE", "1"), env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
            fw = FrozenFP8Weight.from_tensor(_cr(128, 128, gen=gen, scale=0.1))
            fw.cache_col_major()
            wp128, wpr128 = _cr(128, gen=gen, scale=0.1), _cr(128, gen=gen, scale=0.1)
            wa, wb = _cr(16, 128, gen=gen), _cr(128, 16, gen=gen)
            s_short = fl.FrozenLinearWithFusedLoRA.apply(
                _cr(1, 1024, 128, gen=gen, grad=True),
                fw,
                ((0, 128, 0.5),),
                0.0,
                wa.clone().requires_grad_(),
                wb.clone().requires_grad_(),
            )
            mk.fused_post_norm_add(
                s_short, _cr(1, 1024, 128, gen=gen), wp128, _POST_EPS, emit_grad_amax=True, nvfp4_weight=fw
            ).backward(_cr(1, 1024, 128, gen=gen))
            assert fw.dgu_amax_ema is None

            for sw in (False, True):
                fw_f = FrozenFP8Weight.from_tensor(_cr(128, 128, gen=gen, scale=0.1))
                fw_r = FrozenFP8Weight.from_tensor(fw_f.dequantize())
                fw_f.cache_col_major()
                fw_r.cache_col_major()
                for step in range(3):
                    xb, rb, cb = (
                        _cr(1, 2049, 128, gen=gen),
                        _cr(1, 2049, 128, gen=gen),
                        _cr(1, 2049, 128, gen=gen) * (0.7 + 0.3 * step),
                    )
                    xf, waf, wbf = (t.clone().requires_grad_() for t in (xb, wa, wb))
                    xr, war, wbr = (t.clone().requires_grad_() for t in (xb, wa, wb))
                    sf = fl.FrozenLinearWithFusedLoRA.apply(xf, fw_f, ((0, 128, 0.5),), 0.0, waf, wbf)
                    sr = fl.FrozenLinearWithFusedLoRA.apply(xr, fw_r, ((0, 128, 0.5),), 0.0, war, wbr)
                    yf = (
                        sum(
                            mk.fused_post_norm_add_pre_norm(
                                sf, rb, wp128, _POST_EPS, wpr128, _RMS_EPS, emit_grad_amax=True, nvfp4_weight=fw_f
                            )
                        )
                        if sw
                        else mk.fused_post_norm_add(sf, rb, wp128, _POST_EPS, emit_grad_amax=True, nvfp4_weight=fw_f)
                    )
                    yr = (
                        sum(mk.fused_post_norm_add_pre_norm(sr, rb, wp128, _POST_EPS, wpr128, _RMS_EPS))
                        if sw
                        else mk.fused_post_norm_add(sr, rb, wp128, _POST_EPS)
                    )
                    if step >= 1:
                        with patch.object(nvfp4, "quantize_nvfp4_swizzled", side_effect=AssertionError("unfused")):
                            yf.backward(cb)
                    else:
                        yf.backward(cb)
                    yr.backward(cb)
                    assert fw_f.dgu_amax_ema is not None and not fl._precomputed_grad_nvfp4._entries
                    _close_rel(xf.grad, xr.grad, 0.09, f"norm_nvfp4[sw={sw},step={step}] dx")


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dt, tol in _DTYPE_TOLS:
        ht = 1e-4 if dt == FP32 else tol
        record_check(checks, f"centered_rms_norm[{dt}]", lambda d=dt, t=tol: _check_rms_mode("rms", d, t))
        record_check(
            checks, f"centered_rms_norm_looped[{dt}]", lambda d=dt, t=tol: _check_rms_mode("rms", d, t, hidden=10000)
        )
        record_check(checks, f"post_norm_add[{dt}]", lambda d=dt, t=tol: _check_rms_mode("post", d, t))
        record_check(checks, f"sandwich_norm[{dt}]", lambda d=dt, t=tol: _check_rms_mode("sw", d, t))
        record_check(
            checks, f"sandwich_norm_looped[{dt}]", lambda d=dt, t=tol: _check_rms_mode("sw", d, t, hidden=10000)
        )
        record_check(checks, f"qk_norm_rope[{dt}]", lambda d=dt, t=tol: _check_qk_norm_rope_parity(d, t))
        record_check(checks, f"sigmoid_mul[{dt}]", lambda d=dt, t=tol: _check_sigmoid_mul_parity(d, t))
        record_check(
            checks, f"fused_muse_head_loss[{dt}]", lambda d=dt, t=ht: _check_fused_muse_head_loss_parity(d, t)
        )
    for name, fn in (
        ("bitwise_determinism", _check_bitwise_determinism),
        ("warmup_no_recompile", _check_warmup_prevents_mid_step_recompilation),
        ("tiny_model_and_lora", _check_tiny_muse_glimmer_model_and_lora_parity),
        ("tiny_head_and_sandwich", _check_tiny_muse_glimmer_head_and_sandwich_parity),
        ("frozen_fp8_head_and_restore", _check_frozen_fp8_muse_head_loss_and_restoration),
        ("fused_fp8_producer_bitwise", _check_fused_fp8_producer_bitwise_parity),
        ("fused_fp8_lora_backward", _check_fused_fp8_lora_backward_and_activation_pruning),
        ("prequant_fp8_validation_and_plain_lora", _check_prequant_fp8_validation_and_plain_lora),
        ("packed_silu_fp8_no_spills", _check_packed_silu_fp8_register_spills),
        ("fp8_saved_gate_up", _check_fp8_saved_gate_up_forward_backward_and_storage),
        ("tiny_model_fused_fp8_activation", _check_tiny_model_fused_fp8_activation_parity),
        ("norm_backward_amax_handoff_and_nvfp4", _check_norm_backward_amax_handoff_and_nvfp4),
        ("norm_backward_amax_special_values", _check_norm_backward_amax_special_values),
        ("fp8_saved_post_norm_hat", _check_fp8_saved_post_norm_hat_parity_and_storage),
        ("qkvg_norm_rope_inplace", _check_qkvg_norm_rope_inplace_parity_and_amax),
    ):
        record_check(checks, name, fn)
    return {"checks": checks}


if __name__ == "__main__":
    run()
