#!/usr/bin/env python
"""CUDA parity, determinism, storage, warm-up and register spills for Muse Glimmer."""

from copy import deepcopy
from functools import partial
from itertools import product
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.env import env_pinned, muse_glimmer_fused_head_enabled
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import frozen_nvfp4_linear as nv
from halo.kernels import muse_glimmer as mk
from halo.kernels import muse_glimmer_head as mh
from halo.kernels.fused_glu import GluCombine
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_dropout_linear import X_SRC_CENTERED_RMSNORM, X_SRC_PACKED_SILU_MUL_FP8, X_SRC_SIGMOID_MUL
from halo.models.attention.selection import flash_kernel, preferred_flash_impl
from halo.models.families import muse_glimmer as mg
from halo.models.families import muse_glimmer_graph as graph
from halo.models.families import muse_glimmer_head as head
from halo.models.head_transform import MuseHeadTransform
from halo.models.packed_lora import FrozenQuantizedPackedBase, iter_frozen_fp8_weights, restore_all_packed_base_weights
from tests.common import muse_glimmer_fixtures as fx
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.triton_inspection import after_warmup, assert_bytes, cuda_randn

BF16, FP32, FP8 = torch.bfloat16, torch.float32, torch.float8_e4m3fn
_H, _HQ, _HK, _D = 6656, 32, 2, 128
_DIMS = (_HQ * _D, _HK * _D, _HK * _D, _HQ * _D)
_EPS, _POST, _SCALE = 1e-5, 1e-8, 3.87
_SEQS, _FLAGS = (1024, 4097), (False, True)
_PRODUCERS = ("norm", "sandwich", "sigmoid", "silu")
_DEVICE = torch.device("cuda")
_split = partial(mk.qkvg_split_norm_rope_inplace, eps=_EPS, qk_scale_factor=_SCALE, qkvg_dims=_DIMS, head_dim=_D)


def _close(a, ref, tol, tag, baseline=None):
    assert a is not None and ref is not None and a.shape == ref.shape, tag
    if not tol or not ref.count_nonzero():
        assert torch.equal(a, ref), tag
    else:
        err = fro_rel_err(a, ref)
        assert err < tol if baseline is None else err <= max(tol, 1.6 * fro_rel_err(baseline, ref)), (tag, err, tol)


def _parity(inputs, actual, reference, tol, tag, repeat=None):
    refs = tuple(x.detach().float().clone().requires_grad_(x.requires_grad) for x in inputs)
    expected, cot = reference(*refs), tuple(torch.randn_like(y) for y in actual)
    saved = tuple(g.clone() for g in cot)
    torch.autograd.backward(actual, cot)
    assert_bytes(cot, saved)
    if repeat is not None:
        second = repeat()
        assert_bytes(actual, second)
        assert_bytes((x.grad for x in inputs), torch.autograd.grad(second, inputs, saved))
    torch.autograd.backward(expected, tuple(g.float() for g in saved))
    for x, y in zip(actual, expected, strict=True):
        _close(x, y, tol, tag)
    for x, y in zip(inputs, refs, strict=True):
        assert x.requires_grad == (x.grad is not None) == (y.grad is not None), tag
        if x.requires_grad:
            _close(x.grad, y.grad, tol, tag)


def _post(s, r, w, pre=None, *, fp8=False, **kw):
    if pre is None:
        return (mk.fused_post_norm_add(s, r, w, _POST, **kw),)
    fn = mk.fused_post_norm_add_pre_norm_with_fp8 if fp8 else mk.fused_post_norm_add_pre_norm
    return fn(s, r, w, _POST, pre, _EPS, **kw)[:2]


def _ref_norm(x, w, r=None, pre=None):
    h = fx.ref_rms(x, w, _EPS) if r is None else r + fx.ref_rms(x, w, _POST)
    return (h,) if pre is None else (h, fx.ref_rms(h, pre, _EPS))


def _norms(dtype, tol, mode, width):
    torch.manual_seed({"rms": 11, "post": 13, "sandwich": 17}[mode])
    for seq, train in product(_SEQS, _FLAGS):
        rand = partial(cuda_randn, dtype=dtype, grad=train, scale=0.2)
        x, w = cuda_randn(1, seq, width, dtype=dtype, grad=True), rand(width)
        if mode == "rms":
            inputs, out, repeat = (x, w), (mk.centered_rms_norm(x, w, _EPS),), None
        else:
            r, pre = torch.randn_like(x, requires_grad=True), (rand(width),) if mode == "sandwich" else ()
            run = partial(_post, x, r, w, *pre)
            repeat = run if train and pre and dtype == BF16 and width == _H and seq == 1024 else None
            inputs, out = (x, w, r, *pre), run()
        _parity(inputs, out, _ref_norm, tol, (mode, dtype, seq, width, train), repeat)


def _rope(b, seq, dtype):
    angle = cuda_randn(b, seq, _D // 2, dtype=FP32).repeat(1, 1, 2)
    return angle.cos().to(dtype), angle.sin().to(dtype)


def _qk(dtype, tol):
    torch.manual_seed(19)
    for (b, seq), hf, rotate in product(((1, 1024), (1, 4097), (2, 37)), _FLAGS, _FLAGS):
        rand = partial(cuda_randn, b, dtype=dtype)
        if b == 2:
            q, k = (rand(h, seq, _D).transpose(1, 2).requires_grad_() for h in (_HQ, _HK))
            assert not q.is_contiguous() and not k.is_contiguous()
        else:
            q, k = (rand(seq, h, _D, grad=True) for h in (_HQ, _HK))
        c, s = _rope(b, seq, dtype) if rotate else (None, None)
        ref = partial(fx.ref_qk, cos=c, sin=s, eps=_EPS, scale=_SCALE, head_first=hf)
        out = mk.qk_norm_rope(q, k, c, s, _EPS, _SCALE, head_first=hf)
        _parity((q, k), out, ref, tol, ("qk", dtype, seq, hf, rotate))


def _sigmoid(dtype, tol):
    torch.manual_seed(23)
    for seq, width in product(_SEQS, (_DIMS[0], sum(_DIMS))):
        a = cuda_randn(1, seq, _DIMS[0], dtype=dtype, grad=True)
        g = cuda_randn(1, seq, width, dtype=dtype)[..., -_DIMS[0] :].requires_grad_()
        _parity((a, g), (mk.sigmoid_mul(a, g),), lambda x, y: (x * y.sigmoid(),), tol, ("sigmoid", seq, width))


def _warmup():
    kernels = tuple(fn for name, fn in vars(mk).items() if name.endswith("_kernel"))
    assert len(kernels) >= 11
    model = torch.nn.Module()
    model.norm_w = torch.nn.Parameter(cuda_randn(_H))
    heads = {"head_dim": _D, "num_attention_heads": _HQ, "num_key_value_heads": _HK}
    model.config = MuseGlimmerTextConfig(hidden_size=_H, intermediate_size=19968, **heads)
    with after_warmup(kernels, partial(mk.warm_muse_glimmer_kernels, model), check_spills=True):
        for seq in (1, 37, 512, 1024, 4097):
            for train in _FLAGS:
                x, r = (cuda_randn(1, seq, _H, grad=True) for _ in range(2))
                w, pre = (cuda_randn(_H, grad=train) for _ in range(2))
                mk.centered_rms_norm(x, w, _EPS).sum().backward()
                mk.centered_rms_norm_with_fp8(x, w, _EPS)[0].sum().backward()
                mk.centered_rms_norm_with_fp8(x, w, _EPS, emit_bf16=False)
                _post(x, r, w, pre, fp8=True, emit_bf16=False)
                for wp, fp8 in ((None, False), (pre, False), (pre, True)):
                    sum(o.sum() for o in _post(x, r, w, wp, fp8=fp8)).backward()
            q, k = (cuda_randn(1, seq, h, _D, grad=True) for h in (_HQ, _HK))
            for (c, s), flag in product((_rope(1, seq, BF16), (None, None)), _FLAGS):
                out = mk.qk_norm_rope(q, k, c, s, _EPS, _SCALE, head_first=flag)
                sum(o.sum() for o in out).backward()
                leaf = cuda_randn(1, seq, sum(_DIMS), grad=True)
                sum(o.sum() for o in _split(leaf, c, s, emit_grad_amax=flag)).backward()
                fl.pop_precomputed_grad_amax(leaf.grad)
            if seq >= 2048 and nv.supports_frozen_nvfp4_device(_DEVICE):
                w = w.detach()
                for wp in (None, w):
                    fw = fl.FrozenFP8Weight.from_tensor(cuda_randn(_H, 128))
                    for _ in range(2):
                        x = torch.randn_like(x, requires_grad=True)
                        out = _post(x, r, w, wp, emit_grad_amax=True, nvfp4_weight=fw)
                        sum(o.sum() for o in out).backward()
                        fl.pop_precomputed_grad_amax(x.grad)
                        fl.pop_precomputed_grad_nvfp4(x.grad)
            a = cuda_randn(1, seq, _DIMS[0], grad=True)
            gate = cuda_randn(1, seq, sum(_DIMS))[..., -_DIMS[0] :].requires_grad_()
            mk.sigmoid_mul(a, torch.randn_like(a, requires_grad=True)).sum().backward()
            mk.sigmoid_mul(a, gate).sum().backward()
            mk.sigmoid_mul_with_fp8(a, gate)[0].sum().backward()
            mk.sigmoid_mul_with_fp8(a, gate, emit_bf16=False)
            gu = cuda_randn(seq, 39936, grad=True)
            mk.packed_silu_mul_fused(gu, emit_bf16=False, save_fp8_gu=True)
            GluCombine.silu().packed(gu).sum().backward()
            for fn in (mk.packed_silu_mul_with_fp8, mk.packed_silu_mul_with_fp8_saved):
                fn(gu)[0].sum().backward()


def _tiny(seed, dtype=FP32):
    model = fx.tiny_muse(dtype, "cuda", seed=seed)
    return model, torch.randint(0, model.config.text_config.vocab_size, (2, 16), device="cuda")


def _step(model, ids, fused, labels=None, seed=77, fp8=False, checkpoint=False):
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.manual_seed(seed)
    model.zero_grad(set_to_none=True)
    with (
        env_pinned("HALO_MUSE_GLIMMER_KERNELS", str(int(fused))),
        env_pinned("HALO_MUSE_GLIMMER_FUSED_HEAD", str(int(fused and labels is not None))),
        env_pinned("HALO_FROZEN_FP8_BASE", str(int(fp8))),
        patch.object(mg, "run_sandwich_decoder_block", wraps=mg.run_sandwich_decoder_block) as spy,
    ):
        out = model(input_ids=ids, labels=ids if labels is None else labels, use_cache=False)
        if any(p.requires_grad for p in model.parameters()):
            out.loss.backward()
    return out, {n: p.grad.detach() for n, p in model.named_parameters() if p.grad is not None}, spy.call_count


def _match(actual, eager, fp32=None, tol=1e-4):
    (out, grads, _), (expected, baseline, _) = actual, eager
    refs = baseline if fp32 is None else fp32
    assert abs(out.loss.item() - expected.loss.item()) <= tol * max(abs(expected.loss.item()), 1)
    assert grads.keys() == baseline.keys() == refs.keys()
    for n, ref in refs.items():
        _close(grads[n], ref, tol, n, baseline[n] if fp32 is not None else None)


def _packed_step(m, ids, *, lora=True):
    size, state = fx.unique_bytes(m), deepcopy(m.state_dict())
    result, attrs = _step(m, ids, True), (mg._PACKED_ATTN_ATTR, mg._PACKED_MLP_ATTR)
    extra = (t for mod in m.modules() for a in attrs if isinstance(t := getattr(mod, a, None), torch.Tensor))
    assert fx.unique_bytes(m, extra) == size
    torch.testing.assert_close(m.state_dict(), state, rtol=0, atol=0)
    for layer in m.base_model.model.model.language_model.layers if lora else ():
        for mod, proj, attr in ((layer.mlp, "gate_proj", attrs[1]), (layer.self_attn, "q_proj", attrs[0])):
            assert getattr(mod, proj).base_layer.weight.data_ptr() == getattr(mod, attr).data_ptr()
    return result


def _tiny_lora():
    base, ids = _tiny(0)
    _match(_step(deepcopy(base), ids, True, seed=1234), _step(deepcopy(base), ids, False, seed=1234))
    base.requires_grad_(False)
    _match(_packed_step(deepcopy(base), ids, lora=False), _step(base, ids, False))
    for drop, flash in ((0.0, False), (0.05, False), (0.0, True)):
        if flash:
            try:
                flash_kernel(impl := preferred_flash_impl())
            except ImportError:
                continue
        torch.manual_seed(9 if flash else 7)
        adapter, step = fx.muse_lora(base, drop), partial(_step, ids=ids, seed=99 if flash else 77)
        for dt in (FP32, BF16):
            model = deepcopy(adapter).to(dt)
            if dt == BF16 and flash:
                model.config._attn_implementation = model.config.text_config._attn_implementation = impl
            ref = deepcopy(model)
            eager = step(ref, fused=False)
            if dt == FP32:
                refs = eager[1]
                if flash:
                    continue
            fused = step(model, fused=True) if flash else _packed_step(model, ids)
            assert any("lora_A" in n and g.norm() > 0 for n, g in fused[1].items())
            if not drop:
                _match(fused, eager, refs if dt == BF16 else None, 2e-2 if dt == BF16 else 1e-4)
                if dt == FP32:
                    opt = torch.optim.SGD((*model.parameters(), *ref.parameters()), lr=0.01)
                    for _ in range(2):
                        opt.step()
                        _match(step(model, fused=True), step(ref, fused=False))
            else:
                _match(step(model, fused=True), fused, tol=0)
                if dt == FP32:
                    _match(step(deepcopy(adapter), fused=True, checkpoint=True), fused)


def _sandwich():
    model, ids = _tiny(101)
    labels = ids.clone()
    labels[:, :6] = LABEL_IGNORE_INDEX
    eager = _step(deepcopy(model), ids, False, labels)
    assert eager[2] == 0 and eager[0].logits is not None
    targets, layers = labels[:, 1:], model.config.text_config.num_hidden_layers
    acc = (eager[0].logits[:, :-1].argmax(-1) == targets).sum() / (targets != LABEL_IGNORE_INDEX).sum()
    for mode, calls in (("normal", layers), ("hook", layers - 1), ("gc", 2 * layers)):
        m, hook = deepcopy(model), Mock(return_value=None)
        if mode == "hook":
            m.model.language_model.layers[0].post_attention_layernorm.register_forward_hook(hook)
        out, grads, count = _step(m, ids, True, labels, checkpoint=mode == "gc")
        assert count == calls and out.logits is None and abs(out.token_accuracy - acc) <= 1e-4
        assert hook.call_count == int(mode == "hook")
        _match((out, grads, count), eager)


def _tiny_fp8():
    model, ids = _tiny(43, BF16)
    original = model.lm_head.weight.requires_grad_(False).clone()
    with after_warmup((liger_cross_entropy_kernel,), partial(head._warm_muse_head, model)):
        _step(model, ids, True, ids, fp8=True, checkpoint=True)
        model.gradient_checkpointing_disable()
        _step(model, ids, True, ids, fp8=True)
    assert isinstance(getattr(model, head._PACKED_LM_HEAD_ATTR), FrozenQuantizedPackedBase)
    assert not model.lm_head.weight.numel() and model.state_dict()["lm_head.weight"].shape == original.shape
    assert restore_all_packed_base_weights(model) >= 1
    _close(model.lm_head.weight, original, 5e-2, "restored lm_head")
    base, ids = _tiny(103, BF16)
    torch.manual_seed(107)
    m = fx.muse_lora(base.float().requires_grad_(False), 0.05).bfloat16()
    with torch.no_grad(), env_pinned("HALO_FROZEN_FP8_BASE", "1"):
        m(input_ids=ids, labels=ids, use_cache=False)
    with (
        patch.object(fl, "quantize_rowwise_fp8", wraps=fl.quantize_rowwise_fp8) as quantize,
        patch.object(fl, "fused_dropout_lora_a_fwd", wraps=fl.fused_dropout_lora_a_fwd) as project,
    ):
        out, grads, _ = _step(m, ids, True, fp8=True, seed=101)
    quantize.assert_not_called()
    assert project.call_count == 4 * m.config.text_config.num_hidden_layers
    assert all(c.args[0].dtype == FP8 and c.kwargs["x_scale"] is not None for c in project.call_args_list)
    assert grads and grads.keys() == {n for n, p in m.named_parameters() if p.requires_grad}
    assert torch.isfinite(out.loss) and all(torch.isfinite(g).all() for g in grads.values())


def _fp8_checkpoint_replay():
    base, ids = _tiny(109)
    layers = base.config.text_config.num_hidden_layers
    for reentrant in _FLAGS:
        model = fx.muse_lora(base.requires_grad_(False), 0.05).bfloat16()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        for warm in _FLAGS:
            with patch.object(fl, "fused_dropout_lora_a_fwd", wraps=fl.fused_dropout_lora_a_fwd) as project:
                _step(model, ids, True, fp8=True)
            # Reentrant checkpointing runs its first pass without gradients, so it cannot save packed gate/up.
            per_layer = [FP8 if warm else BF16] * 4
            if reentrant:
                per_layer[-1] = BF16
            assert [c.args[0].dtype for c in project.call_args_list] == per_layer * (2 * layers)


def _decoder_graph(ema=False):
    base, ids = _tiny(117)
    # At the NVFP4 threshold the fused gate/up dWB uses unordered FP32 atomics.
    # Exercise all adapters below it, and check the EMA path bitwise without those two adapters.
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"] if ema else fx.LORA_TARGETS
    model = fx.muse_lora(base.requires_grad_(False), 0.25, rank=64, targets=targets).bfloat16()
    text = model.base_model.model.model.language_model
    text.config._attn_implementation = "flash_attention_2"
    eager = deepcopy(text)
    # Reach the delayed NVFP4 scaling path with single-tile attention.
    h = text.embed_tokens(ids).detach().repeat(64 if ema else 1, 1, 1).requires_grad_()
    mask = torch.ones(h.shape[:2], device=h.device, dtype=torch.long)
    cot = torch.randn_like(h)
    seeds = (70001, 80003, 90007)

    def step(decoder, attention_mask=mask, **extra):
        params = tuple(p for p in decoder.parameters() if p.requires_grad)
        out = decoder(inputs_embeds=h, attention_mask=attention_mask, use_cache=False, **extra).last_hidden_state
        return out.detach(), torch.autograd.grad(out, (h, *params), cot)

    def maxima(decoder):
        return [w.dgu_amax_ema for _, w in iter_frozen_fp8_weights(decoder) if w.dgu_amax_ema is not None]

    with (
        env_pinned("HALO_MUSE_GLIMMER_KERNELS", "1"),
        env_pinned("HALO_MUSE_GLIMMER_CUDAGRAPH", "1"),
        env_pinned("HALO_FROZEN_FP8_BASE", "1"),
        patch.object(fl, "sample_lora_dropout_seeds", side_effect=lambda n: seeds[:n]) as draw,
        patch.object(mg, "run_sandwich_decoder_block", wraps=mg.run_sandwich_decoder_block) as block_spy,
    ):
        if ema:
            # Default token cap keeps >= 2,048-token batches on the faster eager path.
            for _ in range(2):
                block_spy.reset_mock()
                step(text)
                assert block_spy.call_count == len(text.layers)
                with env_pinned("HALO_MUSE_GLIMMER_CUDAGRAPH", "0"):
                    step(eager)
            block_spy.reset_mock()
        with patch.object(graph, "_MAX_TOKENS", max(graph._MAX_TOKENS, h.size(0) * h.size(1))):
            step(text)
            assert block_spy.call_count == len(text.layers)
            with env_pinned("HALO_MUSE_GLIMMER_CUDAGRAPH", "0"):
                step(eager)
            if ema:
                assert maxima(text)
            previous = None
            bsz, seq = h.shape[:2]
            cu = torch.arange(0, (bsz + 1) * seq, seq, device=h.device, dtype=torch.int32)
            one_doc_varlen = {
                "cu_seq_lens_q": cu,
                "cu_seq_lens_k": cu,
                "max_length_q": seq,
                "max_length_k": seq,
                "position_ids": torch.arange(seq, device=h.device).unsqueeze(0).expand(bsz, seq),
            }
            for attention_mask, extra in ((mask, {}), (None, {}), (mask, one_doc_varlen)):
                rng = torch.Generator().set_state(torch.get_rng_state())
                salt = torch.empty(1, dtype=torch.int64).random_(generator=rng).item()
                block_spy.reset_mock()
                out, grads = step(text, attention_mask, **extra)
                assert block_spy.call_count == (3 * len(text.layers) if previous is None else 0)
                if previous is not None:
                    assert not torch.equal(previous, out)
                previous = out
                draw.side_effect = lambda n, salt=salt: tuple(seed ^ salt for seed in seeds[:n])
                with env_pinned("HALO_MUSE_GLIMMER_CUDAGRAPH", "0"):
                    expected, eager_grads = step(eager, None if extra else attention_mask)
                assert_bytes(out, expected)
                assert_bytes(grads, eager_grads)
                assert_bytes(maxima(text), maxima(eager))
                draw.side_effect = lambda n: seeds[:n]

            packed_cu = torch.arange(0, (bsz * 2 + 1) * (seq // 2), seq // 2, device=h.device, dtype=torch.int32)
            block_spy.reset_mock()
            step(
                text,
                None,
                cu_seq_lens_q=packed_cu,
                cu_seq_lens_k=packed_cu,
                max_length_q=seq // 2,
                max_length_k=seq // 2,
            )
            assert block_spy.call_count == len(text.layers)

            assert restore_all_packed_base_weights(text)
            block_spy.reset_mock()
            step(text)
            assert block_spy.call_count == len(text.layers)
            padded = mask.clone()
            padded[:, -1] = 0
            block_spy.reset_mock()
            step(text, padded)
            assert block_spy.call_count == len(text.layers)
            # A capture error after warmup must not poison this step or retry every iteration.
            step(text)
            with (
                patch.object(torch.cuda, "graph", side_effect=RuntimeError("capture failed")) as capture,
                patch.object(graph.logger, "warning") as warn,
            ):
                step(text)
                step(text)
                capture.assert_called_once()
                warn.assert_called_once()


def _head_loss(dtype, tol, quantized=False):
    assert mh._SPARSE_COMPACTION_MIN_TOKENS == 2048 and muse_glimmer_fused_head_enabled()
    torch.manual_seed(41 if quantized else 31)
    seq, width, vocab = 2081 if quantized else 2049, 256, 512
    opts = {"output_multiplier": 0.19611613513818404, "final_logit_softcapping": 5.0}
    tr = MuseHeadTransform.transform(MuseGlimmerTextConfig(hidden_size=width, vocab_size=vocab, **opts))
    x = cuda_randn(1, seq, width, dtype=dtype, scale=2.0 if quantized else 2.5)
    w = cuda_randn(vocab, width, dtype=dtype, scale=0.4 if quantized else 0.5)
    labels = torch.randint(0, vocab, (1, seq), device="cuda")
    if not quantized:
        labels[:, 1::3] = (x[:, :-1:3].float() @ w.float().T).argmax(-1)
    labels[:, 1::2] = LABEL_IGNORE_INDEX
    target = labels[:, 1:].reshape(-1)
    valid = int((target != LABEL_IGNORE_INDEX).sum())
    qw = fl.FrozenFP8Weight.from_tensor(w) if quantized else None
    opts = {"output_multiplier": tr.logit_scale, "softcap": tr.softcap, "quantized_weight": qw}
    modes = [(False, False, tol), (True, False, tol)] if not quantized else [(False, False, 0.08)]
    if quantized and nv.supports_frozen_nvfp4_device(_DEVICE):
        modes.append((False, True, 0.16))
    for (train, nvfp4, dx_tol), sparse in product(modes, _FLAGS):
        count = torch.tensor(valid + 512, device="cuda") if sparse else valid + 512
        for n in (None,) if quantized else (None, count):
            h, weight = x.clone().requires_grad_(), w.new_empty((0,)) if quantized else w.clone().requires_grad_(train)
            opts.update(num_items_in_batch=n, sparse_compaction=sparse)
            with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", str(int(nvfp4))):
                loss, acc = mh.fused_muse_head_loss(h, weight, labels, **opts)
                loss.backward()
            rx, rw = x.float().clone().requires_grad_(), w.float().clone().requires_grad_(train)
            logits = tr.project(partial(F.linear, weight=rw), rx[:, :-1]).reshape(-1, vocab)
            ref = F.cross_entropy(logits, target, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / (n or valid)
            ref.backward()
            accuracy = (logits.argmax(-1) == target).sum() / valid
            assert (quantized or 0.2 < accuracy < 0.5) and abs(acc - accuracy) <= tol
            assert abs(loss - ref) <= tol * max(abs(ref), 1)
            assert h.grad[:, -1].count_nonzero() == 0 and (train or weight.grad is None)
            _close(h.grad[:, :-1], rx.grad[:, :-1], dx_tol, "head dh")
            if train:
                _close(weight.grad, rw.grad, tol, "head dw")


def _fp8_producers():
    for kind in _PRODUCERS:
        widths = (1, 127, 8192, 8193, 19968) if kind == "silu" else (1, 127, 4096, _H, 8192)
        for width in widths:
            values = fx.fp8_inputs(kind, width, nonfinite=True, device="cuda")
            (ref, _, _), (out, pair, _) = (fx.fp8_producer(kind, values, fused=f) for f in _FLAGS)
            assert_bytes((*out, *pair), (*ref, *fl.quantize_rowwise_fp8(ref[-1])))
            assert not pair[0][1].float().count_nonzero() and torch.isnan(pair[0][2].float()).all()


def _prequant_lora():
    for kind in (*_PRODUCERS, "plain"):
        plain, rows = kind == "plain", 16 if kind == "plain" else 6
        torch.manual_seed(99 if plain else 89)
        base = (cuda_randn(rows, 64),) if plain else fx.fp8_inputs(kind, 64, nonfinite=False, device="cuda")
        weight = fl.FrozenFP8Weight.from_tensor(cuda_randn(32, 64, scale=1 if plain else 0.1))
        a, b, cot = cuda_randn(rows if plain else 8, 8 if plain else 64), cuda_randn(32, 8), cuda_randn(rows, 32)
        for p in (0.0,) if plain else (0.0, 0.05):
            runs = []
            for fused in _FLAGS:
                *values, wa, wb = (t.clone().requires_grad_() for t in (*base, a, b))
                if plain:
                    x, pair = values[0], fl.quantize_rowwise_fp8(values[0])
                    fn, args = fl.FrozenLinearWithLoRA.apply, (wa, wb)
                else:
                    out, pair, source = fx.fp8_producer(kind, values, fused=fused)
                    x, fn, args = out[-1], fl.FrozenLinearWithFusedLoRA.apply, (p, wa, wb, source)
                torch.manual_seed(97)
                with patch.object(fl, "quantize_rowwise_fp8", wraps=fl.quantize_rowwise_fp8) as quantize:
                    y = fn(x, weight, ((0, 32, 0.5),), *args, *((pair,) if fused else ()))
                assert quantize.call_count == int(not fused)
                if not plain:
                    saved = {t.data_ptr() for t in y.grad_fn.saved_tensors}
                    assert x.data_ptr() not in saved and source[1].data_ptr() in saved
                runs.append((y, *torch.autograd.grad(y, (*values, wa, wb), cot)))
            assert_bytes(*runs)
        if plain:
            q, s = pair
            invalid = [(v, s) for v in (q.float(), q[:, :-1], q.t().contiguous().t(), q[:1].expand_as(q), q.cpu())]
            for bad in invalid + [(q, v) for v in (s.bfloat16(), s.flatten(), s.cpu())]:
                with pytest.raises(ValueError, match="prequant_fp8"):
                    fl.fp8_rowwise_forward(x, weight, prequant_fp8=bad)


def _fp8_only_lora():
    torch.manual_seed(17)
    weight = fl.FrozenFP8Weight.from_tensor(cuda_randn(32, 64))
    wa, wb, cot = cuda_randn(16, 64, grad=True), cuda_randn(32, 16, grad=True), cuda_randn(6, 32)
    for kind in _PRODUCERS:
        values = tuple(t.requires_grad_() for t in fx.fp8_inputs(kind, 64, nonfinite=False, device="cuda"))
        x, *args = values
        if kind == "norm":
            edge, _, q, scale, src = mk.centered_rms_norm_with_fp8(
                x, *args, _EPS, emit_bf16=False, return_x_source=True
            )
        elif kind == "sandwich":
            mid, edge, _, q, scale, src = mk.fused_post_norm_add_pre_norm_with_fp8(
                x, *args[:2], _POST, args[2], _EPS, emit_bf16=False, return_x_source=True
            )
            assert mid.is_contiguous() and src[1] is mid
        elif kind == "sigmoid":
            edge, q, scale = mk.sigmoid_mul_with_fp8(*values, emit_bf16=False)
            src = X_SRC_SIGMOID_MUL, *values
        else:
            edge, (q, scale), saved = mk.packed_silu_mul_fused(x, emit_bf16=False, save_fp8_gu=True)
            src = X_SRC_PACKED_SILU_MUL_FP8, *saved
        assert edge.shape == q.shape and edge.stride() == (0, 0) and edge.untyped_storage().nbytes() == 2
        assert_bytes((q, scale), fx.fp8_producer(kind, values, fused=True)[1])
        decoded = (q.float() * scale).to(BF16).requires_grad_()
        for p in (0.0, 0.05):
            runs = []
            for activation in (edge, decoded):
                torch.manual_seed(31)
                out = fl.FrozenLinearWithFusedLoRA.apply(
                    activation, weight, ((0, 32, 0.5),), p, wa, wb, src, (q, scale)
                )
                ptrs = {t.data_ptr() for t in out.grad_fn.saved_tensors}
                assert edge.data_ptr() not in ptrs and src[1].data_ptr() in ptrs
                runs.append((out, *torch.autograd.grad(out, (activation, wa, wb), cot)))
            assert_bytes(*runs)
        for bad in (None, (src[0],)):
            with pytest.raises(ValueError, match="x_source"):
                fl.FrozenLinearWithFusedLoRA.apply(edge, weight, ((0, 32, 0.5),), 0.0, wa, wb, bad, (q, scale))


def _saved_gate():
    torch.manual_seed(239)
    for dt in (BF16, torch.float16):
        for width in (1, 127, 1024, 8193, 19968):
            gu = cuda_randn(2, 3, 2 * width + 16, dtype=dt)[..., 8:-8].requires_grad_()
            ref = gu.detach().clone().requires_grad_()
            y, q, s, gq, gs = mk.packed_silu_mul_with_fp8_saved(gu)
            ry, rq, rs = mk.packed_silu_mul_with_fp8(ref)
            assert_bytes((y, q, s), (ry, rq, rs))
            for i, part in enumerate(gu.detach().flatten(0, 1).chunk(2, -1)):
                assert_bytes((gq.chunk(2, -1)[i], gs[:, i : i + 1]), fl.quantize_rowwise_fp8(part))
            saved = y.grad_fn.saved_tensors
            assert len(saved) == 2 and saved[0] is gq and saved[1] is gs
            assert all(t.untyped_storage().data_ptr() != gu.untyped_storage().data_ptr() for t in saved)
            cot = torch.randn_like(y)
            torch.autograd.backward((y, ry), (cot, cot))
            _close(gu.grad, ref.grad, 0.04, ("saved gu", dt, width))
        nf = fx.fp8_inputs("silu", 127, nonfinite=True, device="cuda")[0].to(dt)
        nf[1].zero_()
        assert_bytes(mk.packed_silu_mul_with_fp8_saved(nf)[:3], mk.packed_silu_mul_with_fp8(nf))
        empty = cuda_randn(2, 0, 254, dtype=dt, grad=True)
        y, q, s, gq, gs = mk.packed_silu_mul_with_fp8_saved(empty)
        assert [t.shape for t in (y, q, s, gq, gs)] == [(2, 0, 127), (0, 127), (0, 1), (0, 254), (0, 2)]
        y.sum().backward()
        assert empty.grad.shape == empty.shape
    gu, y = cuda_randn(1, 39936), cuda_randn(1, 19968)
    ptrs = gu, y, torch.empty_like(y, dtype=FP8), y.new_empty((1, 1), dtype=FP32)
    for save in _FLAGS:
        buffers = (torch.empty_like(gu, dtype=FP8), y.new_empty((1, 2), dtype=FP32)) if save else (None, None)
        block = mk._LOOPED_FP8_GLU_BLOCK if save else 32768
        launch = mk._packed_silu_mul_fp8_fwd_kernel[(1,)]
        assert launch(*ptrs, 19968, 39936, block, *buffers, save, save, num_warps=16).n_spills == 0


def _amax(grad, enabled):
    amax = fl.pop_precomputed_grad_amax(grad)
    assert (amax is not None) == enabled and fl.pop_precomputed_grad_amax(grad) is None
    if enabled:
        assert_bytes(amax, grad.abs().amax().float())


def _norm_amax():
    torch.manual_seed(227)
    for mode, train, enabled in product(("post", "sandwich", "fp8"), _FLAGS, _FLAGS):
        x, r = (cuda_randn(1, 17, _H, grad=True) for _ in range(2))
        w, pre = (cuda_randn(_H, dtype=FP32, grad=train, scale=0.1) for _ in range(2))
        out = _post(x, r, w, None if mode == "post" else pre, fp8=mode == "fp8", emit_grad_amax=enabled)
        _amax(torch.autograd.grad(out, x, tuple(torch.randn_like(o) for o in out))[0], enabled)
    if not nv.supports_frozen_nvfp4_device(_DEVICE):
        return
    with env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        fw = fl.FrozenFP8Weight.from_tensor(cuda_randn(256, 128, scale=0.1))
        fw.cache_col_major()
        a, b = cuda_randn(16, 128, grad=True), cuda_randn(256, 16, grad=True)
        s = fl.FrozenLinearWithFusedLoRA.apply(cuda_randn(1, 17, 128, grad=True), fw, ((0, 256, 0.37),), 0.0, a, b)
        (y,) = _post(s, torch.randn_like(s), cuda_randn(256, scale=0.1), emit_grad_amax=True)
        with (
            patch.object(fl, "fp8_rowwise_backward_dx", wraps=fl.fp8_rowwise_backward_dx) as dx,
            patch.object(nv, "quantize_nvfp4_swizzled", wraps=nv.quantize_nvfp4_swizzled) as quantize,
            patch.object(nv, "nvfp4_mm_prequant", wraps=nv.nvfp4_mm_prequant) as mm,
        ):
            y.backward(torch.randn_like(y))
        grad, amax = quantize.call_args.args[0], quantize.call_args.kwargs["amax"]
        assert_bytes(amax, grad.abs().amax().float())
        assert amax.data_ptr() == dx.call_args.kwargs["amax"].data_ptr()
        assert_bytes(mm.call_args.args[:3], nv.quantize_nvfp4_swizzled(grad))


def _amax_special():
    for n, case, sandwich in product((127, _H), ("finite", "zero", "inf", "nan"), _FLAGS):
        x = torch.zeros(19, n, dtype=BF16, device="cuda")
        dy = torch.full_like(x, {"finite": 1.003, "zero": 0, "inf": 1e20, "nan": 1.003}[case], dtype=FP32)
        if case == "nan":
            dy[-1, -1] = float("nan")
        rs = dy.new_full((19,), 1e20 if case == "inf" else 1)
        w, dx, dw = dy.new_zeros((n,)), torch.empty_like(x), dy.new_empty((3, n))
        amax, (block, warps) = dy.new_zeros((), dtype=torch.int32), mk._norm_launch_config(n)
        if sandwich:
            inputs = dy, torch.zeros_like(dy), x, x, w, w, rs, torch.ones_like(rs)
            ptrs = *inputs, dx, torch.empty_like(x), dw, torch.empty_like(dw)
            args = 19, n, 3, n, n, n, block, True, True, True, True
            fn = mk._fused_post_norm_add_pre_norm_bwd_kernel
        else:
            ptrs, args = (dy, x, w, rs, dx, dw), (19, n, 3, n, n, block, True, True)
            fn = mk._centered_rms_norm_bwd_kernel
        fn[(3,)](*ptrs, *args, amax, True, num_warps=warps)
        expected = dx.abs().amax().float()
        if case == "nan":
            assert torch.isnan(expected) and amax.item() == 0x7FC00000
        else:
            assert_bytes(amax.view(FP32), expected)
            assert expected == {"finite": 1, "zero": 0, "inf": float("inf")}[case]


def _saved_norms():
    torch.manual_seed(311)
    x, r = (cuda_randn(1, 2049, _H, grad=True) for _ in range(2))
    w, pre = (cuda_randn(_H, scale=0.2) for _ in range(2))
    ch, cp = torch.randn_like(x), torch.randn_like(x)
    with env_pinned("HALO_FROZEN_FP8_BASE", "1"):
        short = mk.centered_rms_norm_with_fp8(x[:, :1024].clone(), w, _EPS)[0]
        assert short.grad_fn.saved_tensors[0].dtype == BF16
    args, sw = (x, r, w, _POST, pre, _EPS), mk.fused_post_norm_add_pre_norm_with_fp8
    calls = {
        "input": partial(mk.centered_rms_norm_with_fp8, x, w, _EPS, return_x_source=True),
        "post": partial(_post, x, r, w, emit_grad_amax=True),
        "sandwich": partial(sw, *args, emit_grad_amax=True, return_x_source=True),
    }
    for mode, run in calls.items():
        sandwich = mode == "sandwich"
        with env_pinned("HALO_FROZEN_FP8_BASE", "1"):
            fused = run()
        with env_pinned("HALO_FROZEN_FP8_BASE", "0"):
            plain = run()
        count, saved = 2 if sandwich else 1, fused[0].grad_fn.saved_tensors
        assert saved[0].dtype == FP8 and (not sandwich or saved[2].dtype == FP8)
        forbidden = {t.untyped_storage().data_ptr() for t in (x, fused[0])}
        assert all(t is None or t.untyped_storage().data_ptr() not in forbidden for t in saved)
        if mode != "post":
            q, s, src = fused[-3:]
            assert src[0] == X_SRC_CENTERED_RMSNORM and src[1] is saved[2 if sandwich else 0]
            _close(q.float() * s, plain[-3].float() * plain[-2], 2e-3, mode)
            if not sandwich:
                _close(q.float() * s, plain[0].view(-1, _H).float(), 3.5e-2, mode)
        for a, b in zip(fused[:count], plain[:count], strict=True):
            torch.testing.assert_close(a, b, rtol=1.6e-2, atol=2e-2)
            _close(a, b, 1e-4, mode)
        rx, rr = x.detach().float().requires_grad_(), r.detach().float().requires_grad_()
        ref = _ref_norm(rx, w.float(), None if mode == "input" else rr, pre.float() if sandwich else None)
        cot = (ch, cp)[:count]
        torch.autograd.backward(ref, tuple(g.float() for g in cot))
        dx, *dr = torch.autograd.grad(fused[:count], x if mode == "input" else (x, r), cot)
        _close(dx, rx.grad, 1.5e-2, mode)
        _amax(dx, bool(dr))
        if sandwich:
            _close(dr[0], rr.grad, 1e-2, mode)
        elif dr:
            assert_bytes(dr[0], ch)


def _qkvg():
    torch.manual_seed(317)
    for b, seq in ((1, 257), (2, 128)):
        base, cot = (cuda_randn(b, seq, sum(_DIMS)) for _ in range(2))
        cq, ck, cv, cg = cot.split(_DIMS, -1)
        for c, s in (_rope(b, seq, BF16), (None, None)):
            q, k, v, gate = base.split(_DIMS, -1)
            rq, rk = (x.clone().view(b, seq, -1, _D).requires_grad_() for x in (q, k))
            oq, ok = mk.qk_norm_rope(rq, rk, c, s, _EPS, _SCALE, head_first=False)
            torch.autograd.backward((oq, ok), (cq.view_as(oq), ck.view_as(ok)))
            for emit in _FLAGS:
                src = base.clone().requires_grad_()
                packed = src.clone()
                ptr, out = packed.data_ptr(), _split(packed, c, s, _owned=True, emit_grad_amax=emit)
                assert all(t._base is None and t.untyped_storage().data_ptr() == ptr for t in out)
                assert_bytes(out, (oq, ok, v.view_as(ok), gate))
                (grad,) = torch.autograd.grad(out, src, (cq.view_as(oq), ck.view_as(ok), cv.view_as(ok), cg))
                dq, dk, dv, dg = grad.split(_DIMS, -1)
                _close(dq.view_as(rq), rq.grad, 1.5e-2, "qkvg dq")
                _close(dk.view_as(rk), rk.grad, 1.5e-2, "qkvg dk")
                assert_bytes((dv, dg), (cv, cg))
                _amax(grad, emit)
    leaf = cuda_randn(1, 16, sum(_DIMS), grad=True)
    packed = leaf.clone()
    alias, out = packed.detach(), _split(packed, None, None)
    assert_bytes(alias, leaf)
    assert out[0].data_ptr() != alias.data_ptr()
    (dx,) = torch.autograd.grad(sum(t.sum() for t in out), packed)
    sum(t.sum() for t in _split(leaf, None, None)).backward()
    assert_bytes(leaf.grad, dx)
    packed = leaf.clone()
    before, (q, *_) = packed.square().sum(), _split(packed, None, None, _owned=True)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        before.backward()
    q.detach().zero_()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        q.sum().backward()


def _norm_nvfp4():
    torch.manual_seed(317)
    w, pre = (cuda_randn(128, scale=0.1) for _ in range(2))
    a, b = cuda_randn(16, 128), cuda_randn(128, 16)
    with env_pinned("HALO_FROZEN_FP8_BASE", "1"), env_pinned("HALO_FROZEN_FP8_BWD_NVFP4", "1"):
        for seq, wp in ((1024, None), (2049, None), (2049, pre)):
            fw = fl.FrozenFP8Weight.from_tensor(cuda_randn(128, 128, scale=0.1))
            ref = fl.FrozenFP8Weight.from_tensor(fw.dequantize())
            for weight in (fw, ref):
                weight.cache_col_major()
            for step in range(1 if seq == 1024 else 3):
                x, r, cot = (cuda_randn(1, seq, 128) for _ in range(3))
                grads = []
                for weight in (fw, ref):
                    xx, wa, wb = (t.clone().requires_grad_() for t in (x, a, b))
                    s = fl.FrozenLinearWithFusedLoRA.apply(xx, weight, ((0, 128, 0.5),), 0.0, wa, wb)
                    opts = {"emit_grad_amax": True, "nvfp4_weight": fw} if weight is fw else {}
                    y = sum(_post(s, r, w, wp, **opts))
                    with patch.object(nv, "quantize_nvfp4_swizzled", wraps=nv.quantize_nvfp4_swizzled) as quantize:
                        y.backward(cot * (0.7 + 0.3 * step if seq > 1024 else 1))
                    assert quantize.call_count == int(weight is ref or step == 0)
                    grads.append(xx.grad)
                assert (fw.dgu_amax_ema is None) == (seq == 1024) and not fl._precomputed_grad_nvfp4._entries
                _close(*grads, 0.09, ("norm_nvfp4", wp is not None, step))


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels", partial_state=False)
def run(ctx):
    mg.apply_muse_glimmer_patches()
    head.apply_muse_glimmer_head_patch()
    checks = {}
    for dt, tol in ((FP32, 1e-5), (BF16, 2e-2)):
        for mode, width in (("rms", _H), ("rms", 10000), ("post", _H), ("sandwich", _H), ("sandwich", 10000)):
            record_check(checks, f"{mode}[{dt},{width}]", partial(_norms, dt, tol, mode, width))
        for fn in (_qk, _sigmoid, _head_loss):
            name = f"{fn.__name__.lstrip('_')}[{dt}]"
            record_check(checks, name, partial(fn, dt, max(tol, 1e-4) if fn is _head_loss else tol))
    cases = [_warmup, _tiny_lora, _sandwich, _fp8_producers, _saved_gate, _norm_amax, _amax_special]
    if fl.supports_frozen_fp8_device(_DEVICE):
        record_check(checks, "frozen_fp8_head", partial(_head_loss, BF16, 5e-2, True))
        cases.extend((_tiny_fp8, _fp8_checkpoint_replay, _prequant_lora, _fp8_only_lora, _saved_norms))
        cases.append(_decoder_graph)
    if nv.supports_frozen_nvfp4_device(_DEVICE):
        cases.append(_norm_nvfp4)
        record_check(checks, "decoder_graph_ema", partial(_decoder_graph, ema=True))
    for fn in (*cases, _qkvg):
        record_check(checks, fn.__name__.lstrip("_"), fn)
    return {"checks": checks}


if __name__ == "__main__":
    run()
