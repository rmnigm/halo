#!/usr/bin/env python
"""CPU tests for Muse Glimmer's fused head loss: chunk sizing, sparse compaction, token_accuracy parity,
all-masked/zero-denom edges, FP8 head parity/lifecycle, FP16 GradScaler overflow guard, and hook fallbacks."""

from __future__ import annotations

import functools
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
from peft.utils.other import ModulesToSaveWrapper
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels import muse_glimmer_head as _mgh
from halo.kernels.frozen_lora_linear import FrozenFP8Weight
from halo.kernels.frozen_nvfp4_linear import FrozenNVFP4Weight, dequantize_nvfp4, quantize_nvfp4_swizzled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models import packed_lora as _pl
from halo.models.families import muse_glimmer_head as _mghf
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_V, _H = 202_048, 6_656
BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32
_close = torch.testing.assert_close


def _liger_geom(bt: int, h: int, v: int, c: int) -> tuple[int, int]:
    chunk = min(triton.next_power_of_2(triton.cdiv(bt, triton.cdiv(v, c * h))), bt)
    return chunk, triton.cdiv(bt, chunk)


def _hl(h, w, labels, *, mult=0.25, softcap=5.0, **kw):
    return _mgh.fused_muse_head_loss(h, w, labels, output_multiplier=mult, softcap=softcap, **kw)


def _fake_liger_flce(recorded: list[dict]):
    def _impl(x, w, target, **kw):
        recorded.append(
            {
                "input_shape": tuple(x.shape),
                "target_shape": tuple(target.shape),
                "return_predicted_tokens": False,
                **kw,
            }
        )
        logits = F.linear(x.float(), w.float(), kw.get("bias"))
        if (sc := kw.get("softcap")) is not None:
            logits = sc * torch.tanh(logits / sc)
        ign, red = kw.get("ignore_index", -100), kw.get("reduction", "mean")
        loss = F.cross_entropy(logits, target, ignore_index=ign, reduction=red)
        valid = target != ign
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            loss = (x.sum() * 0.0).float() + ((w.sum() * 0.0).float() if w.requires_grad else 0.0)
        preds = logits.detach().argmax(dim=-1)
        acc = (
            (((preds == target) & valid).float().sum() / n_valid) + (loss * 0.0)
            if kw.get("return_token_accuracy")
            else None
        )
        ptok = preds if kw.get("return_predicted_tokens") else None
        return SimpleNamespace(loss=loss, z_loss=None, token_accuracy=acc, predicted_tokens=ptok)

    return _impl


def _make_head_batch(
    seed: int, seq: int, hidden: int, vocab: int, dtype: torch.dtype, mult: float = 0.25, softcap: float = 5.0
):
    torch.manual_seed(seed)
    h = torch.randn(1, seq, hidden, dtype=dtype) * (1.5 if dtype == BF16 else 1.0)
    w, labels = torch.randn(vocab, hidden, dtype=dtype) * 0.4, torch.randint(0, vocab, (1, seq), dtype=torch.long)
    with torch.no_grad():
        top = ((h[:, :-1, :].float() * mult) @ w.float().T).argmax(dim=-1)
    pos = torch.arange(seq - 1)
    labels[:, 1:] = torch.where(pos % 3 == 0, top, labels[:, 1:])
    labels[:, 1:] = torch.where(pos % 2 == 0, torch.full_like(labels[:, 1:], LABEL_IGNORE_INDEX), labels[:, 1:])
    shift_t = labels[:, 1:].reshape(-1)
    valid = shift_t != LABEL_IGNORE_INDEX
    n_valid = int(valid.sum().item())
    ref_h = h.float().clone().requires_grad_(True)
    rl = softcap * torch.tanh(F.linear(ref_h[:, :-1, :] * mult, w.float()) / softcap)
    ref_loss = F.cross_entropy(
        rl.reshape(-1, vocab), shift_t, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"
    ) / float(n_valid)
    ref_loss.backward()
    ref_acc = ((rl.detach().reshape(-1, vocab).argmax(dim=-1) == shift_t) & valid).sum().float() / float(n_valid)
    return h, w, labels, n_valid, ref_h, ref_loss, ref_acc


@pytest.mark.parametrize("elem_size,exp_chunk", [(2, 2048), (4, 1024)], ids=["bf16", "fp32"])
def test_resolve_chunk_mem_const_bounds_logits_and_avoids_reread_thrashing(elem_size, exp_chunk):
    for bt in (1, 128, 512, 1023, 1024, 2047, 2048, 4095, 4096, 8191, 8192, 16383, 16384, 32767, 32768):
        c = _mgh._resolve_chunk_mem_const(bt, _H, _V, elem_size)
        chunk, n_chunks = _liger_geom(bt, _H, _V, c)
        assert isinstance(c, int) and c >= 1
        if bt <= exp_chunk:
            assert n_chunks == 1 and chunk == bt
        elif bt <= exp_chunk * 16:
            assert (
                chunk == exp_chunk
                and chunk * _V * elem_size <= _mgh._TARGET_LOGITS_BYTES
                and _liger_geom(bt, _H, _V, c + 1)[0] > exp_chunk
            )
        else:
            assert c == 1
    assert _mgh._resolve_chunk_mem_const(65_536, _H, _V, elem_size) == 1


def test_resolve_chunk_mem_const_and_fp8_chunk_size_edges():
    c = _mgh._resolve_chunk_mem_const(512, 256, 1024, 2, target_logits_bytes=256 * 1024 * 2)
    assert _liger_geom(512, 256, 1024, c) == (256, 2) and _liger_geom(512, 256, 1024, c + 1)[0] > 256
    for args in ((0, _H, _V, 2), (1024, 0, _V, 2), (1024, _H, 0, 2), (1024, _H, 1, 2)):
        assert _mgh._resolve_chunk_mem_const(*args) == 1
    assert _mgh._resolve_chunk_mem_const(4096, _H, _V, 2, target_logits_bytes=16) >= 1
    for bt, need_fp8, exp in (
        (1, True, 1),
        (2048, True, 2048),
        (4095, True, 1024),
        (8191, True, 1024),
        (4095, False, 2048),
    ):
        assert _mgh._resolve_quantized_chunk_size(bt, _V, 2, needs_quantized_bwd=need_fp8) == exp


def test_sparse_compaction_triggers_at_1024_and_matches_reference():
    assert _mgh._SPARSE_COMPACTION_MIN_TOKENS == 128
    base_h, base_w, labels, n_valid, ref_h, ref_loss, ref_acc = _make_head_batch(7, 1024, 32, 64, FP32)
    assert 0 < n_valid < 1023 and 0.2 < ref_acc.item() < 0.5

    rec: list[dict] = []
    h, w = base_h.clone().requires_grad_(True), base_w.clone().requires_grad_(False)
    with patch.object(_mgh, "liger_fused_linear_cross_entropy", _fake_liger_flce(rec)):
        loss, acc = _hl(h, w, labels, num_items_in_batch=n_valid, sparse_compaction=True)
    loss.backward()
    r0 = rec[0]
    assert (
        r0["input_shape"] == (n_valid, 32)
        and r0["target_shape"] == (n_valid,)
        and r0["return_token_accuracy"]
        and not r0["return_predicted_tokens"]
    )
    assert r0["chunk_mem_const"] == _mgh._resolve_chunk_mem_const(n_valid, 32, 64, h.element_size())
    assert (
        not acc.requires_grad and acc.dtype == FP32 and torch.count_nonzero(h.grad[:, -1, :]) == 0 and w.grad is None
    )
    _close(loss, ref_loss, atol=1e-5, rtol=1e-5)
    _close(acc, ref_acc, atol=1e-6, rtol=1e-6)
    _close(h.grad, ref_h.grad, atol=1e-5, rtol=1e-5)

    # Below threshold or trainable weight disables compaction.
    rec_s, rec_tw = [], []
    with patch.object(_mgh, "liger_fused_linear_cross_entropy", _fake_liger_flce(rec_s)):
        _hl(base_h[:, :64, :].clone().requires_grad_(True), w, labels[:, :64], sparse_compaction=True)
    assert rec_s[0]["input_shape"] == (63, 32)

    h_tw, w_tw = base_h.clone().requires_grad_(True), base_w.clone().requires_grad_(True)
    with patch.object(_mgh, "liger_fused_linear_cross_entropy", _fake_liger_flce(rec_tw)):
        loss_tw, acc_tw = _hl(h_tw, w_tw, labels, sparse_compaction=True)
    loss_tw.backward()
    assert rec_tw[0]["input_shape"] == (1023, 32) and w_tw.grad is not None and w_tw.grad.norm() > 0
    _close(loss_tw, ref_loss, atol=1e-5, rtol=1e-5)
    _close(acc_tw, ref_acc, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("train_w", [False, True], ids=["frozen_w", "trainable_w"])
@pytest.mark.parametrize("n_items", [None, 0, torch.tensor(0), 16], ids=["none", "int0", "tensor0", "int16"])
def test_all_masked_and_zero_denominator_stay_finite(sparse, train_w, n_items):
    torch.manual_seed(13)
    h, w = torch.randn(1, 256, 16, requires_grad=True), torch.randn(32, 16, requires_grad=train_w)
    labels, rec = torch.full((1, 256), LABEL_IGNORE_INDEX, dtype=torch.long), []
    with patch.object(_mgh, "liger_fused_linear_cross_entropy", _fake_liger_flce(rec)):
        loss, acc = _hl(h, w, labels, mult=0.5, num_items_in_batch=n_items, sparse_compaction=sparse)
    loss.backward()
    assert (rec == []) if (sparse and not train_w) else (len(rec) == 1)
    assert torch.isfinite(loss) and loss.item() == 0.0 and torch.isfinite(acc)
    assert acc.item() == 0.0 and not acc.requires_grad
    assert h.grad is not None and torch.isfinite(h.grad).all() and torch.count_nonzero(h.grad) == 0
    assert (w.grad is not None and torch.count_nonzero(w.grad) == 0) if train_w else (w.grad is None)


def test_empty_shifted_targets_and_hook_and_kwarg_fallbacks():
    h, w = torch.randn(1, 1, 16, requires_grad=True), torch.randn(32, 16, requires_grad=True)
    loss, acc = _hl(h, w, torch.zeros(1, 1, dtype=torch.long), mult=1.0)
    loss.backward()
    assert loss.item() == 0.0 and acc.item() == 0.0 and not acc.requires_grad
    assert torch.count_nonzero(h.grad) == 0 and torch.count_nonzero(w.grad) == 0

    head = nn.Linear(16, 32, bias=False, dtype=BF16)
    assert not _mghf._can_fuse_lm_head(head)
    with patch.object(torch.Tensor, "is_cuda", True):
        assert _mghf._can_fuse_lm_head(head) and not _mghf._can_fuse_lm_head(nn.Linear(16, 32, bias=True, dtype=BF16))
        assert not _mghf._can_fuse_lm_head(nn.Linear(16, 32, bias=False, dtype=torch.float64))
        regs = (
            head.register_forward_hook,
            head.register_forward_pre_hook,
            head.register_full_backward_hook,
            head.register_full_backward_pre_hook,
        )
        for reg in regs:
            handle = reg(lambda *_a: None)
            try:
                assert not _mghf._can_fuse_lm_head(head)
            finally:
                handle.remove()
            assert _mghf._can_fuse_lm_head(head)
        leg = nn.Linear(16, 32, bias=False, dtype=BF16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            lh = leg.register_backward_hook(lambda *_a: None)
        try:
            assert not _mghf._can_fuse_lm_head(leg)
        finally:
            lh.remove()
        assert _mghf._can_fuse_lm_head(leg)

    cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    orig_fwd, called_orig, called_fused = cls.forward, [], []

    def _fake_orig(self, input_ids=None, labels=None, **kw):
        called_orig.append(kw)
        return SimpleNamespace(loss=torch.tensor(0.0, requires_grad=True), logits=None)

    def _fake_fused(*a, **kw):
        called_fused.append(kw)
        return torch.tensor(0.0, requires_grad=True), torch.tensor(1.0)

    try:
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).train().float()
        ids = torch.randint(0, model.config.text_config.vocab_size, (1, 8))
        cls.forward = _fake_orig
        _mghf.apply_muse_glimmer_head_patch()
        stub_h = torch.zeros(1, 8, model.config.text_config.hidden_size)
        with (
            patch.object(model.model, "forward", return_value=SimpleNamespace(last_hidden_state=stub_h)),
            patch.object(_mghf, "_can_fuse_lm_head", return_value=True),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(_mghf, "fused_muse_head_loss", side_effect=_fake_fused),
        ):
            model(input_ids=ids, labels=ids, ignore_index=-100, label_smoothing=0.0)
            assert len(called_fused) == 1 and not called_orig
            model(input_ids=ids, labels=ids, ignore_index=0)
            model(input_ids=ids, labels=ids, label_smoothing=0.1)
            assert len(called_fused) == 1 and called_orig[0]["ignore_index"] == 0
            assert called_orig[1]["label_smoothing"] == 0.1
    finally:
        cls.forward = orig_fwd


@pytest.mark.parametrize("bwd_mode", ["fp8_bwd", "bf16_bwd"])
def test_frozen_fp8_muse_head_loss_cpu_parity_chunking_and_all_masked(bwd_mode):
    base_h, base_w, labels, _, ref_h, ref_loss, ref_acc = _make_head_batch(17, 140, 32, 64, BF16)
    fp8_w, empty_w = FrozenFP8Weight.from_tensor(base_w), torch.empty((0,), dtype=BF16)
    with patch.object(_mgh, "_resolve_quantized_chunk_size", return_value=16):
        h = base_h.clone().requires_grad_(True)
        loss, acc = _hl(h, empty_w, labels, sparse_compaction=True, quantized_weight=fp8_w, fp8_bwd_mode=bwd_mode)
        loss.backward()
    assert abs(loss.item() - ref_loss.item()) <= 5e-2 * max(abs(ref_loss.item()), 1.0)
    assert abs(acc.item() - ref_acc.item()) <= 5e-2 and torch.count_nonzero(h.grad[:, -1, :]) == 0
    assert ((h.grad[:, :-1, :].float() - ref_h.grad[:, :-1, :]).norm() / ref_h.grad[:, :-1, :].norm()).item() < 0.08

    h_ign, ign = base_h.clone().requires_grad_(True), torch.full_like(labels, LABEL_IGNORE_INDEX)
    l_ign, a_ign = _hl(h_ign, empty_w, ign, sparse_compaction=False, quantized_weight=fp8_w, fp8_bwd_mode=bwd_mode)
    l_ign.backward()
    assert l_ign.item() == 0.0 and a_ign.item() == 0.0 and torch.count_nonzero(h_ign.grad) == 0


def test_resolve_quantized_lm_head_quantizes_restores_and_skips_tied_or_trainable():
    torch.manual_seed(23)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).bfloat16().train()
    orig_w = model.lm_head.weight.detach().clone()
    x = torch.randn(1, 4, model.config.text_config.hidden_size, dtype=BF16)
    orig_res = _pl.resolve_packable_projections

    def _cpu_res(o, a, p, i, **kw):
        return orig_res(o, a, p, i, require_cuda=False, fp8_mode="fp8_bwd")

    with patch.object(_mghf, "resolve_packable_projections", side_effect=_cpu_res):
        assert model.lm_head.weight.requires_grad and _mghf._resolve_quantized_lm_head(model, model.lm_head, x) is None
        model.lm_head.weight.requires_grad_(False)
        fp8_base = _mghf._resolve_quantized_lm_head(model, model.lm_head, x)
        assert isinstance(fp8_base, _pl.FrozenQuantizedPackedBase) and model.lm_head.weight.numel() == 0
        assert getattr(model, _mghf._PACKED_LM_HEAD_ATTR) is fp8_base
        sd_w, ref_y = model.state_dict()["lm_head.weight"], F.linear(x.float(), orig_w.float())
        assert sd_w.shape == orig_w.shape and (sd_w.float() - orig_w.float()).norm() / orig_w.float().norm() < 0.05
        assert (model.lm_head(x).float() - ref_y).norm() / ref_y.norm() < 0.05
        assert _pl.restore_all_packed_base_weights(model) == 1 and model.lm_head.weight.shape == orig_w.shape
        assert not hasattr(model, _mghf._PACKED_LM_HEAD_ATTR)

        model.lm_head.weight = model.get_input_embeddings().weight
        model.lm_head.weight.requires_grad_(False)
        assert _mghf._resolve_quantized_lm_head(model, model.lm_head, x) is None and model.lm_head.weight.numel() > 0
        wrapped = ModulesToSaveWrapper(model.get_input_embeddings(), adapter_name="default")
        model.set_input_embeddings(wrapped)
        assert wrapped.original_module.weight is model.lm_head.weight and wrapped.original_module.weight.numel() > 0
        assert _mghf._resolve_quantized_lm_head(model, model.lm_head, x) is None


def test_frozen_fp8_muse_head_loss_fp16_grad_scaler_no_overflow_on_ignored_tokens():
    torch.manual_seed(31)
    h = (torch.randn(1, 16, 32, dtype=FP16) * 0.5).requires_grad_(True)
    fp8_w = FrozenFP8Weight.from_tensor(torch.randn(64, 32, dtype=FP16) * 0.1)
    labels = torch.randint(0, 64, (1, 16), dtype=torch.long)
    labels[:, 1::2] = LABEL_IGNORE_INDEX
    kw = {"num_items_in_batch": 1, "sparse_compaction": False, "quantized_weight": fp8_w, "fp8_bwd_mode": "fp8_bwd"}
    loss, _ = _hl(h, torch.empty((0,), dtype=FP16), labels, **kw)
    (loss * 65536.0).backward()
    assert h.grad is not None and h.grad.dtype == FP16 and torch.isfinite(h.grad).all()
    assert torch.count_nonzero(h.grad[:, -1, :]) == 0 and torch.count_nonzero(h.grad[:, 0:-1:2, :]) == 0
    assert h.grad.abs().max().item() > 0.0


@pytest.mark.parametrize(("mode", "weight_type"), [("mlp", FrozenFP8Weight), ("all", FrozenNVFP4Weight)])
def test_muse_head_quantization_follows_nvfp4_scope(mode, weight_type):
    model = nn.Module()
    model.lm_head = nn.Linear(128, 256, bias=False).bfloat16().requires_grad_(False)
    x = torch.randn(1, 7, 128, dtype=BF16)
    resolver = functools.partial(_pl.resolve_packable_projections, require_cuda=False, nvfp4_mode=mode)
    with patch.object(_mghf, "resolve_packable_projections", resolver):
        bundle = _mghf._resolve_quantized_lm_head(model, model.lm_head, x)
    assert isinstance(bundle.weight, weight_type)
    torch.testing.assert_close(model.state_dict()["lm_head.weight"], bundle.weight.dequantize(), rtol=0, atol=0)


def test_nvfp4_head_loss_and_dx_match_chunked_quantized_reference():
    torch.manual_seed(73)
    hidden = torch.randn(2, 9, 128, dtype=BF16, requires_grad=True)
    weight = FrozenNVFP4Weight.from_tensor(torch.randn(256, 128, dtype=BF16) * 0.1)
    targets = torch.randint(0, 256, (2, 9))
    targets[:, ::3] = LABEL_IGNORE_INDEX
    with patch.object(_mgh, "_resolve_quantized_chunk_size", return_value=7):
        actual_loss, actual_accuracy = _hl(
            hidden,
            torch.empty(0, dtype=BF16),
            None,
            shift_labels=targets,
            quantized_weight=weight,
            mult=0.196,
        )
    actual_loss.backward()

    scaled = (hidden.detach() * 0.196).reshape(-1, 128)
    target_flat = targets.flatten()
    forward_weight = weight.dequantize(out_dtype=FP32)
    backward_weight = dequantize_nvfp4(weight.w_bwd, weight.scale_bwd, weight.global_scale_bwd)
    losses, accuracies, gradients = [], [], []
    for start in range(0, scaled.shape[0], 7):
        activation = dequantize_nvfp4(*quantize_nvfp4_swizzled(scaled[start : start + 7]))
        logits = (activation @ forward_weight.t()).to(BF16).float().requires_grad_()
        capped = 5.0 * torch.tanh(logits / 5.0)
        target_chunk = target_flat[start : start + 7]
        loss = F.cross_entropy(capped, target_chunk, ignore_index=LABEL_IGNORE_INDEX, reduction="none")
        d_logits = torch.autograd.grad(loss.sum(), logits)[0].to(BF16)
        quantized_grad = dequantize_nvfp4(*quantize_nvfp4_swizzled(d_logits))
        gradients.append((quantized_grad @ backward_weight.t()).to(BF16))
        losses.append(loss.detach())
        accuracies.append(((capped.argmax(-1) == target_chunk) & (target_chunk != LABEL_IGNORE_INDEX)).float())
    count = (target_flat != LABEL_IGNORE_INDEX).sum()
    expected_loss = torch.cat(losses).sum() / count
    expected_accuracy = torch.cat(accuracies).sum() / count
    expected_dx = (torch.cat(gradients).float() * count.float().reciprocal()).to(BF16).reshape_as(hidden) * 0.196
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(actual_accuracy, expected_accuracy, rtol=0, atol=0)
    torch.testing.assert_close(hidden.grad, expected_dx, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
