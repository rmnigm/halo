#!/usr/bin/env python
"""CPU tests for Muse Glimmer's fused head loss: chunk sizing, sparse compaction, token_accuracy parity,
all-masked/zero-denom edges, FP8 head parity/lifecycle, FP16 GradScaler overflow guard, and hook fallbacks."""

from __future__ import annotations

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
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models import packed_lora as _pl
from halo.models.families import muse_glimmer_head as _mghf
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_V, _H = 202_048, 6_656
BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32
_close = torch.testing.assert_close


def _hl(h, w, labels, *, mult=0.25, softcap=5.0, **kw):
    return _mgh.fused_muse_head_loss(h, w, labels, output_multiplier=mult, softcap=softcap, **kw)


def _fake_liger_flce(recorded: list[dict]):
    def _impl(x, w, target, **kw):
        recorded.append({"input_shape": tuple(x.shape), **kw})
        logits = F.linear(x.float(), w.float(), kw.get("bias"))
        if (sc := kw.get("softcap")) is not None:
            logits = sc * torch.tanh(logits / sc)
        ign, red = kw.get("ignore_index", -100), kw.get("reduction", "mean")
        loss = F.cross_entropy(logits, target, ignore_index=ign, reduction=red)
        valid = target != ign
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            loss = (x.sum() * 0.0).float() + ((w.sum() * 0.0).float() if w.requires_grad else 0.0)
        acc = (
            (((logits.detach().argmax(dim=-1) == target) & valid).float().sum() / n_valid) + (loss * 0.0)
            if kw.get("return_token_accuracy")
            else None
        )
        return SimpleNamespace(loss=loss, z_loss=None, token_accuracy=acc, predicted_tokens=None)

    return _impl


def _make_batch(seed: int, seq: int, hidden: int, vocab: int, dt: torch.dtype, mult=0.25, softcap=5.0):
    torch.manual_seed(seed)
    h = torch.randn(1, seq, hidden, dtype=dt) * (1.5 if dt == BF16 else 1.0)
    w, labels = torch.randn(vocab, hidden, dtype=dt) * 0.4, torch.randint(0, vocab, (1, seq), dtype=torch.long)
    with torch.no_grad():
        top = ((h[:, :-1, :].float() * mult) @ w.float().T).argmax(dim=-1)
    pos = torch.arange(seq - 1)
    labels[:, 1:] = torch.where(pos % 3 == 0, top, labels[:, 1:])
    labels[:, 1:] = torch.where(pos % 2 == 0, torch.full_like(labels[:, 1:], LABEL_IGNORE_INDEX), labels[:, 1:])
    st = labels[:, 1:].reshape(-1)
    valid = st != LABEL_IGNORE_INDEX
    n_valid = int(valid.sum().item())
    rh = h.float().clone().requires_grad_(True)
    rl = softcap * torch.tanh(F.linear(rh[:, :-1, :] * mult, w.float()) / softcap)
    r_loss = F.cross_entropy(rl.reshape(-1, vocab), st, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / n_valid
    r_loss.backward()
    r_acc = ((rl.detach().reshape(-1, vocab).argmax(dim=-1) == st) & valid).sum().float() / n_valid
    return h, w, labels, n_valid, rh, r_loss, r_acc


@pytest.mark.parametrize("elem_size,exp_chunk", [(2, 2048), (4, 1024)], ids=["bf16", "fp32"])
def test_resolve_chunk_sizes_bound_logits(elem_size, exp_chunk):
    for bt in (1, 1024, 2048, 4096, 8192, 16384, 32768):
        c = _mgh._resolve_chunk_mem_const(bt, _H, _V, elem_size)
        chunk = min(triton.next_power_of_2(triton.cdiv(bt, triton.cdiv(_V, c * _H))), bt)
        n_chunks = triton.cdiv(bt, chunk)
        assert isinstance(c, int) and c >= 1
        if bt <= exp_chunk:
            assert n_chunks == 1 and chunk == bt
        elif bt <= exp_chunk * 16:
            assert chunk == exp_chunk and chunk * _V * elem_size <= _mgh._TARGET_LOGITS_BYTES
        else:
            assert c == 1
    assert _mgh._resolve_chunk_mem_const(0, _H, _V, elem_size) == 1
    for bt, need_fp8, exp in ((1, True, 1), (2048, True, 2048), (4095, True, 1024), (4095, False, 2048)):
        assert _mgh._resolve_quantized_chunk_size(bt, _V, 2, needs_quantized_bwd=need_fp8) == exp


def test_sparse_compaction_matches_reference_and_gates():
    assert _mgh._SPARSE_COMPACTION_MIN_TOKENS == 2048
    bh, bw, labels, n_valid, rh, r_loss, r_acc = _make_batch(7, 2064, 32, 64, FP32)
    rec: list[dict] = []
    h, w = bh.clone().requires_grad_(True), bw.clone().requires_grad_(False)
    with patch.object(_mgh, "liger_fused_linear_cross_entropy", _fake_liger_flce(rec)):
        loss, acc = _hl(h, w, labels, num_items_in_batch=n_valid, sparse_compaction=True)
    loss.backward()
    assert rec[0]["input_shape"] == (n_valid, 32) and rec[0]["return_token_accuracy"]
    assert (
        not acc.requires_grad and acc.dtype == FP32 and torch.count_nonzero(h.grad[:, -1, :]) == 0 and w.grad is None
    )
    _close(loss, r_loss, atol=1e-5, rtol=1e-5)
    _close(acc, r_acc, atol=1e-6, rtol=1e-6)
    _close(h.grad, rh.grad, atol=1e-5, rtol=1e-5)

    rec_s, rec_tw = [], []
    with patch.object(_mgh, "liger_fused_linear_cross_entropy", _fake_liger_flce(rec_s)):
        _hl(bh[:, :1024, :].clone().requires_grad_(True), w, labels[:, :1024], sparse_compaction=True)
    assert rec_s[0]["input_shape"] == (1023, 32)
    h_tw, w_tw = bh.clone().requires_grad_(True), bw.clone().requires_grad_(True)
    with patch.object(_mgh, "liger_fused_linear_cross_entropy", _fake_liger_flce(rec_tw)):
        _hl(h_tw, w_tw, labels, sparse_compaction=True)[0].backward()
    assert rec_tw[0]["input_shape"] == (2063, 32) and w_tw.grad is not None and w_tw.grad.norm() > 0


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("train_w", [False, True], ids=["frozen_w", "trainable_w"])
@pytest.mark.parametrize("n_items", [None, 0, torch.tensor(0)], ids=["none", "int0", "tensor0"])
def test_all_masked_and_zero_denominator_stay_finite(sparse, train_w, n_items):
    torch.manual_seed(13)
    seq = _mgh._SPARSE_COMPACTION_MIN_TOKENS + 16
    h, w = torch.randn(1, seq, 16, requires_grad=True), torch.randn(32, 16, requires_grad=train_w)
    labels, rec = torch.full((1, seq), LABEL_IGNORE_INDEX, dtype=torch.long), []
    with patch.object(_mgh, "liger_fused_linear_cross_entropy", _fake_liger_flce(rec)):
        loss, acc = _hl(h, w, labels, mult=0.5, num_items_in_batch=n_items, sparse_compaction=sparse)
    loss.backward()
    assert (rec == []) if (sparse and not train_w) else (len(rec) == 1)
    assert torch.isfinite(loss) and loss.item() == 0.0 and acc.item() == 0.0 and torch.count_nonzero(h.grad) == 0


def test_empty_targets_hook_and_kwarg_fallbacks():
    h, w = torch.randn(1, 1, 16, requires_grad=True), torch.randn(32, 16, requires_grad=True)
    loss, acc = _hl(h, w, torch.zeros(1, 1, dtype=torch.long), mult=1.0)
    loss.backward()
    assert loss.item() == 0.0 and acc.item() == 0.0 and torch.count_nonzero(h.grad) == 0

    head = nn.Linear(16, 32, bias=False, dtype=BF16)
    assert not _mghf._can_fuse_lm_head(head)
    with patch.object(torch.Tensor, "is_cuda", True):
        assert _mghf._can_fuse_lm_head(head) and not _mghf._can_fuse_lm_head(nn.Linear(16, 32, bias=True, dtype=BF16))
        for reg in (head.register_forward_hook, head.register_forward_pre_hook, head.register_full_backward_hook):
            handle = reg(lambda *_a: None)
            try:
                assert not _mghf._can_fuse_lm_head(head)
            finally:
                handle.remove()
        legacy = nn.Linear(16, 32, bias=False, dtype=BF16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            lh = legacy.register_backward_hook(lambda *_a: None)
        try:
            assert not _mghf._can_fuse_lm_head(legacy)
        finally:
            lh.remove()

    cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    orig_fwd, called_orig, called_fused = cls.forward, [], []
    try:
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).train().float()
        ids = torch.randint(0, model.config.text_config.vocab_size, (1, 8))
        cls.forward = lambda self, input_ids=None, labels=None, **kw: (
            called_orig.append(kw),
            SimpleNamespace(loss=torch.tensor(0.0, requires_grad=True), logits=None),
        )[1]
        _mghf.apply_muse_glimmer_head_patch()
        stub_h = torch.zeros(1, 8, model.config.text_config.hidden_size)
        with (
            patch.object(model.model, "forward", return_value=SimpleNamespace(last_hidden_state=stub_h)),
            patch.object(_mghf, "_can_fuse_lm_head", return_value=True),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(
                _mghf,
                "fused_muse_head_loss",
                side_effect=lambda *a, **kw: (
                    called_fused.append(kw),
                    (torch.tensor(0.0, requires_grad=True), torch.tensor(1.0)),
                )[1],
            ),
        ):
            model(input_ids=ids, labels=ids, ignore_index=-100, label_smoothing=0.0)
            model(input_ids=ids, labels=ids, ignore_index=0)
            model(input_ids=ids, labels=ids, label_smoothing=0.1)
            assert (
                len(called_fused) == 1
                and called_orig[0]["ignore_index"] == 0
                and called_orig[1]["label_smoothing"] == 0.1
            )
    finally:
        cls.forward = orig_fwd


def test_frozen_fp8_head_parity_lifecycle_and_fp16_scaler():
    bh, bw, labels, _, rh, r_loss, r_acc = _make_batch(17, 140, 32, 64, BF16)
    fp8_w, empty_w = FrozenFP8Weight.from_tensor(bw), torch.empty((0,), dtype=BF16)
    with patch.object(_mgh, "_resolve_quantized_chunk_size", return_value=16):
        h = bh.clone().requires_grad_(True)
        loss, acc = _hl(h, empty_w, labels, sparse_compaction=True, quantized_weight=fp8_w)
        loss.backward()
    assert abs(loss.item() - r_loss.item()) <= 5e-2 * max(abs(r_loss.item()), 1.0)
    assert abs(acc.item() - r_acc.item()) <= 5e-2 and torch.count_nonzero(h.grad[:, -1, :]) == 0
    assert ((h.grad[:, :-1, :].float() - rh.grad[:, :-1, :]).norm() / rh.grad[:, :-1, :].norm()).item() < 0.08

    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).bfloat16().train()
    orig_w, x = (
        model.lm_head.weight.detach().clone(),
        torch.randn(1, 4, model.config.text_config.hidden_size, dtype=BF16),
    )
    orig_res = _pl.resolve_packable_projections
    with patch.object(
        _mghf,
        "resolve_packable_projections",
        side_effect=lambda o, a, p, i, **kw: orig_res(o, a, p, i, require_cuda=False, use_fp8=True),
    ):
        assert _mghf._resolve_quantized_lm_head(model, model.lm_head, x) is None
        model.lm_head.weight.requires_grad_(False)
        fp8_base = _mghf._resolve_quantized_lm_head(model, model.lm_head, x)
        assert isinstance(fp8_base, _pl.FrozenQuantizedPackedBase) and model.lm_head.weight.numel() == 0
        assert model.state_dict()["lm_head.weight"].shape == orig_w.shape
        assert _pl.restore_all_packed_base_weights(model) == 1 and model.lm_head.weight.shape == orig_w.shape
        model.lm_head.weight = model.get_input_embeddings().weight
        model.lm_head.weight.requires_grad_(False)
        assert _mghf._resolve_quantized_lm_head(model, model.lm_head, x) is None
        model.set_input_embeddings(ModulesToSaveWrapper(model.get_input_embeddings(), adapter_name="default"))
        assert _mghf._resolve_quantized_lm_head(model, model.lm_head, x) is None

    h16 = (torch.randn(1, 16, 32, dtype=FP16) * 0.5).requires_grad_(True)
    lbl16 = torch.randint(0, 64, (1, 16), dtype=torch.long)
    lbl16[:, 1::2] = LABEL_IGNORE_INDEX
    qw16 = FrozenFP8Weight.from_tensor(torch.randn(64, 32, dtype=FP16) * 0.1)
    l16, _ = _hl(
        h16, torch.empty((0,), dtype=FP16), lbl16, num_items_in_batch=1, sparse_compaction=False, quantized_weight=qw16
    )
    (l16 * 65536.0).backward()
    assert torch.isfinite(h16.grad).all() and torch.count_nonzero(h16.grad[:, -1, :]) == 0 and h16.grad.abs().max() > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
