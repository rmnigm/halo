#!/usr/bin/env python
"""CPU tests for Muse Glimmer's fused head loss: dynamic Liger ``chunk_mem_const`` sizing, sparse compaction at
``T=1024``, ``return_token_accuracy`` parity, all-masked / zero-denominator edge cases, and hook fallbacks."""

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

from halo.kernels import muse_glimmer_head
from halo.kernels.frozen_lora_linear import FrozenFP8Weight
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_head import (
    _SPARSE_COMPACTION_MIN_TOKENS,
    _TARGET_LOGITS_BYTES,
    _resolve_chunk_mem_const,
    _resolve_fp8_chunk_size,
    fused_muse_head_loss,
)
from halo.models import packed_lora
from halo.models.families import muse_glimmer_head as muse_glimmer_head_family
from halo.models.families.muse_glimmer_head import (
    _PACKED_LM_HEAD_ATTR,
    _can_fuse_lm_head,
    _resolve_fp8_lm_head,
    apply_muse_glimmer_head_patch,
)
from halo.models.packed_lora import FrozenFP8PackedBase, restore_all_packed_base_weights
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_RELEASE_VOCAB = 202_048
_RELEASE_HIDDEN = 6_656


def _liger_chunk_geometry(num_tokens: int, hidden_size: int, vocab_size: int, chunk_mem_const: int) -> tuple[int, int]:
    """Exact ``(chunk_size, num_chunks)`` arithmetic from ``liger_kernel.ops.fused_linear_cross_entropy``."""
    inc_factor = triton.cdiv(vocab_size, chunk_mem_const * hidden_size)
    chunk_size = min(triton.next_power_of_2(triton.cdiv(num_tokens, inc_factor)), num_tokens)
    return chunk_size, triton.cdiv(num_tokens, chunk_size)


def _fake_liger_flce(recorded: list[dict]):
    """CPU reference matching ``liger_fused_linear_cross_entropy`` including its ``0.0 / 0 = nan`` all-masked
    ``token_accuracy`` behavior and autograd-attached floating-point outputs."""

    def _impl(
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        *,
        bias=None,
        ignore_index: int = -100,
        reduction: str = "mean",
        softcap: float | None = None,
        accum_dtype=None,
        return_token_accuracy: bool = False,
        return_predicted_tokens: bool = False,
        chunk_mem_const: int = 1,
    ):
        recorded.append(
            {
                "input_shape": tuple(input_tensor.shape),
                "target_shape": tuple(target.shape),
                "reduction": reduction,
                "softcap": softcap,
                "accum_dtype": accum_dtype,
                "return_token_accuracy": return_token_accuracy,
                "return_predicted_tokens": return_predicted_tokens,
                "chunk_mem_const": chunk_mem_const,
            }
        )
        logits = F.linear(input_tensor.float(), weight.float(), bias)
        if softcap is not None:
            logits = softcap * torch.tanh(logits / softcap)
        loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)
        # Keep gradient connections intact on all-masked batches just like Liger's zero-grad forward pass.
        valid_mask = target != ignore_index
        total_non_ignore = int(valid_mask.sum().item())
        if total_non_ignore == 0:
            loss = (input_tensor.sum() * 0.0).float()
            if weight.requires_grad:
                loss = loss + (weight.sum() * 0.0).float()
        token_accuracy = None
        if return_token_accuracy:
            correct = ((logits.detach().argmax(dim=-1) == target) & valid_mask).to(torch.float32).sum()
            # Mirror Liger's unguarded division and non-detached autograd output tensor.
            token_accuracy = (correct / total_non_ignore) + (loss * 0.0)
        predicted_tokens = logits.detach().argmax(dim=-1) if return_predicted_tokens else None
        return SimpleNamespace(
            loss=loss,
            z_loss=None,
            token_accuracy=token_accuracy,
            predicted_tokens=predicted_tokens,
        )

    return _impl


@pytest.mark.parametrize("element_size,expected_target_chunk", [(2, 2048), (4, 1024)], ids=["bf16", "fp32"])
def test_resolve_chunk_mem_const_bounds_logits_and_avoids_reread_thrashing(element_size, expected_target_chunk):
    """At release ``V=202,048, H=6,656``, dynamic ``chunk_mem_const`` runs 1 chunk up to ``expected_target_chunk``,
    stays at ``expected_target_chunk`` up to 16x that length (bounding transient logits <= 800 MiB), and is maximal."""
    for bt in (1, 128, 512, 1023, 1024, 2047, 2048, 4095, 4096, 8191, 8192, 16383, 16384, 32767, 32768):
        c = _resolve_chunk_mem_const(bt, _RELEASE_HIDDEN, _RELEASE_VOCAB, element_size)
        assert isinstance(c, int) and c >= 1
        chunk_size, num_chunks = _liger_chunk_geometry(bt, _RELEASE_HIDDEN, _RELEASE_VOCAB, c)
        if bt <= expected_target_chunk:
            assert num_chunks == 1 and chunk_size == bt, (bt, c, chunk_size, num_chunks)
        elif bt <= expected_target_chunk * 16:
            assert chunk_size == expected_target_chunk, (bt, c, chunk_size, num_chunks)
            assert chunk_size * _RELEASE_VOCAB * element_size <= _TARGET_LOGITS_BYTES
            # Maximality: bumping chunk_mem_const by 1 would blow past the target chunk budget.
            larger_chunk, _ = _liger_chunk_geometry(bt, _RELEASE_HIDDEN, _RELEASE_VOCAB, c + 1)
            assert larger_chunk > expected_target_chunk, (bt, c, larger_chunk)
        else:
            assert c == 1

    # Above the 16x ceiling (e.g., 65536 bf16), falls back to chunk_mem_const=1 without crashing.
    assert _resolve_chunk_mem_const(65_536, _RELEASE_HIDDEN, _RELEASE_VOCAB, element_size) == 1


def test_resolve_chunk_mem_const_exact_multiples_and_degenerate_shapes():
    """Exact ``V % H == 0`` has no off-by-one jump, and degenerate/huge shapes still return a valid positive int."""
    # V=1024, H=256, elem=2, budget=1024*2*256 bytes -> target_tokens=256.
    budget = 256 * 1024 * 2
    c = _resolve_chunk_mem_const(512, 256, 1024, 2, target_logits_bytes=budget)
    chunk_size, num_chunks = _liger_chunk_geometry(512, 256, 1024, c)
    assert chunk_size == 256 and num_chunks == 2
    assert _liger_chunk_geometry(512, 256, 1024, c + 1)[0] > 256

    assert _resolve_chunk_mem_const(0, 6656, 202_048, 2) == 1
    assert _resolve_chunk_mem_const(1024, 0, 202_048, 2) == 1
    assert _resolve_chunk_mem_const(1024, 6656, 0, 2) == 1
    assert _resolve_chunk_mem_const(1024, 6656, 1, 2) == 1
    # Budget smaller than a single token's logits row still returns a valid positive integer.
    assert _resolve_chunk_mem_const(4096, 6656, 202_048, 2, target_logits_bytes=16) >= 1


def test_sparse_compaction_triggers_at_1024_and_matches_reference():
    assert _SPARSE_COMPACTION_MIN_TOKENS == 128
    torch.manual_seed(7)
    batch, seq, hidden, vocab = 1, 1024, 32, 64
    output_multiplier = 0.25
    softcap = 5.0

    base_h = torch.randn(batch, seq, hidden, dtype=torch.float32)
    base_w = torch.randn(vocab, hidden, dtype=torch.float32) * 0.4
    labels = torch.randint(0, vocab, (batch, seq), dtype=torch.long)
    # Mask half the shifted targets and force ~1/3 of valid targets to match argmax for non-vacuous accuracy.
    with torch.no_grad():
        top_ids = ((base_h[:, :-1, :] * output_multiplier) @ base_w.T).argmax(dim=-1)
    pos = torch.arange(seq - 1)
    labels[:, 1:] = torch.where(pos % 3 == 0, top_ids, labels[:, 1:])
    labels[:, 1:] = torch.where(pos % 2 == 0, torch.full_like(labels[:, 1:], LABEL_IGNORE_INDEX), labels[:, 1:])

    shift_targets = labels[:, 1:].reshape(-1)
    valid_mask = shift_targets != LABEL_IGNORE_INDEX
    valid_count = int(valid_mask.sum().item())
    assert 0 < valid_count < seq - 1

    # Eager reference.
    ref_h = base_h.clone().requires_grad_(True)
    ref_logits = softcap * torch.tanh(F.linear(ref_h[:, :-1, :] * output_multiplier, base_w) / softcap)
    ref_loss = F.cross_entropy(
        ref_logits.reshape(-1, vocab), shift_targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"
    ) / float(valid_count)
    ref_loss.backward()
    ref_acc = ((ref_logits.detach().reshape(-1, vocab).argmax(dim=-1) == shift_targets) & valid_mask).sum().float() / (
        float(valid_count)
    )
    assert 0.2 < ref_acc.item() < 0.5

    recorded: list[dict] = []
    h = base_h.clone().requires_grad_(True)
    w = base_w.clone().requires_grad_(False)
    with patch.object(muse_glimmer_head, "liger_fused_linear_cross_entropy", _fake_liger_flce(recorded)):
        loss, token_acc = fused_muse_head_loss(
            h,
            w,
            labels,
            output_multiplier=output_multiplier,
            softcap=softcap,
            num_items_in_batch=valid_count,
            sparse_compaction=True,
        )
    loss.backward()

    assert len(recorded) == 1
    assert recorded[0]["input_shape"] == (valid_count, hidden), "sparse compaction did not compact T=1024 rows"
    assert recorded[0]["target_shape"] == (valid_count,)
    assert recorded[0]["return_token_accuracy"] is True
    assert recorded[0]["return_predicted_tokens"] is False
    assert recorded[0]["chunk_mem_const"] == _resolve_chunk_mem_const(valid_count, hidden, vocab, h.element_size())
    assert not token_acc.requires_grad and token_acc.dtype == torch.float32
    torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(token_acc, ref_acc, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(h.grad, ref_h.grad, atol=1e-5, rtol=1e-5)
    assert torch.count_nonzero(h.grad[:, -1, :]) == 0
    assert w.grad is None

    # Below _SPARSE_COMPACTION_MIN_TOKENS or with trainable weight, compaction stays off.
    recorded_short: list[dict] = []
    short_h = base_h[:, :64, :].clone().requires_grad_(True)
    with patch.object(muse_glimmer_head, "liger_fused_linear_cross_entropy", _fake_liger_flce(recorded_short)):
        fused_muse_head_loss(
            short_h,
            w,
            labels[:, :64],
            output_multiplier=output_multiplier,
            softcap=softcap,
            sparse_compaction=True,
        )
    assert recorded_short[0]["input_shape"] == (63, hidden)

    recorded_train_w: list[dict] = []
    h_tw = base_h.clone().requires_grad_(True)
    w_tw = base_w.clone().requires_grad_(True)
    with patch.object(muse_glimmer_head, "liger_fused_linear_cross_entropy", _fake_liger_flce(recorded_train_w)):
        loss_tw, acc_tw = fused_muse_head_loss(
            h_tw,
            w_tw,
            labels,
            output_multiplier=output_multiplier,
            softcap=softcap,
            sparse_compaction=True,
        )
    loss_tw.backward()
    assert recorded_train_w[0]["input_shape"] == (seq - 1, hidden)
    assert w_tw.grad is not None and w_tw.grad.norm() > 0
    torch.testing.assert_close(loss_tw, ref_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(acc_tw, ref_acc, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("sparse_compaction", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("train_weight", [False, True], ids=["frozen_w", "trainable_w"])
@pytest.mark.parametrize(
    "num_items_in_batch", [None, 0, torch.tensor(0), 16], ids=["none", "int0", "tensor0", "int16"]
)
def test_all_masked_and_zero_denominator_stay_finite(sparse_compaction, train_weight, num_items_in_batch):
    """All-masked batches never produce NaN loss, NaN token_accuracy, or NaN gradients even when
    ``num_items_in_batch == 0`` and Liger returns ``0.0 / 0 = nan`` for ``token_accuracy``."""
    torch.manual_seed(13)
    seq, hidden, vocab = 256, 16, 32
    h = torch.randn(1, seq, hidden, dtype=torch.float32, requires_grad=True)
    w = torch.randn(vocab, hidden, dtype=torch.float32, requires_grad=train_weight)
    labels = torch.full((1, seq), LABEL_IGNORE_INDEX, dtype=torch.long)

    recorded: list[dict] = []
    with patch.object(muse_glimmer_head, "liger_fused_linear_cross_entropy", _fake_liger_flce(recorded)):
        loss, token_acc = fused_muse_head_loss(
            h,
            w,
            labels,
            output_multiplier=0.5,
            softcap=5.0,
            num_items_in_batch=num_items_in_batch,
            sparse_compaction=sparse_compaction,
        )
    loss.backward()

    if sparse_compaction and not train_weight:
        assert recorded == [], "sparse compaction should short-circuit all-masked frozen-head batches before Liger"
    else:
        assert len(recorded) == 1

    assert torch.isfinite(loss) and loss.item() == 0.0
    assert torch.isfinite(token_acc) and token_acc.item() == 0.0
    assert not token_acc.requires_grad and token_acc.dtype == torch.float32
    assert h.grad is not None and torch.isfinite(h.grad).all() and torch.count_nonzero(h.grad) == 0
    if train_weight:
        assert w.grad is not None and torch.isfinite(w.grad).all() and torch.count_nonzero(w.grad) == 0
    else:
        assert w.grad is None


def test_empty_shifted_targets_return_zero_loss_and_accuracy():
    h = torch.randn(1, 1, 16, dtype=torch.float32, requires_grad=True)
    w = torch.randn(32, 16, dtype=torch.float32, requires_grad=True)
    labels = torch.zeros(1, 1, dtype=torch.long)
    loss, token_acc = fused_muse_head_loss(h, w, labels, output_multiplier=1.0, softcap=5.0)
    loss.backward()
    assert loss.item() == 0.0 and token_acc.item() == 0.0 and not token_acc.requires_grad
    assert h.grad is not None and torch.count_nonzero(h.grad) == 0
    assert w.grad is not None and torch.count_nonzero(w.grad) == 0


def test_can_fuse_lm_head_falls_back_on_forward_and_backward_hooks():
    head = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    assert not _can_fuse_lm_head(head), "CPU head must not fuse"

    with patch.object(torch.Tensor, "is_cuda", True):
        assert _can_fuse_lm_head(head)
        assert not _can_fuse_lm_head(nn.Linear(16, 32, bias=True, dtype=torch.bfloat16))
        assert not _can_fuse_lm_head(nn.Linear(16, 32, bias=False, dtype=torch.float64))

        for register in (
            head.register_forward_hook,
            head.register_forward_pre_hook,
            head.register_full_backward_hook,
            head.register_full_backward_pre_hook,
        ):
            handle = register(lambda *_args: None)
            try:
                assert not _can_fuse_lm_head(head), f"hook registered via {register.__name__} did not trigger fallback"
            finally:
                handle.remove()
            assert _can_fuse_lm_head(head)

        legacy_head = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            legacy_handle = legacy_head.register_backward_hook(lambda *_args: None)
        try:
            assert not _can_fuse_lm_head(legacy_head)
        finally:
            legacy_handle.remove()
        assert _can_fuse_lm_head(legacy_head)


def test_head_patch_falls_back_on_non_default_ignore_index_or_label_smoothing():
    cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    orig_forward = cls.forward
    called_original: list[dict] = []
    called_fused: list[dict] = []
    try:
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).train().float()
        ids = torch.randint(0, model.config.text_config.vocab_size, (1, 8))

        def stub_original(self, input_ids=None, labels=None, **kwargs):
            called_original.append({"input_ids": input_ids, "labels": labels, **kwargs})
            return SimpleNamespace(loss=torch.tensor(0.0, requires_grad=True), logits=None)

        def stub_fused(*args, **kwargs):
            called_fused.append(dict(kwargs))
            return torch.tensor(0.0, requires_grad=True), torch.tensor(1.0)

        cls.forward = stub_original
        apply_muse_glimmer_head_patch()

        stub_hidden = torch.zeros(1, 8, model.config.text_config.hidden_size)
        with (
            patch.object(model.model, "forward", return_value=SimpleNamespace(last_hidden_state=stub_hidden)),
            patch.object(muse_glimmer_head_family, "_can_fuse_lm_head", return_value=True),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(muse_glimmer_head_family, "fused_muse_head_loss", side_effect=stub_fused),
        ):
            # Default ignore_index=-100 and label_smoothing=0.0 fuse cleanly without forwarding to self.model.
            model(input_ids=ids, labels=ids, ignore_index=-100, label_smoothing=0.0)
            assert len(called_fused) == 1 and not called_original

            # Non-default ignore_index or label_smoothing fall back cleanly to original_forward.
            model(input_ids=ids, labels=ids, ignore_index=0)
            assert len(called_fused) == 1 and len(called_original) == 1 and called_original[-1]["ignore_index"] == 0

            model(input_ids=ids, labels=ids, label_smoothing=0.1)
            assert (
                len(called_fused) == 1 and len(called_original) == 2 and called_original[-1]["label_smoothing"] == 0.1
            )
    finally:
        cls.forward = orig_forward


def test_resolve_fp8_chunk_size_bounds_single_and_multi_chunk_memory():
    """At release ``V=202,048`` BF16, single-chunk runs up to 2048 tokens (``d_logits`` freed before ``w_col``), and
    multi-chunk caps ``logits + dy_fp8`` to 1024 tokens so peak stays strictly below the BF16 head."""
    assert _resolve_fp8_chunk_size(1, _RELEASE_VOCAB, 2, needs_fp8_bwd=True) == 1
    assert _resolve_fp8_chunk_size(2048, _RELEASE_VOCAB, 2, needs_fp8_bwd=True) == 2048
    assert _resolve_fp8_chunk_size(4095, _RELEASE_VOCAB, 2, needs_fp8_bwd=True) == 1024
    assert _resolve_fp8_chunk_size(8191, _RELEASE_VOCAB, 2, needs_fp8_bwd=True) == 1024
    assert _resolve_fp8_chunk_size(4095, _RELEASE_VOCAB, 2, needs_fp8_bwd=False) == 2048


@pytest.mark.parametrize("bwd_mode", ["fp8_bwd", "bf16_bwd"])
def test_frozen_fp8_muse_head_loss_cpu_parity_chunking_and_all_masked(bwd_mode):
    """Frozen FP8 ``fused_muse_head_loss`` matches the FP32 reference across multi-chunk tokens, softcap,
    ``output_multiplier``, sparse compaction, and all-masked batches."""
    torch.manual_seed(17)
    batch, seq, hidden, vocab = 1, 140, 32, 64
    output_multiplier = 0.25
    softcap = 5.0

    base_h = torch.randn(batch, seq, hidden, dtype=torch.bfloat16) * 1.5
    base_w = torch.randn(vocab, hidden, dtype=torch.bfloat16) * 0.4
    labels = torch.randint(0, vocab, (batch, seq), dtype=torch.long)
    with torch.no_grad():
        top_ids = ((base_h[:, :-1, :].float() * output_multiplier) @ base_w.float().T).argmax(dim=-1)
    pos = torch.arange(seq - 1)
    labels[:, 1:] = torch.where(pos % 3 == 0, top_ids, labels[:, 1:])
    labels[:, 1:] = torch.where(pos % 2 == 0, torch.full_like(labels[:, 1:], LABEL_IGNORE_INDEX), labels[:, 1:])

    shift_targets = labels[:, 1:].reshape(-1)
    valid_mask = shift_targets != LABEL_IGNORE_INDEX
    valid_count = int(valid_mask.sum().item())

    ref_h = base_h.float().clone().requires_grad_(True)
    ref_logits = softcap * torch.tanh(F.linear(ref_h[:, :-1, :] * output_multiplier, base_w.float()) / softcap)
    ref_loss = F.cross_entropy(
        ref_logits.reshape(-1, vocab), shift_targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"
    ) / float(valid_count)
    ref_loss.backward()
    ref_acc = ((ref_logits.detach().reshape(-1, vocab).argmax(dim=-1) == shift_targets) & valid_mask).sum().float() / (
        float(valid_count)
    )

    fp8_w = FrozenFP8Weight.from_tensor(base_w)
    empty_w = torch.empty((0,), dtype=torch.bfloat16)
    # Force multi-chunk execution on small vocab (chunk_size=16).
    with patch.object(muse_glimmer_head, "_resolve_fp8_chunk_size", return_value=16):
        h = base_h.clone().requires_grad_(True)
        loss, acc = fused_muse_head_loss(
            h,
            empty_w,
            labels,
            output_multiplier=output_multiplier,
            softcap=softcap,
            sparse_compaction=True,
            fp8_weight=fp8_w,
            fp8_bwd_mode=bwd_mode,
        )
        loss.backward()

    assert abs(loss.item() - ref_loss.item()) <= 5e-2 * max(abs(ref_loss.item()), 1.0)
    assert abs(acc.item() - ref_acc.item()) <= 5e-2
    assert torch.count_nonzero(h.grad[:, -1, :]) == 0
    rel_dx = (h.grad[:, :-1, :].float() - ref_h.grad[:, :-1, :]).norm() / ref_h.grad[:, :-1, :].norm()
    assert rel_dx.item() < 0.08, (bwd_mode, rel_dx.item())

    # All-masked batch without sparse compaction stays finite with zero loss/acc/grad.
    all_ignored = torch.full_like(labels, LABEL_IGNORE_INDEX)
    h_ign = base_h.clone().requires_grad_(True)
    loss_ign, acc_ign = fused_muse_head_loss(
        h_ign,
        empty_w,
        all_ignored,
        output_multiplier=output_multiplier,
        softcap=softcap,
        sparse_compaction=False,
        fp8_weight=fp8_w,
        fp8_bwd_mode=bwd_mode,
    )
    loss_ign.backward()
    assert torch.isfinite(loss_ign) and loss_ign.item() == 0.0
    assert torch.isfinite(acc_ign) and acc_ign.item() == 0.0
    assert torch.count_nonzero(h_ign.grad) == 0


def test_resolve_fp8_lm_head_quantizes_restores_and_skips_tied_or_trainable():
    """``_resolve_fp8_lm_head`` quantizes untied frozen BF16 ``lm_head`` (freeing BF16 storage), preserves
    ``state_dict`` and fallback ``lm_head(x)``, restores via ``restore_all_packed_base_weights``, and skips tied or
    trainable heads."""
    torch.manual_seed(23)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).bfloat16().train()
    orig_w = model.lm_head.weight.detach().clone()
    x = torch.randn(1, 4, model.config.text_config.hidden_size, dtype=torch.bfloat16)

    orig_resolve = packed_lora.resolve_packable_projections

    def _cpu_resolve(owner, cache_attr, projs, inp, **kwargs):
        return orig_resolve(owner, cache_attr, projs, inp, require_cuda=False, fp8_mode="fp8_bwd")

    with patch.object(muse_glimmer_head_family, "resolve_packable_projections", side_effect=_cpu_resolve):
        # Trainable lm_head stays BF16.
        assert model.lm_head.weight.requires_grad
        assert _resolve_fp8_lm_head(model, model.lm_head, x) is None
        assert model.lm_head.weight.shape == orig_w.shape

        # Frozen untied lm_head quantizes to FrozenFP8PackedBase and frees BF16 storage.
        model.lm_head.weight.requires_grad_(False)
        fp8_base = _resolve_fp8_lm_head(model, model.lm_head, x)
        assert isinstance(fp8_base, FrozenFP8PackedBase)
        assert getattr(model, _PACKED_LM_HEAD_ATTR) is fp8_base
        assert model.lm_head.weight.numel() == 0

        # state_dict() and direct fallback lm_head(x) dequantize seamlessly while quantized.
        sd_w = model.state_dict()["lm_head.weight"]
        assert sd_w.shape == orig_w.shape and sd_w.dtype == torch.bfloat16
        assert (sd_w.float() - orig_w.float()).norm() / orig_w.float().norm() < 0.05
        y_fallback = model.lm_head(x)
        y_ref = F.linear(x.float(), orig_w.float())
        assert (y_fallback.float() - y_ref).norm() / y_ref.norm() < 0.05

        # restore_all_packed_base_weights restores BF16 weight and cleans up cache/hooks.
        assert restore_all_packed_base_weights(model) == 1
        assert model.lm_head.weight.shape == orig_w.shape
        assert not hasattr(model, _PACKED_LM_HEAD_ATTR)

        # Tied embeddings are never quantized.
        model.lm_head.weight = model.get_input_embeddings().weight
        model.lm_head.weight.requires_grad_(False)
        assert _resolve_fp8_lm_head(model, model.lm_head, x) is None
        assert model.lm_head.weight.numel() > 0

        # PEFT ModulesToSaveWrapper around input embeddings whose original_module.weight is tied to lm_head.weight.
        emb = model.get_input_embeddings()
        wrapped_emb = ModulesToSaveWrapper(emb, adapter_name="default")
        model.set_input_embeddings(wrapped_emb)
        assert wrapped_emb.original_module.weight is model.lm_head.weight
        assert _resolve_fp8_lm_head(model, model.lm_head, x) is None
        assert wrapped_emb.original_module.weight.numel() > 0


def test_frozen_fp8_muse_head_loss_fp16_grad_scaler_no_overflow_on_ignored_tokens():
    """FP16 backward with ``GradScaler`` scale ``65536.0`` (> ``fp16.max=65504``) multiplies in FP32 so ignored rows
    stay ``0.0`` rather than ``0.0 * inf = NaN``."""
    torch.manual_seed(31)
    hidden, vocab = 32, 64
    base_h = torch.randn(1, 16, hidden, dtype=torch.float16) * 0.5
    base_w = torch.randn(vocab, hidden, dtype=torch.float16) * 0.1
    labels = torch.randint(0, vocab, (1, 16), dtype=torch.long)
    labels[:, 1::2] = LABEL_IGNORE_INDEX

    fp8_w = FrozenFP8Weight.from_tensor(base_w)
    empty_w = torch.empty((0,), dtype=torch.float16)
    h = base_h.clone().requires_grad_(True)
    loss, _ = fused_muse_head_loss(
        h,
        empty_w,
        labels,
        output_multiplier=0.25,
        softcap=5.0,
        num_items_in_batch=1,
        sparse_compaction=False,
        fp8_weight=fp8_w,
        fp8_bwd_mode="fp8_bwd",
    )
    (loss * 65536.0).backward()

    assert h.grad is not None and h.grad.dtype == torch.float16
    assert torch.isfinite(h.grad).all(), "FP16 GradScaler 65536.0 produced inf/NaN gradients"
    assert torch.count_nonzero(h.grad[:, -1, :]) == 0
    # Shifted targets at even indices of shift_targets (labels[:, 1::2]) are ignored -> zero grad at h[:, 0::2].
    assert torch.count_nonzero(h.grad[:, 0:-1:2, :]) == 0
    assert h.grad.abs().max().item() > 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
