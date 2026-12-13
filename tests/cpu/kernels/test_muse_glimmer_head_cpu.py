"""Chunked Muse head loss, shifted row selection, gradient scaling and projection lifecycle."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import triton
from peft.utils.other import ModulesToSaveWrapper
from torch.nn import Linear

from halo.kernels import muse_glimmer_head as head
from halo.kernels.frozen_lora_linear import FrozenFP8Weight
from halo.kernels.logprobs import LABEL_IGNORE_INDEX as IGNORE
from halo.models import packed_lora as packed
from halo.models.families import muse_glimmer_head as family
from tests.common.muse_glimmer_fixtures import tiny_muse

BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32
_loss = partial(head.fused_muse_head_loss, output_multiplier=0.25, softcap=5.0)


@pytest.mark.parametrize("size,limit", [(2, 2048), (4, 1024)])
def test_chunk_bounds(size, limit):
    vocab, width = 202_048, 6656
    for n in (1, 1024, 2048, 4096, 8192, 16384, 32768):
        c = head._resolve_chunk_mem_const(n, width, vocab, size)
        chunk = min(n, triton.next_power_of_2(triton.cdiv(n, triton.cdiv(vocab, c * width))))
        assert isinstance(c, int) and c >= 1
        bounded = chunk == min(n, limit) and chunk * vocab * size <= head._TARGET_LOGITS_BYTES
        assert bounded if n <= limit * 16 else c == 1
    assert head._resolve_chunk_mem_const(0, width, vocab, size) == 1
    for n, bwd, expected in ((1, True, 1), (2048, True, 2048), (4095, True, 1024), (4095, False, 2048)):
        assert head._resolve_quantized_chunk_size(n, vocab, 2, needs_quantized_bwd=bwd) == expected


@pytest.mark.parametrize("name", ["labels", "shift_labels"])
def test_rejects_bad_targets_before_launch(name):
    h, w, t = torch.randn(2, 8, 4), torch.randn(16, 4), torch.zeros(2, 8, dtype=torch.long)
    with patch.object(head, "liger_fused_linear_cross_entropy") as launch:
        for bad in (t[:, :-1], t.flatten(), t.T, t.float(), t.to("meta")):
            with pytest.raises(ValueError, match=f"^{name} must"):
                _loss(h, w, **{"labels": t, name: bad})
        launch.assert_not_called()


def _cpu_ce(x, w, target, *, bias, ignore_index, reduction, softcap, return_token_accuracy, **kw):
    assert return_token_accuracy and ignore_index == IGNORE and reduction == "sum" and bias is None and softcap == 5
    logits = softcap * (F.linear(x, w) / softcap).tanh()
    loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)
    accuracy = (logits.argmax(-1) == target).sum() / (target != ignore_index).sum()
    return SimpleNamespace(loss=loss, token_accuracy=accuracy + loss * 0)


@pytest.mark.parametrize("mode", ["long", "short", "train", "batch", "shifted", "fp8"])
def test_head_matches_full_logits(mode):
    fp8, shifted, train = mode == "fp8", mode == "shifted", mode == "train"
    b, n = (3, 701) if shifted or mode == "batch" else (1, {"short": 1024, "fp8": 140}.get(mode, 2064))
    torch.manual_seed(17 if fp8 else 7)
    dtype = BF16 if fp8 else FP32
    h = (torch.randn(b, n, 32, dtype=dtype) * (1.5 if fp8 else 1)).requires_grad_()
    w = (torch.randn(64, 32, dtype=dtype) * 0.4).requires_grad_(train)
    ref, labels = h.detach().float().requires_grad_(), torch.randint(64, (b, n))
    x, t = (ref, labels) if shifted else (ref[:, :-1], labels[:, 1:])
    logits = 5 * (F.linear(x * 0.25, w.detach().float()) / 5).tanh()
    t[:, ::3], t[:, ::2] = logits.argmax(-1)[:, ::3], IGNORE
    valid = t != IGNORE
    expected = F.cross_entropy(logits.flatten(0, 1), t.flatten(), reduction="sum") / valid.sum()
    expected.backward()
    args = {"quantized_weight": FrozenFP8Weight.from_tensor(w)} if fp8 else {"num_items_in_batch": valid.sum().item()}
    if shifted:
        args["shift_labels"], labels = t.int(), None
    ce_spy = patch.object(head, "liger_fused_linear_cross_entropy", side_effect=_cpu_ce)
    with ce_spy as ce, patch.object(head, "_resolve_quantized_chunk_size", return_value=16):
        loss, acc = _loss(h, w.new_empty(0) if fp8 else w, labels, **args)
        loss.backward()
    assert head._SPARSE_COMPACTION_MIN_TOKENS == 2048 and not acc.requires_grad and acc.dtype == FP32
    assert (shifted or not h.grad[:, -1].count_nonzero()) and (w.grad.norm() > 0 if train else w.grad is None)
    assert abs(acc - (logits.argmax(-1) == t).sum() / valid.sum()) <= (0.05 if fp8 else 1e-6)
    if fp8:
        assert abs(loss - expected) <= 0.05 * max(abs(expected), 1)
        assert (h.grad.float() - ref.grad).norm() < 0.08 * ref.grad.norm()
    else:
        rows = x[valid] if t.numel() >= 2048 and not train else x.flatten(0, 1)
        assert ce.call_count == 1 and torch.equal(ce.call_args.args[0], rows * 0.25)
        torch.testing.assert_close((loss, h.grad), (expected, ref.grad), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("count", [None, 0, torch.tensor(0)])
def test_empty_or_all_masked(sparse, train, count):
    for n in (1, 2064):
        h, w = torch.ones(1, n, 16, requires_grad=True), torch.ones(32, 16, requires_grad=train)
        with patch.object(head, "liger_fused_linear_cross_entropy", side_effect=_cpu_ce) as ce:
            loss_fn = partial(_loss, output_multiplier=1 if n == 1 else 0.5, num_items_in_batch=count)
            loss, acc = loss_fn(h, w, torch.full((1, n), IGNORE), sparse_compaction=sparse)
        loss.backward()
        assert ce.call_count == int(n > 1 and (train or not sparse))
        assert loss == acc == 0 and not h.grad.count_nonzero() and (not train or not w.grad.count_nonzero())


@pytest.mark.parametrize("n", [16, 2053])
def test_fp16_retained_backward_scales_in_fp32(n):
    torch.manual_seed(17)
    h, labels = (torch.randn(1, n, 32, dtype=FP16) * 0.5).requires_grad_(), torch.randint(64, (1, n))
    labels[:, 1::2] = IGNORE
    qw = FrozenFP8Weight.from_tensor(torch.randn(64, 32, dtype=FP16) * 0.1)
    fn = partial(_loss, num_items_in_batch=1, sparse_compaction=False, output_multiplier=1 if n > 16 else 0.25)
    loss, _ = fn(h, h.new_empty(0), labels, quantized_weight=qw)
    (base,) = torch.autograd.grad(loss, h, retain_graph=True)
    assert not base[:, -1].count_nonzero() and base[:, -3:].count_nonzero()
    for factor in (65536.0, -0.75):
        (grad,) = torch.autograd.grad(loss * factor, h, retain_graph=True)
        assert torch.isfinite(grad).all() and grad.count_nonzero()
        assert n == 16 or torch.equal(grad, (base.float() * factor).half())


def test_quantized_head_lifecycle(monkeypatch):
    model = tiny_muse(BF16)
    lm, shape = model.lm_head, model.lm_head.weight.shape
    resolve = partial(family._resolve_quantized_lm_head, model, lm, torch.randn(1, 4, shape[1], dtype=BF16))
    pack = partial(packed.resolve_packable_projections, require_cuda=False, use_fp8=True)
    monkeypatch.setattr(family, "resolve_packable_projections", pack)
    assert resolve() is None
    lm.weight.requires_grad_(False)
    assert isinstance(resolve(), packed.FrozenQuantizedPackedBase) and lm.weight.numel() == 0
    assert model.state_dict()["lm_head.weight"].shape == shape
    assert packed.restore_all_packed_base_weights(model) == 1 and lm.weight.shape == shape
    lm.weight = model.get_input_embeddings().weight.requires_grad_(False)
    assert resolve() is None
    model.set_input_embeddings(ModulesToSaveWrapper(model.get_input_embeddings(), adapter_name="default"))
    assert resolve() is None


def test_hooks_and_kwarg_fallbacks(monkeypatch):
    model, lm = tiny_muse(), Linear(16, 32, bias=False, dtype=BF16)
    assert not family._can_fuse_lm_head(lm)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FUSED_HEAD", "1")
    assert family._can_fuse_lm_head(lm) and not family._can_fuse_lm_head(Linear(16, 32, dtype=BF16))
    for hook in ("forward", "forward_pre", "full_backward", "backward"):
        layer = Linear(16, 32, bias=False, dtype=BF16)
        getattr(layer, f"register_{hook}_hook")(lambda *_: None)
        assert not family._can_fuse_lm_head(layer)
    monkeypatch.setattr(type(model), "forward", lambda self, input_ids=None, labels=None, **kw: kw)
    family.apply_muse_glimmer_head_patch()
    ids = torch.randint(model.config.text_config.vocab_size, (1, 8))
    monkeypatch.setattr(model.model, "forward", lambda **kw: SimpleNamespace(last_hidden_state=ids.float()[..., None]))
    with patch.object(family, "fused_muse_head_loss", return_value=(torch.tensor(0.0), torch.tensor(1.0))) as fused:
        assert model(input_ids=ids, labels=ids, ignore_index=-100, label_smoothing=0.0).token_accuracy == 1
        for kw in ({"ignore_index": 0}, {"label_smoothing": 0.1}):
            assert model(input_ids=ids, labels=ids, **kw) == kw
        fused.assert_called_once()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
