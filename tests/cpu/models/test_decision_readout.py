"""CPU tests for ``DecisionReadoutHead``, ``DecisionModel``, readout loading, and generic bidirectional hooks."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import Gemma2Config, Gemma2Model, LlamaConfig, LlamaForCausalLM

from halo.checkpoint.format import DECISION_CONFIG_FILE, DECISION_READOUT_FILE
from halo.configs.decision import DecisionConfig
from halo.data.collators.decision import DECISION_BATCH_KEYS, DecisionDataCollator
from halo.data.decision_protocol import QUESTION_TYPE_CHOICE, QUESTION_TYPE_NOUL, QUESTION_TYPE_SCORE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.decision import attach_decision_head, init_readout_from_lm_head
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.bidirectional import apply_bidirectional_attention
from halo.models.decision.readout import (
    DecisionModel,
    DecisionReadoutHead,
    DecisionReadoutSpec,
    read_decision_config,
    resolve_decision_readout_spec,
    write_decision_config,
)
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model, find_peft_model
from halo.trainers.decision import adapters as decision_adapters
from halo.trainers.decision.adapters import forward_decision_option_logits
from halo.trainers.decision.loss import DecisionLoss
from halo.trainers.decision.trainer import DecisionTrainer
from halo.trainers.hidden_state_forward import HiddenStateForwardMixin
from tests.common.attention_stubs import causal_attention
from tests.common.flex_sliding import flex_sliding_on_cpu


def _tiny_llama(*, attn_implementation: str = "eager", tie_word_embeddings: bool = False) -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=tie_word_embeddings,
        attn_implementation=attn_implementation,
    )
    return LlamaForCausalLM(cfg)


def _tiny_hybrid_gemma2(*, attn_implementation: str = "eager") -> Gemma2Model:
    cfg = Gemma2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
        attn_implementation=attn_implementation,
    )
    return Gemma2Model(cfg)


def test_decision_readout_head_roundtrip_and_mismatch(tmp_path):
    head = DecisionReadoutHead(32, 6, bias=True)
    head.save_weights(tmp_path)
    assert (tmp_path / DECISION_READOUT_FILE).is_file()

    reloaded = DecisionReadoutHead(32, 6, bias=True)
    reloaded.load_weights(tmp_path)
    assert torch.equal(reloaded.weight, head.weight)
    assert torch.equal(reloaded.bias, head.bias)

    wrong = DecisionReadoutHead(32, 8, bias=True)
    with pytest.raises(ValueError, match="shape mismatches"):
        wrong.load_weights(tmp_path)


def test_decision_model_forwards_device_mesh_and_unwraps_through_peft():
    backbone = _tiny_llama()
    sentinel_mesh = object()
    backbone._device_mesh = sentinel_mesh
    peft_backbone = get_peft_model(
        backbone,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM),
    )
    model = DecisionModel(peft_backbone, DecisionReadoutHead(32, 5))

    assert model._device_mesh is sentinel_mesh
    assert find_peft_model(model) is peft_backbone
    assert base_transformers_model(model) is backbone
    assert backbone_with_layers(model) is backbone.model
    assert backbone_with_layers(peft_backbone.base_model) is backbone.model


def test_resolve_decision_readout_spec_reads_sidecars_and_per_type_temps(tmp_path):
    head = DecisionReadoutHead(32, 5, bias=False)
    head.save_weights(tmp_path)
    write_decision_config(
        str(tmp_path),
        {
            "mode": "linear_readout",
            "num_options": 5,
            "hidden_size": 32,
            "bias": False,
            "bidirectional_attention": True,
            "attention_mode": "noncausal_full_attention",
            "codes": ["A", "B", "C", "D", "E"],
            "calibration_temperature": 1.25,
            "calibration_temperatures": {"global": 1.25, "choice": 1.1, "noul": 1.4, "score": 1.3},
        },
    )
    assert (tmp_path / DECISION_CONFIG_FILE).is_file()
    assert read_decision_config(str(tmp_path))["mode"] == "linear_readout"

    spec = resolve_decision_readout_spec(str(tmp_path), _tiny_llama().config)
    assert spec.mode == "linear_readout"
    assert spec.num_options == 5
    assert spec.bidirectional_attention is True
    assert spec.attention_mode == "noncausal_full_attention"
    assert spec.calibration_temperature == pytest.approx(1.25)
    assert spec.calibration_temperatures == {"global": 1.25, "choice": 1.1, "noul": 1.4, "score": 1.3}


@pytest.mark.parametrize("tie_word_embeddings", [False, True], ids=["untied", "tied"])
def test_init_readout_from_lm_head_copies_exact_rows(tie_word_embeddings: bool):
    backbone = _tiny_llama(tie_word_embeddings=tie_word_embeddings)
    head = DecisionReadoutHead(32, 6, bias=True)
    token_ids = (3, 7, 11, 15)
    init_readout_from_lm_head(head, backbone, token_ids)

    ref_weight = (
        backbone.get_input_embeddings().weight if tie_word_embeddings else backbone.get_output_embeddings().weight
    )
    expected = ref_weight.detach().index_select(0, torch.tensor(token_ids))
    assert torch.allclose(head.weight[: len(token_ids)], expected)
    assert torch.all(head.bias[: len(token_ids)] == 0)


def test_attach_decision_head_loads_or_requires_weights(tmp_path):
    backbone = _tiny_llama()
    spec = DecisionReadoutSpec(mode="linear_readout", num_options=4, hidden_size=32)
    with pytest.raises(FileNotFoundError, match=DECISION_READOUT_FILE):
        attach_decision_head(backbone, spec, sidecar_dir=str(tmp_path), require_weights=True)

    head = DecisionReadoutHead(32, 4)
    head.save_weights(tmp_path)
    wrapped = attach_decision_head(backbone, spec, sidecar_dir=str(tmp_path), require_weights=True)
    assert isinstance(wrapped, DecisionModel)
    assert torch.equal(wrapped.readout.weight, head.weight)


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
@pytest.mark.parametrize("use_lora", [False, True], ids=["full-ft", "lora"])
def test_apply_bidirectional_attention_dense_model_affects_prefix_tokens(attn_impl: str, use_lora: bool):
    """Lifting causality on a plain dense model (Llama, eager/SDPA) lets token 0 attend to later tokens for both full FT
    and LoRA without mutating ``config.use_bidirectional_attention``."""
    model = _tiny_llama(attn_implementation=attn_impl)
    model.eval()
    if use_lora:
        model = get_peft_model(
            model,
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM),
        )

    ids_a = torch.tensor([[5, 6, 7, 8]])
    ids_b = torch.tensor([[5, 6, 7, 19]])
    mask = torch.ones_like(ids_a)

    with torch.no_grad():
        causal_a = model(input_ids=ids_a, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
        causal_b = model(input_ids=ids_b, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
    assert torch.allclose(causal_a[:, 0], causal_b[:, 0], atol=1e-5)

    handle = apply_bidirectional_attention(model, attn_implementation=attn_impl, attention_mode="bidirectional")
    assert handle is not None
    assert getattr(model.config, "use_bidirectional_attention", None) is not True

    with torch.no_grad():
        bidir_a = model(input_ids=ids_a, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
        bidir_b = model(input_ids=ids_b, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
        bidir_none_a = model(input_ids=ids_a, attention_mask=None, output_hidden_states=True).hidden_states[-1]
        bidir_none_b = model(input_ids=ids_b, attention_mask=None, output_hidden_states=True).hidden_states[-1]
    assert not torch.allclose(bidir_a[:, 0], bidir_b[:, 0], atol=1e-4)
    assert not torch.allclose(bidir_none_a[:, 0], bidir_none_b[:, 0], atol=1e-4)

    # Pad tokens must stay isolated from real tokens under bidirectional attention.
    ids_pad_a = torch.tensor([[5, 6, 7, 10]])
    ids_pad_b = torch.tensor([[5, 6, 7, 25]])
    pad_mask = torch.tensor([[1, 1, 1, 0]])
    with torch.no_grad():
        out_pad_a = model(input_ids=ids_pad_a, attention_mask=pad_mask, output_hidden_states=True).hidden_states[-1]
        out_pad_b = model(input_ids=ids_pad_b, attention_mask=pad_mask, output_hidden_states=True).hidden_states[-1]
    assert torch.allclose(out_pad_a[:, :3], out_pad_b[:, :3], atol=1e-5)
    handle.remove()


def test_apply_bidirectional_attention_hybrid_selective_and_mode_transition():
    """On a hybrid sliding+full model, ``noncausal_full_attention`` lifts full layers while keeping sliding layers
    causal, and switching modes updates causality and hooks cleanly."""
    model = _tiny_hybrid_gemma2(attn_implementation="eager")
    model.eval()
    apply_bidirectional_attention(model, attn_implementation="eager", attention_mode="bidirectional")
    assert model.layers[0].self_attn.is_causal is False
    assert model.layers[1].self_attn.is_causal is False

    handle = apply_bidirectional_attention(
        model, attn_implementation="eager", attention_mode="noncausal_full_attention"
    )
    assert model.layers[0].self_attn.is_causal is True
    assert model.layers[1].self_attn.is_causal is False

    ids_a = torch.tensor([[4, 5, 6, 7, 8]])
    ids_b = torch.tensor([[4, 5, 6, 7, 22]])
    mask = torch.ones_like(ids_a)
    with torch.no_grad():
        out_a = model(input_ids=ids_a, attention_mask=mask).last_hidden_state
        out_b = model(input_ids=ids_b, attention_mask=mask).last_hidden_state
    assert not torch.allclose(out_a[:, 0], out_b[:, 0], atol=1e-4)
    handle.remove()

    with pytest.raises(ValueError, match="Unsupported attention_mode"):
        apply_bidirectional_attention(model, attn_implementation="eager", attention_mode="invalid")  # type: ignore[arg-type]


def _eager_noncausal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    scaling: float,
) -> torch.Tensor:
    """Reference eager GQA attention matching HF Transformers' ``eager_attention_forward``."""
    group = query.shape[1] // key.shape[1]
    k_rep = key.repeat_interleave(group, dim=1)
    v_rep = value.repeat_interleave(group, dim=1)
    scores = torch.matmul(query, k_rep.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        mask = attention_mask[:, :, :, : key.shape[-2]]
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask.to(scores.dtype)
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(weights, v_rep).transpose(1, 2).contiguous()


@pytest.mark.parametrize(
    "mask_kind",
    ["none", "bool_pad_4d", "bool_full_4d", "additive_pad_4d"],
)
def test_sdpa_flex_sliding_noncausal_wide_head_matches_eager(mask_kind: str):
    """Non-causal wide-head global calls (e.g. Gemma 4 ``head_dim=512`` under ``noncausal_full_attention``) hit
    ``_matmul_global_attention`` and match eager attention forward and backward to ``atol=1e-4``."""
    batch, heads, kv_heads, seq, dim = 2, 8, 2, 12, 512
    scaling = 1.0
    gen = torch.Generator().manual_seed(17)
    q_base = torch.randn(batch, heads, seq, dim, generator=gen) * 0.1
    k_base = torch.randn(batch, kv_heads, seq, dim, generator=gen) * 0.1
    v_base = torch.randn(batch, kv_heads, seq, dim, generator=gen) * 0.1
    grad_out = torch.randn(batch, seq, heads, dim, generator=gen) * 0.1

    pad_2d = torch.tensor([[1] * seq, [1] * 8 + [0] * (seq - 8)], dtype=torch.bool)
    if mask_kind == "none":
        mask = None
    elif mask_kind == "bool_pad_4d":
        mask = pad_2d[:, None, None, :]
    elif mask_kind == "bool_full_4d":
        mask = pad_2d[:, None, None, :].expand(batch, 1, seq, seq).clone()
    else:
        mask = torch.zeros(batch, 1, 1, seq, dtype=torch.float32).masked_fill(
            ~pad_2d[:, None, None, :], torch.finfo(torch.float32).min
        )

    module = causal_attention(heads=heads, kv_heads=kv_heads, head_dim=dim, scaling=scaling, sliding_window=None)
    module.is_causal = False

    q_got, k_got, v_got = (t.clone().requires_grad_(True) for t in (q_base, k_base, v_base))
    q_ref, k_ref, v_ref = (t.clone().requires_grad_(True) for t in (q_base, k_base, v_base))

    calls: list[int] = []
    real_matmul = sdpa_flex_sliding._matmul_global_attention

    def spy(*args, **kwargs):
        calls.append(1)
        return real_matmul(*args, **kwargs)

    with patch.object(sdpa_flex_sliding, "_matmul_global_attention", spy):
        out_got, _ = flex_sliding_on_cpu(module, q_got, k_got, v_got, mask, scaling=scaling)
    out_got.backward(grad_out)

    out_ref = _eager_noncausal_attention(q_ref, k_ref, v_ref, mask, scaling=scaling)
    out_ref.backward(grad_out)

    assert calls == [1], f"expected _matmul_global_attention to serve non-causal wide-head call ({mask_kind})"
    torch.testing.assert_close(out_got, out_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(q_got.grad, q_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(k_got.grad, k_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(v_got.grad, v_ref.grad, atol=1e-4, rtol=1e-4)

    # Padded keys must stay strictly isolated from real query outputs.
    if mask is not None:
        k_pert = k_base.clone()
        v_pert = v_base.clone()
        k_pert[1, :, 8:] = 9.0
        v_pert[1, :, 8:] = -7.0
        with torch.no_grad():
            out_pert, _ = flex_sliding_on_cpu(module, q_base, k_pert, v_pert, mask, scaling=scaling)
        torch.testing.assert_close(out_pert[1, :8], out_got.detach()[1, :8], atol=1e-5, rtol=1e-5)


def test_sdpa_flex_sliding_noncausal_narrow_head_keeps_sdpa():
    """Narrow-head non-causal modules (e.g. Gemma 4 vision tower, ``head_dim=72``) stay on SDPA even when flash SDPA
    is disabled process-wide."""
    module = causal_attention(heads=4, kv_heads=4, head_dim=72, scaling=1.0, sliding_window=None)
    module.is_causal = False
    q = torch.randn(1, 4, 16, 72)
    k = torch.randn(1, 4, 16, 72)
    v = torch.randn(1, 4, 16, 72)
    calls: list[int] = []
    real_matmul = sdpa_flex_sliding._matmul_global_attention

    with (
        patch.object(torch.backends.cuda, "flash_sdp_enabled", lambda: False),
        patch.object(
            sdpa_flex_sliding, "_matmul_global_attention", lambda *a, **k: calls.append(1) or real_matmul(*a, **k)
        ),
    ):
        out, _ = flex_sliding_on_cpu(module, q, k, v, None, scaling=1.0)
    assert calls == []
    expected = _eager_noncausal_attention(q, k, v, None, scaling=1.0)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)


class _ReadoutSyncGuard(TorchDispatchMode):
    """Records boolean-mask / sync ops (``aten.nonzero``, ``masked_scatter``, ``masked_select``, and optionally
    ``_local_scalar_dense``) in fwd or bwd."""

    def __init__(self, *, forbid_scalar: bool = True) -> None:
        self.forbid_scalar = forbid_scalar
        self.forbidden_ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        tokens = ("aten.nonzero", "masked_scatter", "masked_select")
        if self.forbid_scalar:
            tokens = (*tokens, "_local_scalar_dense")
        if any(tok in name for tok in tokens):
            self.forbidden_ops.append(name)
        return func(*args, **(kwargs or {}))


class _MinimalTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"
    model_input_names = ["input_ids", "attention_mask"]

    def save_pretrained(self, output_dir: str) -> None:
        pass


class _ForwardingWrapper(torch.nn.Module):
    """Minimal container wrapper mimicking DDP/FSDP ``.module`` forwarding for cache-invalidation tests."""

    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class _StubReadoutTrainer(HiddenStateForwardMixin):
    """Minimal trainer stub exposing ``accelerator.unwrap_model`` and ``HiddenStateForwardMixin``."""

    def __init__(self) -> None:
        self.unwrap_calls = 0

        def _unwrap(m):
            self.unwrap_calls += 1
            while hasattr(m, "module"):
                m = m.module
            return m

        self.accelerator = SimpleNamespace(unwrap_model=_unwrap)


def _reference_masked_scatter_logits(
    projected_slots: torch.Tensor,
    slot_mask: torch.Tensor,
    option_mask: torch.Tensor,
    active_slot_indices: torch.Tensor,
    column_indices: torch.Tensor,
) -> torch.Tensor:
    """Previous boolean ``masked_scatter`` readout path kept as an exact mathematical oracle."""
    batch_size, max_slots = slot_mask.shape
    max_options = option_mask.size(-1)
    if column_indices.numel() == 0:
        return projected_slots.new_zeros((batch_size, max_slots, max_options)) + (projected_slots.sum() * 0.0)
    gathered = projected_slots[active_slot_indices, column_indices]
    full_valid_mask = slot_mask.unsqueeze(-1) & option_mask
    out = projected_slots.new_full((batch_size, max_slots, max_options), float("-inf"))
    return out.masked_scatter(full_valid_mask, gathered)


def _ragged_decision_features(*, max_k: int, include_empty_row: bool) -> list[dict]:
    """Ragged multi-slot and single-slot features spanning ``K=2..max_k``."""
    score_k = min(5, max_k)
    score_opts = list(range(score_k))
    choice3 = [i % max_k for i in (1, 3, 4)]
    score4 = [i % max_k for i in (0, 1, 2, 3)]
    features: list[dict] = [
        {
            "input_ids": [5, 6, 7, 8, 9, 10],
            "attention_mask": [1] * 6,
            "slot_positions": [2, 5],
            "option_ids": [[0, 1], list(range(max_k))],
            "question_types": [QUESTION_TYPE_NOUL, QUESTION_TYPE_CHOICE],
            "labels": [1, max_k - 1],
            "soft_labels": [[0.2, 0.8], [1.0 / max_k] * max_k],
        },
        {
            "input_ids": [11, 12, 13, 14],
            "attention_mask": [1] * 4,
            "slot_positions": [3],
            "option_ids": [score_opts],
            "question_types": [QUESTION_TYPE_SCORE],
            "labels": [min(2, score_k - 1)],
            "soft_labels": [[1.0 / score_k] * score_k],
        },
    ]
    if include_empty_row:
        features.append(
            {
                "input_ids": [15, 16, 17],
                "attention_mask": [1] * 3,
                "slot_positions": [],
                "option_ids": [],
                "question_types": [],
                "labels": [],
                "soft_labels": [],
            }
        )
    features.append(
        {
            "input_ids": [18, 19, 20, 21, 22],
            "attention_mask": [1] * 5,
            "slot_positions": [1, 3, 4],
            "option_ids": [choice3, [0, 1], score4],
            "question_types": [QUESTION_TYPE_CHOICE, QUESTION_TYPE_NOUL, QUESTION_TYPE_SCORE],
            "labels": [0, 1, 3],
            "soft_labels": [[0.6, 0.3, 0.1], [0.4, 0.6], [0.1, 0.1, 0.2, 0.6]],
        }
    )
    return features


@pytest.mark.parametrize("padding_free", [False, True], ids=["padded", "padding_free"])
@pytest.mark.parametrize(
    ("readout_mode", "max_k"),
    [("linear_readout", 255), ("linear_readout", 5), ("lm_head", 12)],
    ids=["linear_k255", "linear_k5_sliced", "lm_head_k12"],
)
def test_zero_sync_decision_readout_fwd_bwd_parity_and_no_nonzero(padding_free: bool, readout_mode: str, max_k: int):
    """Zero-sync integer ``scatter`` readout matches boolean ``masked_scatter`` to ``1e-6`` forward and backward
    across ragged multi-slot/single-slot batches (``K=2..255``, padded and ``padding_free``) with ZERO
    ``aten::nonzero`` dispatches."""
    assert "valid_logit_indices" in DECISION_BATCH_KEYS
    tok = _MinimalTokenizer()
    collator = DecisionDataCollator(
        tok,
        pad_to_multiple_of=None if padding_free else 8,
        padding_side="right",
        padding_free=padding_free,
    )
    batch = collator(_ragged_decision_features(max_k=max_k, include_empty_row=True))
    assert "valid_logit_indices" in batch

    # Direct scatter-vs-masked_scatter parity on ragged projected slots (including K=255 and empty rows).
    gen = torch.Generator().manual_seed(42)
    num_slots = batch["flat_slot_positions"].numel()
    num_cols = max_k
    base_proj = torch.randn(num_slots, num_cols, generator=gen)
    p_got = base_proj.clone().requires_grad_(True)
    p_ref = base_proj.clone().requires_grad_(True)
    col_idx = batch["active_option_ids"]
    grad_out = torch.randn(*batch["option_mask"].shape, generator=gen)
    valid_mask = batch["slot_mask"].unsqueeze(-1) & batch["option_mask"]
    grad_masked = torch.where(valid_mask, grad_out, torch.zeros_like(grad_out))

    with _ReadoutSyncGuard(forbid_scalar=True) as scatter_guard:
        out_got = decision_adapters._scatter_slot_option_logits(
            p_got,
            batch["slot_mask"],
            batch["option_mask"],
            None,
            col_idx,
            active_slot_indices=batch["active_slot_indices"],
            valid_logit_indices=batch["valid_logit_indices"],
        )
        out_got.backward(grad_masked)
    assert not scatter_guard.forbidden_ops, f"Unexpected sync ops in scatter fwd+bwd: {scatter_guard.forbidden_ops}"

    out_ref = _reference_masked_scatter_logits(
        p_ref, batch["slot_mask"], batch["option_mask"], batch["active_slot_indices"], col_idx
    )
    out_ref.backward(grad_masked)
    assert torch.equal(out_got, out_ref)
    torch.testing.assert_close(p_got.grad, p_ref.grad, atol=1e-6, rtol=1e-6)

    # Full model forward + DecisionLoss + backward parity and ZERO aten::nonzero / masked_scatter dispatches.
    torch.manual_seed(7)
    base_lm = _tiny_llama(attn_implementation="eager")
    if readout_mode == "linear_readout":
        model_got: torch.nn.Module = DecisionModel(base_lm.model, DecisionReadoutHead(32, max(max_k, 16), bias=True))
        torch.manual_seed(7)
        ref_lm = _tiny_llama(attn_implementation="eager")
        model_ref: torch.nn.Module = DecisionModel(ref_lm.model, DecisionReadoutHead(32, max(max_k, 16), bias=True))
    else:
        model_got = base_lm
        torch.manual_seed(7)
        model_ref = _tiny_llama(attn_implementation="eager")
    model_ref.load_state_dict(model_got.state_dict())

    loss_fn = DecisionLoss(loss_type="hybrid_ce", brier_weight=0.75, ordinal_emd_weight=0.75)
    trainer_got = _StubReadoutTrainer()
    trainer_ref = _StubReadoutTrainer()

    # For padding_free, eager Llama takes position_ids without cu_seq_lens kwargs; remove them only if unsupported.
    run_batch = {
        k: v for k, v in batch.items() if k not in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
    }

    with _ReadoutSyncGuard(forbid_scalar=False) as full_guard:
        logits_got = forward_decision_option_logits(trainer_got, model_got, run_batch)
        loss_got = loss_fn.mean(
            logits_got,
            run_batch["option_mask"],
            run_batch["slot_mask"],
            labels=run_batch["labels"],
            question_types=run_batch["question_types"],
            soft_labels=run_batch["soft_labels"],
        )
        loss_got.backward()
    assert not full_guard.forbidden_ops, f"Unexpected sync ops in fwd+bwd: {full_guard.forbidden_ops}"

    # Compare against boolean fallback path (precomputed index tensors stripped).
    legacy_batch = {
        k: v
        for k, v in run_batch.items()
        if k
        not in (
            "flat_slot_positions",
            "active_slot_indices",
            "active_option_ids",
            "unique_option_ids",
            "option_inverse",
            "valid_logit_indices",
        )
    }
    logits_ref = forward_decision_option_logits(trainer_ref, model_ref, legacy_batch)
    loss_ref = loss_fn.mean(
        logits_ref,
        legacy_batch["option_mask"],
        legacy_batch["slot_mask"],
        labels=legacy_batch["labels"],
        question_types=legacy_batch["question_types"],
        soft_labels=legacy_batch["soft_labels"],
    )
    loss_ref.backward()

    torch.testing.assert_close(logits_got, logits_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(loss_got, loss_ref, atol=1e-6, rtol=1e-6)
    for (name, p_g), (_, p_r) in zip(model_got.named_parameters(), model_ref.named_parameters(), strict=True):
        if p_r.grad is None:
            assert p_g.grad is None, name
        else:
            assert p_g.grad is not None, name
            torch.testing.assert_close(p_g.grad, p_r.grad, atol=1e-6, rtol=1e-6)


def test_cached_unwrap_backbone_and_top_level_model_invalidate_on_rewrap(tmp_path):
    """Per-step ``unwrap_model``, ``resolve_readout_backbone``, and ``DecisionTrainer._top_level_model`` cache across
    repeated calls and immediately invalidate whenever PEFT or container wrapping changes."""
    backbone = _tiny_llama(attn_implementation="eager")
    model = DecisionModel(backbone.model, DecisionReadoutHead(32, 8))
    trainer = _StubReadoutTrainer()
    collator = DecisionDataCollator(_MinimalTokenizer(), pad_to_multiple_of=8)
    batch = collator(_ragged_decision_features(max_k=8, include_empty_row=False))

    resolve_calls = 0
    real_resolve = decision_adapters.resolve_readout_backbone

    def spy_resolve(b):
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(b)

    with patch.object(decision_adapters, "resolve_readout_backbone", spy_resolve):
        with torch.no_grad():
            forward_decision_option_logits(trainer, model, batch)
            forward_decision_option_logits(trainer, model, batch)
            forward_decision_option_logits(trainer, model, batch)
        assert trainer.unwrap_calls == 1
        assert resolve_calls == 1

        # Wrapping model in a container invalidates _unwrap_model cleanly.
        wrapped = _ForwardingWrapper(model)
        with torch.no_grad():
            forward_decision_option_logits(trainer, wrapped, batch)
            forward_decision_option_logits(trainer, wrapped, batch)
        assert trainer.unwrap_calls == 2
        assert resolve_calls == 1  # unwrapped DecisionModel & its backbone are unchanged

        # Replacing backbone with a PEFT-wrapped backbone invalidates _readout_backbone cleanly.
        peft_backbone = get_peft_model(
            _tiny_llama(attn_implementation="eager"),
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM),
        )
        model.backbone = peft_backbone
        with torch.no_grad():
            forward_decision_option_logits(trainer, model, batch)
            forward_decision_option_logits(trainer, model, batch)
        assert resolve_calls == 2
        assert decision_adapters._readout_backbone(trainer, model) is peft_backbone.base_model.model.model

    # DecisionTrainer._top_level_model caches unwrap_framework_wrappers and invalidates if trainer.model changes.
    dt = DecisionTrainer(
        model=DecisionModel(_tiny_llama(attn_implementation="eager").model, DecisionReadoutHead(32, 4)),
        args=DecisionConfig(output_dir=str(tmp_path), max_steps=1, bf16=False, report_to="none", use_cpu=True),
        processing_class=_MinimalTokenizer(),
        parallelism_config=ParallelismConfig(),
    )
    unwrap_top_calls = 0
    orig_top = DecisionTrainer.__mro__[2]._top_level_model  # DistributedTrainerMixin._top_level_model

    def spy_top(self):
        nonlocal unwrap_top_calls
        unwrap_top_calls += 1
        return orig_top(self)

    with patch.object(DecisionTrainer.__mro__[2], "_top_level_model", spy_top):
        first = dt._top_level_model()
        second = dt._top_level_model()
        assert first is second and unwrap_top_calls == 1

        new_wrapper = _ForwardingWrapper(first)
        dt.model = new_wrapper
        third = dt._top_level_model()
        assert third is first and unwrap_top_calls == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
