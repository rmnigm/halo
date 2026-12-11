"""CPU tests for generic decision prompt encoding, option-token resolution, and ``DecisionDataCollator``."""

from __future__ import annotations

import jinja2
import pytest

from halo.data.collators.decision import DECISION_BATCH_KEYS, DecisionDataCollator
from halo.data.decision_protocol import (
    QUESTION_TYPE_CHOICE,
    QUESTION_TYPE_NOUL,
    QUESTION_TYPE_SCORE,
    build_default_option_codes,
    discover_single_token_codes,
    encode_decision_batch,
    encode_decision_rows,
    resolve_option_tokens,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.decision.readout import DecisionReadoutSpec


class _StubTokenizer:
    """Minimal deterministic tokenizer for CPU unit tests without network access."""

    def __init__(self, *, reject_system: bool = False) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = 2
        self.bos_token = "<bos>"
        self.add_bos_token = False
        self.padding_side = "right"
        self.model_input_names = ["input_ids", "attention_mask"]
        self.all_special_tokens = ["<bos>", "<eos>", "<pad>"]
        self.all_special_ids = [0, 1, 2]
        self.chat_template = "stub"
        self._reject_system = reject_system
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
        self._inv: dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<bos>"}
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
            tid = len(self._vocab)
            self._vocab[ch] = tid
            self._inv[tid] = ch

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, **kwargs):
        if self._reject_system and any(m["role"] == "system" for m in messages):
            raise jinja2.TemplateError("System role not supported")
        rendered = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return rendered + ("\nassistant:" if add_generation_prompt else "")

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        ids: list[int] = []
        for token in text.split():
            if token in self._vocab:
                ids.append(self._vocab[token])
            else:
                tid = 100 + (abs(hash(token)) % 500)
                ids.append(tid)
        return ids or [self.eos_token_id]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return "".join(self._inv.get(int(tid), f"tok_{tid}") for tid in ids)


def test_build_default_option_codes_excel_sequence():
    codes = build_default_option_codes(28)
    assert codes[0] == "A"
    assert codes[25] == "Z"
    assert codes[26] == "AA"
    assert codes[27] == "AB"


def test_discover_and_resolve_option_tokens():
    tok = _StubTokenizer()
    codes, tids = discover_single_token_codes(tok, max_options=10)
    assert codes == list("ABCDEFGHIJ")
    assert len(set(tids)) == 10

    spec = DecisionReadoutSpec(mode="lm_head", num_options=4, hidden_size=16)
    resolved_codes, resolved_ids = resolve_option_tokens(spec, tok)
    assert resolved_codes == ("A", "B", "C", "D")
    assert len(resolved_ids) == 4


@pytest.mark.parametrize("reject_system", [False, True], ids=["system-ok", "system-folded"])
def test_encode_decision_rows_and_batch_with_shuffle(reject_system: bool):
    tok = _StubTokenizer(reject_system=reject_system)
    example = {
        "state": {"msg": "hello <eos> world"},
        "questions": [
            {"id": "q1", "type": "choice", "instructions": "Pick one", "options": ["alpha", "beta", "gamma"]},
            {"id": "q2", "type": "noul", "instructions": "Is ok?"},
            {"id": "q3", "type": "score", "instructions": "Rate", "scale": ["1", "2", "3", "4"]},
        ],
        "targets": {"q1": "beta", "q2": True, "q3": "3"},
        "soft_labels": {"q1": [0.1, 0.8, 0.1], "q2": {"false": 0.2, "true": 0.8}, "q3": [0.0, 0.1, 0.8, 0.1]},
    }
    rows = encode_decision_rows(
        example,
        tokenizer=tok,
        codes=("A", "B", "C", "D"),
        max_length=512,
        state_field="state",
        questions_field="questions",
        targets_field="targets",
        soft_targets_field="soft_labels",
        shuffle_options=True,
        shuffle_options_seed=7,
        example_idx=0,
    )
    assert len(rows) == 3
    assert [r["question_types"][0] for r in rows] == [QUESTION_TYPE_CHOICE, QUESTION_TYPE_NOUL, QUESTION_TYPE_SCORE]
    # Choice label stays aligned with its max-probability soft label after permutation.
    choice_lbl = rows[0]["labels"][0]
    assert rows[0]["soft_labels"][0][choice_lbl] == pytest.approx(0.8)
    assert rows[1]["labels"] == [1]
    assert rows[2]["labels"] == [2]

    batch = encode_decision_batch(
        {k: [v] for k, v in example.items()},
        [0],
        tokenizer=tok,
        codes=("A", "B", "C", "D"),
        max_length=512,
        state_field="state",
        questions_field="questions",
        targets_field="targets",
        soft_targets_field="soft_labels",
    )
    assert len(batch["input_ids"]) == 3
    assert len(batch["soft_labels"]) == 3


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_collator_padded_preserves_tokenizer_padding_side_and_shifts_slots(padding_side: str):
    tok = _StubTokenizer()
    tok.padding_side = "right"
    collator = DecisionDataCollator(tok, pad_to_multiple_of=8, padding_side=padding_side)
    features = [
        {
            "input_ids": [10, 11, 12],
            "attention_mask": [1, 1, 1],
            "slot_positions": [2],
            "option_ids": [[0, 1]],
            "question_types": [QUESTION_TYPE_NOUL],
            "labels": [1],
            "soft_labels": [[0.2, 0.8]],
        },
        {
            "input_ids": [20, 21, 22, 23, 24],
            "attention_mask": [1, 1, 1, 1, 1],
            "slot_positions": [4],
            "option_ids": [[0, 1, 2]],
            "question_types": [QUESTION_TYPE_CHOICE],
            "labels": [2],
            "soft_labels": [[0.1, 0.2, 0.7]],
        },
    ]
    batch = collator(features)
    assert tok.padding_side == "right"
    assert batch["input_ids"].shape == (2, 8)
    assert batch["option_mask"].shape == (2, 1, 3)
    if padding_side == "left":
        assert batch["slot_positions"][0, 0].item() == 7
        assert batch["slot_positions"][1, 0].item() == 7
    else:
        assert batch["slot_positions"][0, 0].item() == 2
        assert batch["slot_positions"][1, 0].item() == 4
    assert batch["unique_option_ids"].tolist() == [0, 1, 2]
    assert set(batch).issuperset({"input_ids", "attention_mask"})
    assert "slot_positions" in DECISION_BATCH_KEYS


def test_collator_padding_free_packs_cu_seq_lens_and_rejects_prepadded():
    tok = _StubTokenizer()
    collator = DecisionDataCollator(tok, padding_free=True)
    features = [
        {
            "input_ids": [10, 11, 12],
            "attention_mask": [1, 1, 1],
            "slot_positions": [2],
            "option_ids": [[0, 1]],
            "question_types": [QUESTION_TYPE_NOUL],
            "labels": [1],
        },
        {
            "input_ids": [20, 21, 22, 23],
            "attention_mask": [1, 1, 1, 1],
            "slot_positions": [3],
            "option_ids": [[0, 1, 2]],
            "question_types": [QUESTION_TYPE_CHOICE],
            "labels": [LABEL_IGNORE_INDEX],
        },
    ]
    batch = collator(features)
    assert batch["input_ids"].shape == (1, 7)
    assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1, 2, 3]]
    assert batch["cu_seq_lens_q"].tolist() == [0, 3, 7]
    assert batch["slot_positions"].tolist() == [[2], [6]]
    assert batch["flat_slot_positions"].tolist() == [2, 6]

    with pytest.raises(ValueError, match="pre-padded"):
        collator([{**features[0], "attention_mask": [1, 1, 0]}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
