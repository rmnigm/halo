"""Data collator for decision-model batches: pads sequences (or packs varlen ``padding_free``) and aligns ragged slots."""

from __future__ import annotations

from typing import Any, Literal

import torch
from transformers import PreTrainedTokenizerBase

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.segment_markers import SegmentMarkers, segment_marker_kwargs

DECISION_BATCH_KEYS = frozenset(
    {
        "slot_positions",
        "max_flat_options",
        "slot_mask",
        "option_ids",
        "option_mask",
        "question_types",
        "labels",
        "soft_labels",
        "flat_slot_positions",
        "active_slot_indices",
        "active_option_ids",
        "unique_option_ids",
        "option_inverse",
        "valid_logit_indices",
    }
)


def _pad_token_sequences(
    features: list[dict[str, Any]],
    *,
    pad_token_id: int,
    padding_side: Literal["right", "left"],
    pad_to_multiple_of: int | None,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Pad ``input_ids`` and ``attention_mask`` without mutating ``tokenizer.padding_side``."""
    ids_list: list[list[int]] = []
    masks_list: list[list[int]] = []
    raw_lens: list[int] = []
    for i, feature in enumerate(features):
        raw_ids = feature["input_ids"]
        ids = [int(tid) for tid in (raw_ids.tolist() if isinstance(raw_ids, torch.Tensor) else raw_ids)]
        if not ids:
            raise ValueError(f"DecisionDataCollator row {i} has empty input_ids.")
        raw_mask = feature.get("attention_mask")
        if raw_mask is not None:
            mask = [int(v) for v in (raw_mask.tolist() if isinstance(raw_mask, torch.Tensor) else raw_mask)]
            if len(mask) != len(ids):
                raise ValueError(
                    f"DecisionDataCollator row {i} has attention_mask length {len(mask)} != input_ids length {len(ids)}."
                )
        else:
            mask = [1] * len(ids)
        ids_list.append(ids)
        masks_list.append(mask)
        raw_lens.append(len(ids))

    seq_len = max(raw_lens)
    if pad_to_multiple_of is not None and pad_to_multiple_of > 1:
        seq_len = ((seq_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

    batch_size = len(features)
    input_ids = torch.full((batch_size, seq_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)
    for i, (ids, mask) in enumerate(zip(ids_list, masks_list, strict=True)):
        length = len(ids)
        start = seq_len - length if padding_side == "left" else 0
        input_ids[i, start : start + length] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, start : start + length] = torch.tensor(mask, dtype=torch.long)
    return input_ids, attention_mask, raw_lens


def _fill_soft_labels(
    soft_labels: torch.Tensor | None,
    feature: dict[str, Any],
    *,
    row_idx: int,
    q_len: int,
    option_counts: list[int],
) -> None:
    f_soft = feature.get("soft_labels")
    if soft_labels is None or f_soft is None:
        return
    if len(f_soft) != q_len:
        raise ValueError(f"Decision row {row_idx} soft_labels length {len(f_soft)} != slot count {q_len}.")
    for q, probs in enumerate(f_soft):
        k_len = len(probs)
        if k_len != option_counts[q]:
            raise ValueError(
                f"Decision row {row_idx} slot {q} soft_labels width {k_len} != option count {option_counts[q]}."
            )
        if k_len > 0:
            soft_labels[row_idx, q, :k_len] = torch.as_tensor(probs, dtype=torch.float32)


class DecisionDataCollator:
    """Collate decision rows into padded or varlen ``padding_free`` batches with ragged multi-slot tensors."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        pad_to_multiple_of: int | None = None,
        padding_side: Literal["right", "left"] = "right",
        padding_free: bool = False,
        return_seq_idx: bool = False,
    ) -> None:
        if padding_side not in ("right", "left"):
            raise ValueError(f"padding_side must be 'right' or 'left', got {padding_side!r}.")
        if padding_free and pad_to_multiple_of is not None:
            raise ValueError(
                f"DecisionDataCollator cannot combine padding_free=True with pad_to_multiple_of={pad_to_multiple_of}."
            )
        if return_seq_idx and not padding_free:
            raise ValueError("DecisionDataCollator return_seq_idx=True requires padding_free=True.")
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        self.padding_side = padding_side
        self.padding_free = padding_free
        self.return_seq_idx = return_seq_idx

    def _pad_token_id(self) -> int:
        if self.tokenizer.pad_token_id is not None:
            return int(self.tokenizer.pad_token_id)
        if self.tokenizer.eos_token_id is not None:
            return int(self.tokenizer.eos_token_id)
        return 0

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("DecisionDataCollator received an empty batch.")

        batch_size = len(features)
        if self.padding_free:
            raw_ids_list: list[list[int]] = []
            raw_lens: list[int] = []
            for i, feature in enumerate(features):
                raw_ids = feature["input_ids"]
                ids_list = [int(tid) for tid in (raw_ids.tolist() if isinstance(raw_ids, torch.Tensor) else raw_ids)]
                if not ids_list:
                    raise ValueError(f"DecisionDataCollator padding_free row {i} has empty input_ids.")
                raw_mask = feature.get("attention_mask")
                if raw_mask is not None:
                    mask_vals = raw_mask.tolist() if isinstance(raw_mask, torch.Tensor) else raw_mask
                    if len(mask_vals) != len(ids_list):
                        raise ValueError(
                            f"DecisionDataCollator padding_free row {i} has attention_mask length {len(mask_vals)} "
                            f"!= input_ids length {len(ids_list)}."
                        )
                    if any(int(v) == 0 for v in mask_vals):
                        raise ValueError(
                            f"DecisionDataCollator padding_free=True does not accept pre-padded features: "
                            f"row {i} has zeros in attention_mask."
                        )
                raw_ids_list.append(ids_list)
                raw_lens.append(len(ids_list))

            doc_offsets = [0]
            for length in raw_lens:
                doc_offsets.append(doc_offsets[-1] + length)
            seq_len = doc_offsets[-1]
            row_offsets: list[int] | None = doc_offsets[:-1]

            batch: dict[str, Any] = {
                "input_ids": torch.tensor([[tid for ids in raw_ids_list for tid in ids]], dtype=torch.long),
                "position_ids": torch.tensor([[pos for n in raw_lens for pos in range(n)]], dtype=torch.long),
            }
            batch.update(
                segment_marker_kwargs(
                    batch["position_ids"],
                    SegmentMarkers(seq_idx=self.return_seq_idx, cu_seq_lens=True),
                )
            )
        else:
            input_ids, attention_mask, raw_lens = _pad_token_sequences(
                features,
                pad_token_id=self._pad_token_id(),
                padding_side=self.padding_side,
                pad_to_multiple_of=self.pad_to_multiple_of,
            )
            batch = {"input_ids": input_ids, "attention_mask": attention_mask}
            seq_len = int(input_ids.shape[1])
            row_offsets = None

        self._pack_slot_fields(
            batch,
            features,
            batch_size=batch_size,
            seq_len=seq_len,
            raw_lens=raw_lens,
            row_offsets=row_offsets,
        )
        return batch

    def _pack_slot_fields(
        self,
        batch: dict[str, Any],
        features: list[dict[str, Any]],
        *,
        batch_size: int,
        seq_len: int,
        raw_lens: list[int],
        row_offsets: list[int] | None,
    ) -> None:
        q_max = max((len(feature["slot_positions"]) for feature in features), default=0)
        k_max = max((len(opts) for feature in features for opts in feature["option_ids"]), default=0)

        slot_positions = torch.zeros((batch_size, q_max), dtype=torch.long)
        slot_mask = torch.zeros((batch_size, q_max), dtype=torch.bool)
        option_ids = torch.zeros((batch_size, q_max, k_max), dtype=torch.long)
        option_mask = torch.zeros((batch_size, q_max, k_max), dtype=torch.bool)
        question_types = torch.zeros((batch_size, q_max), dtype=torch.long)
        labels = torch.full((batch_size, q_max), LABEL_IGNORE_INDEX, dtype=torch.long)

        has_soft = any(feature.get("soft_labels") is not None for feature in features)
        soft_labels = torch.zeros((batch_size, q_max, k_max), dtype=torch.float32) if has_soft else None

        flat_slots_list: list[int] = []
        active_slot_idx_list: list[int] = []
        active_opt_id_list: list[int] = []
        valid_logit_idx_list: list[int] = []
        max_flat_options = 1

        for i, feature in enumerate(features):
            f_slots = feature["slot_positions"]
            f_opts = feature["option_ids"]
            f_qtypes = feature["question_types"]
            f_labels = feature["labels"]
            q_len = len(f_slots)
            if not (len(f_opts) == len(f_qtypes) == len(f_labels) == q_len):
                raise ValueError(
                    f"Decision row {i} has mismatched slot lengths: slot_positions={q_len}, "
                    f"option_ids={len(f_opts)}, question_types={len(f_qtypes)}, labels={len(f_labels)}."
                )
            if q_len == 0:
                continue

            raw_len = raw_lens[i]
            pad_offset = (
                row_offsets[i]
                if row_offsets is not None
                else (seq_len - raw_len if self.padding_side == "left" else 0)
            )
            slot_mask[i, :q_len] = True
            question_types[i, :q_len] = torch.as_tensor(f_qtypes, dtype=torch.long)
            labels[i, :q_len] = torch.as_tensor(f_labels, dtype=torch.long)

            shifted_slots: list[int] = []
            for pos in f_slots:
                pos_int = int(pos)
                if pos_int < 0 or pos_int >= raw_len:
                    raise ValueError(
                        f"Decision row {i} slot position {pos_int} out of bounds for input_ids length {raw_len}."
                    )
                shifted = pos_int + pad_offset
                if shifted < 0 or shifted >= seq_len:
                    raise ValueError(
                        f"Decision row {i} shifted slot position {shifted} out of bounds for seq_len={seq_len}."
                    )
                shifted_slots.append(shifted)
            slot_positions[i, :q_len] = torch.as_tensor(shifted_slots, dtype=torch.long)

            for q, opts in enumerate(f_opts):
                k_len = len(opts)
                slot_idx = len(flat_slots_list)
                flat_slots_list.append(shifted_slots[q] if row_offsets is not None else i * seq_len + shifted_slots[q])
                if k_len > 0:
                    active_slot_idx_list.extend([slot_idx] * k_len)
                    active_opt_id_list.extend(int(opt_id) for opt_id in opts)
                    base_logit_idx = (i * q_max + q) * k_max
                    valid_logit_idx_list.extend(range(base_logit_idx, base_logit_idx + k_len))
                    option_ids[i, q, :k_len] = torch.as_tensor(opts, dtype=torch.long)
                    option_mask[i, q, :k_len] = True

            option_counts = [len(opts) for opts in f_opts]
            row_flat_options = sum(option_counts)
            if row_flat_options > max_flat_options:
                max_flat_options = row_flat_options
            _fill_soft_labels(soft_labels, feature, row_idx=i, q_len=q_len, option_counts=option_counts)

        active_option_ids = torch.tensor(active_opt_id_list, dtype=torch.long)
        if active_option_ids.numel() > 0:
            unique_option_ids, option_inverse = active_option_ids.unique(return_inverse=True)
        else:
            unique_option_ids = torch.empty((0,), dtype=torch.long)
            option_inverse = torch.empty((0,), dtype=torch.long)

        batch["max_flat_options"] = max_flat_options
        batch["slot_positions"] = slot_positions
        batch["slot_mask"] = slot_mask
        batch["option_ids"] = option_ids
        batch["option_mask"] = option_mask
        batch["question_types"] = question_types
        batch["labels"] = labels
        batch["flat_slot_positions"] = torch.tensor(flat_slots_list, dtype=torch.long)
        batch["active_slot_indices"] = torch.tensor(active_slot_idx_list, dtype=torch.long)
        batch["active_option_ids"] = active_option_ids
        batch["unique_option_ids"] = unique_option_ids
        batch["option_inverse"] = option_inverse
        batch["valid_logit_indices"] = torch.tensor(valid_logit_idx_list, dtype=torch.long)
        if soft_labels is not None:
            batch["soft_labels"] = soft_labels
