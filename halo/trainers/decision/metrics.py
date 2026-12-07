"""Eval output packing/unpacking, slot-level decision metrics, and post-hoc temperature calibration."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from halo.configs.decision import DecisionConfig
from halo.data.decision_protocol import QUESTION_TYPE_CHOICE, QUESTION_TYPE_NOUL, QUESTION_TYPE_SCORE
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_EVAL_SLOT_META_WIDTH = 3
_ECE_NUM_BINS = 15
_MAX_CALIBRATION_TEMP = 10.0
_MIN_TYPE_CALIBRATION_SLOTS = 50
_QUESTION_TYPE_NAMES: tuple[tuple[str, int], ...] = (
    ("choice", QUESTION_TYPE_CHOICE),
    ("noul", QUESTION_TYPE_NOUL),
    ("score", QUESTION_TYPE_SCORE),
)


def _filter_valid_eval_slots(
    option_logits: np.ndarray,
    option_mask: np.ndarray,
    labels: np.ndarray,
    question_types: np.ndarray | None = None,
    *,
    require_finite_target: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Flatten and filter ``(option_logits, option_mask, labels, question_types)`` to valid supervised slots."""
    logits_arr = np.asarray(option_logits, dtype=np.float64)
    mask_arr = np.asarray(option_mask, dtype=bool)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if logits_arr.ndim < 2 or logits_arr.shape != mask_arr.shape or logits_arr.size == 0 or labels_arr.size == 0:
        return None
    num_options = logits_arr.shape[-1]
    if num_options == 0:
        return None

    logits_2d = logits_arr.reshape(-1, num_options)
    mask_2d = mask_arr.reshape(-1, num_options)
    labels_1d = labels_arr.reshape(-1)
    if labels_1d.shape[0] != logits_2d.shape[0]:
        return None

    row_idx = np.arange(labels_1d.shape[0])
    in_range = (labels_1d >= 0) & (labels_1d < num_options)
    safe_labels = np.where(in_range, labels_1d, 0)
    valid = in_range & mask_2d.any(axis=-1) & mask_2d[row_idx, safe_labels]
    if require_finite_target:
        valid = valid & np.all(np.isfinite(logits_2d) | ~mask_2d, axis=-1)
    if not np.any(valid):
        return None

    qtypes_arr = None if question_types is None else np.asarray(question_types, dtype=np.int64).reshape(-1)[valid]
    return logits_2d[valid], mask_2d[valid], labels_1d[valid], qtypes_arr


def _expected_calibration_error(
    confidences: np.ndarray, correctness: np.ndarray, num_bins: int = _ECE_NUM_BINS
) -> float:
    """Equal-width bin Expected Calibration Error over ``[0, 1]``."""
    if confidences.size == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    total = float(confidences.size)
    ece = 0.0
    for idx in range(num_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        in_bin = (
            (confidences >= low) & (confidences <= high) if idx == 0 else (confidences > low) & (confidences <= high)
        )
        count = int(in_bin.sum())
        if count > 0:
            ece += (count / total) * abs(float(correctness[in_bin].mean()) - float(confidences[in_bin].mean()))
    return float(ece)


def pack_decision_eval_outputs(
    option_logits: torch.Tensor,
    option_mask: torch.Tensor,
    slot_mask: torch.Tensor,
    labels: torch.Tensor | None,
    question_types: torch.Tensor | None,
    *,
    max_flat_options: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ragged ``[B, Q_max, K_max]`` outputs into 2D ``(preds[B, M], meta[B, 3*Q_max])`` tensors so HF's
    ``pad_across_processes`` and ``EvalLoopContainer`` (which pad only ``dim=1``) handle varying ``Q_max`` and
    ``K_max`` across batches and ranks. Passing CPU ``max_flat_options`` avoids host-device syncs when ``Q_max > 1``."""
    batch_size, max_slots = slot_mask.shape
    device = option_logits.device
    slot_mask_b = slot_mask.bool()
    option_mask_b = option_mask.bool()
    slot_active = slot_mask_b & option_mask_b.any(dim=-1)
    active_opt = slot_active.unsqueeze(-1) & option_mask_b

    ignore_f = float(LABEL_IGNORE_INDEX)
    if batch_size == 0 or max_slots == 0 or option_logits.size(-1) == 0:
        max_flat = max(int(max_flat_options), 1) if max_flat_options is not None else 1
        preds_2d = option_logits.new_full((batch_size, max_flat), ignore_f, dtype=torch.float32)
    else:
        flat_mask = active_opt.reshape(batch_size, -1)
        flat_logits = option_logits.reshape(batch_size, -1).float()
        if max_flat_options is not None:
            max_flat = max(int(max_flat_options), 1)
        elif max_slots == 1:
            max_flat = option_logits.size(-1)
        else:
            max_flat = max(int(flat_mask.sum(dim=1).max().item()), 1)
        # Route inactive entries (and any overflow if max_flat_options under-reports) to the extra scratch column
        # ``max_flat`` and slice it off after scatter.
        dest_idx = torch.where(flat_mask, (flat_mask.long().cumsum(dim=1) - 1).clamp(max=max_flat), max_flat)
        buf = option_logits.new_full((batch_size, max_flat + 1), ignore_f, dtype=torch.float32)
        buf.scatter_(1, dest_idx, flat_logits)
        preds_2d = buf[:, :max_flat].contiguous()

    if max_slots == 0:
        meta_2d = torch.full((batch_size, _EVAL_SLOT_META_WIDTH), LABEL_IGNORE_INDEX, dtype=torch.long, device=device)
        return preds_2d, meta_2d

    ignore = torch.full((), LABEL_IGNORE_INDEX, dtype=torch.long, device=device)
    if labels is None:
        lbl_tensor = torch.full((batch_size, max_slots), LABEL_IGNORE_INDEX, dtype=torch.long, device=device)
    else:
        lbl_tensor = labels.long()
    if question_types is None:
        qtype_tensor = torch.full((batch_size, max_slots), QUESTION_TYPE_CHOICE, dtype=torch.long, device=device)
    else:
        qtype_tensor = question_types.long()

    k_per_slot = torch.where(slot_active, option_mask_b.sum(dim=-1).long(), ignore)
    lbl_per_slot = torch.where(slot_active, lbl_tensor, ignore)
    qtype_per_slot = torch.where(slot_active, qtype_tensor, ignore)
    meta_2d = torch.stack((lbl_per_slot, qtype_per_slot, k_per_slot), dim=-1).reshape(
        batch_size, max_slots * _EVAL_SLOT_META_WIDTH
    )
    return preds_2d, meta_2d


def unpack_decision_eval_outputs(
    predictions: np.ndarray,
    label_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode 2D packed eval arrays from :func:`pack_decision_eval_outputs` into compact slot-level
    ``(option_logits[N, K_max], option_mask[N, K_max], labels[N], question_types[N])``."""
    preds_arr = np.asarray(predictions, dtype=np.float64)
    meta_arr = np.asarray(label_ids, dtype=np.int64)
    if preds_arr.ndim != 2 or meta_arr.ndim != 2 or preds_arr.shape[0] != meta_arr.shape[0]:
        raise ValueError(
            f"Packed decision eval outputs must be 2D with matching batch dimension, got "
            f"predictions={preds_arr.shape} and label_ids={meta_arr.shape}."
        )

    batch_size, pred_width = preds_arr.shape
    num_triples = meta_arr.shape[1] // _EVAL_SLOT_META_WIDTH
    if batch_size == 0 or num_triples == 0:
        return (
            np.empty((0, 0), dtype=np.float64),
            np.empty((0, 0), dtype=bool),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    triples = meta_arr[:, : num_triples * _EVAL_SLOT_META_WIDTH].reshape(
        batch_size, num_triples, _EVAL_SLOT_META_WIDTH
    )
    lbl = triples[:, :, 0]
    qtype = triples[:, :, 1]
    k_vals = triples[:, :, 2]

    k_pos = np.maximum(k_vals, 0)
    offsets = np.cumsum(k_pos, axis=1) - k_pos
    valid = (k_vals > 0) & (lbl != LABEL_IGNORE_INDEX) & (lbl >= 0) & (lbl < k_vals)
    row_idx, slot_idx = np.nonzero(valid)
    if row_idx.size == 0:
        return (
            np.empty((0, 0), dtype=np.float64),
            np.empty((0, 0), dtype=bool),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    kept_k = k_vals[row_idx, slot_idx]
    kept_offsets = offsets[row_idx, slot_idx]
    kept_labels = lbl[row_idx, slot_idx]
    kept_qtypes = qtype[row_idx, slot_idx]
    max_options = int(kept_k.max())
    eff_k = np.minimum(kept_k, np.maximum(pred_width - kept_offsets, 0))

    col = np.arange(max_options, dtype=np.int64)[None, :]
    option_mask = col < eff_k[:, None]
    if pred_width > 0:
        gather_col = np.minimum(kept_offsets[:, None] + col, pred_width - 1)
        option_logits = np.where(option_mask, preds_arr[row_idx[:, None], gather_col], -np.inf)
    else:
        option_logits = np.full((row_idx.size, max_options), -np.inf, dtype=np.float64)
    return (
        option_logits,
        option_mask,
        kept_labels.astype(np.int64, copy=False),
        kept_qtypes.astype(np.int64, copy=False),
    )


def compute_decision_metrics(
    option_logits: np.ndarray,
    option_mask: np.ndarray,
    labels: np.ndarray,
    question_types: np.ndarray | None = None,
    *,
    temperature: float = DecisionConfig.temperature,
    compute_calibration_metrics: bool = DecisionConfig.compute_calibration_metrics,
) -> dict[str, float]:
    """Compute slot-level accuracy, macro-F1, NLL, Brier, ECE-15, and per-primitive decision metrics."""
    filtered = _filter_valid_eval_slots(option_logits, option_mask, labels, question_types)
    if filtered is None:
        empty: dict[str, float] = {"accuracy": 0.0, "macro_f1": 0.0, "nll": 0.0}
        if compute_calibration_metrics:
            empty["brier_score"] = 0.0
            empty["ece_15"] = 0.0
        return empty

    valid_logits, valid_mask, valid_labels, valid_qtypes = filtered
    scaled = np.where(valid_mask, valid_logits / float(temperature), -np.inf)
    row_max = np.max(scaled, axis=-1, keepdims=True)
    shifted = np.where(valid_mask, scaled - row_max, -np.inf)
    exp_vals = np.where(valid_mask, np.exp(shifted), 0.0)
    sum_exp = exp_vals.sum(axis=-1, keepdims=True)
    log_probs = np.where(valid_mask, shifted - np.log(sum_exp), -np.inf)
    probs = np.where(valid_mask, exp_vals / sum_exp, 0.0)

    preds = np.argmax(scaled, axis=-1)
    valid_rows = np.arange(valid_labels.shape[0])

    metrics: dict[str, float] = {
        "accuracy": float(np.mean(preds == valid_labels)),
        "macro_f1": float(f1_score(valid_labels, preds, average="macro", zero_division=0)),
        "nll": float(-np.mean(log_probs[valid_rows, valid_labels])),
    }
    if compute_calibration_metrics:
        one_hot = np.zeros_like(probs)
        one_hot[valid_rows, valid_labels] = 1.0
        brier = np.sum(np.where(valid_mask, (probs - one_hot) ** 2, 0.0), axis=-1)
        metrics["brier_score"] = float(np.mean(brier))
        confidences = np.max(probs, axis=-1)
        correctness = (preds == valid_labels).astype(np.float64)
        metrics["ece_15"] = _expected_calibration_error(confidences, correctness, num_bins=_ECE_NUM_BINS)

    if valid_qtypes is not None:
        choice_mask = valid_qtypes == QUESTION_TYPE_CHOICE
        if np.any(choice_mask):
            metrics["choice_accuracy"] = float(np.mean(preds[choice_mask] == valid_labels[choice_mask]))

        noul_mask = (valid_qtypes == QUESTION_TYPE_NOUL) & (valid_mask.sum(axis=-1) == 2)
        if np.any(noul_mask):
            noul_labels = valid_labels[noul_mask]
            noul_scores = probs[noul_mask, 1]
            if np.unique(noul_labels).size >= 2 and np.all(np.isfinite(noul_scores)):
                auroc = float(roc_auc_score(noul_labels, noul_scores))
                if not np.isnan(auroc):
                    metrics["noul_auroc"] = auroc

        score_mask = valid_qtypes == QUESTION_TYPE_SCORE
        if np.any(score_mask):
            metrics["score_mae"] = float(np.mean(np.abs(preds[score_mask] - valid_labels[score_mask])))

    return metrics


def fit_calibration_temperature(
    logits: np.ndarray,
    option_mask: np.ndarray,
    labels: np.ndarray,
    *,
    init_temperature: float = DecisionConfig.temperature,
    min_temp: float = DecisionConfig.min_calibration_temperature,
    max_temp: float = _MAX_CALIBRATION_TEMP,
) -> float:
    """Minimize masked option NLL on CPU over a positive scalar temperature clamped to ``[min_temp, max_temp]``."""
    if not (math.isfinite(min_temp) and min_temp > 0.0):
        raise ValueError(f"min_temp must be finite and > 0, got {min_temp!r}.")
    if not (math.isfinite(max_temp) and max_temp >= min_temp):
        raise ValueError(f"max_temp must be finite and >= min_temp ({min_temp}), got {max_temp!r}.")

    safe_init = (
        float(np.clip(init_temperature, min_temp, max_temp))
        if math.isfinite(init_temperature) and init_temperature > 0.0
        else float(np.clip(1.0, min_temp, max_temp))
    )
    if min_temp == max_temp:
        return float(min_temp)
    filtered = _filter_valid_eval_slots(logits, option_mask, labels, require_finite_target=True)
    if filtered is None:
        return safe_init

    log_min_temp = math.log(min_temp)
    log_max_temp = math.log(max_temp)
    valid_logits, valid_mask, valid_labels, _ = filtered
    logits_t = torch.from_numpy(np.where(valid_mask, valid_logits, 0.0))
    mask_t = torch.from_numpy(valid_mask)
    labels_t = torch.from_numpy(valid_labels)
    log_temp = torch.tensor(math.log(safe_init), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = log_temp.clamp(log_min_temp, log_max_temp).exp()
        scaled = torch.where(mask_t, logits_t / temp, logits_t.new_full((), float("-inf")))
        log_probs = F.log_softmax(scaled, dim=-1)
        nll = -log_probs.gather(-1, labels_t.unsqueeze(-1)).mean()
        nll.backward()
        return nll

    optimizer.step(_closure)
    fitted = float(log_temp.detach().clamp(log_min_temp, log_max_temp).exp().item())
    if not math.isfinite(fitted) or fitted <= 0.0:
        return safe_init
    return fitted


def fit_per_type_calibration_temperatures(
    logits: np.ndarray,
    option_mask: np.ndarray,
    labels: np.ndarray,
    question_types: np.ndarray | None,
    min_temp: float = DecisionConfig.min_calibration_temperature,
    max_temp: float = _MAX_CALIBRATION_TEMP,
    min_type_slots: int = _MIN_TYPE_CALIBRATION_SLOTS,
    *,
    init_temperature: float = DecisionConfig.temperature,
) -> dict[str, float]:
    """Fit global and per-question-type calibration temperatures clamped to ``[min_temp, max_temp]``, falling back to
    ``'global'`` for any type with fewer than ``min_type_slots`` valid finite slots."""
    global_temp = fit_calibration_temperature(
        logits,
        option_mask,
        labels,
        init_temperature=init_temperature,
        min_temp=min_temp,
        max_temp=max_temp,
    )
    temperatures: dict[str, float] = {
        "global": global_temp,
        "choice": global_temp,
        "noul": global_temp,
        "score": global_temp,
    }
    if question_types is None:
        return temperatures
    filtered = _filter_valid_eval_slots(logits, option_mask, labels, question_types, require_finite_target=True)
    if filtered is None:
        return temperatures

    valid_logits, valid_mask, valid_labels, valid_qtypes = filtered
    assert valid_qtypes is not None
    for type_name, qtype_id in _QUESTION_TYPE_NAMES:
        type_mask = valid_qtypes == qtype_id
        if int(type_mask.sum()) >= min_type_slots:
            temperatures[type_name] = fit_calibration_temperature(
                valid_logits[type_mask],
                valid_mask[type_mask],
                valid_labels[type_mask],
                init_temperature=global_temp,
                min_temp=min_temp,
                max_temp=max_temp,
            )
    return temperatures
