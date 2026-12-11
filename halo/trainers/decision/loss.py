"""Option-restricted decision losses in fp32: hard/soft CE, KL, focal, label smoothing, Brier, and ordinal EMD^2."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from halo.configs.decision import DECISION_LOSS_TYPES, DecisionConfig
from halo.data.decision_protocol import QUESTION_TYPE_SCORE
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_PROB_EPS = 1e-12
SOFT_DECISION_LOSS_TYPES = frozenset({"soft_cross_entropy", "kl"})
_HYBRID_LOSS_TYPE = "hybrid_ce"


def _zero_connected_loss(option_logits: torch.Tensor) -> torch.Tensor:
    """Scalar fp32 zero wired to finite entries of ``option_logits`` so FSDP2/EP backward hooks still fire."""
    logits_fp32 = option_logits.float()
    finite = torch.isfinite(logits_fp32)
    return torch.where(finite, logits_fp32, logits_fp32.new_zeros(())).sum() * 0.0


@dataclass(frozen=True)
class DecisionLoss:
    """Per-slot option-restricted decision objective evaluated strictly in fp32 over valid options."""

    loss_type: str
    brier_weight: float = DecisionConfig.brier_weight
    ordinal_emd_weight: float = DecisionConfig.ordinal_emd_weight
    label_smoothing: float = DecisionConfig.label_smoothing
    focal_gamma: float = DecisionConfig.focal_gamma
    temperature: float = DecisionConfig.temperature

    def __post_init__(self) -> None:
        if self.loss_type not in DECISION_LOSS_TYPES:
            raise ValueError(
                f"Unsupported decision loss_type={self.loss_type!r}. Expected one of {list(DECISION_LOSS_TYPES)}."
            )
        if self.temperature <= 0.0:
            raise ValueError(f"DecisionLoss.temperature must be positive, got {self.temperature}.")
        if self.brier_weight < 0.0:
            raise ValueError(f"DecisionLoss.brier_weight must be non-negative, got {self.brier_weight}.")
        if self.ordinal_emd_weight < 0.0:
            raise ValueError(f"DecisionLoss.ordinal_emd_weight must be non-negative, got {self.ordinal_emd_weight}.")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(f"DecisionLoss.label_smoothing must be in [0, 1), got {self.label_smoothing}.")
        if self.focal_gamma < 0.0:
            raise ValueError(f"DecisionLoss.focal_gamma must be non-negative, got {self.focal_gamma}.")

    @property
    def uses_soft_targets(self) -> bool:
        return self.loss_type in SOFT_DECISION_LOSS_TYPES

    def valid_slot_mask(
        self,
        slot_mask: torch.Tensor,
        option_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        soft_labels: torch.Tensor | None = None,
        *,
        real_rows: int | None = None,
    ) -> torch.Tensor:
        """Boolean ``[B, Q_max]`` mask of supervised slots included in the objective."""
        mask = slot_mask.bool() & option_mask.bool().any(dim=-1)
        if real_rows is not None and real_rows < mask.size(0):
            row_mask = torch.arange(mask.size(0), device=mask.device) < real_rows
            mask = mask & row_mask.unsqueeze(-1)
        k_max = option_mask.size(-1)
        opt_mask_b = option_mask.bool()
        if labels is not None and k_max > 0:
            in_bounds = (labels != LABEL_IGNORE_INDEX) & (labels >= 0) & (labels < k_max)
            safe_labels = labels.clamp(min=0, max=max(k_max - 1, 0))
            valid_hard = in_bounds & opt_mask_b.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        else:
            valid_hard = torch.zeros_like(mask)
        if self.loss_type == _HYBRID_LOSS_TYPE:
            if labels is None and soft_labels is None:
                raise ValueError(
                    "DecisionLoss(loss_type='hybrid_ce') requires labels or soft_labels in the batch, got neither."
                )
            has_soft = (
                torch.where(opt_mask_b, soft_labels.float(), soft_labels.new_zeros((), dtype=torch.float32)).sum(
                    dim=-1
                )
                > 0.0
                if soft_labels is not None
                else torch.zeros_like(mask)
            )
            return mask & (has_soft | valid_hard)
        if self.uses_soft_targets:
            if soft_labels is None:
                raise ValueError(
                    f"DecisionLoss(loss_type={self.loss_type!r}) requires soft_labels in the batch, got None."
                )
            zero = soft_labels.new_zeros((), dtype=torch.float32)
            soft_sum = torch.where(opt_mask_b, soft_labels.float(), zero).sum(dim=-1)
            return mask & (soft_sum > 0.0)
        if labels is None:
            raise ValueError(f"DecisionLoss(loss_type={self.loss_type!r}) requires labels in the batch, got None.")
        return mask & valid_hard

    def mean(
        self,
        option_logits: torch.Tensor,
        option_mask: torch.Tensor,
        slot_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        question_types: torch.Tensor | None = None,
        soft_labels: torch.Tensor | None = None,
        *,
        real_rows: int | None = None,
    ) -> torch.Tensor:
        """Mean fp32 loss across all valid supervised slots, or a graph-connected zero if none are valid."""
        losses, valid_mask = self._per_slot_masked(
            option_logits,
            option_mask,
            slot_mask,
            labels=labels,
            question_types=question_types,
            soft_labels=soft_labels,
            real_rows=real_rows,
        )
        return losses.sum() / valid_mask.sum().float().clamp_min(1.0)

    def _per_slot_masked(
        self,
        option_logits: torch.Tensor,
        option_mask: torch.Tensor,
        slot_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        question_types: torch.Tensor | None = None,
        soft_labels: torch.Tensor | None = None,
        *,
        real_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Branchless, fixed-shape fp32 per-slot losses ``[B, Q_max]`` (``0.0`` at invalid slots) and ``valid_mask``."""
        valid_mask = self.valid_slot_mask(slot_mask, option_mask, labels, soft_labels, real_rows=real_rows)
        logits_fp32 = option_logits.float()
        zero = logits_fp32.new_zeros(())
        k_max = logits_fp32.size(-1)
        if k_max == 0 or logits_fp32.numel() == 0:
            return logits_fp32.new_zeros(valid_mask.shape) + _zero_connected_loss(option_logits), valid_mask

        active_opt_mask = option_mask.bool() & valid_mask.unsqueeze(-1)
        safe_logits = torch.where(active_opt_mask, logits_fp32, zero)
        neg_inf = logits_fp32.new_full((), float("-inf"))
        # Valid slots mask invalid options to -inf; invalid slots stay 0.0 so log_softmax never sees an all-(-inf) row.
        invalid_opt_fill = torch.where(valid_mask.unsqueeze(-1), neg_inf, zero)
        scaled = torch.where(active_opt_mask, safe_logits / self.temperature, invalid_opt_fill)
        log_probs = F.log_softmax(scaled, dim=-1)
        safe_log_probs = torch.where(active_opt_mask, log_probs, zero)
        probs = torch.where(active_opt_mask, safe_log_probs.exp(), zero)

        if self.loss_type == _HYBRID_LOSS_TYPE:
            if soft_labels is not None:
                raw_soft = torch.where(active_opt_mask, soft_labels.float(), zero)
                soft_sum = raw_soft.sum(dim=-1, keepdim=True)
                slot_has_soft = (soft_sum.squeeze(-1) > 0.0) & valid_mask
                soft_target_dist = raw_soft / soft_sum.clamp_min(_PROB_EPS)
            else:
                slot_has_soft = torch.zeros_like(valid_mask)
                soft_target_dist = torch.zeros_like(probs)

            if labels is not None:
                slot_has_hard = valid_mask & (labels != LABEL_IGNORE_INDEX) & (labels >= 0) & (labels < k_max)
                safe_labels: torch.Tensor | None = torch.where(
                    slot_has_hard, labels.long(), labels.new_zeros((), dtype=torch.long)
                )
                hard_one_hot = torch.where(active_opt_mask, F.one_hot(safe_labels, num_classes=k_max).float(), zero)
                if self.label_smoothing > 0.0:
                    valid_counts = active_opt_mask.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
                    uniform = torch.where(active_opt_mask, 1.0 / valid_counts, zero)
                    hard_target_dist = (1.0 - self.label_smoothing) * hard_one_hot + self.label_smoothing * uniform
                else:
                    hard_target_dist = hard_one_hot
            else:
                safe_labels = None
                hard_target_dist = torch.zeros_like(probs)

            target_dist = torch.where(slot_has_soft.unsqueeze(-1), soft_target_dist, hard_target_dist)
            target_dist = torch.where(active_opt_mask, target_dist, zero)
        elif self.uses_soft_targets:
            assert soft_labels is not None
            raw_soft = torch.where(active_opt_mask, soft_labels.float(), zero)
            target_dist = raw_soft / raw_soft.sum(dim=-1, keepdim=True).clamp_min(_PROB_EPS)
            safe_labels = None
        else:
            assert labels is not None
            safe_labels = torch.where(valid_mask, labels.long(), labels.new_zeros((), dtype=torch.long))
            target_dist = torch.where(active_opt_mask, F.one_hot(safe_labels, num_classes=k_max).float(), zero)

        total = self._primary_loss(safe_log_probs, active_opt_mask, valid_mask, safe_labels, target_dist)

        if self.brier_weight > 0.0:
            brier = torch.where(active_opt_mask, (probs - target_dist).pow(2), zero).sum(dim=-1)
            total = total + self.brier_weight * brier

        if self.ordinal_emd_weight > 0.0 and question_types is not None:
            is_score = valid_mask & (question_types == QUESTION_TYPE_SCORE)
            k_valid = active_opt_mask.sum(dim=-1)
            num_transitions = (k_valid - 1).clamp_min(1).float()
            positions = torch.arange(k_max, device=probs.device).view(*([1] * (probs.ndim - 1)), k_max)
            transition_mask = active_opt_mask & (positions < (k_valid - 1).unsqueeze(-1))
            cdf_diff_sq = (probs.cumsum(dim=-1) - target_dist.cumsum(dim=-1)).pow(2)
            emd_sq = torch.where(transition_mask, cdf_diff_sq, zero).sum(dim=-1) / num_transitions
            total = total + self.ordinal_emd_weight * torch.where(is_score, emd_sq, zero)

        return torch.where(valid_mask, total, zero), valid_mask

    def _primary_loss(
        self,
        safe_log_probs: torch.Tensor,
        active_opt_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        safe_labels: torch.Tensor | None,
        target_dist: torch.Tensor,
    ) -> torch.Tensor:
        zero = safe_log_probs.new_zeros(())
        if self.loss_type == "cross_entropy":
            assert safe_labels is not None
            return -safe_log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        if self.loss_type == "label_smoothing_ce":
            assert safe_labels is not None
            nll = -safe_log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
            valid_counts = active_opt_mask.sum(dim=-1).float().clamp_min(1.0)
            mean_nll = -safe_log_probs.sum(dim=-1) / valid_counts
            return (1.0 - self.label_smoothing) * nll + self.label_smoothing * mean_nll
        if self.loss_type == "focal":
            assert safe_labels is not None
            log_pt = safe_log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
            if self.focal_gamma == 0.0:
                return -log_pt
            # At p_t == 1 (log_pt == 0), d/dp_t (1 - p_t)^gamma diverges when 0 < gamma < 1.
            u = (-torch.expm1(log_pt)).clamp_min(0.0)
            u_pos = valid_mask & (u > 0.0)
            u_safe = torch.where(u_pos, u, safe_log_probs.new_ones(()))
            return torch.where(u_pos, u_safe.pow(self.focal_gamma) * (-log_pt), zero)
        if self.loss_type in ("soft_cross_entropy", _HYBRID_LOSS_TYPE):
            return -(target_dist * safe_log_probs).sum(dim=-1)
        log_target = target_dist.clamp_min(_PROB_EPS).log()
        return torch.where(active_opt_mask, target_dist * (log_target - safe_log_probs), zero).sum(dim=-1)


def build_decision_loss(args: DecisionConfig) -> DecisionLoss:
    """Build a :class:`DecisionLoss` from validated :class:`DecisionConfig` fields."""
    return DecisionLoss(
        loss_type=args.loss_type,
        brier_weight=args.brier_weight,
        ordinal_emd_weight=args.ordinal_emd_weight,
        label_smoothing=args.label_smoothing if args.loss_type in ("label_smoothing_ce", _HYBRID_LOSS_TYPE) else 0.0,
        focal_gamma=args.focal_gamma,
        temperature=args.temperature,
    )
