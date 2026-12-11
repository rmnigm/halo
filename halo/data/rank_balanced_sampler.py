"""Deterministic rank-balanced sampler for variable-length ``padding_free`` batches across data-parallel ranks."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset
from torch.utils.data import IterableDataset, Sampler

# Balances linear token compute (sum(L)) alongside quadratic full-attention work (sum(L^2)): at L=5000 both terms
# contribute equally, keeping both sum(L) and sum(L^2) cross-rank skew under ~1-3% without starving short-doc strata.
DEFAULT_QUADRATIC_COST_WEIGHT = 2.0e-4


def _arrow_list_lengths(dataset: Dataset) -> list[int] | None:
    """Return ``input_ids`` lengths via PyArrow C++ kernels without materializing Python token lists."""
    column = dataset.data.column("input_ids")
    if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)):
        return None
    raw_lengths = pc.list_value_length(column)
    indices = getattr(dataset, "_indices", None)
    if indices is not None:
        raw_lengths = pc.take(raw_lengths, indices.column(0))
    return [int(length) for length in raw_lengths.to_pylist()]


def extract_sequence_lengths(dataset: Any) -> list[int] | None:
    """Return per-row ``input_ids`` lengths for map-style datasets, or ``None`` if unavailable."""
    if isinstance(dataset, (IterableDataset, Mapping)):
        return None
    if isinstance(dataset, Dataset):
        if "input_ids" not in dataset.column_names:
            return None
        arrow_lengths = _arrow_list_lengths(dataset)
        if arrow_lengths is not None:
            return arrow_lengths
        return [len(ids) for ids in dataset["input_ids"]]
    try:
        size = len(dataset)
    except TypeError:
        return None
    if size == 0:
        return []
    first = dataset[0]
    if not isinstance(first, Mapping) or "input_ids" not in first:
        return None
    return [len(dataset[idx]["input_ids"]) for idx in range(size)]


def partition_step_indices(
    step_indices: Sequence[int],
    costs: Sequence[float],
    dp_size: int,
    *,
    step_index: int = 0,
) -> list[list[int]]:
    """Partition one global step's ``dp_size * micro_bs`` indices into ``dp_size`` equal-size bins using stratified
    descending-to-ascending LPT matching, balancing both linear and quadratic sequence costs simultaneously."""
    if dp_size < 1:
        raise ValueError(f"dp_size must be >= 1, got {dp_size}.")
    total = len(step_indices)
    if total % dp_size != 0:
        raise ValueError(f"step_indices length ({total}) must be divisible by dp_size ({dp_size}).")
    if dp_size == 1 or total == 0:
        return [list(step_indices)] if dp_size == 1 else [[] for _ in range(dp_size)]

    ordered = sorted(step_indices, key=lambda idx: (-costs[idx], idx))
    micro_bs = total // dp_size
    bins: list[list[int]] = [[] for _ in range(dp_size)]
    bin_costs = [0.0] * dp_size

    if dp_size == 2:
        tie_first = step_index & 1
        for round_idx in range(micro_bs):
            base = round_idx * 2
            idx_hi, idx_lo = ordered[base], ordered[base + 1]
            c0, c1 = bin_costs[0], bin_costs[1]
            if c0 < c1 or (c0 == c1 and tie_first == 0):
                first_bin, second_bin = 0, 1
            else:
                first_bin, second_bin = 1, 0
            bins[first_bin].append(idx_hi)
            bins[second_bin].append(idx_lo)
            bin_costs[first_bin] += costs[idx_hi]
            bin_costs[second_bin] += costs[idx_lo]
        return bins

    for round_idx in range(micro_bs):
        base = round_idx * dp_size
        bin_order = sorted(range(dp_size), key=lambda b: (bin_costs[b], (b + step_index) % dp_size))
        for offset, bin_id in enumerate(bin_order):
            sample_idx = ordered[base + offset]
            bins[bin_id].append(sample_idx)
            bin_costs[bin_id] += costs[sample_idx]
    return bins


class RankBalancedSampler(Sampler[int]):
    """Shuffled epoch sampler that reorders each global step's ``dp_size * batch_size`` indices into ``dp_size``
    contiguous equal-size microbatches balanced by ``L + quadratic_weight * L^2``.

    Yields a strict permutation of ``range(len(lengths))`` so ``DataLoader`` + accelerate's ``BatchSamplerShard``
    hands every DP rank its balanced slice with zero duplicates, zero drops, and identical global-step membership to
    unbiased IID shuffling."""

    def __init__(
        self,
        lengths: Sequence[int],
        *,
        batch_size: int,
        dp_size: int,
        seed: int = 0,
        quadratic_weight: float = DEFAULT_QUADRATIC_COST_WEIGHT,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"RankBalancedSampler requires batch_size >= 1, got {batch_size}.")
        if dp_size < 1:
            raise ValueError(f"RankBalancedSampler requires dp_size >= 1, got {dp_size}.")
        if not math.isfinite(quadratic_weight) or quadratic_weight < 0.0:
            raise ValueError(f"RankBalancedSampler requires finite quadratic_weight >= 0, got {quadratic_weight!r}.")
        costs: list[float] = []
        for idx, length in enumerate(lengths):
            if length < 0:
                raise ValueError(f"RankBalancedSampler received negative sequence length {length} at index {idx}.")
            seq_len = float(length)
            costs.append(seq_len + quadratic_weight * seq_len * seq_len)

        self._costs = costs
        self._batch_size = int(batch_size)
        self._dp_size = int(dp_size)
        self._seed = int(seed)
        self._quadratic_weight = float(quadratic_weight)
        self._epoch = 0

    @property
    def dp_size(self) -> int:
        return self._dp_size

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def epoch(self) -> int:
        return self._epoch

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self._costs)

    def __iter__(self) -> Iterator[int]:
        num_samples = len(self._costs)
        if num_samples == 0:
            return iter(())

        generator = torch.Generator()
        generator.manual_seed(self._seed + self._epoch)
        perm = torch.randperm(num_samples, generator=generator).tolist()

        if self._dp_size == 1:
            return iter(perm)

        step_size = self._dp_size * self._batch_size
        full_end = (num_samples // step_size) * step_size
        ordered: list[int] = []
        ordered_extend = ordered.extend
        for step_index, start in enumerate(range(0, full_end, step_size)):
            bins = partition_step_indices(
                perm[start : start + step_size],
                self._costs,
                self._dp_size,
                step_index=step_index,
            )
            for rank_bin in bins:
                ordered_extend(rank_bin)
        if full_end < num_samples:
            ordered_extend(perm[full_end:])
        return iter(ordered)
