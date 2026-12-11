"""CPU tests for ``RankBalancedSampler``, ``DecisionConfig.balance_rank_loads``, and Gemma 4 DP2 recipe parsing."""

from __future__ import annotations

import random

import pytest
import torch
from accelerate.data_loader import prepare_data_loader
from datasets import Dataset
from torch.utils.data import DataLoader, IterableDataset, Subset
from transformers import LlamaConfig, LlamaModel

from halo.configs.decision import DecisionConfig, DecisionScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.data.collators.decision import DecisionDataCollator
from halo.data.decision_protocol import QUESTION_TYPE_CHOICE
from halo.data.rank_balanced_sampler import (
    DEFAULT_QUADRATIC_COST_WEIGHT,
    RankBalancedSampler,
    extract_sequence_lengths,
    partition_step_indices,
)
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.decision.readout import DecisionModel, DecisionReadoutHead
from halo.trainers.decision.trainer import DecisionTrainer
from halo.trainers.loop.dataloaders import set_sampler_epoch
from tests.common.repo import REPO_ROOT

_SYNTHETIC_LENGTH_BUCKETS: tuple[tuple[float, int, int], ...] = (
    (0.45, 220, 512),
    (0.35, 512, 1150),
    (0.15, 1150, 2200),
    (0.05, 2200, 3840),
)


class _MinimalTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"
    model_input_names = ["input_ids", "attention_mask"]

    def save_pretrained(self, output_dir: str) -> None:
        pass


class _DummyIterableDataset(IterableDataset):
    def __iter__(self):
        yield {"input_ids": [1, 2, 3]}


def _sample_heavy_tailed_lengths(num_rows: int = 1024, *, seed: int = 42) -> list[int]:
    rng = random.Random(seed)
    cumulative: list[tuple[float, int, int]] = []
    acc = 0.0
    for weight, lo, hi in _SYNTHETIC_LENGTH_BUCKETS:
        acc += weight
        cumulative.append((acc, lo, hi))
    lengths: list[int] = []
    for _ in range(num_rows):
        u = rng.random()
        lo, hi = cumulative[-1][1], cumulative[-1][2]
        for bound, b_lo, b_hi in cumulative:
            if u <= bound:
                lo, hi = b_lo, b_hi
                break
        lengths.append(rng.randint(lo, hi))
    return lengths


def _skew_metrics(
    order: list[int], lengths: list[int], *, dp_size: int, batch_size: int
) -> tuple[float, float, float, float]:
    """Return ``(mean_tok_ratio, max_tok_ratio, mean_sq_ratio, max_sq_ratio)`` across full global steps."""
    step_size = dp_size * batch_size
    num_steps = len(order) // step_size
    tok_ratios: list[float] = []
    sq_ratios: list[float] = []
    for step in range(num_steps):
        chunk = order[step * step_size : (step + 1) * step_size]
        bins = [chunk[rank * batch_size : (rank + 1) * batch_size] for rank in range(dp_size)]
        tok_sums = [sum(lengths[idx] for idx in rank_bin) for rank_bin in bins]
        sq_sums = [sum(lengths[idx] ** 2 for idx in rank_bin) for rank_bin in bins]
        tok_ratios.append(max(tok_sums) / min(tok_sums))
        sq_ratios.append(max(sq_sums) / min(sq_sums))
    return (
        sum(tok_ratios) / len(tok_ratios),
        max(tok_ratios),
        sum(sq_ratios) / len(sq_ratios),
        max(sq_ratios),
    )


def _toy_decision_dataset(lengths: list[int]) -> Dataset:
    rows = []
    for idx, seq_len in enumerate(lengths):
        ids = [4 + ((idx + pos) % 50) for pos in range(seq_len)]
        rows.append(
            {
                "input_ids": ids,
                "slot_positions": [seq_len - 1],
                "option_ids": [[0, 1, 2]],
                "question_types": [QUESTION_TYPE_CHOICE],
                "labels": [idx % 3],
            }
        )
    return Dataset.from_list(rows)


def _tiny_decision_model() -> DecisionModel:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        attn_implementation="eager",
    )
    backbone = LlamaModel(cfg)
    readout = DecisionReadoutHead(hidden_size=16, num_options=3, bias=False)
    return DecisionModel(backbone, readout)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
@pytest.mark.parametrize("num_rows", [0, 7, 128, 139])
def test_exact_epoch_coverage_zero_duplicates_or_drops(world_size: int, num_rows: int):
    lengths = _sample_heavy_tailed_lengths(num_rows, seed=7)
    batch_size = 4
    sampler = RankBalancedSampler(lengths, batch_size=batch_size, dp_size=world_size, seed=123)
    assert len(sampler) == num_rows

    order = list(sampler)
    assert len(order) == num_rows
    assert sorted(order) == list(range(num_rows))

    # Global-step membership must match the unbiased IID permutation step-for-step.
    gen = torch.Generator().manual_seed(123)
    iid_perm = torch.randperm(num_rows, generator=gen).tolist()
    step_size = world_size * batch_size
    for start in range(0, (num_rows // step_size) * step_size, step_size):
        assert set(order[start : start + step_size]) == set(iid_perm[start : start + step_size])


def test_deterministic_epoch_shuffling_and_set_epoch():
    lengths = _sample_heavy_tailed_lengths(256, seed=11)
    sampler_a = RankBalancedSampler(lengths, batch_size=16, dp_size=2, seed=42)
    sampler_b = RankBalancedSampler(lengths, batch_size=16, dp_size=2, seed=42)

    epoch0_a = list(sampler_a)
    epoch0_a_repeat = list(sampler_a)
    epoch0_b = list(sampler_b)
    assert epoch0_a == epoch0_a_repeat == epoch0_b

    sampler_a.set_epoch(1)
    sampler_b.set_epoch(1)
    epoch1_a = list(sampler_a)
    epoch1_b = list(sampler_b)
    assert epoch1_a == epoch1_b
    assert epoch1_a != epoch0_a
    assert sorted(epoch1_a) == list(range(len(lengths)))


@pytest.mark.parametrize("world_size,batch_size", [(2, 32), (2, 48), (4, 32), (8, 32)])
def test_cross_rank_token_and_quadratic_skew_drops_below_five_percent(world_size: int, batch_size: int):
    lengths = _sample_heavy_tailed_lengths(1024, seed=42)
    gen = torch.Generator().manual_seed(42)
    random_order = torch.randperm(len(lengths), generator=gen).tolist()

    rand_tok_mean, rand_tok_max, rand_sq_mean, rand_sq_max = _skew_metrics(
        random_order, lengths, dp_size=world_size, batch_size=batch_size
    )
    sampler = RankBalancedSampler(
        lengths,
        batch_size=batch_size,
        dp_size=world_size,
        seed=42,
        quadratic_weight=DEFAULT_QUADRATIC_COST_WEIGHT,
    )
    bal_order = list(sampler)
    bal_tok_mean, bal_tok_max, bal_sq_mean, bal_sq_max = _skew_metrics(
        bal_order, lengths, dp_size=world_size, batch_size=batch_size
    )

    # Random batching exhibits >35% quadratic skew (and >14% linear skew) on this heavy-tailed corpus.
    assert rand_sq_mean > 1.35
    assert rand_sq_max > 1.90
    assert rand_tok_mean > 1.14
    assert rand_tok_max > 1.40

    # Stratified LPT collapses cross-rank imbalance to <5% on both sum(L) and sum(L^2).
    assert bal_tok_mean < 1.02
    assert bal_tok_max < 1.05
    assert bal_sq_mean < 1.05
    assert bal_sq_max < rand_sq_max


def test_accelerate_batch_sampler_shard_and_set_sampler_epoch():
    lengths = _sample_heavy_tailed_lengths(256, seed=9)
    dataset = [{"idx": idx, "length": length} for idx, length in enumerate(lengths)]
    dp_size = 2
    batch_size = 16

    def _collate(rows: list[dict[str, int]]) -> dict[str, list[int]]:
        return {"idx": [r["idx"] for r in rows], "length": [r["length"] for r in rows]}

    rank_loaders = []
    for rank in range(dp_size):
        sampler = RankBalancedSampler(lengths, batch_size=batch_size, dp_size=dp_size, seed=77)
        raw_loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=_collate, drop_last=False)
        prepared = prepare_data_loader(
            raw_loader,
            device=torch.device("cpu"),
            num_processes=dp_size,
            process_index=rank,
            split_batches=False,
            put_on_device=False,
            even_batches=True,
        )
        rank_loaders.append(prepared)

    epoch0_rank0 = [batch["idx"] for batch in rank_loaders[0]]
    epoch0_rank1 = [batch["idx"] for batch in rank_loaders[1]]
    assert len(epoch0_rank0) == len(epoch0_rank1) == len(lengths) // (dp_size * batch_size)

    seen: list[int] = []
    for b0, b1 in zip(epoch0_rank0, epoch0_rank1, strict=True):
        assert len(b0) == len(b1) == batch_size
        assert set(b0).isdisjoint(b1)
        tok0 = sum(lengths[i] for i in b0)
        tok1 = sum(lengths[i] for i in b1)
        assert max(tok0, tok1) / min(tok0, tok1) < 1.05
        seen.extend(b0)
        seen.extend(b1)
    assert sorted(seen) == list(range(len(lengths)))

    # set_sampler_epoch traverses BatchSamplerShard -> BatchSampler -> RankBalancedSampler.
    applied = [set_sampler_epoch(loader, 1) for loader in rank_loaders]
    assert all(count >= 1 for count in applied)
    epoch1_rank0 = [batch["idx"] for batch in rank_loaders[0]]
    assert epoch1_rank0 != epoch0_rank0


def test_extract_sequence_lengths_across_dataset_types():
    lengths = [5, 12, 3, 19, 8]
    ds = _toy_decision_dataset(lengths)
    assert extract_sequence_lengths(ds) == lengths

    selected = ds.select([4, 1, 3])
    assert extract_sequence_lengths(selected) == [8, 12, 19]

    split = ds.train_test_split(test_size=2, seed=42)
    for part in split.values():
        assert extract_sequence_lengths(part) == [len(row["input_ids"]) for row in part]

    subset = Subset(ds, [2, 0, 4])
    assert extract_sequence_lengths(subset) == [3, 5, 8]

    plain_list = [{"input_ids": [1] * n} for n in lengths]
    assert extract_sequence_lengths(plain_list) == lengths

    assert extract_sequence_lengths(_DummyIterableDataset()) is None
    assert extract_sequence_lengths(Dataset.from_dict({"text": ["a", "b"]})) is None


def test_fail_loud_validation_rules():
    with pytest.raises(ValueError, match="batch_size"):
        RankBalancedSampler([10, 20], batch_size=0, dp_size=2)
    with pytest.raises(ValueError, match="dp_size"):
        RankBalancedSampler([10, 20], batch_size=2, dp_size=0)
    with pytest.raises(ValueError, match="quadratic_weight"):
        RankBalancedSampler([10, 20], batch_size=2, dp_size=2, quadratic_weight=-1e-4)
    with pytest.raises(ValueError, match="negative sequence length"):
        RankBalancedSampler([10, -1], batch_size=1, dp_size=2)
    with pytest.raises(ValueError, match="divisible by dp_size"):
        partition_step_indices([0, 1, 2], [1.0, 2.0, 3.0], dp_size=2)

    for bad_strategy in ("sequential", "group_by_length", "batch_rebalance"):
        with pytest.raises(ValueError, match="balance_rank_loads"):
            DecisionConfig(output_dir="/tmp/unused", balance_rank_loads=True, train_sampling_strategy=bad_strategy)


def test_decision_trainer_installs_rank_balanced_sampler_and_preserves_gradients(tmp_path):
    lengths = [6, 18, 8, 22, 10, 16, 7, 20]
    ds = _toy_decision_dataset(lengths)
    tokenizer = _MinimalTokenizer()
    args = DecisionConfig(
        output_dir=str(tmp_path),
        per_device_train_batch_size=4,
        balance_rank_loads=True,
        padding_free=False,
        bf16=False,
        use_cpu=True,
        seed=42,
        report_to="none",
        fit_calibration_temperature=False,
    )
    trainer = DecisionTrainer(
        model=_tiny_decision_model(),
        args=args,
        train_dataset=ds,
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(world_size=1, gpus_per_node=1, use_grouped_gemm=False),
    )

    sampler = trainer._get_train_sampler()
    assert isinstance(sampler, RankBalancedSampler)
    assert sampler.batch_size == 4
    assert sampler.dp_size == 1

    # Reject IterableDataset loudly when balance_rank_loads=True.
    with pytest.raises(ValueError, match="balance_rank_loads=True requires a map-style"):
        trainer._get_train_sampler(_DummyIterableDataset())

    # Exact gradient equivalence: averaging gradients across 2 balanced equal-size microbatches equals
    # averaging gradients across 2 random equal-size microbatches of the exact same global batch.
    collator = DecisionDataCollator(tokenizer, pad_to_multiple_of=None, padding_free=False)
    torch.manual_seed(0)
    base_state = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}

    def _avg_grads(rank0_idx: list[int], rank1_idx: list[int]) -> dict[str, torch.Tensor]:
        trainer.model.load_state_dict(base_state)
        accum: dict[str, torch.Tensor] = {}
        for rank_idx in (rank0_idx, rank1_idx):
            trainer.model.zero_grad(set_to_none=True)
            batch = collator([ds[i] for i in rank_idx])
            loss = trainer.compute_loss(trainer.model, batch)
            loss.backward()
            for name, param in trainer.model.named_parameters():
                if param.grad is not None:
                    accum[name] = accum.get(name, torch.zeros_like(param.grad)) + 0.5 * param.grad.detach()
        return accum

    all_idx = list(range(8))
    costs = [float(length) + DEFAULT_QUADRATIC_COST_WEIGHT * float(length) ** 2 for length in lengths]
    bal_bins = partition_step_indices(all_idx, costs, dp_size=2, step_index=0)
    rand_grads = _avg_grads(all_idx[:4], all_idx[4:])
    bal_grads = _avg_grads(bal_bins[0], bal_bins[1])
    assert set(rand_grads) == set(bal_grads) and len(bal_grads) > 0
    for name in bal_grads:
        assert torch.allclose(rand_grads[name], bal_grads[name], atol=1e-5, rtol=1e-4), f"grad mismatch on {name}"


def test_gemma4_ep2_recipe_yaml_parses_with_zero_noop_keys():
    yaml_path = REPO_ROOT / "examples/decision/gemma4/decision-gemma4-26b-a4b-fullft-ep2.yaml"
    assert yaml_path.is_file()
    parser = HaloArgumentParser((DecisionScriptArguments, DecisionConfig, ModelArguments, ParallelismArguments))
    script_args, decision_cfg, model_args, dist_args = parser.parse_yaml_file(str(yaml_path))

    assert script_args.readout_mode == "linear_readout"
    assert script_args.bidirectional_attention is True
    assert script_args.attention_mode == "noncausal_full_attention"
    assert script_args.shuffle_options is True
    assert decision_cfg.padding_free is True
    assert decision_cfg.balance_rank_loads is True
    assert decision_cfg.loss_type == "hybrid_ce"
    assert decision_cfg.per_device_train_batch_size == 16
    assert decision_cfg.gradient_accumulation_steps == 2
    assert dist_args.expert_parallel_size == 2
    assert dist_args.bf16_optimizer is True
    assert dist_args.fsdp_defer_grad_sync is True
    assert model_args.use_peft is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
