"""Weight-space merges of same-architecture checkpoints (linear, slerp, task arithmetic, TIES), streamed one
tensor at a time into a sharded safetensors checkpoint behind the key-coverage, knob and in-place gates."""

from __future__ import annotations

import contextlib
import keyword
import logging
import math
import os
import re
import shutil
from collections.abc import Callable, Collection
from typing import NamedTuple

import torch
from safetensors import safe_open
from transformers import AutoConfig

from halo.checkpoint.atomic import save_safetensors_file
from halo.checkpoint.config_export import finalize_exported_config
from halo.checkpoint.format import (
    DECISION_CONFIG_FILE,
    DECISION_READOUT_FILE,
    DEFAULT_MAX_SHARD_SIZE,
    SAFETENSORS_METADATA,
)
from halo.checkpoint.reading import header_nbytes, header_numel, iter_checkpoint_shard_entries
from halo.checkpoint.tools.offline_export import (
    copy_checkpoint_aux_files,
    preflight_resource_warning,
    reject_in_place_conversion,
)
from halo.checkpoint.writing import StreamingShardWriter, is_tie_reconcile_key
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.model_preparation import declared_load_ignores
from halo.models.decision.readout import read_decision_config, write_decision_config
from halo.models.introspection.config_access import TIE_WORD_EMBEDDINGS_FLAG, config_sources
from halo.models.moe.balancing import is_balancing_state_key
from halo.models.mtp.spec import tail_load_patterns

logger = logging.getLogger(__name__)

_SLERP_DOT_THRESHOLD = 0.9995  # above this the vectors are ~colinear → lerp (slerp is unstable)
_DECISION_COMPAT_KEYS = ("mode", "num_options", "bias", "bidirectional_attention", "attention_mode", "codes")
_DECISION_LM_HEAD_KEYS: tuple[str, ...] = (
    "lm_head.weight",
    "language_model.lm_head.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
)
_DECISION_EXCUSED_HEAD_KEYS: frozenset[str] = frozenset({"lm_head.weight", "language_model.lm_head.weight"})
_DECISION_EXCUSED_MEDIA_ROOTS: frozenset[str] = frozenset(
    {
        "vision_tower",
        "embed_vision",
        "multi_modal_projector",
        "mm_projector",
        "visual",
        "audio_tower",
        "embed_audio",
    }
)

# Outside these ranges the ops merge something else without raising: a density outside (0, 1] keeps every delta, a t
# outside [0, 1] extrapolates past both models, and a non-finite value writes non-finite weights.
KNOB_DOMAINS: dict[str, tuple[Callable[[float], bool], str]] = {
    "t": (lambda value: 0.0 <= value <= 1.0, "in [0, 1]"),
    "density": (lambda value: 0.0 < value <= 1.0, "in (0, 1]"),
    "lambda": (math.isfinite, "finite"),
}
# Per-key tensor arguments the caller controls through a CLI knob rather than a value.
_KNOB_BY_TENSOR_ARG = {"weights": "models:weight", "base": "base_model"}


def _parse_model_spec(spec: str) -> tuple[str, float | None]:
    """``path`` or ``path:weight`` → (path, weight), ``None`` when no weight was given so the knob gate can tell an
    explicit ``:1.0``. Splits on the last colon; a suffix that is not a float is part of the path."""
    if ":" in spec:
        head, _, tail = spec.rpartition(":")
        try:
            return head, float(tail)
        except ValueError:
            return spec, None
    return spec, None


class _TensorReader:
    """Lazy per-key tensor reader over a checkpoint's safetensors, caching open file handles."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        # Keys come from the shards themselves, so a checkpoint whose index drifted still merges the tensors there.
        self.weight_map = {key: shard for shard, _reader, key in iter_checkpoint_shard_entries(model_dir)}
        self._handles: dict[str, object] = {}

    def keys(self) -> set[str]:
        return set(self.weight_map)

    def remap_keys(self, alias_to_raw: dict[str, str]) -> None:
        """Expose raw shard keys under canonical reference names (e.g. ``model.layers.*`` → ``layers.*``)."""
        self.weight_map = {alias: self.weight_map[raw] for alias, raw in alias_to_raw.items()}
        self._raw_by_alias = dict(alias_to_raw)

    def _raw(self, key: str) -> str:
        return getattr(self, "_raw_by_alias", {}).get(key, key)

    def get(self, key: str) -> torch.Tensor:
        return self._handle(key).get_tensor(self._raw(key))

    def nbytes(self, key: str) -> int:
        return header_nbytes(self._handle(key).get_slice(self._raw(key)))

    def numel(self, key: str) -> int:
        return header_numel(self._handle(key).get_slice(self._raw(key)))

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(self._handle(key).get_slice(self._raw(key)).get_shape())

    def _handle(self, key: str):
        path = self.weight_map[key]
        handle = self._handles.get(path)
        if handle is None:
            handle = safe_open(path, framework="pt", device="cpu")
            self._handles[path] = handle
        return handle


def _reference_keys(readers: list[_TensorReader], base_reader: _TensorReader | None) -> list[str]:
    """The key set to merge over: the base's for ``task_arithmetic``/``ties``, since model[0]'s would silently drop a
    parameter it lacks (an untied ``lm_head.weight``); model[0]'s otherwise."""
    return sorted((base_reader if base_reader is not None else readers[0]).keys())


def _tied_head_key(reference: list[str], base_only: set[str], readers: list[_TensorReader], config) -> set[str]:
    """The tied half of the base's head/embedding pair when the merged models rebuild it, else nothing. That head is
    the merged embedding again, provided every merged model stores the other half and the shipped config ties the pair
    at both of its levels (a text-only class reads the text sub-config's flag, a multimodal wrapper its own)."""
    pair = [key for key in reference if is_tie_reconcile_key(key)]
    tied_away = [key for key in pair if key in base_only]
    kept = [key for key in pair if all(key in reader.weight_map for reader in readers)]
    if len(pair) != 2 or len(tied_away) != 1 or len(kept) != 1:
        return set()
    if not all(getattr(level, TIE_WORD_EMBEDDINGS_FLAG, False) for level in config_sources(config)):
        return set()
    return set(tied_away)


def _excused_base_keys(
    reference: list[str], readers: list[_TensorReader], config_source: str, *, trust_remote_code: bool
) -> set[str]:
    """Base keys no merged model stores and the shipped model never reads from a checkpoint: the tied head, and keys
    the class drops at load (``_keys_to_ignore_on_load_unexpected``: Qwen3.5/3.6's ``mtp.*``, GLM-4.7-Flash's
    ``model.layers.47.*``). Judged against the config the merge ships; the merge leaves them out too."""
    base_only = {key for key in reference if not any(key in reader.weight_map for reader in readers)}
    if not base_only:
        return set()
    config = AutoConfig.from_pretrained(config_source, trust_remote_code=trust_remote_code)
    # The text class's tail too, as Nemotron-H's composite names none: not its other drops, a vision tower the composite reads.
    patterns = (*declared_load_ignores(config), *tail_load_patterns(declared_load_ignores(config.get_text_config())))
    # Matched as transformers matches them: searched anywhere in the key.
    load_ignored = {key for key in base_only if any(re.search(pattern, key) for pattern in patterns)}
    return load_ignored | _tied_head_key(reference, base_only, readers, config)


def _check_key_coverage(reference: set[str], contributors: list[_TensorReader], excused: set[str]) -> None:
    """Refuse a contributor not matching the merge's reference before any output exists: a key it lacks has nothing to
    merge, one beyond the reference would be silently dropped, and a shape differing between contributors has no
    merge."""
    for reader in contributors:
        missing = sorted(reference - reader.keys())
        extra = sorted(reader.keys() - reference - excused)
        if missing or extra:
            raise ValueError(
                f"{reader.model_dir} does not carry the merge's reference key set (the base's under "
                f"task_arithmetic/ties, else the first model's): it lacks {len(missing)} tensor(s) "
                f"{missing[:5]}, which have nothing to merge from it, and carries {len(extra)} more "
                f"{extra[:5]}, which the merged checkpoint would silently drop. A head saved untied "
                f"(lm_head.weight present) in one model and tied in another differs this way; a base "
                f"may store more than its fine-tunes only where the shipped config ties that head or "
                f"its model class drops the keys at load (_keys_to_ignore_on_load_unexpected). Merge "
                f"checkpoints of one parameter layout."
            )
    for key in sorted(reference):
        shapes = {reader.model_dir: reader.shape(key) for reader in contributors}
        if len(set(shapes.values())) > 1:
            raise ValueError(f"shape mismatch for {key!r} across the merged checkpoints: {shapes}")


# The merge ops compute in float32; the caller casts the result.


def _merge_linear(tensors: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    # A weighted average, as a raw sum (default weights 1.0) would scale every tensor by the model count silently.
    total = sum(weights)
    if total == 0:
        raise ValueError("linear merge weights sum to zero")
    out = torch.zeros_like(tensors[0], dtype=torch.float32)
    for t, w in zip(tensors, weights, strict=True):
        out += (w / total) * t.float()
    return out


def _merge_slerp(t0: torch.Tensor, t1: torch.Tensor, t: float) -> torch.Tensor:
    """Per-tensor spherical interpolation, the cosine taken on magnitude-normalized copies: a neutralized GptOss sink's
    ``dtype.min`` squared overflows fp32, so a raw norm reads ``inf`` and the arc sums to ``-inf`` from finite
    input."""
    v0 = t0.float().flatten()
    v1 = t1.float().flatten()
    scale = torch.maximum(v0.abs().max(), v1.abs().max())
    if scale == 0:
        return torch.lerp(t0.float(), t1.float(), t)
    v0, v1 = v0 / scale, v1 / scale
    n0, n1 = v0.norm(), v1.norm()
    if n0 == 0 or n1 == 0:
        return torch.lerp(t0.float(), t1.float(), t)
    dot = torch.dot(v0 / n0, v1 / n1).clamp(-1.0, 1.0)
    if dot.abs() > _SLERP_DOT_THRESHOLD:
        return torch.lerp(t0.float(), t1.float(), t)
    theta0 = torch.acos(dot)
    sin0 = torch.sin(theta0)
    s0 = torch.sin((1.0 - t) * theta0) / sin0
    s1 = torch.sin(t * theta0) / sin0
    return ((s0 * v0 + s1 * v1) * scale).reshape(t0.shape)


def _merge_task_arithmetic(base: torch.Tensor, tensors: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    out = base.float().clone()
    for t, w in zip(tensors, weights, strict=True):
        out += w * (t.float() - base.float())
    return out


def _merge_ties(
    base: torch.Tensor,
    tensors: list[torch.Tensor],
    weights: list[float],
    density: float,
    lambda_: float,
) -> torch.Tensor:
    """TIES: trim each task vector to its top-``density`` magnitudes, elect a per-element sign, then
    average the sign-agreeing (weighted) deltas and add ``lambda_`` × that onto the base."""
    base_f = base.float()
    deltas = []
    for t, w in zip(tensors, weights, strict=True):
        delta = (t.float() - base_f) * w
        if 0.0 < density < 1.0 and delta.numel() > 0:
            k = max(1, round(density * delta.numel()))
            thresh = delta.abs().flatten().kthvalue(delta.numel() - k + 1).values
            delta = torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))
        deltas.append(delta)
    stacked = torch.stack(deltas, dim=0)
    elected_sign = torch.sign(stacked.sum(dim=0))
    agree = (torch.sign(stacked) == elected_sign) & (elected_sign != 0)
    weighted = stacked * agree
    count = agree.sum(dim=0).clamp(min=1)
    merged_delta = weighted.sum(dim=0) / count
    return base_f + lambda_ * merged_delta


class _MergeMethod(NamedTuple):
    """One merge method's contract: the op, the per-key tensors it takes, its scalar CLI knobs with defaults, and its
    RAM preflight working set (peak float32 copies of one tensor beside its inputs, by model count)."""

    op: Callable[..., torch.Tensor]
    tensor_args: tuple[str, ...]
    knobs: dict[str, float]
    fp32_copies: Callable[[int], float]


# fp32_copies: the allocator's peak with bf16 inputs (every ``.float()`` copies), as test_merge_models pins it.
MERGE_METHODS: dict[str, _MergeMethod] = {
    "linear": _MergeMethod(_merge_linear, ("tensors", "weights"), {}, lambda n_models: 3),
    "slerp": _MergeMethod(_merge_slerp, ("t0", "t1"), {"t": 0.5}, lambda n_models: 5),
    "task_arithmetic": _MergeMethod(_merge_task_arithmetic, ("base", "tensors", "weights"), {}, lambda n_models: 4),
    "ties": _MergeMethod(
        _merge_ties,
        ("base", "tensors", "weights"),
        {"density": 0.6, "lambda": 1.0},
        lambda n_models: 5.25 * n_models + 5,
    ),
}
# Effective values for consumed knobs the caller left unset (None = unset, so explicitness shows).
KNOB_DEFAULTS: dict[str, float] = {knob: default for m in MERGE_METHODS.values() for knob, default in m.knobs.items()}


def knob_dest(knob: str) -> str:
    """``lambda`` → ``lambda_`` (PEP 8's escape)."""
    return f"{knob}_" if keyword.iskeyword(knob) else knob


def _method_knobs(method: str) -> frozenset[str]:
    """Every knob ``method`` actually reads, scalar and tensor-valued alike."""
    spec = MERGE_METHODS[method]
    tensor_knobs = {_KNOB_BY_TENSOR_ARG[name] for name in spec.tensor_args if name in _KNOB_BY_TENSOR_ARG}
    return frozenset(tensor_knobs | set(spec.knobs))


def _check_method_knobs(method: str, explicit: set[str]) -> None:
    """Refuse any explicit knob the method never reads, which would merge something other than what was asked."""
    knobs = _method_knobs(method)
    ignored = sorted(explicit - knobs)
    if ignored:
        raise ValueError(
            f"--method {method} does not use {', '.join(ignored)} — it reads only "
            f"{', '.join(sorted(knobs))}. Drop the knob(s) or pick the method "
            f"that consumes them; ignoring them would merge something other than what was asked."
        )


def _check_knob_domains(method: str, values: dict[str, float]) -> None:
    for knob in MERGE_METHODS[method].knobs:
        accepts, domain = KNOB_DOMAINS[knob]
        if not accepts(values[knob]):
            raise ValueError(f"--{knob} must be {domain} for --method {method}, got {values[knob]}")


def _validated_request(
    model_specs: list[str],
    method: str,
    base_model: str | None,
    knobs: dict[str, float] | None,
    tokenizer_source: str | None,
) -> tuple[list[str], list[float], dict[str, float]]:
    """``(model paths, their weights, every knob's value)``, refused before any I/O when a knob is unknown, unread by
    ``method`` or out of its domain, or when the sources do not fit it."""
    parsed = [_parse_model_spec(s) for s in model_specs]
    paths = [p for p, _ in parsed]
    given_weights = [w for _, w in parsed]

    given_knobs = {name: value for name, value in (knobs or {}).items() if value is not None}
    unknown = sorted(set(given_knobs) - set(KNOB_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown merge knob(s) {unknown}; the merge ops declare {sorted(KNOB_DEFAULTS)}")
    explicit = set(given_knobs) | ({"base_model"} if base_model is not None else set())
    if any(w is not None for w in given_weights):
        explicit.add("models:weight")
    _check_method_knobs(method, explicit)
    weights = [1.0 if w is None else w for w in given_weights]
    if not all(math.isfinite(w) for w in weights):
        raise ValueError(f"--models weights must be finite, got {weights}")
    knob_values = {**KNOB_DEFAULTS, **given_knobs}
    _check_knob_domains(method, knob_values)

    if method == "slerp" and len(paths) != 2:
        raise ValueError(f"slerp merges exactly two models, got {len(paths)}")
    if method in ("task_arithmetic", "ties") and not base_model:
        raise ValueError(f"{method} requires --base_model (the model the task vectors are relative to)")
    if len(paths) < 2 and method != "slerp":
        raise ValueError("need at least two --models to merge")
    # A Hub repo here would run a third-party repo's config code under --trust_remote_code's local default.
    if tokenizer_source is not None and not os.path.isdir(tokenizer_source):
        raise ValueError(
            f"--tokenizer_source {tokenizer_source!r} is not a local directory. Download the repo first "
            f"(hf download {tokenizer_source} --exclude '*.safetensors' --local-dir <dir>) and "
            f"point --tokenizer_source at that directory."
        )
    return paths, weights, knob_values


def _merge_single_tensor(
    key: str,
    tensors: list[torch.Tensor],
    base_tensor: torch.Tensor | None,
    method: str,
    weights: list[float],
    knob_values: dict[str, float],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Merge one key's tensors through ``method``'s fp32 op, passing identical non-floating-point tensors through."""
    # Integer/bool entries are structure (DeepSeek-V4's int64 tid2eid, expert-count buffers), and averaging them
    # into bf16 would corrupt the model, so they pass through when they agree.
    if not tensors[0].is_floating_point():
        if any(not torch.equal(t, tensors[0]) for t in tensors[1:]):
            raise ValueError(
                f"{key!r} is a non-floating-point tensor ({tensors[0].dtype}) that differs "
                f"between the models — it encodes structure (e.g. a routing table), and there is "
                f"no meaningful average. Merge models that share it."
            )
        return tensors[0]

    spec = MERGE_METHODS[method]
    op_knobs = {knob_dest(knob): knob_values[knob] for knob in spec.knobs}
    per_key: dict[str, object] = {"tensors": tensors, "t0": tensors[0], "t1": tensors[-1], "weights": weights}
    if base_tensor is not None:
        per_key["base"] = base_tensor
    out = spec.op(**{name: per_key[name] for name in spec.tensor_args}, **op_knobs)
    # Balancing tensors keep their trained dtype; casting the fp32 biases to --dtype quantizes the routing.
    return out.to(tensors[0].dtype if is_balancing_state_key(key) else out_dtype)


def _stream_merged_tensors(
    ref_keys: list[str],
    readers: list[_TensorReader],
    base_reader: _TensorReader | None,
    method: str,
    weights: list[float],
    knob_values: dict[str, float],
    out_dtype: torch.dtype,
    writer: StreamingShardWriter,
    verbose: bool,
) -> None:
    """Merge ``ref_keys`` one at a time through ``method``'s op, so only one key's copies are resident."""
    for i, key in enumerate(ref_keys):
        tensors = [r.get(key) for r in readers]
        base_tensor = base_reader.get(key) if base_reader is not None else None
        merged = _merge_single_tensor(key, tensors, base_tensor, method, weights, knob_values, out_dtype)
        writer.add(key, merged)
        # Left bound, the previous key's copies would sit beside the next key's reads.
        del merged, tensors, base_tensor
        if verbose and (i + 1) % 100 == 0:
            logger.info(f"  merged {i + 1}/{len(ref_keys)} tensors")


def _validate_decision_configs(paths: list[str]) -> None:
    """Verify ``decision_config.json`` structural fields match across all contributors that carry one."""
    configs: list[tuple[str, dict]] = []
    for path in paths:
        payload = read_decision_config(path)
        if payload is not None:
            configs.append((path, payload))
    if len(configs) <= 1:
        return
    ref_path, ref_cfg = configs[0]
    for path, cfg in configs[1:]:
        for key in _DECISION_COMPAT_KEYS:
            if cfg.get(key) != ref_cfg.get(key):
                raise ValueError(
                    f"{DECISION_CONFIG_FILE} field {key!r} differs between {ref_path} ({ref_cfg.get(key)!r}) "
                    f"and {path} ({cfg.get(key)!r}); merge checkpoints sharing one decision readout layout."
                )


def _decision_base_lm_head_key(reader: _TensorReader) -> str | None:
    """Return the LM-head (or tied input embedding) weight key in a CausalLM or composite VLM contributor."""
    for cand in _DECISION_LM_HEAD_KEYS:
        if cand in reader.weight_map:
            return cand
    return None


def _is_excused_decision_causal_key(key: str) -> bool:
    """True for an untied LM head or a composite VLM vision/audio/projector key absent from a DecisionModel."""
    if key in _DECISION_EXCUSED_HEAD_KEYS:
        return True
    return key.removeprefix("model.").partition(".")[0] in _DECISION_EXCUSED_MEDIA_ROOTS


def _map_decision_causal_keys(ref_keys: set[str], raw_keys: set[str]) -> dict[str, str] | None:
    """Map every ``ref_keys`` entry 1-to-1 onto a CausalLM or composite VLM contributor's ``raw_keys``."""
    alias_to_raw: dict[str, str] = {}
    used_raw: set[str] = set()
    for key in ref_keys:
        matched: str | None = None
        for cand in (key, f"model.{key}", f"model.language_model.{key}", f"language_model.{key}"):
            if cand in raw_keys:
                matched = cand
                break
        if matched is None or matched in used_raw:
            return None
        alias_to_raw[key] = matched
        used_raw.add(matched)
    return alias_to_raw


def _align_decision_causal_contributors(
    paths: list[str],
    readers: list[_TensorReader],
    base_reader: _TensorReader | None,
) -> dict[str, str]:
    """When merging a ``linear_readout`` DecisionModel (``layers.*`` or ``language_model.*`` + ``readout.safetensors``)
    with a pretrained CausalLM or composite VLM checkpoint (``model.layers.*`` / ``model.language_model.*`` + head or
    tied embeddings), remap the base's backbone keys 1-to-1 to the DecisionModel's layout and return
    ``{model_dir: lm_head_key}`` for joint readout projection."""
    if not os.path.isfile(os.path.join(paths[0], DECISION_READOUT_FILE)):
        return {}
    ref_keys = readers[0].keys()
    causal_lm_keys: dict[str, str] = {}
    targets: list[tuple[str, _TensorReader]] = [
        (p, r)
        for p, r in zip(paths[1:], readers[1:], strict=True)
        if not os.path.isfile(os.path.join(p, DECISION_READOUT_FILE))
    ]
    if base_reader is not None and not os.path.isfile(os.path.join(base_reader.model_dir, DECISION_READOUT_FILE)):
        targets.append((base_reader.model_dir, base_reader))
    for model_dir, reader in targets:
        # A directory with decision_config.json (minus readout.safetensors) is a DecisionModel backbone, not a CausalLM.
        if os.path.isfile(os.path.join(model_dir, DECISION_CONFIG_FILE)):
            continue
        raw_keys = reader.keys()
        lm_key = _decision_base_lm_head_key(reader)
        if lm_key is None:
            continue
        alias_to_raw = _map_decision_causal_keys(ref_keys, raw_keys)
        if alias_to_raw is None:
            continue
        unmapped = raw_keys - set(alias_to_raw.values())
        unexpected = sorted(key for key in unmapped if not _is_excused_decision_causal_key(key))
        if unexpected:
            raise ValueError(
                f"{model_dir} carries {len(unexpected)} unexpected tensor(s) {unexpected[:5]} beyond the aligned "
                f"DecisionModel backbone, LM head and composite media towers; refusing to silently drop them."
            )
        causal_lm_keys[model_dir] = lm_key
        # Keep the raw lm_head key accessible for readout projection before remapping backbone keys.
        reader._decision_lm_head_shard = reader.weight_map[lm_key]
        reader._decision_lm_head_key = lm_key
        reader.remap_keys(alias_to_raw)
    return causal_lm_keys


def _plan_decision_readout_sidecar(
    paths: list[str],
    readers: list[_TensorReader],
    base_model: str | None,
    base_reader: _TensorReader | None,
    *,
    method: str,
    weights: list[float],
    causal_lm_keys: dict[str, str] | None = None,
    preserve_readout_norm: bool = False,
) -> tuple[str, ...]:
    """Verify ``readout.safetensors`` presence, key sets, shapes and metadata compatibility before writing."""
    _validate_decision_configs(paths)
    causal_dirs = set(causal_lm_keys or ())
    present = [p for p in paths if os.path.isfile(os.path.join(p, DECISION_READOUT_FILE))]
    if not present:
        if preserve_readout_norm:
            raise ValueError("--preserve_readout_norm requires DecisionModel checkpoints with readout.safetensors.")
        return ()
    missing = [p for p in paths if p not in present and p not in causal_dirs]
    if missing:
        raise ValueError(
            f"Only {len(present)}/{len(paths)} merged checkpoints contain {DECISION_READOUT_FILE} "
            f"(missing in {missing}). Merge checkpoints that share the same decision readout layout, or pass a "
            f"same-architecture CausalLM base checkpoint for joint lm_head readout interpolation."
        )
    if causal_dirs:
        ref_cfg = read_decision_config(paths[0]) or {}
        token_ids = [int(t) for t in (ref_cfg.get("token_ids") or ref_cfg.get("option_token_ids") or [])]
        if not token_ids:
            raise ValueError(
                f"Joint readout merge with CausalLM checkpoint(s) {sorted(causal_dirs)} requires 'token_ids' in "
                f"{os.path.join(paths[0], DECISION_CONFIG_FILE)}."
            )
        with safe_open(os.path.join(paths[0], DECISION_READOUT_FILE), framework="pt", device="cpu") as fh0:
            ref_shape = tuple(fh0.get_slice("weight").get_shape())
        reader_by_dir = dict(zip(paths, readers, strict=True))
        if base_model and base_reader is not None:
            reader_by_dir[base_model] = base_reader
        for cdir in sorted(causal_dirs):
            creader = reader_by_dir[cdir]
            with safe_open(creader._decision_lm_head_shard, framework="pt", device="cpu") as cfh:
                lm_shape = tuple(cfh.get_slice(creader._decision_lm_head_key).get_shape())
            if len(lm_shape) != 2 or lm_shape[1] != ref_shape[1]:
                raise ValueError(
                    f"CausalLM head {creader._decision_lm_head_key!r} shape {lm_shape} in {cdir} is incompatible "
                    f"with readout weight shape {ref_shape}."
                )
            if any(tid < 0 or tid >= lm_shape[0] for tid in token_ids[: ref_shape[0]]):
                raise ValueError(
                    f"token_ids in {os.path.join(paths[0], DECISION_CONFIG_FILE)} exceed vocab size {lm_shape[0]} "
                    f"in {cdir}."
                )
    base_has_sidecar = bool(base_model and os.path.isfile(os.path.join(base_model, DECISION_READOUT_FILE)))
    base_is_causal = bool(base_model and base_model in causal_dirs)
    if base_model is not None and not base_has_sidecar and not base_is_causal and sum(weights) == 0.0:
        raise ValueError(
            f"{base_model} has no {DECISION_READOUT_FILE}, so {DECISION_READOUT_FILE} falls back to linear averaging "
            f"across contributors, which requires non-zero weight sum (got weights={weights} under method={method!r})."
        )
    contributors = [*present, *([base_model] if base_has_sidecar and base_model is not None else [])]
    ref_keys: set[str] | None = None
    shapes_by_key: dict[str, dict[str, tuple[int, ...]]] = {}
    for model_dir in contributors:
        sidecar_path = os.path.join(model_dir, DECISION_READOUT_FILE)
        with safe_open(sidecar_path, framework="pt", device="cpu") as fh:
            keys = set(fh.keys())
            if ref_keys is None:
                ref_keys = keys
            elif keys != ref_keys:
                raise ValueError(
                    f"{sidecar_path} key set {sorted(keys)} differs from "
                    f"{os.path.join(contributors[0], DECISION_READOUT_FILE)} key set {sorted(ref_keys)}."
                )
            for key in keys:
                shapes_by_key.setdefault(key, {})[model_dir] = tuple(fh.get_slice(key).get_shape())
    for key, shapes in sorted(shapes_by_key.items()):
        if len(set(shapes.values())) > 1:
            raise ValueError(
                f"shape mismatch for {DECISION_READOUT_FILE} tensor {key!r} across merged checkpoints: {shapes}"
            )
    if (
        base_is_causal
        and not base_has_sidecar
        and ref_keys is not None
        and "base" in MERGE_METHODS[method].tensor_args
    ):
        unsupported = sorted(ref_keys - {"weight", "bias"})
        if unsupported:
            raise ValueError(
                f"Cannot merge {DECISION_READOUT_FILE} tensor(s) {unsupported} under method={method!r}: "
                f"CausalLM/VLM base_model {base_model!r} only projects 'weight' and zero-initialized 'bias'."
            )
    return (DECISION_READOUT_FILE,)


def _project_causal_lm_head_to_readout(
    reader: _TensorReader,
    ref_weight: torch.Tensor,
    token_ids: list[int],
) -> torch.Tensor:
    """Slice ``lm_head.weight[token_ids]`` from a CausalLM contributor into the ``DecisionReadoutHead`` weight layout."""
    shard_path = reader._decision_lm_head_shard
    lm_key = reader._decision_lm_head_key
    with safe_open(shard_path, framework="pt", device="cpu") as fh:
        lm_w = fh.get_tensor(lm_key)
    n_init = min(len(token_ids), ref_weight.shape[0])
    if lm_w.ndim != 2 or lm_w.shape[1] != ref_weight.shape[1]:
        raise ValueError(
            f"CausalLM head {lm_key!r} shape {tuple(lm_w.shape)} in {reader.model_dir} is incompatible with "
            f"readout weight shape {tuple(ref_weight.shape)}."
        )
    idx = torch.tensor(token_ids[:n_init], dtype=torch.long)
    out = ref_weight.float().clone()
    out[:n_init] = lm_w.index_select(0, idx).float()
    return out.to(ref_weight.dtype)


def _merge_decision_readout_sidecar(
    paths: list[str],
    readers: list[_TensorReader],
    base_model: str | None,
    base_reader: _TensorReader | None,
    output_dir: str,
    method: str,
    weights: list[float],
    knob_values: dict[str, float],
    verbose: bool,
    *,
    causal_lm_keys: dict[str, str] | None = None,
    preserve_readout_norm: bool = False,
) -> None:
    """Merge ``readout.safetensors`` across ``paths`` (projecting ``lm_head[token_ids]`` for CausalLM base
    contributors), preserving each tensor's native stored dtype and optionally restoring per-row L2 norms."""
    causal_dirs = set(causal_lm_keys or ())
    ref_cfg = read_decision_config(paths[0]) or {}
    token_ids = [int(t) for t in (ref_cfg.get("token_ids") or ref_cfg.get("option_token_ids") or [])]

    base_path = os.path.join(base_model, DECISION_READOUT_FILE) if base_model else ""
    has_base_sidecar = bool(base_path and os.path.isfile(base_path))
    has_base_causal = bool(base_model and base_model in causal_dirs and base_reader is not None)
    if base_model is not None and not has_base_sidecar and not has_base_causal:
        sidecar_method = "linear"
        logger.info(
            f"{base_model} has no {DECISION_READOUT_FILE}; linearly averaging {DECISION_READOUT_FILE} "
            f"across {len(paths)} merged checkpoints."
        )
    else:
        sidecar_method = method

    merged: dict[str, torch.Tensor] = {}
    with contextlib.ExitStack() as stack:
        handles = [
            (
                stack.enter_context(safe_open(os.path.join(p, DECISION_READOUT_FILE), framework="pt", device="cpu"))
                if os.path.isfile(os.path.join(p, DECISION_READOUT_FILE))
                else None
            )
            for p in paths
        ]
        base_handle = (
            stack.enter_context(safe_open(base_path, framework="pt", device="cpu")) if has_base_sidecar else None
        )
        assert handles[0] is not None
        for key in sorted(handles[0].keys()):
            ref_tensor = handles[0].get_tensor(key)
            tensors: list[torch.Tensor] = []
            for p, reader, handle in zip(paths, readers, handles, strict=True):
                if handle is not None:
                    tensors.append(handle.get_tensor(key))
                elif key == "weight" and p in causal_dirs:
                    tensors.append(_project_causal_lm_head_to_readout(reader, ref_tensor, token_ids))
                elif key == "bias" and p in causal_dirs:
                    tensors.append(torch.zeros_like(ref_tensor))
                else:
                    tensors.append(ref_tensor)
            if base_handle is not None:
                base_tensor = base_handle.get_tensor(key)
            elif has_base_causal and base_reader is not None and key == "weight":
                base_tensor = _project_causal_lm_head_to_readout(base_reader, ref_tensor, token_ids)
            elif has_base_causal and base_reader is not None and key == "bias":
                base_tensor = torch.zeros_like(ref_tensor)
            else:
                base_tensor = None
            if base_tensor is None and "base" in MERGE_METHODS[sidecar_method].tensor_args:
                raise ValueError(
                    f"Cannot merge {DECISION_READOUT_FILE} tensor {key!r} under method={sidecar_method!r}: "
                    f"base_model {base_model!r} provides no base tensor for {key!r}."
                )
            native_dtype = ref_tensor.dtype
            merged_t = _merge_single_tensor(
                key, tensors, base_tensor, sidecar_method, weights, knob_values, native_dtype
            )
            if preserve_readout_norm and key == "weight" and merged_t.ndim == 2:
                ref_norms = ref_tensor.float().norm(dim=-1, keepdim=True).clamp(min=1e-8)
                cur_norms = merged_t.float().norm(dim=-1, keepdim=True).clamp(min=1e-8)
                merged_t = (merged_t.float() * (ref_norms / cur_norms)).to(native_dtype)
            merged[key] = merged_t.contiguous()

    out_path = os.path.join(output_dir, DECISION_READOUT_FILE)
    save_safetensors_file(merged, out_path, metadata=SAFETENSORS_METADATA)
    if verbose:
        logger.info(
            f"  merged {DECISION_READOUT_FILE} ({len(merged)} tensor(s)) via '{sidecar_method}' "
            f"(preserve_readout_norm={preserve_readout_norm}) → {output_dir}"
        )


def _reset_merged_decision_calibration(output_dir: str) -> None:
    """Reset stale calibration temperature(s) in ``output_dir/decision_config.json`` after a weight merge."""
    payload = read_decision_config(output_dir)
    if payload is None:
        return
    payload["calibration_temperature"] = 1.0
    if "temperature" in payload:
        payload["temperature"] = 1.0
    payload.pop("calibration_temperatures", None)
    config_path = write_decision_config(output_dir, payload)
    logger.info(
        f"Reset calibration_temperature=1.0 (and cleared calibration_temperatures) in {config_path} — "
        "re-calibrate temperature on a held-out split after model soup."
    )


def _copy_aux_files(
    source_dir: str,
    output_dir: str,
    dtype: str,
    verbose: bool,
    *,
    allow_missing_tokenizer: bool,
    trust_remote_code: bool,
    carried: Collection[str] = (),
) -> None:
    """Reproduce ``source_dir``'s non-weight files in ``output_dir``, since re-saving the config would write the
    source's ``auto_map`` with none of the modules it names. The config's ``dtype`` is then set to the merged dtype and
    the card tagged."""
    # No resume state: it describes a single training run, so one input's would seed a resume with state the merged
    # weights never trained under.
    copy_checkpoint_aux_files(source_dir, output_dir, include_resume_sidecars=False, carried=carried)
    if not any(name.startswith(("tokenizer", "vocab", "spiece", "merges")) for name in os.listdir(output_dir)):
        # A merged artifact with no usable tokenizer would fail at the next pipeline stage's load instead.
        if not allow_missing_tokenizer:
            raise RuntimeError(
                f"{source_dir} shipped no tokenizer files, so the merged checkpoint in {output_dir} "
                f"has none and every from_pretrained-based consumer will fail to build a tokenizer. "
                f"The merged weights are already written — re-run with --tokenizer_source pointing at "
                f"a local directory that carries the tokenizer (it is copied verbatim), or pass "
                f"--allow_missing_tokenizer if a tokenizer-less artifact is genuinely what you want."
            )
        logger.warning(f"{source_dir} shipped no tokenizer files (--allow_missing_tokenizer).")
    if verbose:
        logger.info(f"  copied config/tokenizer/processor files from {source_dir}")

    # The canonical torch name: `--dtype bf16` is accepted but `torch.bf16` would break every from_pretrained.
    config = AutoConfig.from_pretrained(output_dir, trust_remote_code=trust_remote_code)
    config.dtype = str(DTYPE_BY_NAME[dtype]).removeprefix("torch.")
    config.save_pretrained(output_dir)
    # The merge tools and pinned servers read a family-less vendor config (Bailing/Ling) and a source-schema family
    # (Step-3.7) through these rewrites alone.
    finalize_exported_config(config, output_dir, source=source_dir)


def merge_models(
    model_specs: list[str],
    output_dir: str,
    method: str,
    base_model: str | None = None,
    dtype: str = "bfloat16",
    knobs: dict[str, float] | None = None,
    tokenizer_source: str | None = None,
    max_shard_size: str = DEFAULT_MAX_SHARD_SIZE,
    allow_missing_tokenizer: bool = False,
    trust_remote_code: bool = True,
    preserve_readout_norm: bool = False,
    verbose: bool = True,
) -> None:
    """Merge ``model_specs`` into ``output_dir``; a knob the chosen method does not read is refused."""
    paths, weights, knob_values = _validated_request(model_specs, method, base_model, knobs, tokenizer_source)

    # Writing the result into a source directory would delete the source shards it does not overwrite.
    for source in [*paths, base_model, tokenizer_source]:
        if source and os.path.isdir(source):
            reject_in_place_conversion(source, output_dir)
    readers = [_TensorReader(p) for p in paths]
    base_reader = _TensorReader(base_model) if base_model else None
    causal_lm_keys = _align_decision_causal_contributors(paths, readers, base_reader)
    contributors = [*readers, *([base_reader] if base_reader is not None else [])]

    # Minus the base keys the shipped model rebuilds or drops at load; every contributor must provide exactly these.
    aux_source = (
        tokenizer_source or (paths[0] if (base_model and base_model in causal_lm_keys) else base_model) or paths[0]
    )
    ref_keys = _reference_keys(readers, base_reader)
    excused = _excused_base_keys(ref_keys, readers, aux_source, trust_remote_code=trust_remote_code)
    ref_keys = [key for key in ref_keys if key not in excused]
    _check_key_coverage(set(ref_keys), contributors, excused)
    merged_sidecars = _plan_decision_readout_sidecar(
        paths,
        readers,
        base_model,
        base_reader,
        method=method,
        weights=weights,
        causal_lm_keys=causal_lm_keys,
        preserve_readout_norm=preserve_readout_norm,
    )

    # Created past the last input gate, so a refused merge leaves no directory behind.
    os.makedirs(output_dir, exist_ok=True)

    if verbose:
        logger.info(f"Merging {len(paths)} models via '{method}' over {len(ref_keys)} tensors → {output_dir}")

    with StreamingShardWriter(output_dir, max_shard_size, enabled=True) as writer:
        # Peak RAM is the costliest key (every contributor's stored copy plus the method's fp32 working set) and the
        # writer's staged parts. On disk the artifact is one input's size.
        working_bytes_per_element = MERGE_METHODS[method].fp32_copies(len(readers)) * torch.float32.itemsize
        costliest_key_bytes = max(
            (
                sum(reader.nbytes(key) for reader in contributors)
                + math.ceil(working_bytes_per_element * readers[0].numel(key))
                for key in ref_keys
            ),
            default=0,
        )
        preflight_resource_warning(
            "merge_models",
            output_dir,
            disk_bytes=sum(os.path.getsize(shard) for shard in set(readers[0].weight_map.values())),
            ram_bytes=costliest_key_bytes + writer.max_resident_bytes,
        )

        _stream_merged_tensors(
            ref_keys, readers, base_reader, method, weights, knob_values, DTYPE_BY_NAME[dtype], writer, verbose
        )

        writer.close_as_hf_checkpoint()
    if verbose:
        logger.info(f"  wrote merged weights to {output_dir}")
    _copy_aux_files(
        aux_source,
        output_dir,
        dtype,
        verbose,
        allow_missing_tokenizer=allow_missing_tokenizer,
        trust_remote_code=trust_remote_code,
        carried=merged_sidecars,
    )
    src_meta = os.path.join(paths[0], DECISION_CONFIG_FILE)
    if os.path.isfile(src_meta):
        shutil.copy2(src_meta, os.path.join(output_dir, DECISION_CONFIG_FILE))
    if merged_sidecars:
        _merge_decision_readout_sidecar(
            paths,
            readers,
            base_model,
            base_reader,
            output_dir,
            method,
            weights,
            knob_values,
            verbose,
            causal_lm_keys=causal_lm_keys,
            preserve_readout_norm=preserve_readout_norm,
        )
    _reset_merged_decision_calibration(output_dir)
    logger.info(f"✓ Merged model saved to {output_dir}")
