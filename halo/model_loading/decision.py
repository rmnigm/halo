"""Decision checkpoint loading, sidecar resolution and ``lm_head`` readout initialization across ``lm_head`` and
``linear_readout`` modes."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download, is_offline_mode, snapshot_download
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError, RemoteEntryNotFoundError
from peft import PeftConfig, PeftModel
from transformers import AutoModel, PreTrainedTokenizerBase
from transformers.utils import CONFIG_NAME

from halo.checkpoint.format import (
    ADAPTER_CONFIG_FILE,
    DECISION_CONFIG_FILE,
    DECISION_READOUT_FILE,
    TRAINING_PROVENANCE_FILE,
)
from halo.checkpoint.reading import StreamingCheckpointReader
from halo.model_loading.dtype import configure_float32_matmul_precision, normalize_model_init_dtype
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import (
    apply_family_patches,
    auto_load_model,
    resolve_auto_model_class,
    resolve_build_config,
)
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
from halo.models.attention.bidirectional import apply_bidirectional_attention
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy, uses_gpt_oss_sinks
from halo.models.attention.selection import (
    effective_attn_implementation,
    resolve_attn_implementation,
    verify_live_sinks_carried,
)
from halo.models.decision.readout import (
    DecisionModel,
    DecisionReadoutHead,
    DecisionReadoutSpec,
    resolve_decision_readout_spec,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

DECISION_SIDECAR_FILES = (DECISION_CONFIG_FILE, DECISION_READOUT_FILE)
_LM_HEAD_WEIGHT_KEYS = (
    "lm_head.weight",
    "language_model.lm_head.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
)


def download_decision_sidecars(
    source: str,
    revision: str | None = None,
    *,
    local_files_only: bool | None = None,
) -> str:
    """Download present decision sidecar files from a Hub repo and return their snapshot directory, or ``''``."""
    snapshot_dir = ""
    local_only = is_offline_mode() if local_files_only is None else local_files_only
    for filename in DECISION_SIDECAR_FILES:
        try:
            downloaded = hf_hub_download(source, filename, revision=revision, local_files_only=local_only)
            snapshot_dir = os.path.dirname(downloaded)
        except (RemoteEntryNotFoundError, EntryNotFoundError):
            continue
        except LocalEntryNotFoundError:
            if not (local_only or is_offline_mode()):
                raise
    return snapshot_dir


def has_text_only_causal_lm_sibling(checkpoint_config: Any) -> bool:
    """True when ``checkpoint_config`` resolves to a text-only ``*ForCausalLM`` class."""
    try:
        resolve_auto_model_class(checkpoint_config, text_only=True)
    except ValueError:
        return False
    return True


def _is_tied_embeddings(config: Any) -> bool:
    if config is None:
        return False
    return bool(
        getattr(config, "tie_word_embeddings", False)
        or getattr(getattr(config, "text_config", None), "tie_word_embeddings", False)
    )


def _slice_lm_head_rows(
    weight: torch.Tensor,
    token_ids: Sequence[int],
    *,
    expected_hidden: int,
    source_label: str,
) -> torch.Tensor:
    if hasattr(weight, "full_tensor"):
        weight = weight.full_tensor()
    if weight.ndim != 2 or weight.shape[1] != expected_hidden:
        raise ValueError(
            f"init_readout_from_lm_head expected 2D weight with hidden_size={expected_hidden} from {source_label}, "
            f"got shape {tuple(weight.shape)}."
        )
    min_tid, max_tid = min(token_ids), max(token_ids)
    if min_tid < 0 or max_tid >= weight.shape[0]:
        raise ValueError(
            f"init_readout_from_lm_head token_ids range [{min_tid}, {max_tid}] exceeds {source_label} vocab size "
            f"{weight.shape[0]}."
        )
    idx = torch.tensor(list(token_ids), dtype=torch.long, device=weight.device)
    return weight.detach().index_select(0, idx).clone()


def _resolve_local_checkpoint_dir(checkpoint_source: str, revision: str | None) -> str:
    if os.path.isdir(checkpoint_source):
        return checkpoint_source
    return snapshot_download(checkpoint_source, revision=revision, local_files_only=is_offline_mode())


def read_lm_head_rows(
    checkpoint_source: str,
    revision: str | None,
    token_ids: Sequence[int],
    *,
    expected_hidden: int,
) -> tuple[torch.Tensor, str]:
    """Stream only ``lm_head.weight`` off disk/HF cache, slice ``token_ids``, and release the full matrix."""
    if not checkpoint_source:
        raise ValueError(
            "init_readout_from_lm_head=True requires a pretrained checkpoint source for untied models. "
            "Pass init_readout_from_lm_head: false to initialize a fresh random readout head."
        )
    local_dir = _resolve_local_checkpoint_dir(checkpoint_source, revision)
    with StreamingCheckpointReader(local_dir, _LM_HEAD_WEIGHT_KEYS) as reader:
        lm_head_key = next((key for key in _LM_HEAD_WEIGHT_KEYS if key in reader.available), None)
        if lm_head_key is None:
            raise ValueError(
                f"init_readout_from_lm_head=True could not find any of {list(_LM_HEAD_WEIGHT_KEYS)} in checkpoint "
                f"{local_dir!r}. Pass init_readout_from_lm_head: false to initialize a fresh random readout head."
            )
        lm_head_weight = reader.get(lm_head_key)
    rows = _slice_lm_head_rows(
        lm_head_weight, token_ids, expected_hidden=expected_hidden, source_label=f"{local_dir}:{lm_head_key}"
    )
    del lm_head_weight
    return rows, lm_head_key


def init_readout_from_lm_head(
    head: DecisionReadoutHead,
    backbone: Any,
    token_ids: Sequence[int],
    *,
    checkpoint_source: str = "",
    revision: str | None = None,
    read_rows_fn: Any = None,
) -> None:
    """Copy pretrained ``lm_head.weight[token_ids]`` (or tied input embeddings) into ``head.weight[:len(token_ids)]``."""
    if not token_ids:
        raise ValueError(
            "init_readout_from_lm_head=True requires at least one single-token option ID. "
            "Pass init_readout_from_lm_head: false to initialize a fresh random readout head."
        )
    if len(token_ids) > head.num_options:
        raise ValueError(
            f"init_readout_from_lm_head received {len(token_ids)} token_ids for a head with only "
            f"{head.num_options} options."
        )

    rows: torch.Tensor | None = None
    source_desc = ""
    if _is_tied_embeddings(getattr(backbone, "config", None)):
        input_emb = backbone.get_input_embeddings() if hasattr(backbone, "get_input_embeddings") else None
        if input_emb is not None and getattr(input_emb, "weight", None) is not None:
            rows = _slice_lm_head_rows(
                input_emb.weight,
                token_ids,
                expected_hidden=head.hidden_size,
                source_label="tied input embeddings",
            )
            source_desc = "tied input embeddings (in-memory)"
    if rows is None:
        output_emb = backbone.get_output_embeddings() if hasattr(backbone, "get_output_embeddings") else None
        if output_emb is not None and getattr(output_emb, "weight", None) is not None:
            rows = _slice_lm_head_rows(
                output_emb.weight,
                token_ids,
                expected_hidden=head.hidden_size,
                source_label="backbone output embeddings",
            )
            source_desc = "backbone output embeddings (in-memory)"
    if rows is None:
        reader = read_rows_fn or read_lm_head_rows
        rows, lm_head_key = reader(
            checkpoint_source,
            revision,
            token_ids,
            expected_hidden=head.hidden_size,
        )
        source_desc = f"streaming {lm_head_key} from {checkpoint_source}"

    n_init = len(token_ids)
    with torch.no_grad():
        head.weight[:n_init].copy_(rows.to(device=head.weight.device, dtype=head.weight.dtype))
        if head.bias is not None:
            head.bias[:n_init].zero_()
    del rows
    if is_global_main_process():
        logger.info(f"Initialized {n_init}/{head.num_options} DecisionReadoutHead rows from {source_desc}.")


def attach_decision_head(
    backbone: nn.Module,
    spec: DecisionReadoutSpec,
    *,
    sidecar_dir: str = "",
    init_from_lm_head: bool = False,
    init_token_ids: Sequence[int] = (),
    checkpoint_source: str = "",
    revision: str | None = None,
    read_rows_fn: Any = None,
    require_weights: bool = False,
    fallback_dtype: torch.dtype | None = None,
    fallback_device: torch.device | str | None = None,
) -> nn.Module:
    """Wrap ``backbone`` in :class:`DecisionModel` for ``linear_readout`` mode, loading ``readout.safetensors`` if
    present or initializing from ``lm_head`` when requested."""
    if spec.mode == "lm_head":
        return backbone

    first_param = next(backbone.parameters(), None)
    head_dtype = first_param.dtype if first_param is not None and first_param.is_floating_point() else fallback_dtype
    head_device = first_param.device if first_param is not None else fallback_device
    head = DecisionReadoutHead(
        spec.hidden_size,
        spec.num_options,
        bias=spec.bias,
        dtype=head_dtype,
        device=head_device,
    )
    weights_path = os.path.join(sidecar_dir, DECISION_READOUT_FILE) if sidecar_dir else ""
    if weights_path and os.path.isfile(weights_path):
        head.load_weights(weights_path)
        if is_global_main_process():
            logger.info(f"Loaded DecisionReadoutHead weights from {weights_path}")
    elif require_weights:
        raise FileNotFoundError(
            f"{DECISION_READOUT_FILE} is missing from {sidecar_dir!r}; cannot load DecisionReadoutHead "
            f"for readout_mode={spec.mode!r}."
        )
    elif init_from_lm_head:
        init_readout_from_lm_head(
            head,
            backbone,
            init_token_ids,
            checkpoint_source=checkpoint_source,
            revision=revision,
            read_rows_fn=read_rows_fn,
        )
    return DecisionModel(backbone, head)


def _detect_adapter_source(source: str, revision: str | None) -> tuple[bool, str]:
    """Return ``(is_adapter, local_dir_or_snapshot)`` for a local path or Hub repo."""
    if os.path.isdir(source):
        has_adapter = os.path.isfile(os.path.join(source, ADAPTER_CONFIG_FILE))
        has_config = os.path.isfile(os.path.join(source, CONFIG_NAME))
        return has_adapter and not has_config, source

    local_only = is_offline_mode()
    try:
        adapter_cfg = hf_hub_download(source, ADAPTER_CONFIG_FILE, revision=revision, local_files_only=local_only)
    except (RemoteEntryNotFoundError, EntryNotFoundError, LocalEntryNotFoundError):
        return False, download_decision_sidecars(source, revision)

    try:
        hf_hub_download(source, CONFIG_NAME, revision=revision, local_files_only=local_only)
        return False, download_decision_sidecars(source, revision)
    except (RemoteEntryNotFoundError, EntryNotFoundError, LocalEntryNotFoundError):
        download_decision_sidecars(source, revision)
        return True, os.path.dirname(adapter_cfg)


def _resolve_requested_dtype(dtype: torch.dtype | str | None) -> torch.dtype | str | None:
    if dtype is None:
        return None
    return normalize_model_init_dtype({"dtype": dtype})["dtype"]


def _provenance_sinks_policy(sidecar_dir: str) -> SinksPolicy:
    if not sidecar_dir:
        return SinksPolicy.LIVE
    prov_path = os.path.join(sidecar_dir, TRAINING_PROVENANCE_FILE)
    if not os.path.isfile(prov_path):
        return SinksPolicy.LIVE
    with open(prov_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    raw = payload.get("sinks_policy") if isinstance(payload, dict) else None
    if raw == SinksPolicy.NEUTRALIZED.value:
        return SinksPolicy.NEUTRALIZED
    return SinksPolicy.LIVE


def _load_decision_tokenizer(
    source: str,
    *,
    backbone_source: str,
    is_adapter: bool,
    trust_remote_code: bool,
    revision: str | None,
) -> PreTrainedTokenizerBase:
    processing = load_processing_class(source, trust_remote_code=trust_remote_code, revision=revision)
    if processing is None and is_adapter:
        processing = load_processing_class(backbone_source, trust_remote_code=trust_remote_code)
    tokenizer = None if processing is None else resolve_tokenizer(processing)
    if tokenizer is None:
        raise ValueError(
            f"Could not load a tokenizer from {source!r}"
            + (f" or its adapter base {backbone_source!r}." if is_adapter else ".")
        )
    return tokenizer


def load_decision_model(
    source_dir: str | Path,
    *,
    dtype: torch.dtype | str | None = None,
    device: torch.device | str | None = None,
    attn_implementation: str | None = None,
    readout_mode: str = "auto",
    text_only_model: bool = False,
    trust_remote_code: bool = False,
    revision: str | None = None,
) -> tuple[nn.Module, PreTrainedTokenizerBase, DecisionReadoutSpec]:
    """Load a trained decision model, its tokenizer, and resolved :class:`DecisionReadoutSpec` in eval mode.

    Supports local directories and HuggingFace Hub repos across ``lm_head``, ``linear_readout``
    (``readout.safetensors``), and PEFT adapters, routing through Halo's attention selection, sinks policy,
    :func:`finalize_loaded_model`, and bidirectional attention hooks.
    """
    source = os.fspath(source_dir)
    configure_float32_matmul_precision()

    is_adapter, sidecar_dir = _detect_adapter_source(source, revision)
    if is_adapter:
        peft_cfg = PeftConfig.from_pretrained(source, revision=revision)
        backbone_source = peft_cfg.base_model_name_or_path
        if not backbone_source:
            raise ValueError(
                f"{ADAPTER_CONFIG_FILE} in {source!r} does not declare base_model_name_or_path; "
                "cannot resolve the base backbone."
            )
    else:
        backbone_source = source

    backbone_revision = None if is_adapter else revision
    model_config = resolve_build_config(
        backbone_source, revision=backbone_revision, trust_remote_code=trust_remote_code
    )
    spec = resolve_decision_readout_spec(sidecar_dir, model_config, readout_mode=readout_mode)
    resolved_dtype = _resolve_requested_dtype(dtype)
    sinks_policy = _provenance_sinks_policy(sidecar_dir)

    attn_dtype = resolved_dtype if isinstance(resolved_dtype, torch.dtype) else torch.bfloat16
    selected_attn = resolve_attn_implementation(
        model_config, attn_implementation, attn_dtype, sinks_policy=sinks_policy
    )
    effective_attn = apply_family_patches(model_config, selected_attn)

    load_kwargs: dict[str, Any] = {}
    if resolved_dtype is not None:
        load_kwargs["dtype"] = resolved_dtype
    if effective_attn is not None:
        load_kwargs["attn_implementation"] = effective_attn
    if backbone_revision is not None:
        load_kwargs["revision"] = backbone_revision

    model_class = AutoModel if spec.mode == "linear_readout" else None
    backbone = auto_load_model(
        backbone_source,
        trust_remote_code=trust_remote_code,
        model_class=model_class,
        text_only=text_only_model,
        **load_kwargs,
    )

    if is_adapter:
        backbone = PeftModel.from_pretrained(backbone, source, revision=revision, is_trainable=False)

    if device is not None:
        backbone = backbone.to(device=device)

    if uses_gpt_oss_sinks(model_config):
        apply_sinks_policy(
            backbone,
            model_config,
            policy=sinks_policy,
            attn_implementation=effective_attn_implementation(getattr(backbone, "config", None)),
        )
    finalize_loaded_model(backbone, weights_dir=backbone_source if os.path.isdir(backbone_source) else None)
    verify_live_sinks_carried(backbone)

    if spec.bidirectional_attention:
        apply_bidirectional_attention(
            backbone,
            attn_implementation=effective_attn_implementation(getattr(backbone, "config", None)),
            attention_mode=spec.attention_mode,
        )

    model = attach_decision_head(
        backbone,
        spec,
        sidecar_dir=sidecar_dir,
        require_weights=True,
        fallback_dtype=resolved_dtype if isinstance(resolved_dtype, torch.dtype) else None,
        fallback_device=device,
    )
    model.eval()

    tokenizer = _load_decision_tokenizer(
        source,
        backbone_source=backbone_source,
        is_adapter=is_adapter,
        trust_remote_code=trust_remote_code,
        revision=revision,
    )
    return model, tokenizer, spec
