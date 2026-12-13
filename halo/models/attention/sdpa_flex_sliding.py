"""The ``sdpa_flex_sliding`` attention: packed causal sliding layers on FA2 strided varlen (falling back to compiled
FlexAttention), wide-head global layers (causal or non-causal) on matmul or bucketed Q-tiled Tensor-Core varlen
attention with ``O(T)`` zero-sync document masks, and the rest on ``sdpa``."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, causal_mask_function, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.hardware import is_blackwell_gpu, supports_flash_attention
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.wide_head_tiled import (
    DocumentBucket,
    plan_document_buckets,
    warm_wide_head_tiled_kernels,
    wide_head_varlen_attention,
)
from halo.log import warn_once
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import AttentionCall, attention_call, attention_calls, has_sliding_window_layers
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    flash_attention_deterministic,
    flash_kernel,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)
from halo.models.introspection.module_tree import backbone_with_layers

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to bucketed Q-tiled varlen attention.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100+. A length-dependent choice would be a guard the compiled
# kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
_TILE = 128
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Head widths past this (e.g. Gemma 4's d=256 sliding layers) need >101,376 B shared memory/block in Inductor's
# FlexAttention kernels (114,688 B default backward; 147,456 B with _SM100_SLIDING_KERNEL_OPTIONS), which OOMs
# 99 KB workstation/consumer GPUs (SM86, SM89, SM120) while fitting A100 (163 KB), H100/H200 and B200/B300 (227 KB).
_FLEX_WIDE_HEAD_SMEM_THRESHOLD_DIM = 128
_FLEX_WIDE_HEAD_MIN_SMEM_BYTES = 150_000
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256

# Cached on dense mask tensors so every layer of a forward shares them and they are freed with the mask.
_BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
_BUCKETS_ATTR = "_flex_sliding_document_buckets"

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles twice, a training and a forward-only graph, both at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None

_warned_unwarmed_calls: set[tuple] = set()
_fa2_varlen_probed: bool = False
_fa2_varlen_kernel: Callable[..., Any] | None = None


def _fa2_varlen_func() -> Callable[..., Any] | None:
    """Cached FA2 ``flash_attn_varlen_func``, or ``None`` when ``flash_attn`` is unavailable."""
    global _fa2_varlen_probed, _fa2_varlen_kernel
    if not _fa2_varlen_probed:
        _fa2_varlen_probed = True
        try:
            _fa2_varlen_kernel = flash_kernel("flash_attention_2", varlen=True)
        except ImportError:
            _fa2_varlen_kernel = None
    return _fa2_varlen_kernel


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def _bounds_from_start_flags(starts_flag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """From ``[B, S]`` boolean document-start flags, compute ``(doc_start, doc_end)`` int32 bounds in ``O(B * S)``
    with zero host syncs."""
    batch_size, seq_len = starts_flag.shape
    device = starts_flag.device
    if seq_len == 0:
        empty = torch.empty((batch_size, 0), dtype=torch.int32, device=device)
        return empty, empty
    pos = torch.arange(seq_len, dtype=torch.int32, device=device)[None, :]
    doc_start = torch.where(starts_flag, pos, 0).cummax(dim=-1).values
    ends_flag = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
    if seq_len > 1:
        ends_flag[:, :-1] = starts_flag[:, 1:]
    doc_end = torch.where(ends_flag, pos, seq_len - 1).flip(-1).cummin(dim=-1).values.flip(-1)
    return doc_start, doc_end


def build_packed_document_bounds(
    position_ids: torch.Tensor | None,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(doc_start, doc_end)`` int32 ``[B, S]`` inclusive bounds from ``cu_seqlens`` (when ``B == 1``) or
    restarting ``position_ids`` in ``O(B * S)`` with zero host syncs and zero ``[S, S]`` allocation."""
    if seq_len == 0:
        empty = torch.empty((batch_size, 0), dtype=torch.int32, device=device)
        return empty, empty
    if cu_seqlens is not None and batch_size == 1:
        cu_dev = cu_seqlens.to(device=device, dtype=torch.long)
        starts_buf = torch.zeros((seq_len + 1,), dtype=torch.bool, device=device)
        if cu_dev.numel() > 1:
            starts_buf.scatter_(0, cu_dev[:-1].clamp(0, seq_len), True)
        starts_flag = starts_buf[:seq_len].unsqueeze(0)
        starts_flag[0, 0] = True
        return _bounds_from_start_flags(starts_flag)
    if position_ids is not None:
        pos_ids = position_ids.to(device=device)
        if pos_ids.shape[0] == 1 and batch_size > 1:
            pos_ids = pos_ids.expand(batch_size, -1)
        starts_flag = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
        if seq_len > 1:
            starts_flag[:, 1:] = (pos_ids[:, 1:] - pos_ids[:, :-1]) != 1
        return _bounds_from_start_flags(starts_flag)
    doc_start = torch.zeros((batch_size, seq_len), dtype=torch.int32, device=device)
    doc_end = torch.full((batch_size, seq_len), seq_len - 1, dtype=torch.int32, device=device)
    return doc_start, doc_end


def build_packed_document_bounds_from_ids(document_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(doc_start, doc_end)`` int32 ``[B, S]`` inclusive bounds from per-token ``[B, S]`` document IDs in
    ``O(B * S)`` with zero host syncs."""
    batch_size, seq_len = document_ids.shape
    starts_flag = torch.ones((batch_size, seq_len), dtype=torch.bool, device=document_ids.device)
    if seq_len > 1:
        starts_flag[:, 1:] = document_ids[:, 1:] != document_ids[:, :-1]
    return _bounds_from_start_flags(starts_flag)


def _is_pure_sliding_window_causal_mask_fn(mask_function, local_size: int) -> bool:
    """Whether ``mask_function`` is the unmodified ``sliding_window_causal_mask_function(local_size)``."""
    if getattr(mask_function, "__qualname__", None) != "and_masks.<locals>.and_mask":
        return False
    closure = getattr(mask_function, "__closure__", None)
    if not closure or len(closure) != 1:
        return False
    sub_fns = closure[0].cell_contents
    if not isinstance(sub_fns, tuple) or len(sub_fns) != 2:
        return False
    overlay, base = sub_fns
    if base is not causal_mask_function:
        return False
    if getattr(overlay, "__qualname__", None) != "sliding_window_overlay.<locals>.inner_mask":
        return False
    overlay_closure = getattr(overlay, "__closure__", None)
    return bool(overlay_closure and len(overlay_closure) == 1 and overlay_closure[0].cell_contents == local_size)


def _extract_packed_causal_document_ids(mask_function, local_size: int | None) -> torch.Tensor | None:
    """If ``mask_function`` is transformers' unmodified packed causal (or sliding-causal) composition, return its
    ``[B, S]`` document-ID tensor; otherwise ``None``."""
    if getattr(mask_function, "__qualname__", None) != "and_masks.<locals>.and_mask":
        return None
    closure = getattr(mask_function, "__closure__", None)
    if not closure or len(closure) != 1:
        return None
    sub_fns = closure[0].cell_contents
    if not isinstance(sub_fns, tuple) or len(sub_fns) != 2:
        return None
    remapped, packed_fn = sub_fns
    if (
        getattr(remapped, "__qualname__", None) != "remap_positions_for_packed_sequence.<locals>.inner_mask"
        or getattr(packed_fn, "__qualname__", None) != "packed_sequence_mask_function.<locals>.inner_mask"
    ):
        return None
    remap_closure = getattr(remapped, "__closure__", None)
    packed_closure = getattr(packed_fn, "__closure__", None)
    if not remap_closure or not packed_closure or len(packed_closure) != 1:
        return None
    base_fn = next((cell.cell_contents for cell in remap_closure if callable(cell.cell_contents)), None)
    if local_size is None:
        if base_fn is not causal_mask_function:
            return None
    elif not _is_pure_sliding_window_causal_mask_fn(base_fn, local_size):
        return None
    doc_ids = packed_closure[0].cell_contents
    return doc_ids if isinstance(doc_ids, torch.Tensor) and doc_ids.ndim == 2 else None


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(empty, kv_len, lo)
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    if not contiguous.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return first, last


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    q_len = first.shape[0]
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(-1, _TILE), last.view(-1, _TILE)
    starts = torch.arange(0, kv_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + _TILE - 1
    full = (tile_first.amax(dim=1)[:, None] <= starts) & (tile_last.amin(dim=1)[:, None] >= ends)
    reached = (tile_first.amin(dim=1)[:, None] <= ends) & (tile_last.amax(dim=1)[:, None] >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


@dataclass(frozen=True)
class MaskDocuments:
    """The documents a mask isolates, flattened over its batch: ``cu_seqlens`` int32 bounds, the longest document, and
    whether each query sees its document up to itself (causal) or the whole of it."""

    cu_seqlens: torch.Tensor
    max_len: int
    causal: bool


class PackedDocumentMask:
    """Compact ``O(B * S)`` per-document mask for ``sdpa_flex_sliding``: builds FlexAttention ``BlockMask``s and
    varlen ``MaskDocuments`` directly from ``(doc_start, doc_end)`` / ``cu_seqlens`` with zero ``[S, S]`` allocation
    and zero host syncs on the hot path, while materializing a dense mask lazily only on SDPA fallback."""

    def __init__(
        self,
        doc_start: torch.Tensor,
        doc_end: torch.Tensor,
        *,
        causal: bool,
        sliding_window: int | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_len: int | None = None,
    ) -> None:
        if doc_start.ndim != 2 or doc_end.shape != doc_start.shape:
            raise ValueError(
                f"doc_start and doc_end must be matching 2-D [B, S] tensors, got "
                f"{tuple(doc_start.shape)} and {tuple(doc_end.shape)}"
            )
        self.doc_start = doc_start.to(dtype=torch.int32)
        self.doc_end = doc_end.to(dtype=torch.int32)
        self.causal = causal
        self.sliding_window = sliding_window
        self.cu_seqlens = (
            None if cu_seqlens is None else cu_seqlens.to(device=doc_start.device, dtype=torch.int32).contiguous()
        )
        self.max_len = None if max_len is None else int(max_len)
        self._intervals: tuple[torch.Tensor, torch.Tensor] | None = None
        self._block_masks: list[BlockMask] | None = None
        self._documents_built = False
        self._documents: MaskDocuments | None = None
        self._buckets: tuple[DocumentBucket, ...] | None = None
        self._dense: torch.Tensor | None = None

    @property
    def batch_size(self) -> int:
        return self.doc_start.shape[0]

    @property
    def seq_len(self) -> int:
        return self.doc_start.shape[1]

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.batch_size, 1, self.seq_len, self.seq_len)

    @property
    def ndim(self) -> int:
        return 4

    @property
    def dtype(self) -> torch.dtype:
        return torch.bool

    @property
    def device(self) -> torch.device:
        return self.doc_start.device

    def intervals(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-query inclusive ``(first, last)`` int32 ``[B, S]`` key bounds, built once with zero host syncs."""
        if self._intervals is None:
            pos = torch.arange(self.seq_len, dtype=torch.int32, device=self.device)[None, :]
            if self.sliding_window is not None:
                first = torch.maximum(self.doc_start, pos - (self.sliding_window - 1))
                last = (
                    pos.expand_as(self.doc_start)
                    if self.causal
                    else torch.minimum(self.doc_end, pos + (self.sliding_window - 1))
                )
            else:
                first = self.doc_start
                last = pos.expand_as(self.doc_start) if self.causal else self.doc_end
            self._intervals = (first, last)
        return self._intervals

    def block_masks(self) -> list[BlockMask]:
        """FlexAttention ``BlockMask`` per batch row, built directly from ``O(B * S)`` intervals with zero syncs."""
        if self._block_masks is None:
            first, last = self.intervals()
            self._block_masks = [interval_block_mask(first[b], last[b], self.seq_len) for b in range(self.batch_size)]
        return self._block_masks

    def attach_varlen(self, cu_seqlens: torch.Tensor | None, max_len: int | None) -> None:
        """Attach precomputed ``cu_seq_lens_q`` / ``max_length_q`` when ``batch_size == 1`` to avoid deriving them."""
        if self.batch_size != 1 or cu_seqlens is None:
            return
        if self.cu_seqlens is None:
            self.cu_seqlens = cu_seqlens.to(device=self.device, dtype=torch.int32).contiguous()
        if self.max_len is None and max_len is not None:
            self.max_len = int(max_len)

    def varlen_seqlens(self) -> tuple[torch.Tensor, int]:
        """Cached ``(cu_seqlens, max_len)`` int32 per-document bounds for varlen kernels."""
        if self.cu_seqlens is None:
            pos = torch.arange(self.seq_len, dtype=torch.int32, device=self.device)
            starts = [pos[self.doc_start[b] == pos] + b * self.seq_len for b in range(self.batch_size)]
            self.cu_seqlens = torch.cat([*starts, pos.new_tensor([self.batch_size * self.seq_len])]).contiguous()
        if self.max_len is None:
            self.max_len = int(self.cu_seqlens.diff().max().item()) if self.cu_seqlens.numel() > 1 else 0
        return self.cu_seqlens, self.max_len

    def documents(self) -> MaskDocuments | None:
        """``MaskDocuments`` for full-document masks (``None`` for windowed masks), built in ``O(B * S)``."""
        if self._documents_built:
            return self._documents
        self._documents_built = True
        if self.sliding_window is not None:
            self._documents = None
            return None
        cu_seqlens, max_len = self.varlen_seqlens()
        self._documents = MaskDocuments(cu_seqlens, max_len, causal=self.causal)
        return self._documents

    def document_buckets(self) -> tuple[DocumentBucket, ...] | None:
        """Cached length-grouped ``DocumentBucket``s shared across every global layer of a forward."""
        if self._buckets is not None:
            return self._buckets
        docs = self.documents()
        if docs is None:
            return None
        self._buckets = plan_document_buckets(docs.cu_seqlens, batch_size=self.batch_size, seq_len=self.seq_len)
        return self._buckets

    def to_dense(self) -> torch.Tensor:
        """Materialize ``[B, 1, S, S]`` boolean mask lazily; called only when a layer falls back to stock SDPA."""
        if self._dense is None:
            first, last = self.intervals()
            k_pos = torch.arange(self.seq_len, dtype=torch.int32, device=self.device)[None, None, :]
            self._dense = ((k_pos >= first[:, :, None]) & (k_pos <= last[:, :, None]))[:, None]
        return self._dense


def build_packed_document_mask(
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    *,
    causal: bool,
    sliding_window: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_len: int | None = None,
) -> PackedDocumentMask:
    """Construct a compact ``O(B * S)`` :class:`PackedDocumentMask`."""
    return PackedDocumentMask(
        doc_start,
        doc_end,
        causal=causal,
        sliding_window=sliding_window,
        cu_seqlens=cu_seqlens,
        max_len=max_len,
    )


def flex_sliding_mask(
    batch_size: int,
    q_length: int,
    kv_length: int,
    q_offset: int = 0,
    kv_offset: int = 0,
    mask_function=causal_mask_function,
    attention_mask: torch.Tensor | None = None,
    local_size: int | None = None,
    allow_is_causal_skip: bool = True,
    allow_is_bidirectional_skip: bool = False,
    use_vmap: bool = False,
    device: torch.device | str = "cpu",
    **kwargs,
) -> torch.Tensor | PackedDocumentMask | None:
    """``ALL_MASK_ATTENTION_FUNCTIONS`` entry for ``sdpa_flex_sliding``: builds an ``O(B * S)``
    :class:`PackedDocumentMask` for pure packed causal and unpadded sliding-causal calls instead of materializing a
    ``[B, 1, S, S]`` dense boolean mask; delegates every other case to ``sdpa_mask``."""
    config = kwargs.get("config")
    can_compact = (
        attention_mask is None
        and not allow_is_bidirectional_skip
        and not use_vmap
        and q_length > 0
        and q_length == kv_length
        and not isinstance(q_offset, torch.Tensor)
        and not isinstance(kv_offset, torch.Tensor)
        and q_offset == 0
        and kv_offset == 0
        and not getattr(config, "num_kv_shared_layers", 0)
    )
    if can_compact:
        doc_ids = _extract_packed_causal_document_ids(mask_function, local_size)
        if doc_ids is not None:
            doc_start, doc_end = build_packed_document_bounds_from_ids(doc_ids.to(device=device))
            return PackedDocumentMask(doc_start, doc_end, causal=True, sliding_window=local_size)
        if (
            local_size is not None
            and local_size > 0
            and q_length > local_size
            and _is_pure_sliding_window_causal_mask_fn(mask_function, local_size)
        ):
            doc_start, doc_end = build_packed_document_bounds(
                None, batch_size=batch_size, seq_len=q_length, device=torch.device(device)
            )
            return PackedDocumentMask(doc_start, doc_end, causal=True, sliding_window=local_size)
    return sdpa_mask(
        batch_size=batch_size,
        q_length=q_length,
        kv_length=kv_length,
        q_offset=q_offset,
        kv_offset=kv_offset,
        mask_function=mask_function,
        attention_mask=attention_mask,
        local_size=local_size,
        allow_is_causal_skip=allow_is_causal_skip,
        allow_is_bidirectional_skip=allow_is_bidirectional_skip,
        use_vmap=use_vmap,
        device=device,
        **kwargs,
    )


def row_block_masks(attention_mask: torch.Tensor | PackedDocumentMask) -> list[BlockMask] | None:
    """``None`` when a row allows some query a non-contiguous set of keys, left to SDPA. Built once per mask."""
    if isinstance(attention_mask, PackedDocumentMask):
        return attention_mask.block_masks()
    masks = getattr(attention_mask, _BLOCK_MASKS_ATTR, None)
    if masks is not None:
        return masks or None
    kv_len = attention_mask.shape[-1]
    masks = []
    for row in attention_mask.to(torch.bool):
        intervals = key_intervals(row[0])
        if intervals is None:
            masks = []
            break
        masks.append(interval_block_mask(*intervals, kv_len))
    setattr(attention_mask, _BLOCK_MASKS_ATTR, masks)
    return masks or None


def mask_documents(attention_mask: torch.Tensor | PackedDocumentMask) -> MaskDocuments | None:
    """The documents of a :class:`PackedDocumentMask` or ``[B, 1, S, S]`` boolean mask when every query attends
    exactly its own document, either from the document's first token up to itself or all of it, the same way on every
    row; ``None`` for any other mask, which SDPA then serves. Built once per mask."""
    if isinstance(attention_mask, PackedDocumentMask):
        return attention_mask.documents()
    if hasattr(attention_mask, _DOCUMENTS_ATTR):
        return getattr(attention_mask, _DOCUMENTS_ATTR)
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    whole = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts, documents = [], None
    for row in attention_mask:
        intervals = key_intervals(row[0])
        if intervals is None:
            break
        first, last = intervals
        begins = first == positions
        row_starts = positions[begins]
        if row_starts.numel() == 0:
            break
        document = begins.cumsum(dim=0, dtype=torch.int32) - 1
        own_start = first == row_starts[document.clamp(min=0)]
        row_ends = torch.cat([row_starts[1:], positions.new_tensor([seq])]) - 1
        causal &= begins[0] & (own_start & (last == positions)).all()
        whole &= begins[0] & (own_start & (last == row_ends[document.clamp(min=0)])).all()
        starts.append(row_starts + len(starts) * seq)
    else:
        is_causal, is_whole = bool(causal.item()), bool(whole.item())  # one host sync per mask
        if is_causal or is_whole:
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            # A row of one-token documents is both; the causal kernel serves it as exactly.
            documents = MaskDocuments(cu_seqlens, int(cu_seqlens.diff().max()), causal=is_causal)
    setattr(attention_mask, _DOCUMENTS_ATTR, documents)
    return documents


def _cached_document_buckets(
    attention_mask: torch.Tensor | PackedDocumentMask,
    documents: MaskDocuments,
    batch_size: int,
    seq_len: int,
) -> tuple[DocumentBucket, ...]:
    if isinstance(attention_mask, PackedDocumentMask):
        buckets = attention_mask.document_buckets()
        assert buckets is not None
        return buckets
    cached = getattr(attention_mask, _BUCKETS_ATTR, None)
    if cached is not None:
        return cached
    buckets = plan_document_buckets(documents.cu_seqlens, batch_size=batch_size, seq_len=seq_len)
    setattr(attention_mask, _BUCKETS_ATTR, buckets)
    return buckets


def _padded_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Each batch row of ``[B, H, S, D]`` as a contiguous ``[1, H, S', D]``, ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return [
        torch.nn.functional.pad(row, (0, 0, 0, padding)) if padding else row.contiguous() for row in tensor.split(1)
    ]


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: list[BlockMask],
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    flex_device = query.device if query.device.type == "cuda" else (None if query.is_cuda else query.device)
    tuned = (
        query.dtype in (torch.bfloat16, torch.float16)
        and query.shape[-1] == _TUNED_HEAD_DIM
        and is_blackwell_gpu()
        and _flex_smem_supports(query.shape[-1], value.shape[-1], flex_device)
    )
    kernel_options = _SM100_SLIDING_KERNEL_OPTIONS if tuned else None
    rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = torch.cat(
            [
                _compiled_flex(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=query.shape[1] != key.shape[1],
                    kernel_options=kernel_options,
                )
                for q, k, v, block_mask in rows
            ]
        )
    return out[:, :, :q_len].transpose(1, 2).contiguous()


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch, kv_heads, group, q_len, kv_len)
    if causal:
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril()
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    elif attention_mask is not None:
        mask = attention_mask[:, :, :, :kv_len]
        mask = (
            mask[:, :, None]
            if mask.shape[1] == 1
            else mask.view(mask.shape[0], kv_heads, group, mask.shape[2], mask.shape[3])
        )
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask.to(scores.dtype)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


def _varlen_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: MaskDocuments,
    scaling: float,
    *,
    buckets: tuple[DocumentBucket, ...] | None = None,
) -> torch.Tensor:
    """Per-document wide-head attention on bucketed Q-tiled Tensor-Core GEMMs (no SM80 CUTLASS fallback). Returns
    ``[B, S, H, D]``."""
    return wide_head_varlen_attention(
        query,
        key,
        value,
        documents.cu_seqlens,
        scaling,
        causal=documents.causal,
        buckets=buckets,
    )


def _device_shared_memory_optin(device: torch.device | None = None) -> int | None:
    """Opt-in shared memory per block in bytes for a CUDA device, or ``None`` when off CUDA."""
    if not torch.cuda.is_available():
        return None
    if device is not None and device.type != "cuda":
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device() if device is None else device)
    return getattr(props, "shared_memory_per_block_optin", None)


def _flex_smem_supports(head_dim: int, v_head_dim: int, device: torch.device | None = None) -> bool:
    """Whether ``device`` has enough opt-in shared memory for Inductor's FlexAttention kernels at this head width."""
    if max(head_dim, v_head_dim) <= _FLEX_WIDE_HEAD_SMEM_THRESHOLD_DIM:
        return True
    smem = _device_shared_memory_optin(device)
    return smem is None or smem >= _FLEX_WIDE_HEAD_MIN_SMEM_BYTES


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module, *, include_non_causal: bool = False) -> AttentionCall | None:
    call = attention_call(module, include_non_causal=include_non_causal)
    return call if call is not None and _flex_runs(call) else None


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | PackedDocumentMask | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the heads, widths and scaling of the call the warm-up
    compiles for the module, so no call compiles mid-run."""
    flex_device = query.device if query.device.type == "cuda" else (None if query.is_cuda else query.device)
    if not (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and _flex_smem_supports(query.shape[-1], value.shape[-1], flex_device)
        and query.shape[-2] > max(window or 0, _TILE)
    ):
        return False
    call = _flex_call(module, include_non_causal=isinstance(attention_mask, PackedDocumentMask))
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def _varlen_serves(
    query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | PackedDocumentMask | None
) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
        and query.shape[1] % key.shape[1] == 0
    )


def _matmul_serves(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | PackedDocumentMask | None,
    sliding_window: int | None,
    module_is_causal: bool,
) -> bool:
    """Whether a global call enters matmul attention: wide heads (> FLASH_MAX_HEAD_DIM) both causal and non-causal, or
    causal narrow heads when flash SDPA is disabled, with a boolean or additive float 4-D mask within budget."""
    if isinstance(attention_mask, PackedDocumentMask):
        return False
    if not (
        sliding_window is None
        and query.shape[-1] == value.shape[-1]
        and (
            query.shape[-1] > FLASH_MAX_HEAD_DIM or (module_is_causal and not torch.backends.cuda.flash_sdp_enabled())
        )
        and query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES
    ):
        return False
    if attention_mask is None:
        return True
    return (
        attention_mask.ndim == 4
        and (attention_mask.dtype == torch.bool or attention_mask.is_floating_point())
        and attention_mask.shape[0] in (1, query.shape[0])
        and attention_mask.shape[1] in (1, query.shape[1])
        and attention_mask.shape[2] in (1, query.shape[-2])
        and (attention_mask.shape[3] == 1 or attention_mask.shape[3] >= key.shape[-2])
    )


def _effective_dtype(tensor: torch.Tensor) -> torch.dtype:
    device_type = tensor.device.type
    if torch.is_autocast_enabled(device_type) and tensor.dtype != torch.float64:
        return torch.get_autocast_dtype(device_type)
    return tensor.dtype


def _to_varlen_qkv(tensor: torch.Tensor) -> torch.Tensor:
    """View ``[B, H, S, D]`` as ``[B * S, H, D]`` with last-dim stride 1 (zero-copy when ``B == 1``)."""
    transposed = tensor.transpose(1, 2)
    if transposed.shape[0] == 1:
        squeezed = transposed.squeeze(0)
        return squeezed if squeezed.stride(-1) == 1 else squeezed.contiguous()
    return transposed.reshape(-1, transposed.shape[2], transposed.shape[3]).contiguous()


def _fa2_sliding_serves(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | PackedDocumentMask | None,
    sliding_window: int | None,
    is_causal: bool,
) -> bool:
    """Whether a packed sliding-window call (causal or bidirectional) runs FA2 ``flash_attn_varlen_func`` directly on
    strided Q/K/V."""
    if not (
        isinstance(attention_mask, PackedDocumentMask)
        and attention_mask.causal == is_causal
        and attention_mask.sliding_window is not None
        and attention_mask.sliding_window > 0
        and (sliding_window is None or sliding_window == attention_mask.sliding_window)
        and query.shape[-2] > 0
        and query.shape[-2] == key.shape[-2] == value.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] == key.shape[-1] == value.shape[-1]
        and query.shape[-1] <= FLASH_MAX_HEAD_DIM
        and query.shape[-1] % 8 == 0
        and query.shape[1] % key.shape[1] == 0
        and key.shape[1] == value.shape[1]
    ):
        return False
    if torch.cuda.is_available() and not supports_flash_attention():
        return False
    q_dtype = _effective_dtype(query)
    if (
        q_dtype not in (torch.bfloat16, torch.float16)
        or _effective_dtype(key) != q_dtype
        or _effective_dtype(value) != q_dtype
    ):
        return False
    return _fa2_varlen_func() is not None


def _fa2_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_len: int,
    window: int,
    scaling: float,
    *,
    causal: bool = True,
) -> torch.Tensor:
    """Packed sliding-window attention (causal or bidirectional) via FA2 ``flash_attn_varlen_func`` with zero-copy
    strided Q/K/V when ``B == 1``. Returns ``[B, S, H, D]``."""
    batch, heads, seq_len, head_dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)
    q_var = _to_varlen_qkv(query)
    k_var = _to_varlen_qkv(key)
    v_var = _to_varlen_qkv(value)
    cu = (
        cu_seqlens
        if (cu_seqlens.device == query.device and cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous())
        else cu_seqlens.to(device=query.device, dtype=torch.int32).contiguous()
    )
    deterministic = flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled()
    fa2_varlen = _fa2_varlen_func()
    assert fa2_varlen is not None
    window_size = (window - 1, 0) if causal else (window - 1, window - 1)
    out = fa2_varlen(
        q_var,
        k_var,
        v_var,
        cu,
        cu,
        max_len,
        max_len,
        dropout_p=0.0,
        softmax_scale=scaling,
        causal=causal,
        window_size=window_size,
        deterministic=deterministic,
    )
    return out.reshape(batch, seq_len, heads, head_dim)


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | PackedDocumentMask | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Wide-head packed/long global calls on bucketed Q-tiled Tensor-Core varlen attention, other mem-efficient-only
    global calls within budget on matmul attention, masked causal calls on compiled FlexAttention, and the rest on
    ``sdpa``."""
    base_eligible = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
    )
    module_is_causal = getattr(module, "is_causal", False)
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling

    # Compact packed document masks on wide-head global layers go directly to bucketed Q-tiled Tensor-Core attention,
    # avoiding both [T, T] mask materialization and O(T^2) score buffers.
    if (
        base_eligible
        and isinstance(attention_mask, PackedDocumentMask)
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        and _varlen_serves(query, key, attention_mask)
    ):
        attention_mask.attach_varlen(kwargs.get("cu_seq_lens_q"), kwargs.get("max_length_q"))
        documents = mask_documents(attention_mask)
        if documents is not None:
            buckets = _cached_document_buckets(attention_mask, documents, query.shape[0], query.shape[-2])
            return _varlen_attention(query, key, value, documents, scale, buckets=buckets), None

    # Packed sliding-window calls (causal or bidirectional) on half-precision CUDA run FA2 varlen directly on
    # zero-copy strided Q/K/V (FA4's SM100 backward rejects local windows at head_dim=256), skipping FlexAttention
    # tile padding and SliceBackward.
    effective_causal = module_is_causal if is_causal is None else is_causal
    if base_eligible and _fa2_sliding_serves(query, key, value, attention_mask, sliding_window, effective_causal):
        assert isinstance(attention_mask, PackedDocumentMask)
        assert attention_mask.sliding_window is not None
        attention_mask.attach_varlen(kwargs.get("cu_seq_lens_q"), kwargs.get("max_length_q"))
        cu_seqlens, max_len = attention_mask.varlen_seqlens()
        return _fa2_sliding_attention(
            query,
            key,
            value,
            cu_seqlens,
            max_len,
            attention_mask.sliding_window,
            scale,
            causal=attention_mask.causal,
        ), None

    if base_eligible and _matmul_serves(query, key, value, attention_mask, sliding_window, module_is_causal):
        causal = module_is_causal if is_causal is None else is_causal
        return _matmul_global_attention(query, key, value, attention_mask, scale, causal), None

    flex_mask_eligible = (
        base_eligible
        and (module_is_causal or isinstance(attention_mask, PackedDocumentMask))
        and (
            attention_mask is None
            or isinstance(attention_mask, PackedDocumentMask)
            or attention_mask.dtype == torch.bool
        )
    )
    if flex_mask_eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        block_masks = row_block_masks(attention_mask)
        if block_masks is not None:
            return _block_sparse_attention(query, key, value, block_masks, scaling), None

    if (
        base_eligible
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
        and query.shape[-2] == key.shape[-2]
        and query.shape[1] % key.shape[1] == 0
    ):
        if attention_mask is None and query.shape[-2] > 0:
            causal = module_is_causal if is_causal is None else is_causal
            batch, seq_len = query.shape[0], query.shape[-2]
            cu_seqlens = torch.arange(0, (batch + 1) * seq_len, seq_len, dtype=torch.int32, device=query.device)
            documents = MaskDocuments(cu_seqlens, seq_len, causal=causal)
            return _varlen_attention(query, key, value, documents, scale), None
        if (
            attention_mask is not None
            and attention_mask.dtype == torch.bool
            and _varlen_serves(query, key, attention_mask)
        ):
            # The mask decides causality, as it does under SDPA.
            documents = mask_documents(attention_mask)
            if documents is not None:
                buckets = _cached_document_buckets(attention_mask, documents, query.shape[0], query.shape[-2])
                return _varlen_attention(query, key, value, documents, scale, buckets=buckets), None

    dense_mask = attention_mask.to_dense() if isinstance(attention_mask, PackedDocumentMask) else attention_mask
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, dense_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers (sliding windows, packed "
            "documents) on compiled block-sparse FlexAttention with O(T) masks, wide-head global layers on matmul "
            "or bucketed Q-tiled Tensor-Core varlen attention, the rest on SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    calls = {call for call in attention_calls(model) if _flex_runs(call)}
    decoder = backbone_with_layers(model)
    if decoder is not None:
        calls |= {call for call in attention_calls(decoder, include_non_causal=True) if _flex_runs(call)}
    return calls


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call plus the wide-head Q-tiled Triton kernels, so
    no rank compiles one mid-run, and record the deterministic mode they compiled under. Rank-local; the caller fences
    it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    calls = flex_attention_calls(model)
    has_wide = has_head_dim_beyond_flash(model.config)
    if not calls and not has_wide:  # no graph or kernel for a later mode to miss
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    calls = {call for call in calls if _flex_smem_supports(call.head_dim, call.v_head_dim, device)}
    if not calls and not has_wide:  # no graph or kernel for a later mode to miss
        return
    if has_wide:
        warm_wide_head_tiled_kernels(dtype=dtype, device=device)
    for call in sorted(calls, key=str):
        span = max(call.window or 0, _TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        block_masks = row_block_masks(mask[None, None])
        q_shape, k_shape = (1, call.heads, seq, call.head_dim), (1, call.kv_heads, seq, call.head_dim)
        v_shape = (1, call.kv_heads, seq, call.v_head_dim)
        for records_grad in (True, False):
            q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
            k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
            v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
            out = _block_sparse_attention(q, k, v, block_masks, call.scaling)
            if records_grad:
                out.sum().backward()
    if calls:
        _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
        logger.info(
            f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) "
            "(training and forward-only)"
        )


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
