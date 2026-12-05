"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call. The body is
stdlib-only, but importing it runs ``halo/__init__.py``."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import Literal, TypeGuard, get_args, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60
# Default device memory fraction selective gradient checkpointing may fill on dense runs.
DEFAULT_SELECTIVE_GC_BUDGET_FRACTION = 0.90

FrozenFP8BaseMode = Literal["off", "bf16_bwd", "fp8_bwd"]
FROZEN_FP8_BASE_MODES: tuple[str, ...] = get_args(FrozenFP8BaseMode)
DEFAULT_FROZEN_FP8_BASE_MODE: FrozenFP8BaseMode = "fp8_bwd"
FrozenNVFP4BaseMode = Literal["off", "mlp", "all"]

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    raw = os.environ.get(name)
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()


def muse_glimmer_fused_head_enabled() -> bool:
    """Fused chunked softcapped linear cross-entropy for Muse Glimmer training forwards."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_HEAD", default=True)


def muse_glimmer_sparse_head_enabled() -> bool:
    """Compact supervised tokens before Muse Glimmer's fused head GEMM on frozen heads at >= 128 positions."""
    return env_flag("HALO_MUSE_GLIMMER_SPARSE_HEAD", default=True)


def offload_unused_vision_enabled() -> bool:
    """Move frozen unused media towers and projectors to CPU on text-only runs."""
    return env_flag("HALO_OFFLOAD_UNUSED_VISION", default=True)


def selective_gc_enabled() -> bool:
    """Relax per-layer gradient checkpointing from step 2's measured memory, preferring full-attention layers kept."""
    return env_flag("HALO_SELECTIVE_GC", default=True)


def selective_gc_budget_fraction() -> float:
    """Device memory fraction selective gradient checkpointing may fill (in ``(0, 1]``); out-of-range warns."""
    value = env_positive_float("HALO_SELECTIVE_GC_BUDGET_FRACTION", DEFAULT_SELECTIVE_GC_BUDGET_FRACTION)
    if value > 1.0:
        logger.warning(
            f"Ignoring HALO_SELECTIVE_GC_BUDGET_FRACTION={value!r} (expected a fraction in (0, 1]); "
            f"using {DEFAULT_SELECTIVE_GC_BUDGET_FRACTION}."
        )
        return DEFAULT_SELECTIVE_GC_BUDGET_FRACTION
    return value


def muse_glimmer_fused_norms_enabled() -> bool:
    """Whether Muse Glimmer's centered and unweighted RMSNorms run on the fused CUDA kernels."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_NORMS", True)


def muse_glimmer_fused_mlp_enabled() -> bool:
    """Whether Muse Glimmer's SiLU MLP combines gate and up through ``GluCombine.silu()``."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_MLP", True)


def muse_glimmer_fused_attn_enabled() -> bool:
    """Whether Muse Glimmer's attention runs fused QK-norm/RoPE and sigmoid output gating on CUDA."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_ATTN", True)


def muse_glimmer_fused_fp8_act_enabled() -> bool:
    """Whether Muse Glimmer producers emit row-wise FP8 inputs for frozen CUDA projections."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_FP8_ACT", True)


def muse_glimmer_fp8_saved_gate_up_enabled() -> bool:
    """Whether eligible CUDA MLPs save packed gate/up in FP8 for backward."""
    return env_flag("HALO_MUSE_GLIMMER_FP8_SAVED_GATE_UP", True)


def muse_glimmer_fused_bwd_amax_enabled() -> bool:
    """Whether Muse Glimmer sandwich backwards emit the projection gradient's absolute maximum."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_BWD_AMAX", True)


def muse_glimmer_fused_glu_nvfp4_enabled() -> bool:
    """Whether Muse Glimmer's packed SiLU backward fuses NVFP4 gradient quantization for frozen FP8 gate/up bases."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_GLU_NVFP4", True)


def frozen_fp8_base_mode() -> FrozenFP8BaseMode:
    """Row-wise FP8 E4M3 mode for frozen packed/standalone LoRA base weights (``off``, ``bf16_bwd``, ``fp8_bwd``);
    invalid values warn once and fall back to ``fp8_bwd``."""
    raw = env_str("HALO_FROZEN_FP8_BASE")
    if not _is_set(raw):
        return DEFAULT_FROZEN_FP8_BASE_MODE
    value = raw.strip().lower()
    if value in FROZEN_FP8_BASE_MODES:
        return value  # type: ignore[return-value]
    if "HALO_FROZEN_FP8_BASE" not in _warned_flags:
        _warned_flags.add("HALO_FROZEN_FP8_BASE")
        logger.warning(
            f"Ignoring invalid HALO_FROZEN_FP8_BASE={raw!r} "
            f"(expected one of {', '.join(FROZEN_FP8_BASE_MODES)}); using {DEFAULT_FROZEN_FP8_BASE_MODE!r}."
        )
    return DEFAULT_FROZEN_FP8_BASE_MODE


def frozen_nvfp4_base_mode() -> FrozenNVFP4BaseMode:
    """Return the frozen NVFP4 projection scope; reject unknown values."""
    value = env_str("HALO_FROZEN_NVFP4_BASE", "off").strip().lower() or "off"
    if value == "off" or value == "mlp" or value == "all":
        return value
    raise ValueError("HALO_FROZEN_NVFP4_BASE must be 'off', 'mlp' or 'all'.")


def frozen_nvfp4_hadamard_enabled() -> bool:
    """Apply 16-point Walsh-Hadamard block rotation inside NVFP4 quantization and dequantization."""
    return env_flag("HALO_FROZEN_NVFP4_HADAMARD", default=False)


def frozen_fp8_bwd_nvfp4_enabled() -> bool:
    """Cache NVFP4 backward weights for ``FrozenFP8Weight`` (``fp8_bwd`` mode) on Blackwell SM100+; ignored on
    unsupported devices."""
    return env_flag("HALO_FROZEN_FP8_BWD_NVFP4", default=True)


def frozen_fp8_bwd_nvfp4_streaming_enabled() -> bool:
    """Quantize uncached ``FrozenFP8Weight`` backward weights to NVFP4 on the fly in ``fp8_bwd`` mode on Blackwell
    SM100+ with zero extra static memory."""
    return env_flag("HALO_FROZEN_FP8_BWD_NVFP4_STREAMING", default=True)
