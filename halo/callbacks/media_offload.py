"""Offload frozen unused vision/audio towers and projectors to CPU on text-only runs."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from torch.utils._pytree import tree_leaves
from transformers import TrainerCallback

from halo.models.introspection.module_tree import media_module_names
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and type(t.data) is torch.Tensor


def _empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _find_cuda_input_device(obj: object) -> torch.device | None:
    return next((leaf.device for leaf in tree_leaves(obj) if isinstance(leaf, torch.Tensor) and leaf.is_cuda), None)


def _offloadable_bytes(module: nn.Module) -> int | None:
    params, buffers = tuple(module.parameters()), tuple(module.buffers())
    if not params or any(type(b.data) is not torch.Tensor for b in buffers):
        return None
    if any(type(p) is not nn.Parameter or p.requires_grad or not _is_plain_cuda_tensor(p) for p in params):
        return None
    return sum({t.data_ptr(): t.nbytes for t in (*params, *buffers) if _is_plain_cuda_tensor(t)}.values())


class _OffloadedModule:
    def __init__(self, module: nn.Module):
        self.module, self.device = module, next(module.parameters()).device
        module.to("cpu")
        self.handle = module.register_forward_pre_hook(self._before_forward, with_kwargs=True)

    def restore(self, device=None):
        if self.handle is not None:
            self.module.to(device or self.device)
            self.handle.remove()
            self.handle = None

    def _before_forward(self, module, args, kwargs):
        if (device := _find_cuda_input_device((args, kwargs))) is not None:
            self.restore(device)


class UnusedMediaOffloadCallback(TrainerCallback):
    def __init__(self) -> None:
        self._records: dict[str, _OffloadedModule] = {}

    @property
    def offloaded_modules(self) -> list[str]:
        return list(self._records)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        base = base_transformers_model(model) if model is not None else None
        if not isinstance(base, nn.Module):
            return
        freed, newly = 0, []
        for name in media_module_names(base):
            sub = base.get_submodule(name)
            if name in self._records or (size := _offloadable_bytes(sub)) is None:
                continue
            freed += size
            self._records[name] = _OffloadedModule(sub)
            newly.append(name)
        if newly:
            _empty_cuda_cache()
            if is_global_main_process():
                logger.info(f"Offloaded unused frozen media modules {newly} to CPU (freed {freed / 2**30:.2f} GiB)")

    def on_train_end(self, args, state, control, model=None, **kwargs):
        for record in self._records.values():
            record.restore()
        self._records.clear()
