"""Offload frozen unused vision/audio towers and projectors to CPU on text-only runs."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from torch.utils._pytree import tree_leaves
from torch.utils.hooks import RemovableHandle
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


def _is_offloadable(module: nn.Module) -> bool:
    params = list(module.parameters())
    return (
        bool(params)
        and all(type(p) is nn.Parameter and not p.requires_grad and _is_plain_cuda_tensor(p) for p in params)
        and all(type(b.data) is torch.Tensor for b in module.buffers())
    )


def _install_restore_hook(module: nn.Module, restored: list[bool]) -> RemovableHandle:
    handle_box: list[RemovableHandle] = []

    def _restore(target: nn.Module, hook_args: tuple, hook_kwargs: dict) -> None:
        if (dev := _find_cuda_input_device((hook_args, hook_kwargs))) is None:
            return
        target.to(dev)
        restored[0] = True
        for h in handle_box:
            h.remove()
        handle_box.clear()

    handle = module.register_forward_pre_hook(_restore, with_kwargs=True)
    handle_box.append(handle)
    return handle


def _module_cuda_bytes(module: nn.Module) -> int:
    seen: set[int] = set()
    return sum(
        t.numel() * t.element_size()
        for t in (*module.parameters(), *module.buffers())
        if _is_plain_cuda_tensor(t) and (ptr := t.data_ptr()) not in seen and not seen.add(ptr)
    )


class UnusedMediaOffloadCallback(TrainerCallback):
    """Move frozen unused media towers and projectors to CPU at train begin and restore lazily or at train end."""

    def __init__(self) -> None:
        self.offloaded_modules: list[str] = []
        self._records: list[tuple[nn.Module, torch.device, RemovableHandle, list[bool]]] = []

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        base = base_transformers_model(model) if model is not None else None
        if not isinstance(base, nn.Module):
            return
        freed, newly = 0, []
        for name in media_module_names(base):
            if name in self.offloaded_modules or not _is_offloadable(sub := base.get_submodule(name)):
                continue
            orig_dev = next(sub.parameters()).device
            freed += _module_cuda_bytes(sub)
            sub.to("cpu")
            restored = [False]
            self._records.append((sub, orig_dev, _install_restore_hook(sub, restored), restored))
            self.offloaded_modules.append(name)
            newly.append(name)
        if newly:
            _empty_cuda_cache()
            if is_global_main_process():
                logger.info(f"Offloaded unused frozen media modules {newly} to CPU (freed {freed / 2**30:.2f} GiB)")

    def on_train_end(self, args, state, control, model=None, **kwargs):
        for sub, orig_dev, handle, restored in self._records:
            handle.remove()
            if not restored[0]:
                sub.to(orig_dev)
                restored[0] = True
        self._records.clear()
        self.offloaded_modules.clear()
