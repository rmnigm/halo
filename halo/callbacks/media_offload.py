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


def _is_plain_cuda_tensor(tensor: torch.Tensor) -> bool:
    """Plain unsharded CUDA tensor (excludes CPU tensors and FSDP2/TP DTensors)."""
    return tensor.is_cuda and type(tensor.data) is torch.Tensor


def _is_offloadable_media_module(module: nn.Module) -> bool:
    params = list(module.parameters())
    if not params:
        return False
    if not all(
        type(param) is nn.Parameter and not param.requires_grad and _is_plain_cuda_tensor(param) for param in params
    ):
        return False
    return all(type(buf.data) is torch.Tensor for buf in module.buffers())


def _find_cuda_input_device(obj: object) -> torch.device | None:
    for leaf in tree_leaves(obj):
        if isinstance(leaf, torch.Tensor) and leaf.is_cuda:
            return leaf.device
    return None


def _empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _install_restore_hook(module: nn.Module, on_restored: list[bool]) -> RemovableHandle:
    """One-shot pre-hook returning an offloaded submodule to the first CUDA input's device if invoked."""
    handle_box: list[RemovableHandle] = []

    def _restore_on_forward(target: nn.Module, hook_args: tuple, hook_kwargs: dict) -> None:
        device = _find_cuda_input_device((hook_args, hook_kwargs))
        if device is None:
            return
        target.to(device)
        on_restored[0] = True
        for handle in handle_box:
            handle.remove()
        handle_box.clear()

    handle = module.register_forward_pre_hook(_restore_on_forward, with_kwargs=True)
    handle_box.append(handle)
    return handle


def _module_cuda_bytes(module: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for tensor in (*module.parameters(), *module.buffers()):
        if not _is_plain_cuda_tensor(tensor):
            continue
        ptr = tensor.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += tensor.numel() * tensor.element_size()
    return total


class UnusedMediaOffloadCallback(TrainerCallback):
    """Move frozen unused media towers and projectors to CPU at train begin, restore lazily on call, and restore
    any still-offloaded modules at train end."""

    def __init__(self) -> None:
        self.offloaded_modules: list[str] = []
        self._handles: list[RemovableHandle] = []
        self._offloaded_records: list[tuple[nn.Module, torch.device, RemovableHandle, list[bool]]] = []

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        base = base_transformers_model(model)
        if not isinstance(base, nn.Module):
            return
        freed_bytes = 0
        newly_offloaded: list[str] = []
        for name in media_module_names(base):
            if name in self.offloaded_modules:
                continue
            submodule = base.get_submodule(name)
            if not _is_offloadable_media_module(submodule):
                continue
            orig_device = next(submodule.parameters()).device
            freed_bytes += _module_cuda_bytes(submodule)
            submodule.to("cpu")
            restored_flag = [False]
            handle = _install_restore_hook(submodule, restored_flag)
            self._handles.append(handle)
            self._offloaded_records.append((submodule, orig_device, handle, restored_flag))
            self.offloaded_modules.append(name)
            newly_offloaded.append(name)
        if newly_offloaded:
            _empty_cuda_cache()
            if is_global_main_process():
                logger.info(
                    f"Offloaded unused frozen media modules {newly_offloaded} to CPU "
                    f"(freed {freed_bytes / 2**30:.2f} GiB)"
                )

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if not self._offloaded_records:
            return
        for submodule, orig_device, handle, restored_flag in self._offloaded_records:
            handle.remove()
            if not restored_flag[0]:
                submodule.to(orig_device)
                restored_flag[0] = True
        self._offloaded_records.clear()
        self._handles.clear()
        self.offloaded_modules.clear()
