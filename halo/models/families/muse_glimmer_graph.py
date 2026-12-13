"""Single-stream CUDA graph replay for dense Muse Glimmer decoder training."""

from __future__ import annotations

import logging
from weakref import WeakKeyDictionary

import torch
from torch.autograd.function import once_differentiable

from halo.env import frozen_fp8_base_enabled, frozen_fp8_bwd_nvfp4_enabled, muse_glimmer_cudagraph_enabled
from halo.kernels.lora_dropout_linear import is_plain_tensor, lora_dropout_seed_salt
from halo.models.packed_lora import has_module_hooks, is_fsdp_module, iter_frozen_fp8_weights
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

_MAX_TOKENS = 1024
_graphs = WeakKeyDictionary()


class _DecoderGraph:
    def __init__(self, signature):
        self.signature = signature
        self.key = None
        self.busy = False

    def capture(self, model, h, cos, sin, params, weights):
        device = h.device
        self.static_h = h.detach().clone().requires_grad_(h.requires_grad)
        self.static_cos, self.static_sin = cos.clone(), sin.clone()
        self.static_seed_salt = torch.zeros(1, device=device, dtype=torch.int64)
        self.seed_salt_cpu = torch.zeros(1, device="cpu", dtype=torch.int64, pin_memory=True)
        self.salt_copied = torch.cuda.Event()
        self.static_grad_out = torch.zeros_like(h)
        grad_inputs = (self.static_h, *params) if h.requires_grad else params

        def run_layers():
            hidden = self.static_h
            rotary = self.static_cos, self.static_sin
            for i, layer in enumerate(model.layers):
                hidden = layer(
                    hidden,
                    position_embeddings=rotary if model.config.layer_rope_theta[i] else None,
                    attention_mask=None,
                    position_ids=None,
                )
            return model.norm(hidden)

        def gradients(out):
            return torch.autograd.grad((out,), grad_inputs, (self.static_grad_out,))

        snapshots = [(w, None if w.dgu_amax_ema is None else w.dgu_amax_ema.clone()) for w in weights]
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device)
        stream.wait_stream(current)
        torch.cuda.empty_cache()
        pool = torch.cuda.graph_pool_handle()
        self.fwd_graph, self.bwd_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        warn = torch._C._warn_on_accumulate_grad_stream_mismatch()
        torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
        try:
            with (
                torch.cuda.stream(stream),
                lora_dropout_seed_salt(self.static_seed_salt),
                torch.autocast(
                    "cuda", torch.get_autocast_dtype("cuda"), torch.is_autocast_enabled("cuda"), cache_enabled=False
                ),
            ):
                with torch.random.fork_rng(devices=[device]):
                    for _ in range(2):
                        gradients(run_layers())
                with torch.cuda.graph(self.fwd_graph, pool=pool, stream=stream):
                    out = run_layers()
                with torch.cuda.graph(self.bwd_graph, pool=pool, stream=stream):
                    grads = gradients(out)
                self.static_out = out.detach()
                self.static_grad_h = grads[0] if h.requires_grad else None
                self.static_param_grads = grads[int(h.requires_grad) :]
        finally:
            torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(warn)
            current.wait_stream(stream)
            for weight, saved in snapshots:
                if saved is None:
                    weight.dgu_amax_ema = None
                else:
                    weight.dgu_amax_ema.copy_(saved)


class _GraphedDecoderStack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, cos, sin, state, *params):
        ctx.state = state
        state.busy = True
        state.static_h.copy_(h)
        state.static_cos.copy_(cos)
        state.static_sin.copy_(sin)
        # A mask-free caller need not have synchronized since the previous pinned copy.
        state.salt_copied.synchronize()
        state.seed_salt_cpu.random_()
        state.static_seed_salt.copy_(state.seed_salt_cpu, non_blocking=True)
        state.salt_copied.record()
        state.fwd_graph.replay()
        return state.static_out.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        state = ctx.state
        del ctx.state
        state.static_grad_out.copy_(grad_out)
        state.bwd_graph.replay()
        state.busy = False
        grad_h = state.static_grad_h
        return (grad_h.clone() if grad_h is not None else None, None, None, None, *state.static_param_grads)


def _eligible(model, h, kw):
    return (
        model.training
        and torch.is_grad_enabled()
        and muse_glimmer_cudagraph_enabled()
        and h.is_cuda
        and h.dtype in (torch.bfloat16, torch.float16)
        and h.ndim == 3
        and 0 < h.size(0) * h.size(1) <= _MAX_TOKENS
        and is_plain_tensor(h)
        and kw.get("return_dict", model.config.return_dict)
        and not kw.get("output_attentions", model.config.output_attentions)
        and not kw.get("output_hidden_states", model.config.output_hidden_states)
        and not is_multi_rank_run()
        and not is_fsdp_module(model)
        and not has_module_hooks(model)
        and not has_module_hooks(model.norm)
        and len(model.layers) == model.config.num_hidden_layers
        and not any(getattr(layer, "gradient_checkpointing", False) for layer in model.layers)
        and not any(has_module_hooks(module) for module in model.layers.modules())
    )


def clear_decoder_graph(model) -> None:
    if _graphs.get(model) is not None:
        _graphs.pop(model, None)


def can_graph_decoder(model, h, kw) -> bool:
    """Fast pure-Python pre-check before inspecting batch masks or varlen metadata."""
    if model in _graphs and _graphs[model] is None:
        return False
    return _eligible(model, h, kw)


def graphed_decoder(model, h, kw, *, dense: bool):
    """Return the replayed hidden states, or None to run the original forward."""
    if model in _graphs and _graphs[model] is None:
        return None
    if not dense or not _eligible(model, h, kw):
        _graphs.pop(model, None)
        return None
    signature = (h.shape, h.dtype, h.device, h.requires_grad, torch.cuda.current_stream(h.device))
    state = _graphs.get(model)
    if state is None or state.signature != signature:
        # The first uncheckpointed backward initializes projection plans and NVFP4 state.
        _graphs[model] = _DecoderGraph(signature)
        return None
    if state.busy:
        return None

    parameters = tuple(p for mod in (*model.layers, model.norm) for p in mod.parameters())
    params = tuple(p for p in parameters if p.requires_grad)
    if (not params and not h.requires_grad) or any(
        p.device != h.device or not is_plain_tensor(p) or p._backward_hooks or p._post_accumulate_grad_hooks
        for p in parameters
    ):
        _graphs.pop(model)
        return None
    weights = tuple(w for _, w in iter_frozen_fp8_weights(model))
    key = (
        tuple((p.data_ptr(), p.shape, p.dtype, p.stride(), p.requires_grad) for p in parameters),
        tuple(
            (
                id(w),
                w.w_fp8.data_ptr(),
                w.has_bwd_cache,
                id(w.w_col_cache),
                id(w.w_nvfp4_bwd_cache),
                id(w.dgu_amax_ema),
            )
            for w in weights
        ),
        torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None,
        frozen_fp8_base_enabled(),
        frozen_fp8_bwd_nvfp4_enabled(),
    )
    if state.key is not None and state.key != key:
        _graphs[model] = _DecoderGraph(signature)
        return None
    positions = torch.arange(h.size(1), device=h.device).unsqueeze(0)
    cos, sin = model.rotary_emb(h, positions)
    if state.key is None:
        try:
            with torch.cuda.device(h.device):
                state.capture(model, h, cos, sin, params, weights)
        except Exception:
            _graphs[model] = None
            logger.warning(
                "Muse Glimmer CUDA graph capture failed. Using eager execution for this model.", exc_info=True
            )
            return None
        state.key = key
        logger.info("Captured Muse Glimmer decoder CUDA graphs for %s", tuple(h.shape))
    return _GraphedDecoderStack.apply(h, cos, sin, state, *params)
