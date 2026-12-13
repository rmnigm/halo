"""Muse Glimmer eager math, activation producers, packed PEFT lifecycle and patched dispatch."""

from copy import deepcopy
from functools import partial
from inspect import signature
from operator import attrgetter
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.fsdp import FSDPModule
from transformers.integrations import flash_attention as fa

from halo import env
from halo.kernels import frozen_lora_linear as fl
from halo.kernels import lora_dropout_linear as lora
from halo.kernels import muse_glimmer as mk
from halo.kernels.muse_glimmer_head import _SPARSE_COMPACTION_MIN_TOKENS
from halo.models import packed_lora as pl
from halo.models.families import muse_glimmer as mg
from tests.common import muse_glimmer_fixtures as fx
from tests.common.triton_inspection import assert_bytes

BF16 = torch.bfloat16
_MLP, _ATTN = mg._PACKED_MLP_ATTR, mg._PACKED_ATTN_ATTR
_resolve = partial(pl.resolve_packable_projections, require_cuda=False)
_zeros = partial(torch.zeros, dtype=BF16)
_double = partial(torch.randn, dtype=torch.float64, requires_grad=True)
_close = torch.testing.assert_close
_layers = attrgetter("model.language_model.layers")


@pytest.mark.parametrize("kind", ["norm", "sandwich", "sigmoid", "silu"])
@pytest.mark.parametrize("case", ["finite", "nonfinite", "empty"])
def test_fp8_producer(kind, case):
    values = fx.fp8_inputs(kind, 31, nonfinite=case == "nonfinite")
    values = tuple(t[:0] if case == "empty" and t.ndim == 2 else t.requires_grad_(case == "finite") for t in values)
    refs = deepcopy(values)
    out, pair, _ = fx.fp8_producer(kind, values, fused=True)
    ref, _, _ = fx.fp8_producer(kind, refs, fused=False)
    assert not any(t.requires_grad for t in pair)
    assert_bytes((*out, *pair), (*ref, *fl.quantize_rowwise_fp8(ref[-1].detach())))
    if case == "empty":
        assert all(t.shape == (0, 31) for t in (*out, pair[0])) and pair[1].shape == (0, 1)
    elif case == "nonfinite":
        assert all(torch.isnan(t[2].float()).all() for t in pair)
    else:
        torch.autograd.backward(out + ref, tuple(map(torch.ones_like, out + ref)))
        assert_bytes((a.grad for a in values), (b.grad for b in refs))


def test_fp8_saved_guards(monkeypatch):
    x, w = _zeros(2048, 16, requires_grad=True), _zeros(16)
    fw, train = fl.FrozenFP8Weight.from_tensor(_zeros(16, 16)), w.clone().requires_grad_()
    with pytest.raises(ValueError, match="CUDA"):
        fl.fp8_rowwise_forward(x[:2], fw, fl.quantize_rowwise_fp8(x[:2].detach()))
    for shape in ((), (3,), (2, 0), (2, 65538), (2, 16)):
        with pytest.raises(ValueError, match="even last dimension|CUDA BF16/FP16"):
            mk.packed_silu_mul_with_fp8_saved(_zeros(shape))
    gates = [_zeros(0, 2 * width) for width in (0, 1, 127, 19968, 32768, 32769)]
    assert not any(map(mk.supports_fp8_saved_gate_up, gates))
    with patch.object(mk, "_can_run_triton", return_value=True):
        assert list(map(mk.supports_fp8_saved_gate_up, gates)) == [False, True, True, True, True, False]
        for dt in (torch.float32, torch.float64):
            with pytest.raises(ValueError, match="CUDA BF16/FP16"):
                mk.packed_silu_mul_with_fp8_saved(torch.zeros(2, 16, dtype=dt))
    save, fuse = mk._can_save_fp8_norm_hat, mk.can_fuse_norm_nvfp4_bwd
    assert not save(x, w, 16) and not fuse(x, w, fw)
    for name in ("supports_frozen_fp8_device", "supports_frozen_nvfp4_device", "fp8_weight_uses_nvfp4_bwd"):
        monkeypatch.setattr(mk, name, lambda _: True)
    with patch.object(torch.Tensor, "is_cuda", True):
        for a, b in ((x, w), (x[:-1], w), (x, train), (x.float(), w)):
            assert save(a, b, 16) == fuse(a, b, fw) == (a is x and b is w)
        assert not save(x, w, 0) and not fuse(x, w, fw, train)
        with torch.no_grad():
            assert not save(x, w, 16) and save(x, w, 16, grad_enabled=True)
        with env.env_pinned("HALO_FROZEN_FP8_BASE", "0"):
            assert not save(x, w, 16)


def test_qkvg_guards():
    x, c, s = _zeros(1, 4, 96), torch.ones(1, 4, 16, dtype=BF16), _zeros(1, 4, 16)
    fuse = partial(mk.can_fuse_qkvg_norm_rope_inplace, head_dim=16, qk_scale_factor=3.87)
    split = partial(mk.qkvg_split_norm_rope_inplace, eps=1e-5, qkvg_dims=(32, 16, 16, 32), **fuse.keywords)
    assert not fuse(x, c, s)
    with pytest.raises(ValueError, match="contiguous CUDA BF16/FP16"):
        split(x, c, s)
    with patch.object(mk, "_can_run_triton", return_value=True):
        assert fuse(x, c, s) and fuse(x, None, None)
        assert not fuse(x.float(), c, s) and not fuse(x[..., ::2], c, s) and not fuse(x, c.clone().requires_grad_(), s)
        with pytest.raises(ValueError, match="incompatible"):
            split(x, c, s, qkvg_dims=(32, 32, 16, 32))
        out = split(_zeros(1, 0, 96, requires_grad=True), None, None)
        assert [t.shape for t in out] == [(1, 0, 2, 16), (1, 0, 1, 16), (1, 0, 1, 16), (1, 0, 32)]
        assert all(t._base is None for t in out)


@pytest.mark.parametrize("case", ["flag_off", "cpu", "owner_hook", "projection_hook", "trainable", "fp8_off"])
def test_fp8_consumer_guards(case):
    owner = nn.ModuleDict({"proj": nn.Linear(64, 32, bias=False, dtype=BF16)}).requires_grad_(case == "trainable")
    if "hook" in case:
        (owner if case == "owner_hook" else owner.proj).register_forward_hook(lambda *_: None)
    with (
        patch.object(torch.Tensor, "is_cuda", case != "cpu"),
        env.env_pinned("HALO_MUSE_GLIMMER_KERNELS", str(int(case != "flag_off"))),
        env.env_pinned("HALO_FROZEN_FP8_BASE", str(int(case != "fp8_off"))),
        patch.object(mg, "resolve_packable_projections", wraps=_resolve) as resolve,
    ):
        assert mg._resolve_fp8_consumer(owner, "_fp8", (owner.proj,), _zeros(2, 64)) is None
        assert resolve.call_count == int(case in ("projection_hook", "trainable"))


def _check(fn, ref, *inputs):
    _close(fn(*inputs), ref, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(fn, inputs)


@pytest.mark.parametrize("train", [False, True])
def test_norm_gradcheck(train):
    torch.manual_seed(0)
    for shape in ((2, 7, 13), (3, 16)):
        x, w = _double(*shape), (_double(shape[-1], requires_grad=False) * 0.2).requires_grad_(train)
        _check(partial(mk.centered_rms_norm, eps=1e-5), fx.ref_rms(x, w, 1e-5), x, w)
    s, r = _double(2, 4, 15), _double(2, 4, 15)
    wp, pre = ((_double(15, requires_grad=False) * 0.2).requires_grad_(train) for _ in range(2))
    h = r + fx.ref_rms(s, wp, 1e-8)
    _check(partial(mk.fused_post_norm_add, eps_post=1e-8), h, s, r, wp)
    ref = h, fx.ref_rms(h, pre, 1e-5)
    _check(lambda a, b, c, d: mk.fused_post_norm_add_pre_norm(a, b, c, 1e-8, d, 1e-5), ref, s, r, wp, pre)


@pytest.mark.parametrize("head_first", [True, False])
@pytest.mark.parametrize("rope_batch", [0, 1, 2])
def test_qk_gradcheck(head_first, rope_batch):
    torch.manual_seed(0)
    q, k = (_double(2, 5, h, 8) for h in (4, 2))
    angle = _double(rope_batch, 5, 4, requires_grad=False).repeat(1, 1, 2)
    rope = (angle.cos(), angle.sin()) if rope_batch else (None, None)
    ref = fx.ref_qk(q, k, *rope, 1e-5, 3.87, head_first=head_first)
    _check(lambda a, b: mk.qk_norm_rope(a, b, *rope, 1e-5, 3.87, head_first=head_first), ref, q, k)


def test_eager_gradients_empty_and_invalid_inputs():
    torch.manual_seed(0)
    res, sub, cot = _double(2, 5, 19), _double(2, 5, 19), _double(2, 5, 19, requires_grad=False)
    snap = cot.clone()
    (res + mk.centered_rms_norm(sub, _double(19, requires_grad=False) * 0.1, 1e-8)).backward(cot)
    assert torch.equal(cot, snap) and torch.equal(res.grad, snap)
    a = _double(2, 5, 13)
    for g in (_double(2, 5, 13), _double(2, 5, 32, requires_grad=False)[..., 19:].requires_grad_()):
        _check(mk.sigmoid_mul, a * g.sigmoid(), a, g)
    x, w = _double(2, 3, 6), _double(9, 6, requires_grad=False)
    a, b, c, d = _double(2, 3, 2), _double(4, 2), _double(2, 3, 3), _double(5, 3)
    apply = fl.FrozenLinearWithLoRA.apply
    ref = x @ w.T + torch.cat([2 * (a @ b.T), 0.75 * (c @ d.T)], -1)
    _check(lambda x, *args: apply(x, w, ((0, 4, 2.0), (4, 5, 0.75)), *args), ref, x, a, b, c, d)
    out = apply(_double(2, 0, 6), w, ((0, 4, 1.5),), _double(2, 0, 2), b)
    out.sum().backward()
    assert out.shape == (2, 0, 9) and torch.equal(b.grad, torch.zeros_like(b))
    x, r, w = (_zeros(shape, requires_grad=True) for shape in ((2, 0, 16), (2, 0, 16), (16,)))
    assert mk.centered_rms_norm(x, w, 1e-5).shape == mk.fused_post_norm_add(x, r, w, 1e-8).shape == x.shape
    assert mk.sigmoid_mul(x, r).shape == mk.fused_post_norm_add_pre_norm(x, r, w, 1e-8, w, 1e-5)[0].shape == x.shape
    q, k, c = _zeros(2, 0, 4, 8), _zeros(2, 0, 2, 8), _zeros(2, 0, 8)
    a, b = mk.qk_norm_rope(q, k, c, c, 1e-5, 3.87)
    assert a.shape == (2, 4, 0, 8) and b.shape == (2, 2, 0, 8)
    q, k, c = torch.randn(1, 2, 4, 8), torch.randn(1, 2, 2, 8), torch.ones(1, 2, 8)
    for fn, args, why in (
        (mk.centered_rms_norm, (torch.randn(2, 16), w[:15], 1e-5), "weight shape"),
        (mk.fused_post_norm_add, (torch.randn(2, 16), torch.randn(3, 16), w, 1e-8), "does not match"),
        (mk.qk_norm_rope, (q, k, c, None, 1e-5, 3.87), "both cos and sin"),
        (mk.qk_norm_rope, (q[..., :7], k[..., :7], c[..., :7], c[..., :7], 1e-5, 3.87), "even head_dim"),
        (mk.sigmoid_mul, (torch.randn(2, 4, 8), torch.randn(2, 4, 16)), "does not match"),
    ):
        with pytest.raises(ValueError, match=why):
            fn(*args)


@pytest.mark.parametrize("dropout", [None, 0.0, 0.05])
def test_packing_and_safetensors(tmp_path, dropout):
    base = fx.tiny_muse(seed=11).requires_grad_(False)
    model = base if dropout is None else fx.muse_lora(base, dropout, alpha=12)
    layer = _layers(model if dropout is None else model.base_model.model)[0]
    x = torch.randn(2, 6, layer.hidden_size, requires_grad=True)
    fx.check_packed(layer.mlp, _MLP, fx.gate_up, x)
    fx.check_packed(layer.self_attn, _ATTN, fx.qkvg, x)
    mlp, gate = layer.mlp, layer.mlp.gate_proj
    if dropout is None:
        sd = model.state_dict()
        g, u = (f"model.language_model.layers.0.mlp.{p}_proj.weight" for p in ("gate", "up"))
        assert len({t.untyped_storage().data_ptr() for t in (sd[g], sd[u], getattr(mlp, _MLP))}) == 3
        save_file(sd, tmp_path / "plain.safetensors")
        assert torch.equal(load_file(tmp_path / "plain.safetensors")[g], gate.weight)
        model.save_pretrained(tmp_path / "hf")
        assert torch.equal(_layers(type(model).from_pretrained(tmp_path / "hf"))[0].mlp.gate_proj.weight, gate.weight)
        model.cpu()
        assert not hasattr(mlp, _MLP) and gate.weight.storage_offset() == 0
        gate.__class__ = type("FSDPLinear", (FSDPModule, type(gate)), {})
        assert pl.is_fsdp_module(gate) and _resolve(mlp, _MLP, fx.gate_up(mlp), x) is None
    elif not dropout:
        resolve = partial(_resolve, mlp, _MLP, fx.gate_up(mlp), x)
        for fn, state in ((gate.base_layer.weight.requires_grad_, False), (gate.enable_adapters, True)):
            fn(not state)
            assert resolve() is None
            fn(state)
        gate.merge()
        assert resolve() is None
        gate.unmerge()
        with gate.register_forward_hook(lambda *_: None):
            assert resolve() is None
        save_file(deepcopy(model).merge_and_unload().state_dict(), tmp_path / "merged.safetensors")


def test_mixed_adapter_order():
    base = fx.tiny_muse(BF16, seed=37).requires_grad_(False)
    config = partial(LoraConfig, r=4, target_modules=r".*language_model\.layers\.0\.mlp\.(gate_proj|up_proj)")
    pm = get_peft_model(base, config(lora_alpha=8), adapter_name="a_bf16")
    pm.add_adapter("a_fp32", config(lora_alpha=12))
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_" in n:
                p.data = p.normal_(std=0.1).to(BF16 if "a_bf16" in n else torch.float32)
    mlp = _layers(pm.base_model.model)[0].mlp
    ps = fx.gate_up(mlp)
    for order in (["a_bf16", "a_fp32"], ["a_fp32", "a_bf16"]):
        for proj in ps:
            proj.set_adapter(order)
        x = torch.randn(2, 5, mlp.hidden_size, dtype=BF16, requires_grad=True)
        ref = torch.cat([p(x) for p in deepcopy(ps)], -1)
        out = pl.run_packed_projection(mlp, _MLP, ps, x, require_cuda=False, use_fp8=False)
        grad = partial(torch.autograd.grad, inputs=x, grad_outputs=torch.randn_like(ref))
        _close(grad(out), grad(ref), atol=0.05, rtol=0.02)


def test_warmup_and_env():
    model = fx.tiny_muse()
    with (
        env.env_pinned("HALO_FROZEN_FP8_BASE", "0"),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(mk, "_device_supports_bf16", return_value=True),
        patch.object(mk, "_model_cuda_dtypes", return_value=(torch.device("cpu"), torch.float32, torch.float32)),
        patch.object(mk, "centered_rms_norm", wraps=mk.centered_rms_norm) as norm,
        patch.object(mk, "fused_post_norm_add_pre_norm", wraps=mk.fused_post_norm_add_pre_norm) as sandwich,
        patch.object(mk, "sigmoid_mul", wraps=mk.sigmoid_mul) as gate,
    ):
        mk.warm_muse_glimmer_kernels(model)
    assert all({c.args[1].requires_grad for c in spy.call_args_list} == {True, False} for spy in (sandwich, gate))
    assert {c.args[0].dtype for c in norm.call_args_list} == {torch.float32, BF16}
    flags = env.muse_glimmer_kernels_enabled, env.muse_glimmer_fused_head_enabled, env.frozen_fp8_base_enabled
    for fn in (*flags, env.frozen_fp8_bwd_nvfp4_enabled):
        for raw in ("", "0", "1"):
            with env.env_pinned("HALO_" + fn.__name__.removesuffix("_enabled").upper(), raw):
                assert fn() is (raw != "0")
    assert env.DEFAULT_SELECTIVE_GC_BUDGET_FRACTION == 0.9 and _SPARSE_COMPACTION_MIN_TOKENS == 2048


@pytest.mark.parametrize("consumer", [None, object()])
@pytest.mark.parametrize("dtype", [BF16, torch.float16, torch.float32])
def test_mlp_dispatch_and_activation_replacement(consumer, dtype):
    mlp = _layers(fx.tiny_muse(dtype))[0].mlp
    x = torch.randn(2, 3, mlp.hidden_size, dtype=dtype)
    gu = torch.zeros(6, 2 * mlp.intermediate_size, dtype=dtype)
    save = consumer is not None and dtype != torch.float32
    saved = (gu.to(torch.float8_e4m3fn), torch.ones(6, 2)) if save else None
    y = gu.chunk(2, -1)[0]
    pair = fl.quantize_rowwise_fp8(y) if consumer else None
    with (
        patch.object(type(mlp), "forward", type(mlp).forward),
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(mg, "fused_glu_enabled", return_value=True),
        patch.object(mg, "_resolve_fp8_consumer", return_value=consumer),
        patch.object(mg, "run_packed_projection", side_effect=(gu, x)) as project,
        patch.object(mg, "packed_silu_mul_fused", return_value=(y, pair, saved)) as fused,
    ):
        mg._patch_mlp()
        assert mlp(x) is x
        flags, opts = fused.call_args.kwargs, project.call_args.kwargs
        assert flags["emit_fp8"] is (consumer is not None) and flags["save_fp8_gu"] is save
        kind, t, *_ = opts["x_source"]
        assert kind == (lora.X_SRC_PACKED_SILU_MUL_FP8 if save else lora.X_SRC_PACKED_SILU_MUL)
        assert t is (saved[0] if save else gu) and opts["packed_info"] is consumer and opts["prequant_fp8"] is pair
        mlp.act_fn = nn.ReLU()
        assert torch.equal(mlp(x), mlp.down_proj(mlp.gate_proj(x).relu() * mlp.up_proj(x)))


def test_decoder_and_attention_dispatch():
    layer = _layers(fx.tiny_muse())[0].eval()
    attn, cfg = layer.self_attn, layer.config
    x, d = torch.randn(1, 4, cfg.hidden_size), cfg.head_dim
    rope = torch.ones(1, 4, d), torch.zeros(1, 4, d)
    with pytest.raises(RuntimeError, match="expects"):
        mg._verify_forward_prefix(nn.Linear, ("self", "x"), "linear", exact=True)
    params = signature(type(layer).forward).parameters
    with (
        patch.object(type(layer), "forward", autospec=True, return_value=x) as old,
        patch.object(type(attn), "forward", autospec=True, return_value=(x, None)) as original,
        patch.object(mg, "_eligible_input", return_value=True),
        patch.object(mg, "run_sandwich_decoder_block", return_value=x) as block,
        patch.object(mg, "qk_norm_rope", wraps=mk.qk_norm_rope) as qk,
    ):
        mg._patch_decoder_layer()
        assert tuple(signature(type(layer).forward).parameters) == tuple(params)
        assert all(layer(x, None, None, None, None, output_attentions=b) is x for b in (False, True))
        assert block.call_count == old.call_count == 1 and old.call_args.kwargs["output_attentions"] is True
        mg._patch_attention()
        attn.train()(x, rope, None)
        with attn.qk_norm.register_forward_hook(lambda *_: None):
            attn(x, rope, None)
        assert qk.call_count == original.call_count == 1
        q, k = cfg.num_attention_heads * d, cfg.num_key_value_heads * d
        dims, xb = (q, k, k, q), x.bfloat16()
        qt, kt = (_zeros(1, 4, n // d, d) for n in (q, k))
        attn.config._attn_implementation = "flash_attention_2"
        with (
            patch.object(mg, "resolve_packable_projections", return_value=(object(), dims, (False,) * 4)),
            patch.object(mg, "forward_packed_projections", return_value=_zeros(1, 4, sum(dims))),
            patch.object(mg, "can_fuse_qkvg_norm_rope_inplace", return_value=True),
            patch.object(mg, "qkvg_split_norm_rope_inplace", return_value=(qt, kt, kt, _zeros(1, 4, q))) as split,
            patch.object(mg, "run_packed_projection", return_value=xb),
            patch.object(fa, "_flash_attention_forward", return_value=qt) as flash,
        ):
            assert attn(xb, tuple(t.bfloat16() for t in rope), None)[0] is xb
            opts = split.call_args.kwargs
            assert split.call_count == 1 and opts["qkvg_dims"] == dims and opts["_owned"]
            attn.config._attn_implementation = "flash_attention_4"
            attn.is_causal, attn.attention_dropout, attn.scaling, attn.layer_idx = True, 0.1, 0.25, 3
            qkv = (torch.randn(2, 5, h, 8) for h in (4, 2, 2))
            mg._run_bshd_flash_attention(attn.bfloat16(), *qkv, None, {"sliding_window": 128})
            kw = flash.call_args.kwargs
            assert (kw["query_length"], kw["dropout"], kw["sliding_window"]) == (5, 0.1, 128)


@pytest.mark.parametrize("accept", [False, True])
def test_cp_attention(accept, monkeypatch):
    layer = _layers(fx.tiny_muse())[0]
    norm, layer.self_attn = layer.input_layernorm, nn.ModuleDict({"original_attention": layer.self_attn})
    layer.self_attn.forward = lambda hidden_states: (hidden_states, None)
    x = torch.randn(1, 4, layer.hidden_size)
    monkeypatch.setattr(mg, "_can_accept_x_source", lambda _: accept)
    monkeypatch.setattr(mg, "_can_fuse_attention", lambda *_: True)
    with patch.object(mg, "_resolve_fp8_consumer", side_effect=AssertionError("CP owns its projections")):
        assert torch.equal(mg._attention_input_and_forward(layer, x, {}), fx.ref_rms(x, norm.weight, norm.eps))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
