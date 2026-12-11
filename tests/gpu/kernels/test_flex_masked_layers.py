#!/usr/bin/env python
"""The flex-sliding attention on every masked causal layer: Step-3.7's full layers on FlexAttention, and Gemma 4's
head_dim-512 global layers past the matmul budget on the per-document kernel. Outputs stay within SDPA's error against
fp64, documents stay bitwise isolated, and nothing compiles after the warm-up.
"""

from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import flex_attention
from transformers import Gemma4ForCausalLM, Gemma4TextConfig, Step3p7Config, Step3p7ForConditionalGeneration

from halo.hardware import is_blackwell_gpu
from halo.kernels import wide_head_tiled
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.bidirectional import apply_bidirectional_attention
from halo.models.attention.sdpa_flex_sliding import (
    build_packed_document_bounds,
    build_packed_document_mask,
    register_flex_sliding_attention,
    warm_flex_sliding_kernels,
)
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG, TINY_STEP3P7_CONFIG, TINY_STEP3P7_VISION_CONFIG
from tests.common.numerics import fro_rel_err

LAYERS = TINY_STEP3P7_CONFIG["num_hidden_layers"]
PACKINGS = ([150, 30, 90], [100, 7, 200])
GEMMA4_LAYER_TYPES = ["sliding_attention", "full_attention"]
GEMMA4_GLOBAL_LAYERS = GEMMA4_LAYER_TYPES.count("full_attention")
GEMMA4_VOCAB = TINY_GEMMA4_WIDE_HEAD_CONFIG["vocab_size"]


def _step3p7(attn: str) -> Step3p7ForConditionalGeneration:
    config = Step3p7Config(text_config=dict(TINY_STEP3P7_CONFIG), vision_config=dict(TINY_STEP3P7_VISION_CONFIG))
    config.text_config._attn_implementation = attn
    config.vision_config._attn_implementation = "sdpa"
    return Step3p7ForConditionalGeneration(config).cuda()


def _counting(function, calls: list):
    """Proof the path under test ran: a silent fallback to SDPA would reproduce the SDPA model exactly."""
    return lambda *args, **kwargs: calls.append(1) or function(*args, **kwargs)


def _packed(lengths: list[int], vocab: int = TINY_STEP3P7_CONFIG["vocab_size"]) -> dict:
    generator = torch.Generator().manual_seed(sum(lengths))
    ids = torch.randint(3, vocab, (1, sum(lengths)), generator=generator).cuda()
    position_ids = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).cuda()
    return {"input_ids": ids, "position_ids": position_ids, "labels": ids}


def _padded(lengths: list[int], vocab: int = TINY_STEP3P7_CONFIG["vocab_size"]) -> dict:
    generator = torch.Generator().manual_seed(sum(lengths) + 1)
    seq = max(lengths)
    ids = torch.randint(3, vocab, (len(lengths), seq), generator=generator).cuda()
    attention_mask = (torch.arange(seq)[None] < torch.tensor(lengths)[:, None]).long().cuda()
    return {"input_ids": ids, "attention_mask": attention_mask, "labels": ids.masked_fill(attention_mask == 0, -100)}


def _loss_and_grads(model, batch: dict):
    model.zero_grad(set_to_none=True)
    out = model(**batch, use_cache=False)
    out.loss.backward()
    return out.loss.detach(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _document_mask(lengths: list[int], window: int | None) -> torch.Tensor:
    document = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)]).cuda()
    pos = torch.arange(document.numel(), device="cuda")
    mask = (document[:, None] == document[None]) & (pos[None] <= pos[:, None])
    return mask & (pos[:, None] - pos[None] < window) if window else mask


def test_step3p7_matches_sdpa(batch: dict, flex_calls: int):
    """Uncompiled (fp32-exact) FlexAttention must match to fp32 round-off, with ``flex_calls`` layers on it."""
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    reference = _step3p7("sdpa").float()
    candidate = _step3p7(name).float()
    candidate.load_state_dict(reference.state_dict())
    calls = []
    with patch.object(sdpa_flex_sliding, "_compiled_flex", _counting(flex_attention, calls)):
        loss, grads = _loss_and_grads(candidate, batch)
    ref_loss, ref_grads = _loss_and_grads(reference, batch)
    assert len(calls) == flex_calls, f"{len(calls)} FlexAttention calls, want {flex_calls}"
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-6)
    assert grads.keys() == ref_grads.keys()
    for key in ref_grads:
        assert fro_rel_err(grads[key], ref_grads[key]) < 1e-3, key


def _errors(out, grads, expected, expected_grads):
    return [fro_rel_err(out, expected)] + [fro_rel_err(g, e) for g, e in zip(grads, expected_grads, strict=True)]


def test_real_shapes_match_fp64_no_worse_than_sdpa():
    """Within 1.5x mem-efficient SDPA's error against fp64 per-document attention. Head counts are cut to one KV head
    per call so the reference fits; the kernel's numerics do not depend on the count."""
    lengths = [1500, 900, 1200, 496]
    seq = sum(lengths)
    for group, window in ((12, 512), (8, None)):
        generator = torch.Generator(device="cuda").manual_seed(group)
        shape = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
        q = torch.randn(1, group, seq, 128, **shape).requires_grad_()
        k = torch.randn(1, 1, seq, 128, **shape).requires_grad_()
        v = torch.randn(1, 1, seq, 128, **shape).requires_grad_()
        grad = torch.randn(1, seq, group, 128, **shape)
        mask = _document_mask(lengths, window)
        scale = 128**-0.5

        q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
        scores = (q64 @ k64.transpose(-1, -2)) * scale
        expected = (torch.softmax(scores.masked_fill(~mask, float("-inf")), -1) @ v64).transpose(1, 2)
        expected.backward(grad.double())
        expected_grads = (q64.grad, k64.grad, v64.grad)
        del scores

        out, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(group, 1, 128, scale, window),
            q,
            k,
            v,
            mask[None, None],
            scaling=scale,
            sliding_window=window,
        )
        out.backward(grad)
        flex = _errors(out, (q.grad, k.grad, v.grad), expected, expected_grads)

        q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            ref = torch.nn.functional.scaled_dot_product_attention(
                q2, k2.expand(-1, group, -1, -1), v2.expand(-1, group, -1, -1), attn_mask=mask, scale=scale
            ).transpose(1, 2)
        ref.backward(grad)
        sdpa = _errors(ref, (q2.grad, k2.grad, v2.grad), expected, expected_grads)
        for label, got, floor in zip(("output", "dq", "dk", "dv"), flex, sdpa, strict=True):
            assert got <= 1.5 * floor + 1e-4, f"window={window} {label}: flex {got:.2e} against SDPA's {floor:.2e}"


def test_documents_are_isolated_bitwise():
    """On a full and a sliding call (the premise: the perturbed document's own output moves)."""
    lengths = [700, 300, 500]
    seq, first = sum(lengths), lengths[0]
    for window in (None, 256):
        generator = torch.Generator(device="cuda").manual_seed(seq)
        shape = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
        q, k, v = (torch.randn(1, heads, seq, 128, **shape) for heads in (8, 2, 2))
        mask = _document_mask(lengths, window)[None, None]
        with torch.no_grad():
            out, _ = sdpa_flex_sliding.flex_sliding_attention(
                causal_attention(8, 2, 128, sliding_window=window), q, k, v, mask, scaling=1.0, sliding_window=window
            )
            q[:, :, :first] += 1.0
            k[:, :, :first] -= 1.0
            v[:, :, :first] *= 2.0
            moved, _ = sdpa_flex_sliding.flex_sliding_attention(
                causal_attention(8, 2, 128, sliding_window=window),
                q,
                k,
                v,
                mask.clone(),
                scaling=1.0,
                sliding_window=window,
            )
        assert not torch.equal(moved[:, :first], out[:, :first]), "premise: the perturbed document changed"
        assert torch.equal(moved[:, first:], out[:, first:]), f"window={window}: another document moved"


def test_one_warmup_serves_a_step3p7_run():
    """The warm-up compiles a training and a forward-only graph per call the model's layers make; after it nothing
    compiles."""
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = _step3p7(name).to(torch.bfloat16)
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    counters.clear()
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    calls = sdpa_flex_sliding.flex_attention_calls(model)
    assert len(calls) == 2, calls  # Premise: one full and one sliding signature.
    flex = []
    with (
        patch.object(torch._dynamo.config, "error_on_recompile", True),
        patch.object(sdpa_flex_sliding, "_compiled_flex", _counting(sdpa_flex_sliding._compiled_flex, flex)),
    ):
        for batch in (_packed([300, 150, 40]), _packed([129]), _packed([700]), _padded([260, 140])):
            _loss_and_grads(model, batch)
            with torch.no_grad():
                model(**batch, use_cache=False)
    assert flex, "premise: the run took FlexAttention"
    graphs = counters["stats"]["unique_graphs"]
    assert graphs == 2 * len(calls), f"{graphs} compiled graphs; the warm-up compiles two per call"


def test_an_unwarmed_head_count_compiles_nothing():
    """On an unsharded module, a call carrying half the heads is not what the warm-up compiled: it must compile nothing
    (Dynamo raises on any compile here) and match SDPA, while the module's own call runs FlexAttention."""
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = _step3p7(name).to(torch.bfloat16)
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    counters.clear()
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    warmed = counters["stats"]["unique_graphs"]
    module, call = next(
        (m, c)
        for m, c in ((m, sdpa_flex_sliding._flex_call(m)) for m in model.modules())
        if c is not None and c.heads % 2 == 0 and c.kv_heads % 2 == 0
    )
    heads, kv_heads, dim, window, scaling = call.heads, call.kv_heads, call.head_dim, call.window, call.scaling
    lengths = [200, 100]
    seq = sum(lengths)
    mask = _document_mask(lengths, window)
    for tp, flex_calls in ((1, 1), (2, 0)):
        generator = torch.Generator(device="cuda").manual_seed(tp)
        shape = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
        q = torch.randn(1, heads // tp, seq, dim, **shape).requires_grad_()
        k = torch.randn(1, kv_heads // tp, seq, dim, **shape).requires_grad_()
        v = torch.randn(1, kv_heads // tp, seq, dim, **shape).requires_grad_()
        flex = []
        with (
            patch.object(torch._dynamo.config, "error_on_recompile", True),
            patch.object(sdpa_flex_sliding, "_compiled_flex", _counting(sdpa_flex_sliding._compiled_flex, flex)),
        ):
            out, _ = sdpa_flex_sliding.flex_sliding_attention(
                module, q, k, v, mask[None, None], scaling=scaling, sliding_window=window
            )
            out.sum().backward()
        assert len(flex) == flex_calls, f"tp={tp}: {len(flex)} FlexAttention calls, want {flex_calls}"
        group = q.shape[1] // k.shape[1]
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.detach(),
            k.detach().repeat_interleave(group, 1),
            v.detach().repeat_interleave(group, 1),
            attn_mask=mask,
            scale=scaling,
        ).transpose(1, 2)
        assert fro_rel_err(out.detach(), ref) < 2e-2, f"tp={tp}: differs from SDPA"
    graphs = counters["stats"]["unique_graphs"]
    assert graphs == warmed, f"{graphs} compiled graphs after the warm-up's {warmed}"


def _gemma4(attn: str) -> Gemma4ForCausalLM:
    config = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=GEMMA4_LAYER_TYPES)
    config._attn_implementation = attn
    return Gemma4ForCausalLM(config).cuda()


def test_gemma4_packed_globals_match_sdpa(batch: dict, varlen_calls: int):
    """Past the matmul budget (patched to 0) the global layers run the per-document kernel, ``varlen_calls`` times, and
    match SDPA, both on the mem-efficient kernel as the Gemma 4 loader pins it."""
    patch_sdpa_for_wide_heads()
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    reference = _gemma4("sdpa").float()
    candidate = _gemma4(name).float()
    candidate.load_state_dict(reference.state_dict())
    calls = []
    varlen = _counting(sdpa_flex_sliding.wide_head_varlen_attention, calls)
    with (
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(sdpa_flex_sliding, "_compiled_flex", flex_attention),
        patch.object(sdpa_flex_sliding, "wide_head_varlen_attention", varlen),
    ):
        loss, grads = _loss_and_grads(candidate, batch)
    ref_loss, ref_grads = _loss_and_grads(reference, batch)
    assert len(calls) == varlen_calls, f"{len(calls)} per-document calls, want {varlen_calls}"
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-6)
    assert grads.keys() == ref_grads.keys()
    for key in ref_grads:
        assert fro_rel_err(grads[key], ref_grads[key]) < 1e-3, key


def test_gemma4_noncausal_packed_row_matches_documents_alone(lengths: list[int]):
    """Under ``noncausal_full_attention`` (the decision recipe) a padding-free row's tokens get the hidden states their
    documents get alone: the sliding layers on FlexAttention, the global layers past the matmul budget on whole-document
    varlen attention, and both cross no document boundary."""
    patch_sdpa_for_wide_heads()
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = _gemma4(name).float().eval()
    apply_bidirectional_attention(model, attention_mode="noncausal_full_attention")
    batch = _packed(lengths, GEMMA4_VOCAB)
    calls = []
    with (
        torch.no_grad(),
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(sdpa_flex_sliding, "_compiled_flex", flex_attention),
        patch.object(
            sdpa_flex_sliding,
            "wide_head_varlen_attention",
            _counting(sdpa_flex_sliding.wide_head_varlen_attention, calls),
        ),
    ):
        packed = model.model(
            input_ids=batch["input_ids"], position_ids=batch["position_ids"], use_cache=False
        ).last_hidden_state[0]
        alone = torch.cat(
            [
                model.model(
                    input_ids=ids[None], attention_mask=torch.ones_like(ids)[None], use_cache=False
                ).last_hidden_state[0]
                for ids in batch["input_ids"][0].split(lengths)
            ]
        )
    assert len(calls) == GEMMA4_GLOBAL_LAYERS, f"{len(calls)} whole-document varlen calls on the packed row"
    assert fro_rel_err(packed, alone) < 1e-4


def test_a_warmed_gemma4_past_the_budget_runs_without_compiling():
    """After the warm-up, packed forwards and backwards and a forward-only pass leave its graphs the only ones."""
    patch_sdpa_for_wide_heads()
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = _gemma4(name).to(torch.bfloat16)
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    counters.clear()
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    calls = []
    with (
        patch.object(torch._dynamo.config, "error_on_recompile", True),
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(
            sdpa_flex_sliding,
            "wide_head_varlen_attention",
            _counting(sdpa_flex_sliding.wide_head_varlen_attention, calls),
        ),
    ):
        for lengths in ([300, 150, 40], [129, 1, 64], [700, 5]):
            batch = _packed(lengths, GEMMA4_VOCAB)
            _loss_and_grads(model, batch)
            with torch.no_grad():
                model(**batch, use_cache=False)
    assert len(calls) == 3 * 2 * GEMMA4_GLOBAL_LAYERS, "premise: every global layer ran the per-document kernel"
    graphs = counters["stats"]["unique_graphs"]
    assert graphs == 2 * len(sdpa_flex_sliding.flex_attention_calls(model)), f"{graphs} compiled graphs"


def _rms_normed(*shape, generator) -> torch.Tensor:
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16()


def _per_document_reference(q, k, v, rows: list[list[int]], scale: float, *, causal: bool = True) -> torch.Tensor:
    """On the math kernel, the only one taking fp64, which the Gemma 4 checks' process-wide SDPA pin turns off."""
    group = q.shape[1] // k.shape[1]
    out = []
    with sdpa_kernel([SDPBackend.MATH]):
        for row, lengths in enumerate(rows):
            documents, start = [], 0
            for n in lengths:
                span = slice(start, start + n)
                documents.append(
                    torch.nn.functional.scaled_dot_product_attention(
                        q[row : row + 1, :, span],
                        k[row : row + 1, :, span].repeat_interleave(group, 1),
                        v[row : row + 1, :, span].repeat_interleave(group, 1),
                        is_causal=causal,
                        scale=scale,
                    )
                )
                start += n
            out.append(torch.cat(documents, dim=2))
    return torch.cat(out).transpose(1, 2)


def _packed_rows_mask(rows: list[list[int]], *, causal: bool = True) -> torch.Tensor:
    """Document-causal rows, or each token seeing its whole document (a non-causal global layer's packed row)."""
    if causal:
        return torch.stack([_document_mask(lengths, None) for lengths in rows])[:, None]
    documents = [torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)]).cuda() for lengths in rows]
    return torch.stack([d[:, None] == d[None] for d in documents])[:, None]


def test_gemma4_global_shapes_match_fp64_no_worse_than_sdpa(causal: bool):
    """Within 1.5x mem-efficient SDPA's error against fp64. Different splits, so the boundaries cross the batch. One KV
    head with its 8 query heads (Gemma 4's ratio) keeps the reference small. Whole documents are the packed rows of a
    non-causal (bidirectional) global layer."""
    rows = [[1500, 900, 1200, 496], [4000, 96]]
    group, seq, dim, scale = 8, 4096, 512, 1.0
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = _rms_normed(2, group, seq, dim, generator=generator).requires_grad_()
    k = _rms_normed(2, 1, seq, dim, generator=generator).requires_grad_()
    v = _rms_normed(2, 1, seq, dim, generator=generator).requires_grad_()
    grad = torch.randn(2, seq, group, dim, device="cuda", generator=generator).bfloat16()
    mask = _packed_rows_mask(rows, causal=causal)

    q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
    expected = _per_document_reference(q64, k64, v64, rows, scale, causal=causal)
    expected.backward(grad.double())
    expected_grads = (q64.grad, k64.grad, v64.grad)

    calls = []
    with (
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(
            sdpa_flex_sliding,
            "wide_head_varlen_attention",
            _counting(sdpa_flex_sliding.wide_head_varlen_attention, calls),
        ),
    ):
        out, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(group, 1, dim, scale), q, k, v, mask, scaling=scale
        )
    assert calls == [1], "the call must take the per-document kernel"
    out.backward(grad)
    varlen = _errors(out, (q.grad, k.grad, v.grad), expected, expected_grads)

    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        ref = torch.nn.functional.scaled_dot_product_attention(
            q2, k2.expand(-1, group, -1, -1), v2.expand(-1, group, -1, -1), attn_mask=mask, scale=scale
        ).transpose(1, 2)
    ref.backward(grad)
    sdpa = _errors(ref, (q2.grad, k2.grad, v2.grad), expected, expected_grads)
    for label, got, floor in zip(("output", "dq", "dk", "dv"), varlen, sdpa, strict=True):
        assert got <= 1.5 * floor + 1e-4, f"{label}: per-document {got:.2e} against SDPA's {floor:.2e}"


def test_gemma4_global_documents_are_isolated_bitwise():
    """Including the second row's (the premise: the perturbed document's own output moves)."""
    rows = [[700, 300, 500], [1000, 500]]
    seq, first, group = 1500, 700, 8
    generator = torch.Generator(device="cuda").manual_seed(1)
    q = _rms_normed(2, group, seq, 512, generator=generator)
    k = _rms_normed(2, 1, seq, 512, generator=generator)
    v = _rms_normed(2, 1, seq, 512, generator=generator)
    mask = _packed_rows_mask(rows)
    with torch.no_grad(), patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0):
        out, _ = sdpa_flex_sliding.flex_sliding_attention(causal_attention(group, 1, 512), q, k, v, mask, scaling=1.0)
        q[0, :, :first] *= 2.0
        k[0, :, :first] *= -1.0
        v[0, :, :first] += 1.0
        moved, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(group, 1, 512), q, k, v, mask.clone(), scaling=1.0
        )
    assert not torch.equal(moved[0, :first], out[0, :first]), "premise: the perturbed document changed"
    assert torch.equal(moved[0, first:], out[0, first:]), "another document of the row moved"
    assert torch.equal(moved[1], out[1]), "the other row moved"


def test_gemma4_global_packed_mask_matches_fp64(causal: bool):
    """Compact O(T) ``PackedDocumentMask`` + bucketed Q-tiled ``wide_head_varlen_attention`` (with forced multi-tile
    Q-tiling) matches fp64 no worse than mem-efficient SDPA on Gemma 4's ``d=512`` GQA shape."""
    rows = [[1500, 900, 1200, 496], [4000, 96]]
    group, seq, dim, scale = 8, 4096, 512, 1.0
    generator = torch.Generator(device="cuda").manual_seed(7)
    q = _rms_normed(2, group, seq, dim, generator=generator).requires_grad_()
    k = _rms_normed(2, 1, seq, dim, generator=generator).requires_grad_()
    v = _rms_normed(2, 1, seq, dim, generator=generator).requires_grad_()
    grad = torch.randn(2, seq, group, dim, device="cuda", generator=generator).bfloat16()
    dense_mask = _packed_rows_mask(rows, causal=causal)
    pos_ids = torch.stack([torch.cat([torch.arange(n, device="cuda") for n in r]) for r in rows])
    doc_start, doc_end = build_packed_document_bounds(pos_ids, batch_size=2, seq_len=seq, device=q.device)
    packed_mask = build_packed_document_mask(doc_start, doc_end, causal=causal, sliding_window=None)

    q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
    expected = _per_document_reference(q64, k64, v64, rows, scale, causal=causal)
    expected.backward(grad.double())
    expected_grads = (q64.grad, k64.grad, v64.grad)

    with patch.object(wide_head_tiled, "TILE_SCORES_BUDGET_BYTES", 32 * 2**20):
        out, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(group, 1, dim, scale), q, k, v, packed_mask, scaling=scale
        )
    out.backward(grad)
    varlen = _errors(out, (q.grad, k.grad, v.grad), expected, expected_grads)

    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        ref = torch.nn.functional.scaled_dot_product_attention(
            q2, k2.expand(-1, group, -1, -1), v2.expand(-1, group, -1, -1), attn_mask=dense_mask, scale=scale
        ).transpose(1, 2)
    ref.backward(grad)
    sdpa = _errors(ref, (q2.grad, k2.grad, v2.grad), expected, expected_grads)
    for label, got, floor in zip(("output", "dq", "dk", "dv"), varlen, sdpa, strict=True):
        assert got <= 1.5 * floor + 1e-4, f"{label}: packed_mask {got:.2e} against SDPA's {floor:.2e}"


def _legacy_efficient_varlen(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, max_len: int, scale: float
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Legacy mem-efficient SM80 varlen kernel (``fmha_cutlassF/B_..._sm80``) used only as a benchmark baseline."""
    batch, heads, seq, dim = q.shape
    group = heads // k.shape[1]
    q_t = q.transpose(1, 2).reshape(1, batch * seq, heads, dim).contiguous()
    k_t = k.transpose(1, 2).repeat_interleave(group, dim=2).reshape(1, batch * seq, heads, dim).contiguous()
    v_t = v.transpose(1, 2).repeat_interleave(group, dim=2).reshape(1, batch * seq, heads, dim).contiguous()
    out, lse, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
        q_t, k_t, v_t, None, cu_seqlens, cu_seqlens, max_len, max_len, 0.0, 0, compute_log_sumexp=True, scale=scale
    )
    return out, (q_t, k_t, v_t, out, lse, seed, offset)


def test_gemma4_global_varlen_microbench_vs_sm80_efficient():
    """Microbenchmark Gemma 4 26B-A4B Decision SFT global layer (``H=16, kv_H=2, D=512, bs=32, T~28k, non-causal``)
    comparing bucketed Q-tiled Tensor-Core attention against legacy ``fmha_cutlassB_sm80``."""
    # Realistic Decision SFT corpus lengths (32 docs, mean=884, p50=652, p95=2442, max=3811, T=28,288).
    lengths = [
        3811,
        2580,
        2442,
        2110,
        1890,
        1640,
        1480,
        1320,
        1190,
        1080,
        990,
        910,
        840,
        780,
        720,
        670,
        635,
        600,
        570,
        540,
        510,
        480,
        450,
        420,
        390,
        360,
        330,
        300,
        270,
        240,
        200,
        180,
    ]
    seq = sum(lengths)
    heads, kv_heads, dim, scale = 16, 2, 512, 1.0
    max_len = max(lengths)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    doc_start, doc_end = build_packed_document_bounds(None, batch_size=1, seq_len=seq, device=cu.device, cu_seqlens=cu)
    packed_mask = build_packed_document_mask(
        doc_start, doc_end, causal=False, sliding_window=None, cu_seqlens=cu, max_len=max_len
    )
    buckets = packed_mask.document_buckets()
    assert buckets is not None

    generator = torch.Generator(device="cuda").manual_seed(0)
    q0 = _rms_normed(1, heads, seq, dim, generator=generator)
    k0 = _rms_normed(1, kv_heads, seq, dim, generator=generator)
    v0 = _rms_normed(1, kv_heads, seq, dim, generator=generator)
    grad = torch.randn(1, seq, heads, dim, device="cuda", generator=generator).bfloat16()
    wide_head_tiled.warm_wide_head_tiled_kernels(torch.bfloat16, q0.device)

    def _time_ms(fn, *, warmup: int = 2, iters: int = 5) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            fn()
        end_ev.record()
        torch.cuda.synchronize()
        return start_ev.elapsed_time(end_ev) / iters

    def _run_new():
        q = q0.detach().requires_grad_()
        k = k0.detach().requires_grad_()
        v = v0.detach().requires_grad_()
        out = wide_head_tiled.wide_head_varlen_attention(q, k, v, cu, scale, causal=False, buckets=buckets)
        out.backward(grad)
        return out

    def _run_legacy():
        out, saved = _legacy_efficient_varlen(q0, k0, v0, cu, max_len, scale)
        q_t, k_t, v_t, out_t, lse, seed, offset = saved
        torch.ops.aten._efficient_attention_backward(
            grad, q_t, k_t, v_t, None, out_t, cu, cu, max_len, max_len, lse, 0.0, seed, offset, 0, False, scale=scale
        )
        return out

    new_ms = _time_ms(_run_new)
    legacy_ms = _time_ms(_run_legacy)
    speedup = legacy_ms / max(new_ms, 1e-6)
    print(
        f"[gemma4_d512_bench] T={seq} docs={len(lengths)} buckets={len(buckets)} "
        f"new={new_ms:.2f} ms/layer vs legacy_sm80={legacy_ms:.2f} ms/layer ({speedup:.2f}x)",
        flush=True,
    )
    if is_blackwell_gpu():
        assert new_ms < legacy_ms, f"expected SM103 bucketed kernel ({new_ms:.2f} ms) < sm80 ({legacy_ms:.2f} ms)"


def test_gemma4_sliding_fa2_varlen_parity_isolation_and_microbench():
    """FA2 strided varlen SWA (``d=256, window=(W-1, 0)``) matches FP32 exact & FlexAttention to BF16 precision
    (``out max_diff <= 0.005``), isolates packed documents bitwise, and outperforms FlexAttention on Blackwell."""
    assert sdpa_flex_sliding._fa2_varlen_func() is not None, "expected flash_attn_varlen_func in GPU image"

    # 1. Parity vs FP32 exact & FlexAttention (H=16, kv_H=2, D=256, window=1024)
    lengths = [1500, 900, 1200, 496]
    seq, heads, kv_heads, dim, window, scale = sum(lengths), 16, 2, 256, 1024, 1.0
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    doc_start, doc_end = build_packed_document_bounds(None, batch_size=1, seq_len=seq, device=cu.device, cu_seqlens=cu)
    packed_mask = build_packed_document_mask(
        doc_start, doc_end, causal=True, sliding_window=window, cu_seqlens=cu, max_len=max(lengths)
    )
    mask_2d = _document_mask(lengths, window)
    generator = torch.Generator(device="cuda").manual_seed(13)
    q0 = _rms_normed(1, heads, seq, dim, generator=generator)
    k0 = _rms_normed(1, kv_heads, seq, dim, generator=generator)
    v0 = _rms_normed(1, kv_heads, seq, dim, generator=generator)
    grad = torch.randn(1, seq, heads, dim, device="cuda", generator=generator).bfloat16()

    # Exact FP32 per-document causal sliding reference (group=8).
    group = heads // kv_heads
    q32, k32, v32 = (t.detach().float().requires_grad_() for t in (q0, k0, v0))
    ref_docs, start = [], 0
    for n in lengths:
        span = slice(start, start + n)
        pos = torch.arange(n, device="cuda")
        local_mask = (pos[None, :] <= pos[:, None]) & ((pos[:, None] - pos[None, :]) < window)
        scores = (q32[:, :, span] @ k32[:, :, span].repeat_interleave(group, 1).transpose(-1, -2)) * scale
        scores = scores.masked_fill(~local_mask[None, None], float("-inf"))
        ref_docs.append(torch.softmax(scores, dim=-1) @ v32[:, :, span].repeat_interleave(group, 1))
        start += n
    expected = torch.cat(ref_docs, dim=2).transpose(1, 2)
    expected.backward(grad.float())
    expected_grads = (q32.grad, k32.grad, v32.grad)

    module = causal_attention(heads, kv_heads, dim, scale, window)
    q_fa, k_fa, v_fa = (t.detach().clone().requires_grad_() for t in (q0, k0, v0))
    fa_calls: list[int] = []
    with patch.object(
        sdpa_flex_sliding,
        "_fa2_sliding_attention",
        _counting(sdpa_flex_sliding._fa2_sliding_attention, fa_calls),
    ):
        out_fa, _ = sdpa_flex_sliding.flex_sliding_attention(
            module, q_fa, k_fa, v_fa, packed_mask, scaling=scale, sliding_window=window
        )
    assert fa_calls == [1], f"expected FA2 strided varlen SWA to serve call, got {len(fa_calls)}"
    out_fa.backward(grad)
    bf16_round_floor = (expected.bfloat16().float() - expected).abs().max().item()
    out_max_diff = (out_fa.float() - expected).abs().max().item()
    out_mean_diff = (out_fa.float() - expected).abs().mean().item()
    assert out_max_diff <= bf16_round_floor + 0.005, (
        f"FA2 SWA out max_diff {out_max_diff:.5f} > bf16_floor({bf16_round_floor:.5f}) + 0.005"
    )
    assert out_mean_diff <= 0.002, f"FA2 SWA out mean_diff {out_mean_diff:.5f} > 0.002"

    q_fl, k_fl, v_fl = (t.detach().clone().requires_grad_() for t in (q0, k0, v0))
    with patch.object(sdpa_flex_sliding, "_fa2_varlen_func", lambda: None):
        out_fl, _ = sdpa_flex_sliding.flex_sliding_attention(
            module, q_fl, k_fl, v_fl, mask_2d[None, None], scaling=scale, sliding_window=window
        )
    out_fl.backward(grad)
    fa_errs = _errors(out_fa, (q_fa.grad, k_fa.grad, v_fa.grad), expected, expected_grads)
    fl_errs = _errors(out_fl, (q_fl.grad, k_fl.grad, v_fl.grad), expected, expected_grads)
    for label, got, floor in zip(("output", "dq", "dk", "dv"), fa_errs, fl_errs, strict=True):
        assert got <= 1.5 * floor + 2e-3, f"FA2 SWA {label}: {got:.2e} vs FlexAttention {floor:.2e}"

    # 1b. Bidirectional FA2 strided varlen SWA parity vs FP32 exact (window_size=(W-1, W-1)) & isolation.
    bidir_mask = build_packed_document_mask(
        doc_start, doc_end, causal=False, sliding_window=window, cu_seqlens=cu, max_len=max(lengths)
    )
    bidir_module = causal_attention(heads, kv_heads, dim, scale, window)
    bidir_module.is_causal = False
    bidir_ref_docs, b_start = [], 0
    for n in lengths:
        span = slice(b_start, b_start + n)
        pos = torch.arange(n, device="cuda")
        local_bidir = (pos[:, None] - pos[None, :]).abs() < window
        scores = (
            q32.detach()[:, :, span] @ k32.detach()[:, :, span].repeat_interleave(group, 1).transpose(-1, -2)
        ) * scale
        scores = scores.masked_fill(~local_bidir[None, None], float("-inf"))
        bidir_ref_docs.append(torch.softmax(scores, dim=-1) @ v32.detach()[:, :, span].repeat_interleave(group, 1))
        b_start += n
    bidir_expected = torch.cat(bidir_ref_docs, dim=2).transpose(1, 2)
    bidir_calls: list[int] = []
    with (
        torch.no_grad(),
        patch.object(
            sdpa_flex_sliding,
            "_fa2_sliding_attention",
            _counting(sdpa_flex_sliding._fa2_sliding_attention, bidir_calls),
        ),
    ):
        bidir_out, _ = sdpa_flex_sliding.flex_sliding_attention(
            bidir_module, q0, k0, v0, bidir_mask, scaling=scale, sliding_window=window, is_causal=False
        )
    assert bidir_calls == [1], f"expected FA2 strided varlen bidirectional SWA, got {len(bidir_calls)}"
    bidir_bf16_floor = (bidir_expected.bfloat16().float() - bidir_expected).abs().max().item()
    bidir_max_diff = (bidir_out.float() - bidir_expected).abs().max().item()
    bidir_mean_diff = (bidir_out.float() - bidir_expected).abs().mean().item()
    assert bidir_max_diff <= bidir_bf16_floor + 0.005, (
        f"FA2 bidir SWA out max_diff {bidir_max_diff:.5f} > bf16_floor({bidir_bf16_floor:.5f}) + 0.005"
    )
    assert bidir_mean_diff <= 0.002, f"FA2 bidir SWA out mean_diff {bidir_mean_diff:.5f} > 0.002"
    print(
        f"[gemma4_swa_bidir_parity] causal_max={out_max_diff:.5f} (bf16_floor={bf16_round_floor:.5f}) "
        f"bidir_max={bidir_max_diff:.5f} (bf16_floor={bidir_bf16_floor:.5f}, mean={bidir_mean_diff:.5f})",
        flush=True,
    )

    # 2. Bitwise cross-document isolation on FA2 strided varlen SWA.
    first = lengths[0]
    q_iso, k_iso, v_iso = q0.detach().clone(), k0.detach().clone(), v0.detach().clone()
    with torch.no_grad():
        base_iso, _ = sdpa_flex_sliding.flex_sliding_attention(
            module, q_iso, k_iso, v_iso, packed_mask, scaling=scale, sliding_window=window
        )
        q_iso[:, :, :first] += 1.5
        k_iso[:, :, :first] -= 1.5
        v_iso[:, :, :first] *= 2.0
        moved_iso, _ = sdpa_flex_sliding.flex_sliding_attention(
            module, q_iso, k_iso, v_iso, packed_mask, scaling=scale, sliding_window=window
        )
    assert not torch.equal(moved_iso[:, :first], base_iso[:, :first]), "premise: doc 0 must move"
    assert torch.equal(moved_iso[:, first:], base_iso[:, first:]), "FA2 SWA leaked across document boundary"

    # 3. Microbench on Gemma 4 26B-A4B Decision SFT SWA shape (T=28,288, 32 docs, H=16, kv_H=8, D=256, W=1024).
    bench_lengths = [
        3811,
        2580,
        2442,
        2110,
        1890,
        1640,
        1480,
        1320,
        1190,
        1080,
        990,
        910,
        840,
        780,
        720,
        670,
        635,
        600,
        570,
        540,
        510,
        480,
        450,
        420,
        390,
        360,
        330,
        300,
        270,
        240,
        200,
        180,
    ]
    b_seq = sum(bench_lengths)
    b_cu = torch.tensor([0, *torch.tensor(bench_lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    b_ds, b_de = build_packed_document_bounds(None, batch_size=1, seq_len=b_seq, device=b_cu.device, cu_seqlens=b_cu)
    b_mask = build_packed_document_mask(
        b_ds, b_de, causal=True, sliding_window=window, cu_seqlens=b_cu, max_len=max(bench_lengths)
    )
    b_mod = causal_attention(16, 8, dim, scale, window)
    bq0 = _rms_normed(1, 16, b_seq, dim, generator=generator)
    bk0 = _rms_normed(1, 8, b_seq, dim, generator=generator)
    bv0 = _rms_normed(1, 8, b_seq, dim, generator=generator)
    b_grad = torch.randn(1, b_seq, 16, dim, device="cuda", generator=generator).bfloat16()

    def _time_ms(fn, *, warmup: int = 2, iters: int = 5) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            fn()
        end_ev.record()
        torch.cuda.synchronize()
        return start_ev.elapsed_time(end_ev) / iters

    def _run_fa2():
        q = bq0.detach().requires_grad_()
        k = bk0.detach().requires_grad_()
        v = bv0.detach().requires_grad_()
        out, _ = sdpa_flex_sliding.flex_sliding_attention(b_mod, q, k, v, b_mask, scaling=scale, sliding_window=window)
        out.backward(b_grad)
        return out

    def _run_flex():
        q = bq0.detach().requires_grad_()
        k = bk0.detach().requires_grad_()
        v = bv0.detach().requires_grad_()
        with patch.object(sdpa_flex_sliding, "_fa2_varlen_func", lambda: None):
            out, _ = sdpa_flex_sliding.flex_sliding_attention(
                b_mod, q, k, v, b_mask, scaling=scale, sliding_window=window
            )
        out.backward(b_grad)
        return out

    fa2_ms = _time_ms(_run_fa2)
    flex_ms = _time_ms(_run_flex)
    print(
        f"[gemma4_swa_d256_bench] T={b_seq} docs={len(bench_lengths)} out_max_diff={out_max_diff:.5f} "
        f"fa2={fa2_ms:.2f} ms/layer vs flex={flex_ms:.2f} ms/layer ({flex_ms / max(fa2_ms, 1e-6):.2f}x)",
        flush=True,
    )
    if is_blackwell_gpu():
        assert fa2_ms < flex_ms, f"expected FA2 varlen SWA ({fa2_ms:.2f} ms) < FlexAttention ({flex_ms:.2f} ms)"


@gpu_test_main(exact_world_size=1, prefix="flex_masked_layers")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for lengths in PACKINGS:
        record_check(
            checks,
            f"step3p7_packed_matches_sdpa[{lengths}]",
            lambda: test_step3p7_matches_sdpa(_packed(lengths), flex_calls=LAYERS),
        )
    record_check(
        checks,
        "step3p7_single_document_full_layers_keep_sdpa",
        lambda: test_step3p7_matches_sdpa(_packed([300]), flex_calls=LAYERS // 2),
    )
    # Each row runs alone, so every layer calls FlexAttention once per row.
    record_check(
        checks,
        "step3p7_padded_matches_sdpa",
        lambda: test_step3p7_matches_sdpa(_padded([260, 140]), flex_calls=2 * LAYERS),
    )
    record_check(checks, "real_shapes_match_fp64_no_worse_than_sdpa", test_real_shapes_match_fp64_no_worse_than_sdpa)
    record_check(checks, "documents_are_isolated_bitwise", test_documents_are_isolated_bitwise)
    record_check(checks, "one_warmup_serves_a_step3p7_run", test_one_warmup_serves_a_step3p7_run)
    record_check(
        checks,
        "an_unwarmed_head_count_compiles_nothing",
        test_an_unwarmed_head_count_compiles_nothing,
    )
    for lengths in PACKINGS:
        record_check(
            checks,
            f"gemma4_packed_globals_match_sdpa[{lengths}]",
            lambda: test_gemma4_packed_globals_match_sdpa(
                _packed(lengths, GEMMA4_VOCAB), varlen_calls=GEMMA4_GLOBAL_LAYERS
            ),
        )
    record_check(
        checks,
        "gemma4_padded_globals_keep_sdpa",
        lambda: test_gemma4_packed_globals_match_sdpa(_padded([260, 140], GEMMA4_VOCAB), varlen_calls=0),
    )
    record_check(
        checks,
        "a_warmed_gemma4_past_the_budget_runs_without_compiling",
        test_a_warmed_gemma4_past_the_budget_runs_without_compiling,
    )
    for lengths in PACKINGS:
        record_check(
            checks,
            f"gemma4_noncausal_packed_row_matches_documents_alone[{lengths}]",
            lambda lengths=lengths: test_gemma4_noncausal_packed_row_matches_documents_alone(lengths),
        )
    for causal in (True, False):
        record_check(
            checks,
            f"gemma4_global_shapes_match_fp64_no_worse_than_sdpa[{'causal' if causal else 'whole_document'}]",
            lambda causal=causal: test_gemma4_global_shapes_match_fp64_no_worse_than_sdpa(causal),
        )
        record_check(
            checks,
            f"gemma4_global_packed_mask_matches_fp64[{'causal' if causal else 'whole_document'}]",
            lambda causal=causal: test_gemma4_global_packed_mask_matches_fp64(causal),
        )
    record_check(
        checks, "gemma4_global_documents_are_isolated_bitwise", test_gemma4_global_documents_are_isolated_bitwise
    )
    record_check(
        checks,
        "gemma4_global_varlen_microbench_vs_sm80_efficient",
        test_gemma4_global_varlen_microbench_vs_sm80_efficient,
    )
    record_check(
        checks,
        "gemma4_sliding_fa2_varlen_parity_isolation_and_microbench",
        test_gemma4_sliding_fa2_varlen_parity_isolation_and_microbench,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
