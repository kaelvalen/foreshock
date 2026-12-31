"""Try it's KV cache: one token at a time with cached keys gives the logits of re-running everything."""

import importlib.util

import pytest
import torch

from foreshock.codegen.emit import compile_graph
from foreshock.core import templates, validate
from foreshock.core.templates import Body
from foreshock.runtime.playground import cacheable, kv_cache, step

LM = {"input": "x", "logits": "o"}


def lm_graph(block_params: dict, tied: bool, learned_pos: bool) -> dict:
    b = Body()
    b.add("tokens", "Input", shape=["B", "T"], dtype="i64", field="x")
    b.add("emb", "Embedding", num=50, dim=32)
    b.chain("tokens", "emb")
    prev = "emb"
    if learned_pos:
        b.add("pos", "PositionalEmbedding", max_len=64, dim=32)
        b.chain("emb", "pos")
        prev = "pos"
    b.add("blocks", "Subgraph", graph="blk", repeat=3, tie_weights=tied)
    b.add("head", "Linear", **{"in": 32, "out": 50})
    b.wire(prev, "blocks.x")
    b.chain("blocks.out", "head")
    b.add("o", "Output")
    b.chain("head", "o")
    return b.graph("lm", {"blk": templates.pre_ln_block(**{"D": 32, "H": 4, "F": 64, "causal": True, "dropout": 0.0, **block_params})})


def build(graph, tmp_path, name):
    c = compile_graph(graph, validate.analyze(graph))
    path = tmp_path / f"{name}.py"
    path.write_text(c.model_py)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    return mod, mod.Model().eval()


@pytest.mark.parametrize("name,block,tied,pos", [
    ("gpt_learned_positions", {}, False, True),
    ("tied_loop_learned_positions", {}, True, True),
])
def test_cached_decoding_matches_a_full_rerun(name, block, tied, pos, tmp_path):
    g = lm_graph(block, tied, pos)
    assert cacheable(g)
    _, model = build(g, tmp_path, name)
    ids = torch.randint(0, 50, (1, 7))
    with torch.no_grad():
        with kv_cache(model) as cache:
            got = [step(model, LM, ids[:, :4], cache)[0, -1]]  # a prompt of 4, then one token at a time
            got += [step(model, LM, ids[:, t : t + 1], cache)[0, -1] for t in range(4, 7)]
        full = [model(x=ids[:, : t + 1])["o"][0, -1] for t in range(3, 7)]  # no cache: the whole prefix each time
    for a, b in zip(got, full):
        assert torch.allclose(a, b, atol=1e-5)
    assert all(m.kv_cache is None for m in model.modules() if hasattr(type(m), "kv_cache"))  # cleared afterwards


def test_rope_gqa_softcap_attention_caches_exactly(tmp_path):
    """Attention on its own: RoPE positions, grouped KV heads and capped logits under the cache, prompt of 3 then 2 at once."""
    mod, _ = build(lm_graph({}, True, False), tmp_path, "attn_base")
    torch.manual_seed(0)
    attn = mod.Attention(32, 4, kv_heads=2, causal=True, rope=True, qk_norm="rms", softcap=5.0).eval()
    x = torch.randn(1, 6, 32)
    cache = {"slots": [], "i": 0, "pos": 0}
    attn.kv_cache = cache
    with torch.no_grad():
        first = attn(x[:, :3])
        cache.update(pos=3, i=0)
        rest = attn(x[:, 3:])  # two new queries after three cached keys: the causal mask is offset
        attn.kv_cache = None
        full = attn(x)
    assert torch.allclose(torch.cat([first, rest], 1), full, atol=1e-5)


def test_models_that_mix_positions_are_not_cached():
    g = lm_graph({}, False, True)
    g["nodes"].append({"id": "c", "type": "Cumsum", "params": {"dim": 1}})
    assert not cacheable(g)
    g = lm_graph({}, False, True)
    next(n for n in g["subgraphs"]["blk"]["nodes"] if n["type"] == "Attention")["params"]["chunk"] = 4
    assert not cacheable(g)


def test_code_generated_before_the_cache_is_not_cached(tmp_path):
    from foreshock.runtime.playground import cache_ready

    mod, model = build(lm_graph({}, False, True), tmp_path, "new")
    assert cache_ready(model)
    del mod.Attention.kv_cache, mod.PositionalEmbedding.kv_cache  # as in an older run's model.py
    assert not cache_ready(model)


def test_attention_softcap_and_chunk_masks_with_past_cache(tmp_path):
    """past > 0 (both T=1 and T>1) works cleanly with softcap and chunked local causal attention."""
    mod, _ = build(lm_graph({}, True, False), tmp_path, "attn_masks")
    for kw in (
        {"causal": True, "rope": True, "softcap": 5.0},
        {"causal": True, "rope": True, "chunk": 4},
        {"causal": True, "rope": True, "chunk": 4, "softcap": 5.0},
    ):
        torch.manual_seed(0)
        attn = mod.Attention(32, 4, kv_heads=2, **kw).eval()
        x = torch.randn(1, 7, 32)
        with torch.no_grad():
            full = attn(x)
            # Prompt of 3, then T=1 step, then T=3 step (crosses chunk boundary at 4)
            cache = {"state": {}, "pos": 0}
            attn.kv_cache = cache
            y0 = attn(x[:, :3])
            cache["pos"] = 3
            y1 = attn(x[:, 3:4])
            cache["pos"] = 4
            y2 = attn(x[:, 4:7])
            attn.kv_cache = None
        assert torch.allclose(torch.cat([y0, y1, y2], 1), full, atol=1e-5), kw


def test_stateful_cache_hybrid_attention_deltanet_ngram_tied_loop(tmp_path):
    """Token-by-token cached decode matches full-sequence forward across Attention, GatedDeltaNet, NGramMemory, and a tied loop with exit_tol."""
    from foreshock.runtime.playground import cache_ready

    blk = Body()
    blk.add("x", "Input", shape=["B", "T", 32])
    blk.add("ids", "Input", shape=["B", "T"], dtype="i64")
    blk.add("ln1", "RMSNorm", dim=32)
    blk.add("attn", "Attention", dim=32, heads=4, kv_heads=2, causal=True, rope=True, softcap=10.0)
    blk.add("r1", "Add")
    blk.add("ln2", "RMSNorm", dim=32)
    blk.add("delta", "GatedDeltaNet", dim=32, heads=4, conv=4)
    blk.add("r2", "Add")
    blk.add("mem", "NGramMemory", dim=32, orders=[2, 3], heads=2, table=64, mem_dim=8)
    blk.add("r3", "Add")
    blk.add("out", "Output")
    blk.wire("x", "ln1")
    blk.wire("ln1", "attn")
    blk.wire("x", "r1.a")
    blk.wire("attn", "r1.b")
    blk.wire("r1", "ln2")
    blk.wire("ln2", "delta")
    blk.wire("r1", "r2.a")
    blk.wire("delta", "r2.b")
    blk.wire("r2", "mem.in")
    blk.wire("ids", "mem.ids")
    blk.wire("r2", "r3.a")
    blk.wire("mem", "r3.b")
    blk.wire("r3", "out")

    top = Body()
    top.add("tokens", "Input", shape=["B", "T"], dtype="i64", field="x")
    top.add("emb", "Embedding", num=50, dim=32)
    top.add("core", "Subgraph", graph="hybrid", repeat=3, tie_weights=True, exit_tol=0.05)
    top.add("head", "Linear", **{"in": 32, "out": 50})
    top.add("o", "Output")
    top.chain("tokens", "emb")
    top.wire("emb", "core.x")
    top.wire("tokens", "core.ids")
    top.chain("core.out", "head", "o")
    g = top.graph("hybrid_lm", {"hybrid": {"nodes": blk.nodes, "edges": blk.edges}})

    assert cacheable(g)
    _, model = build(g, tmp_path, "hybrid_stateful")
    assert cache_ready(model)

    ids = torch.randint(0, 50, (1, 9))
    with torch.no_grad():
        # Cached: prompt of 3, then 1 token at a time (early exit disabled under cache → fixed 3 repeats)
        with kv_cache(model) as cache:
            got = [step(model, LM, ids[:, :3], cache)[0, -1]]
            got += [step(model, LM, ids[:, t : t + 1], cache)[0, -1] for t in range(3, 9)]
        # Uncached full-sequence forward for every prefix (random weights do not trigger exit_tol=0.05)
        full = [model(x=ids[:, : t + 1])["o"][0, -1] for t in range(2, 9)]
    for a, b in zip(got, full):
        assert torch.allclose(a, b, atol=1e-4)
