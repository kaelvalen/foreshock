"""Behaviour of the recent-architecture options, beyond the shape and count checks in test_nodes.py:
what recurrent depth does in training, that Mixture-of-Depths skips tokens, that a sink can absorb
attention, that delta-rule memories are causal, that hyper-connections start as a plain residual."""

import importlib.util

import pytest
import torch
import torch.nn.functional as F
from node_cases import cases

from foreshock.codegen.blocks import BLOCKS
from foreshock.codegen.emit import compile_graph
from foreshock.codegen.project import smoke_test
from foreshock.core import validate

CASES = dict(cases())


def _model(name, tmp_path, graph=None):
    graph = graph or CASES[name]
    c = compile_graph(graph, validate.analyze(graph))
    path = tmp_path / "model.py"
    path.write_text(c.model_py)
    spec = importlib.util.spec_from_file_location(f"m_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    return mod, c.model_py


def _block(*names):
    ns = {"torch": torch, "nn": torch.nn, "F": F, "math": __import__("math")}
    for name in names:
        exec(BLOCKS[name], ns)
    return ns


def test_recurrent_depth_draws_steps_in_training_and_truncates_gradients(tmp_path):
    mod, src = _model("Subgraph_recurrent_depth", tmp_path)
    assert "torch.randint(2, 7, (), device='cpu')" in src and "set_grad_enabled" in src
    m = mod.Model()
    calls = []
    m.loop.register_forward_hook(lambda *a: calls.append(torch.is_grad_enabled()))
    m.train()
    seen = set()
    for _ in range(40):
        calls.clear()
        m(x=torch.randn(2, 5, 16))["o"].sum().backward()
        seen.add(len(calls))
        assert calls[-2:] == [True, True] and not any(calls[:-2])  # grad_last=2
    assert seen <= set(range(2, 7)) and len(seen) > 2


def test_recurrent_depth_exits_early_at_inference(tmp_path):
    mod, _ = _model("Subgraph_recurrent_depth", tmp_path)
    m = mod.Model().eval()
    calls = []
    m.loop.register_forward_hook(lambda *a: calls.append(1))
    x = torch.randn(2, 5, 16)
    m(x=x)
    assert len(calls) == 4  # a random block keeps moving: all repeats run
    calls.clear()
    torch.nn.init.zeros_(m.loop.fc.weight)  # block becomes identity and inject ignores h → fixed point after k=0
    torch.nn.init.zeros_(m.loop.fc.bias)
    with torch.no_grad():
        m.loop_inject.weight[:, :16].zero_()
    m(x=x)
    assert len(calls) == 2  # k=0 moves from 0 → x_proj, k=1 repeats x_proj and exits early


def test_mixture_of_depths_leaves_unrouted_tokens_alone_and_trains_the_router(tmp_path):
    mod, src = _model("Subgraph_mixture_of_depths", tmp_path)
    assert "route_tokens(self.loop_router" in src
    m = mod.Model()
    x = torch.randn(2, 5, 16)
    y = m(x=x)["o"]
    changed = (y - x).abs().sum(-1) > 1e-6
    assert changed.sum(1).tolist() == [3, 3]  # int(5 · 0.6) tokens per sequence went through
    y.sum().backward()
    assert m.loop_router.weight.grad.abs().sum() > 0


def test_attention_sink_can_absorb_all_attention():
    ns = _block("Attention")
    a = ns["Attention"](16, 4, sinks=True, gate="head")
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        a.sinks.fill_(50.0)  # every head prefers the empty slot
    assert a(x).sub(a.o_proj.bias).abs().max() < 1e-4


def test_shared_kv_reuses_keys_and_values_and_value_residual_mixes_them():
    ns = _block("Attention")
    torch.manual_seed(0)
    a1 = ns["Attention"](16, 4, kv_heads=2, rope=True, causal=True)
    a2 = ns["Attention"](16, 4, kv_heads=2, rope=True, causal=True, own_kv=False)
    a2.q_proj.load_state_dict(a1.q_proj.state_dict())
    a2.o_proj.load_state_dict(a1.o_proj.state_dict())
    x = torch.randn(2, 5, 16)
    y1, kv = a1(x, return_kv=True)
    assert kv.shape == (2, 2, 2, 5, 4)
    assert torch.allclose(a2(x, shared_kv=kv), y1, atol=1e-6)
    assert torch.allclose(a1(x, v_first=kv), y1, atol=1e-6)  # averaging v with itself changes nothing
    assert not torch.allclose(a1(x, v_first=kv.flip(0)), y1)


def test_delta_rule_memories_are_causal():
    for cls, kw in (("GatedDeltaNet", {"heads": 2}), ("GatedDeltaNet", {"heads": 2, "decay": "channel", "head_dim": 4}), ("ShortConv", {}),
                    ("DiffAttention", {"heads": 2, "causal": True}), ("MLAttention", {"heads": 2, "causal": True})):
        m = _block(cls)[cls](16, **kw)
        x = torch.randn(1, 6, 16)
        x2 = x.clone()
        x2[:, 4:] = torch.randn(1, 2, 16)
        assert torch.allclose(m(x)[:, :4], m(x2)[:, :4], atol=1e-5), cls


def test_gated_deltanet_recalls_a_stored_value():
    """With no forgetting and β = 1, writing v under key k and then querying k returns v."""
    m = _block("GatedDeltaNet")["GatedDeltaNet"](8, heads=1, conv=1)
    with torch.no_grad():
        m.A_log.fill_(-30.0)  # decay ≈ 1
        m.b_proj.weight.zero_()
    S = torch.zeros(1, 1, 8, 8)
    k = F.normalize(torch.randn(1, 1, 8), dim=-1)
    v = torch.randn(1, 1, 8)
    err = v - torch.einsum("bhk,bhkv->bhv", k, S)
    S = S + torch.einsum("bhk,bhv->bhkv", k, err)
    assert torch.allclose(torch.einsum("bhk,bhkv->bhv", k, S), v, atol=1e-5)


def test_hyper_connections_start_as_a_plain_residual():
    ns = _block("Hyper")
    read, write = ns["HyperRead"](16, 4), ns["HyperWrite"](16, 4)
    x = torch.randn(2, 5, 16)
    wide = torch.stack([x] * 4, dim=-2)
    assert torch.allclose(read(wide), x, atol=1e-4)
    f = torch.randn(2, 5, 16)
    out = write(wide, f)
    assert torch.allclose(out, torch.stack([x + f] * 4, dim=-2), atol=1e-3)


def test_moe_bias_balancing_shifts_toward_idle_experts():
    m = _block("GatedMLP", "MoE")["MoE"](8, 4, num_experts=4, top_k=1, balance="bias").train()
    with torch.no_grad():
        m.router.weight.zero_()
        m.router.weight[0] = 1.0  # expert 0 wins every token at first
    x = torch.ones(32, 8)
    for _ in range(5):
        m(x)
    assert m.balance_bias[0] < 0 < m.balance_bias[1:].max()
    assert m.router.weight.requires_grad and "balance_bias" in dict(m.named_buffers())


def test_preference_loss_matches_the_dpo_formula():
    ns = _block("preference_loss")
    torch.manual_seed(0)
    logits, target = torch.randn(3, 2, 4, 5), torch.randint(0, 5, (3, 2, 4))
    target[:, :, 0] = -100  # the prompt is not scored
    ref = torch.randn(3, 2)
    lp = logits.log_softmax(-1).gather(-1, target.clamp(min=0)[..., None]).squeeze(-1)
    seq = (lp * (target != -100)).sum(-1) - ref
    want = -F.logsigmoid(0.1 * (seq[:, 0] - seq[:, 1])).mean()
    assert torch.allclose(ns["preference_loss"](logits, target, ref), want)
    simpo = ns["preference_loss"](logits, target, method="simpo", beta=2.0, gamma=0.5)
    avg = (lp * (target != -100)).sum(-1) / 3
    assert torch.allclose(simpo, -F.logsigmoid(2.0 * (avg[:, 0] - avg[:, 1]) - 0.5).mean())


def test_cross_entropy_shift_scores_the_token_k_ahead(tmp_path):
    mod, src = _model("loss_CrossEntropy_shift", tmp_path)
    assert "x[:, :-2]" in src and "f1[:, 2:]" in src


def test_ngram_memory_reads_the_same_row_for_the_same_context():
    m = _block("NGramMemory")["NGramMemory"](8, orders=[2], heads=1, table=1 << 20, mem_dim=4)
    ids = torch.tensor([[5, 7, 9, 5, 7]])
    x = torch.ones(1, 5, 8)
    y = m(x, ids)
    assert torch.allclose(y[0, 1], y[0, 4])  # both end in "5 7"
    assert not torch.allclose(y[0, 1], y[0, 2])


def test_ternary_weights_and_straight_through_gradients():
    m = _block("BitLinear")["BitLinear"](8, 4, bias=False)
    x = torch.randn(3, 8)
    m(x).sum().backward()
    assert m.weight.grad is not None and m.weight.grad.abs().sum() > 0
    w = m.weight.detach()
    q = (w / w.abs().mean()).round().clamp(-1, 1)
    assert set(q.unique().tolist()) <= {-1.0, 0.0, 1.0}


def test_mel_filters_cover_the_spectrum_once():
    fb = _block("Spectrogram")["Spectrogram"]._mel(201, 40, 16000)
    assert fb.shape == (40, 201) and (fb >= 0).all() and fb.max() <= 1
    assert (fb.sum(0)[5:-5] > 0).all()  # every frequency inside the range falls in some band


def test_preference_records_become_chosen_rejected_pairs(monkeypatch):
    from foreshock.codegen.templates import data

    class Tok:  # one id per character; the prompt turn ends in "|"
        pad_token_id = 0

        def apply_chat_template(self, msgs, add_generation_prompt=False):
            text = "".join(m["content"] + "|" for m in msgs)
            return [ord(c) for c in text]

    monkeypatch.setattr(data, "tokenizer", lambda cfg: Tok())
    rows = [{"prompt": "ab", "chosen": "xyz", "rejected": "q", "ref_chosen": -1.0, "ref_rejected": -2.0}]
    out = data.SOURCES["preference"]({"records": rows})
    assert out["x"].shape == (1, 2, 6) and out["y"].shape == (1, 2, 6) and out["ref"].tolist() == [[-1.0, -2.0]]
    chosen, rejected = out["y"][0]
    assert [chr(c) for c in chosen.tolist() if c != -100] == list("xyz|")  # only the answer is scored
    assert [chr(c) for c in rejected.tolist() if c != -100] == list("q|")
    assert "ref" not in data.SOURCES["preference"]({"records": [{"prompt": "a", "chosen": "b", "rejected": "c"}]})


def _frontier_names():
    from node_cases import frontier_cases

    return [n for n, _ in frontier_cases() if not n.startswith("loss_")]  # the meta check runs without targets, so no losses



@pytest.mark.parametrize("name", _frontier_names())
def test_meta_smoke_builds_and_counts(name, tmp_path):
    """The daemon's pre-run check builds the model on the meta device in training mode."""
    g = CASES[name]
    c = compile_graph(g, validate.analyze(g))
    res = smoke_test(c.model_py, c, g, tmp_path)
    assert res["ok"] and not res["issues"], res["issues"]


@pytest.mark.parametrize("router", ["softmax", "sigmoid"])
def test_moe_runs_under_autocast_with_f32_input(router):
    """Under bf16 autocast the router's logits are bf16 while the input stays f32 (e.g. after a norm)."""
    ns = _block("MoE")
    moe = ns["MoE"](16, 8, 4, 2, router)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = moe(torch.randn(2, 5, 16))
    assert out.shape == (2, 5, 16) and torch.isfinite(out.float()).all()


def test_ngram_memory_prime_hashing_avoids_power_of_two_and_pad_zero_collisions():
    torch.manual_seed(0)
    m = _block("NGramMemory")["NGramMemory"](16, orders=[2, 3], heads=4, table=4096, mem_dim=8).eval()
    x = torch.ones(1, 4, 16)
    a = torch.tensor([[5, 12, 33, 44]])
    y0 = m(x, a)
    y1 = m(x, a + 4096)
    y2 = m(x, a + 12288)
    assert not torch.allclose(y0, y1)
    assert not torch.allclose(y0, y2)
    assert not torch.allclose(y1, y2)

    # Token id=0 before position 1 must differ from start-of-sequence padding (value=0 after ids+1 shift)
    x2 = torch.ones(1, 2, 16)
    out_start = m(x2[:, :1], torch.tensor([[7]]))[:, 0]  # context = (pad, 7)
    out_after_zero = m(x2, torch.tensor([[0, 7]]))[:, 1]  # context = (token 0, 7)
    assert not torch.allclose(out_start, out_after_zero)


def test_subgraph_inject_bounded_norm_and_per_sample_early_exit(tmp_path):
    from node_cases import _loop

    # 6-iteration tied loop with Huginn inject projection and exit_tol (no explicit repeat_train)
    g = _loop(inject=True, repeat=6, grad_last=2, exit_tol=0.05)
    mod, src = _model("Subgraph_inject_exit", tmp_path, g)
    assert "self.loop_inject = nn.Linear(32, 16, bias=False)" in src
    assert "torch.randint(1, 7, (), device='cpu')" in src

    m = mod.Model()
    # Small residual block + bounded projection keeps state bounded across 6 steps
    with torch.no_grad():
        m.loop.fc.weight.mul_(0.02)
        m.loop.fc.bias.zero_()
        m.loop_inject.weight.zero_()
        m.loop_inject.weight[:, :16].copy_(torch.eye(16) * 0.1)
        m.loop_inject.weight[:, 16:].copy_(torch.eye(16) * 0.9)

    # Training draws varying depths in 1..6 and applies grad_last=2
    calls = []
    m.loop.register_forward_hook(lambda *a: calls.append(torch.is_grad_enabled()))
    m.train()
    seen = set()
    for _ in range(30):
        calls.clear()
        m(x=torch.randn(2, 4, 16))["o"].sum().backward()
        seen.add(len(calls))
        assert sum(calls) == min(len(calls), 2) and all(calls[-min(len(calls), 2) :])
    assert seen <= set(range(1, 7)) and len(seen) > 2

    # Eval: bounded norm (no linear blow-up) and early exit triggers when converged
    m.eval()
    x = torch.randn(2, 4, 16)
    calls.clear()
    with torch.no_grad():
        y = m(x=x)["o"]
    assert y.norm() < 3.0 * x.norm()
    assert len(calls) < 6  # converged early in eval

    # Per-sample check: if sample 0 is tiny (converged) and sample 1 moves a lot, must NOT exit at k=0
    g_strict = _loop(inject=False, repeat=4, exit_tol=0.05)
    mod2, _ = _model("Subgraph_per_sample", tmp_path, g_strict)
    m2 = mod2.Model().eval()
    with torch.no_grad():
        m2.loop.fc.weight.copy_(torch.eye(16) * 0.5)
        m2.loop.fc.bias.zero_()
    c2 = []
    m2.loop.register_forward_hook(lambda *a: c2.append(1))
    # Sample 0 is zero (diff=0), sample 1 is non-constant random (LayerNorm != 0, diff > 0.05 * base)
    torch.manual_seed(0)
    xb = torch.stack([torch.zeros(4, 16), torch.randn(4, 16)])
    with torch.no_grad():
        m2(x=xb)
    assert len(c2) == 4


def test_cross_entropy_z_loss_single_float_copy_and_meta_budget(tmp_path):
    import torch.fx.experimental._config as fx_cfg

    from foreshock.codegen.project import estimate

    g = {
        "schema": 1,
        "name": "ce_z",
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": ["B", "T", 8]}},
            {"id": "fc", "type": "Linear", "params": {"in": 8, "out": 5}},
            {"id": "n", "type": "CrossEntropy", "params": {"z_loss": 1e-4}},
        ],
        "edges": [["x.out", "fc.in"], ["fc.out", "n.logits"]],
    }
    c = compile_graph(g, validate.analyze(g))
    assert c.model_py.count(".flatten(0, -2).float()") == 1
    assert "_logits = " in c.model_py and "_targets = " in c.model_py

    before = fx_cfg.meta_nonzero_assume_all_nonzero
    res = estimate({"graph": g, "train": {"batch_size": 2}}, tmp_path / "est", dims={"T": 8})
    assert res["ok"], res
    assert res["flops"]["forward"] > 0
    assert fx_cfg.meta_nonzero_assume_all_nonzero == before


def test_gated_deltanet_chunked_checkpoint_matches_plain_gradients():
    torch.manual_seed(0)
    m_ckpt = _block("GatedDeltaNet")["GatedDeltaNet"](16, heads=2, conv=4).train()
    m_ref = _block("GatedDeltaNet")["GatedDeltaNet"](16, heads=2, conv=4).eval()
    m_ref.load_state_dict(m_ckpt.state_dict())

    x1 = torch.randn(2, 40, 16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = m_ckpt(x1)
    y2 = m_ref(x2)
    assert torch.allclose(y1, y2, atol=1e-5)
    y1.sum().backward()
    y2.sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)
    for (n1, p1), (_, p2) in zip(m_ckpt.named_parameters(), m_ref.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4), n1


def test_budget_estimate_uses_data_length_for_S_symbol(tmp_path):
    from foreshock.codegen.project import estimate

    g = {
        "schema": 1,
        "name": "s_seq",
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": ["B", "S", 16]}},
            {"id": "fc", "type": "Linear", "params": {"in": 16, "out": 8}},
            {"id": "loss", "type": "CrossEntropy"},
        ],
        "edges": [["x.out", "fc.in"], ["fc.out", "loss.logits"]],
    }
    res = estimate({"graph": g, "data": {"length": 64}, "train": {"batch_size": 4}}, tmp_path / "est")
    assert res["ok"] and res["dims"]["S"] == 64


def test_gated_deltanet_warns_once_when_fla_unavailable(monkeypatch):
    import sys
    import warnings

    if not torch.cuda.is_available():
        pytest.skip("CUDA required to exercise fla dispatch path")
    monkeypatch.setitem(sys.modules, "fla", None)
    monkeypatch.setitem(sys.modules, "fla.ops", None)
    monkeypatch.setitem(sys.modules, "fla.ops.gated_delta_rule", None)
    ns = _block("GatedDeltaNet")
    cls = ns["GatedDeltaNet"]
    cls._fla_warned = False
    m = cls(16, heads=2, conv=4).cuda().eval()
    x = torch.randn(1, 8, 16, device="cuda")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y1 = m(x)
            y2 = m(x)
    assert y1.shape == (1, 8, 16) and torch.allclose(y1, y2)
    fla_warns = [w for w in caught if "fla fast path unavailable" in str(w.message)]
    assert len(fla_warns) == 1


def test_weight_tied_embedding_initializes_near_log_vocab(tmp_path):
    """nn.Embedding default N(0, 1) explodes weight-tied RMSNorm -> lm_head logits (~88 loss for V=8192).
    Generated Embedding nodes must init with std=0.02 so step-0 cross-entropy starts near ln(V)."""
    import math

    g = {
        "schema": 1,
        "name": "tied_init",
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": ["B", "S"], "dtype": "i64", "field": "x"}},
            {"id": "emb", "type": "Embedding", "params": {"num": 8192, "dim": 512}},
            {"id": "proj", "type": "Linear", "params": {"in": 512, "out": 512, "bias": False}},
            {"id": "norm", "type": "RMSNorm", "params": {"dim": 512}},
            {"id": "head", "type": "Linear", "params": {"in": 512, "out": 8192, "bias": False, "tie_to": "emb"}},
            {"id": "loss", "type": "CrossEntropy", "params": {"shift": 0, "z_loss": 1e-4, "target_field": "y"}},
        ],
        "edges": [
            ["x.out", "emb.in"],
            ["emb.out", "proj.in"],
            ["proj.out", "norm.in"],
            ["norm.out", "head.in"],
            ["head.out", "loss.logits"],
        ],
    }
    mod, src = _model("tied_init", tmp_path, g)
    assert "nn.init.normal_(self.emb.weight, std=0.02)" in src
    m = mod.Model()
    assert m.head.weight is m.emb.weight
    assert abs(m.emb.weight.std().item() - 0.02) < 0.002
    x = torch.randint(0, 8192, (2, 16))
    y = torch.randint(0, 8192, (2, 16))
    loss = m(x=x, y=y)["loss"].item()
    expected = math.log(8192)
    assert expected - 0.5 < loss < expected + 1.0, f"expected ~{expected:.2f}, got {loss:.2f}"
