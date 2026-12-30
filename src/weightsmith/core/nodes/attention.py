"""Attention and the position biases it takes."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import ShapeError, SymbolEnv, TensorType, fmt_shape
from ._checks import (
    IN,
    OUT,
    need,
    need_float,
    need_last_dim,
    need_rank,
    need_rank_at_least,
    need_seq,
)


def _head_dim(p: Params) -> int:
    return p.get("head_dim") or (p["dim"] // p["heads"])


def _q_dim(p: Params) -> int:
    return p["heads"] * _head_dim(p)


def _kv_dim(p: Params) -> int:
    return (p.get("kv_heads") or p["heads"]) * _head_dim(p)


def _attn_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 3, "in", env, "B×T×D")
    need_last_dim(x, p["dim"], "in", env, "dim")
    hd = p.get("head_dim")
    if hd is None:
        if p["dim"] % p["heads"]:
            raise ShapeError(f"dim={p['dim']} is not divisible by heads={p['heads']}", "in")
        hd = p["dim"] // p["heads"]
    elif hd <= 0:
        raise ShapeError(f"head_dim={hd} must be positive", "in")
    kv = p.get("kv_heads") or p["heads"]
    if p["heads"] % kv:
        raise ShapeError(f"heads={p['heads']} is not divisible by kv_heads={kv}", "in")
    if p.get("rope") and hd % 2:
        raise ShapeError("RoPE needs an even head dimension", "in")
    rd = p.get("rotary_dim")
    if rd is not None and (rd <= 0 or rd % 2 or rd > hd):
        raise ShapeError(f"rotary_dim={rd} must be even and in 2..head_dim={hd}", "in")
    kv_shape = [x.shape[0], 2, kv, x.shape[1], hd]
    for port in ("shared_kv", "v_first"):
        s = ins.get(port)
        if s is not None:
            need_float(s, port)
            env.unify_shapes(s.shape, kv_shape, port, f"{port} vs B×2×kv_heads×T×head_dim ")
    if not p.get("own_kv", True) and ins.get("shared_kv") is None:
        raise ShapeError("own_kv=false: connect shared_kv (another Attention's kv output)", "shared_kv")
    m = ins.get("mask")
    if m is not None:
        if len(m.shape) != 2 or not env.unify(m.shape[0], x.shape[0]) or not env.unify(m.shape[1], x.shape[1]):
            raise ShapeError(f"mask must be B×T, got {fmt_shape(env.resolve_shape(m.shape))}", "mask")
    b = ins.get("bias")
    if b is not None:
        t = env.resolve(x.shape[1])
        bs = env.resolve_shape(b.shape)
        if len(bs) not in (3, 4) or not env.unify(bs[-1], t) or not env.unify(bs[-2], t) or not env.unify(bs[-3], p["heads"]):
            raise ShapeError(f"bias must be heads×T×T ({p['heads']}×{t}×{t}), got {fmt_shape(bs)}", "bias")
    return {"out": TensorType(list(x.shape), x.dtype), "kv": TensorType(kv_shape, x.dtype)}


def _attn_weights(p: Params) -> dict[str, int]:
    d, qd, kvd, hd = p["dim"], _q_dim(p), _kv_dim(p), _head_dim(p)
    own = p.get("own_kv", True)
    w: dict[str, int] = {}
    for proj, fin, fout in (("q_proj", d, qd), ("k_proj", d, kvd), ("v_proj", d, kvd), ("o_proj", qd, d)):
        if not own and proj in ("k_proj", "v_proj"):
            continue
        w[f"{proj}.weight"] = fin * fout
        if (p.get("o_bias", True) if proj == "o_proj" else p.get("bias", True)):
            w[f"{proj}.bias"] = fout
    if p.get("qk_norm") == "rms":
        w["q_norm.weight"] = hd
        if own:
            w["k_norm.weight"] = hd
    if p.get("gate", "none") != "none":
        w["g_proj.weight"] = d * (p["heads"] if p["gate"] == "head" else qd)
    if p.get("sinks"):
        w["sinks"] = p["heads"]
    return w


def _attn_targets(p: Params) -> dict[str, tuple[int, int]]:
    t = {"q_proj": (p["dim"], _q_dim(p)), "k_proj": (p["dim"], _kv_dim(p)), "v_proj": (p["dim"], _kv_dim(p)), "o_proj": (_q_dim(p), p["dim"])}
    if not p.get("own_kv", True):
        del t["k_proj"], t["v_proj"]
    return t


register(
    NodeType(
        "Attention",
        "attention",
        "Multi-head self-attention: grouped-query (kv_heads), RoPE (full or partial) or NoPE, QK-norm, chunked local attention, "
        "output gate, attention sinks, optional additive bias; shares keys and values across layers through kv.",
        [Port("in"), Port("bias", optional=True, doc="Additive attention bias, heads×T×T (e.g. RelativePositionBias)"),
         Port("mask", optional=True, doc="Padding mask B×T: 1 = token, 0 = padding (keys)"),
         Port("shared_kv", optional=True, doc="Cross-layer KV sharing: use another layer's kv instead of computing keys and values"),
         Port("v_first", optional=True, doc="Value residual (ResFormer): an earlier layer's kv; its values are averaged into this layer's")],
        [Port("out"), Port("kv", optional=True, doc="The keys (after RoPE) and values this layer attended with, B×2×kv_heads×T×head_dim")],
        {
            "dim": Param(None, "int", required=True, size_of="in[-1]"),
            "heads": Param(8, "int"),
            "kv_heads": Param(None, "int", doc="Grouped-query attention: key/value heads (defaults to heads)"),
            "head_dim": Param(None, "int", doc="Per-head dimension (defaults to dim / heads; set when heads × head_dim ≠ dim, e.g. Qwen3)"),
            "causal": Param(False, "bool"),
            "dropout": Param(0.0, "float"),
            "bias": Param(True, "bool", doc="Bias on q/k/v"),
            "o_bias": Param(True, "bool", doc="Bias on the output projection"),
            "rope": Param(False, "bool", doc="Rotary position embedding on q and k"),
            "rope_theta": Param(10000.0, "float"),
            "rope_scaling": Param(None, "json", doc='e.g. {"type": "llama3", "factor": 32, "low_freq_factor": 1, "high_freq_factor": 4, "original_max_position_embeddings": 8192}'),
            "qk_norm": Param("none", "choice", choices=["none", "rms", "l2"], doc="Normalise q and k per head (rms: learned scale, l2: none)"),
            "chunk": Param(0, "int", doc="Local attention inside chunks of this many tokens (0 = full)"),
            "nope_temp": Param(False, "bool", doc="Llama 4 NoPE layers: scale q by log(position) for long context"),
            "softcap": Param(0.0, "float", doc="Gemma 2: attention logits become softcap · tanh(s / softcap) (0 = off)"),
            "rotary_dim": Param(None, "int", doc="Partial RoPE: rotate only the first rotary_dim dims of each head (GLM, Phi); defaults to head_dim"),
            "gate": Param("none", "choice", choices=["none", "head", "elementwise"],
                          doc="Gated attention (Qwen3-Next): sigmoid(x·W) scales each head's output, one gate per head or per channel"),
            "sinks": Param(False, "bool", doc="Learned attention sink per head (gpt-oss): a logit with no value, so a head can attend to nothing"),
            "own_kv": Param(True, "bool", doc="false: no key/value projections, keys and values come from shared_kv"),
        },
        _attn_infer,
        _attn_weights,
        _attn_targets,
        lambda p: p["dim"],
    )
)


def _xattn_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x, c = need(ins, "in"), need(ins, "context")
    need_float(x, "in")
    need_rank(x, 3, "in", env, "B×T×D")
    need_rank(c, 3, "context", env, "B×S×Dc")
    need_last_dim(x, p["dim"], "in", env, "dim")
    need_last_dim(c, p.get("context_dim") or p["dim"], "context", env, "context_dim")
    if not env.unify(x.shape[0], c.shape[0]):
        raise ShapeError("batch of context differs from input", "context")
    if p["dim"] % p["heads"]:
        raise ShapeError(f"dim={p['dim']} is not divisible by heads={p['heads']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


def _xattn_weights(p: Params) -> dict[str, int]:
    d, c = p["dim"], p.get("context_dim") or p["dim"]
    w = {"q_proj.weight": d * d, "k_proj.weight": c * d, "v_proj.weight": c * d, "o_proj.weight": d * d}
    if p.get("bias", True):
        w |= {"q_proj.bias": d, "k_proj.bias": d, "v_proj.bias": d, "o_proj.bias": d}
    return w


register(
    NodeType(
        "CrossAttention",
        "attention",
        "Queries from the input, keys/values from a context sequence (decoders, conditioning).",
        [Port("in"), Port("context")],
        OUT,
        {"dim": Param(None, "int", required=True, size_of="in[-1]"), "heads": Param(8, "int"), "context_dim": Param(None, "int", doc="Defaults to dim", size_of="context[-1]"),
         "dropout": Param(0.0, "float"), "bias": Param(True, "bool")},
        _xattn_infer,
        _xattn_weights,
        lambda p: {"q_proj": (p["dim"], p["dim"]), "k_proj": (p.get("context_dim") or p["dim"], p["dim"]),
                   "v_proj": (p.get("context_dim") or p["dim"], p["dim"]), "o_proj": (p["dim"], p["dim"])},
        lambda p: p["dim"],
    )
)


def heads_by_time_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_rank_at_least(x, 2, "in", env)
    t = env.resolve(x.shape[1])
    return {"out": TensorType([p["heads"], t, t], "f32")}


register(NodeType("ALiBi", "attention", "Attention with linear biases: a fixed per-head distance penalty → heads×T×T (into Attention.bias).", IN, OUT,
                  {"heads": Param(None, "int", required=True), "causal": Param(True, "bool")}, heads_by_time_infer))

register(NodeType("SlidingWindowBias", "attention", "Masks keys farther than window tokens away → heads×T×T (Mistral-style local attention; add to other biases).", IN, OUT,
                  {"heads": Param(None, "int", required=True), "window": Param(256, "int"), "causal": Param(True, "bool")}, heads_by_time_infer))


def _linattn_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 3, "in", env, "B×T×D")
    need_last_dim(x, p["dim"], "in", env, "dim")
    if p["dim"] % p["heads"]:
        raise ShapeError(f"dim={p['dim']} is not divisible by heads={p['heads']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("LinearAttention", "attention", "Kernelised attention, O(T) in sequence length (elu + 1 feature map; causal = running sums).", IN, OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "heads": Param(8, "int"), "causal": Param(False, "bool")}, _linattn_infer,
                  lambda p: {f"{k}.{w}": p["dim"] * p["dim"] if w == "weight" else p["dim"] for k in ("q_proj", "k_proj", "v_proj", "o_proj") for w in ("weight", "bias")},
                  lambda p: {k: (p["dim"], p["dim"]) for k in ("q_proj", "k_proj", "v_proj", "o_proj")}, lambda p: p["dim"]))


def _mla_weights(p: Params) -> dict[str, int]:
    d, h, qr, kvr = p["dim"], p["heads"], p["q_lora_rank"], p["kv_lora_rank"]
    qk = p["qk_nope_dim"] + p["qk_rope_dim"]
    q = {"q_a_proj.weight": d * qr, "q_a_layernorm.weight": qr, "q_b_proj.weight": qr * h * qk} if qr else {"q_proj.weight": d * h * qk}
    return q | {"kv_a_proj_with_mqa.weight": d * (kvr + p["qk_rope_dim"]), "kv_a_layernorm.weight": kvr,
                "kv_b_proj.weight": kvr * h * (p["qk_nope_dim"] + p["v_head_dim"]), "o_proj.weight": h * p["v_head_dim"] * d}


def _mla_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_seq(x, p["dim"], env)
    if p["qk_rope_dim"] % 2 or p["qk_rope_dim"] <= 0:
        raise ShapeError("qk_rope_dim must be even and positive", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("MLAttention", "attention", "Multi-head latent attention (DeepSeek-V2/V3, Kimi): keys and values come from one small "
                  "latent per token (kv_lora_rank), plus a shared RoPE key; the KV cache stores only that latent.", IN, OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "heads": Param(8, "int"),
                   "q_lora_rank": Param(0, "int", doc="Low-rank query (0 = full projection)"), "kv_lora_rank": Param(64, "int"),
                   "qk_nope_dim": Param(32, "int"), "qk_rope_dim": Param(16, "int"), "v_head_dim": Param(32, "int"),
                   "rope_theta": Param(10000.0, "float"), "causal": Param(False, "bool")},
                  _mla_infer, _mla_weights, out_features=lambda p: p["dim"]))


def _diff_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_seq(x, p["dim"], env)
    if p["dim"] % (2 * p["heads"]):
        raise ShapeError(f"dim={p['dim']} must be divisible by 2·heads={2 * p['heads']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


def _diff_weights(p: Params) -> dict[str, int]:
    d, hd = p["dim"], p["dim"] // p["heads"]
    return {f"{k}.weight": d * d for k in ("q_proj", "k_proj", "v_proj", "o_proj")} | {
        k: hd // 2 for k in ("lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2")} | {"subln.weight": hd}


register(NodeType("DiffAttention", "attention", "Differential attention (Ye et al. 2025): the difference of two softmax maps cancels "
                  "attention noise; λ is learned, starting from a depth-dependent value.", IN, OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "heads": Param(4, "int"), "causal": Param(False, "bool"),
                   "depth": Param(0, "int", doc="Layer index, sets λ_init = 0.8 − 0.6·exp(−0.3·depth)")},
                  _diff_infer, _diff_weights,
                  lambda p: {k: (p["dim"], p["dim"]) for k in ("q_proj", "k_proj", "v_proj", "o_proj")}, lambda p: p["dim"]))


def _win_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 4, "in", env, "B×H×W×C (channels last)")
    need_last_dim(x, p["dim"], "in", env, "dim")
    w = p["window"]
    for d in env.resolve_shape(x.shape[1:3]):
        if isinstance(d, int) and d % w:
            raise ShapeError(f"spatial size {d} is not divisible by window={w}", "in")
    if not 0 <= p["shift"] < w:
        raise ShapeError(f"shift={p['shift']} must be in 0..window-1", "in")
    if p["dim"] % p["heads"]:
        raise ShapeError(f"dim={p['dim']} is not divisible by heads={p['heads']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("WindowAttention", "attention", "Swin attention inside non-overlapping windows of a B×H×W×C map, with a learned "
                  "relative position bias; shift > 0 offsets the windows (use window/2 every other block).", IN, OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "heads": Param(4, "int"), "window": Param(7, "int"), "shift": Param(0, "int")},
                  _win_infer,
                  lambda p: {"qkv.weight": 3 * p["dim"] ** 2, "qkv.bias": 3 * p["dim"], "proj.weight": p["dim"] ** 2, "proj.bias": p["dim"],
                             "relative_position_bias_table": (2 * p["window"] - 1) ** 2 * p["heads"]},
                  lambda p: {"qkv": (p["dim"], 3 * p["dim"]), "proj": (p["dim"], p["dim"])}, lambda p: p["dim"]))
