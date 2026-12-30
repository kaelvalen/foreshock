"""Recurrent and state-space layers over time."""

from __future__ import annotations

import math

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import ShapeError, SymbolEnv, TensorType
from ._checks import IN, OUT, need, need_float, need_last_dim, need_rank, need_seq


def _rnn(gates: int, kind: str):
    def infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
        x = need(ins, "in")
        need_float(x, "in")
        need_rank(x, 3, "in", env, "B×T×F")
        need_last_dim(x, p["input"], "in", env, "input")
        h = p["hidden"] * (2 if p["bidirectional"] else 1)
        return {"out": TensorType([x.shape[0], x.shape[1], h], x.dtype), "last": TensorType([x.shape[0], h], x.dtype)}

    def weights(p: Params) -> dict[str, int]:
        h, dirs = p["hidden"], 2 if p["bidirectional"] else 1
        w: dict[str, int] = {}
        for layer in range(p["layers"]):
            fin = p["input"] if layer == 0 else h * dirs
            for d in range(dirs):
                sfx = f"l{layer}" + ("_reverse" if d else "")
                w[f"rnn.weight_ih_{sfx}"] = gates * h * fin
                w[f"rnn.weight_hh_{sfx}"] = gates * h * h
                if p.get("bias", True):
                    w[f"rnn.bias_ih_{sfx}"] = gates * h
                    w[f"rnn.bias_hh_{sfx}"] = gates * h
        return w

    register(
        NodeType(
            kind,
            "sequence",
            {"LSTM": "Long short-term memory.", "GRU": "Gated recurrent unit.", "RNN": "Elman RNN (tanh)."}[kind]
            + " out: every step; last: the final step (both directions concatenated).",
            IN,
            [Port("out"), Port("last")],
            {"input": Param(None, "int", required=True, size_of="in[-1]"), "hidden": Param(None, "int", required=True), "layers": Param(1, "int"),
             "bidirectional": Param(False, "bool"), "dropout": Param(0.0, "float"), "bias": Param(True, "bool")},
            infer,
            weights,
            out_features=lambda p: p["hidden"] * (2 if p["bidirectional"] else 1),
        )
    )


_rnn(4, "LSTM")
_rnn(3, "GRU")
_rnn(1, "RNN")


def _mamba_dims(p: Params) -> tuple[int, int, int]:
    e = p["expand"] * p["dim"]
    r = p.get("dt_rank") or math.ceil(p["dim"] / 16)
    return e, r, p["d_state"]


def _mamba_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 3, "in", env, "B×T×D")
    need_last_dim(x, p["dim"], "in", env, "dim")
    return {"out": TensorType(list(x.shape), x.dtype)}


def _mamba_weights(p: Params) -> dict[str, int]:
    e, r, n = _mamba_dims(p)
    d = p["dim"]
    return {
        "in_proj.weight": d * 2 * e,
        "conv1d.weight": e * p["d_conv"],
        "conv1d.bias": e,
        "x_proj.weight": e * (r + 2 * n),
        "dt_proj.weight": r * e,
        "dt_proj.bias": e,
        "A_log": e * n,
        "D": e,
        "out_proj.weight": e * d,
    }


register(
    NodeType(
        "Mamba",
        "sequence",
        "Selective state-space mixer (Mamba): causal, linear in sequence length.",
        IN,
        OUT,
        {"dim": Param(None, "int", required=True, size_of="in[-1]"), "d_state": Param(16, "int"), "d_conv": Param(4, "int"), "expand": Param(2, "int"),
         "dt_rank": Param(None, "int", doc="Defaults to ceil(dim / 16)")},
        _mamba_infer,
        _mamba_weights,
        lambda p: {"in_proj": (p["dim"], 2 * _mamba_dims(p)[0]), "out_proj": (_mamba_dims(p)[0], p["dim"])},
        lambda p: p["dim"],
    )
)


def _even_head_dim(p: Params) -> int:
    if p.get("head_dim"):
        return p["head_dim"]
    if p["dim"] % p["heads"]:
        raise ShapeError(f"dim={p['dim']} is not divisible by heads={p['heads']}", "in")
    return p["dim"] // p["heads"]


def _same_seq(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_seq(x, p["dim"], env)
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("ShortConv", "sequence", "Causal depthwise convolution over time, B×T×D → B×T×D: the short conv in Mamba and DeltaNet, "
                  "and the Canon layers that mix neighbouring tokens cheaply.", IN, OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "kernel": Param(4, "int"), "act": Param("none", "choice", choices=["none", "silu"]),
                   "bias": Param(False, "bool")},
                  _same_seq, lambda p: {"weight": p["dim"] * p["kernel"], **({"bias": p["dim"]} if p.get("bias") else {})}))


def _gdn_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_seq(x, p["dim"], env)
    _even_head_dim(p)
    return {"out": TensorType(list(x.shape), x.dtype)}


def _gdn_weights(p: Params) -> dict[str, int]:
    d, h, hd = p["dim"], p["heads"], _even_head_dim(p)
    a = h if p.get("decay", "head") == "head" else h * hd
    return {"q_proj.weight": d * h * hd, "k_proj.weight": d * h * hd, "v_proj.weight": d * h * hd, "a_proj.weight": d * a,
            "b_proj.weight": d * h, "g_proj.weight": d * h * hd, "o_proj.weight": h * hd * d, "A_log": h, "dt_bias": a,
            "conv.weight": 3 * h * hd * p["conv"], "o_norm.weight": hd}


register(NodeType("GatedDeltaNet", "sequence", "Linear attention with the gated delta rule (Yang et al. 2025): a fixed-size state per head "
                  "that decays and is edited per token, O(T). The linear layer of Qwen3-Next; decay=channel is Kimi Delta Attention. Causal.",
                  IN, OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "heads": Param(4, "int"), "head_dim": Param(None, "int", doc="defaults to dim / heads"),
                   "conv": Param(4, "int", doc="Short causal conv on q, k, v"),
                   "decay": Param("head", "choice", choices=["head", "channel"], doc="One forget gate per head (Gated DeltaNet) or per key channel (KDA)")},
                  _gdn_infer, _gdn_weights,
                  lambda p: {k: (p["dim"], p["heads"] * _even_head_dim(p)) for k in ("q_proj", "k_proj", "v_proj")} | {"o_proj": (p["heads"] * _even_head_dim(p), p["dim"])},
                  lambda p: p["dim"]))

register(NodeType("RGLRU", "sequence", "Real-gated linear recurrent unit (Griffin, De et al. 2024): a per-channel decay in (0, 1) set by the input, "
                  "a gated input, no hidden matrix. Causal.", IN, OUT, {"dim": Param(None, "int", required=True, size_of="in[-1]")}, _same_seq,
                  lambda p: {"decay": p["dim"], "gate_a.weight": p["dim"] ** 2, "gate_a.bias": p["dim"], "gate_x.weight": p["dim"] ** 2, "gate_x.bias": p["dim"]},
                  out_features=lambda p: p["dim"]))
register(NodeType("TokenShift", "sequence", "Mixes each token with the one before it, one learned ratio per channel (RWKV). Causal.", IN, OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]")}, _same_seq, lambda p: {"mix": p["dim"]}, out_features=lambda p: p["dim"]))


def _fourier_mix_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 3, "in", env, "B×T×D")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("FourierMix", "sequence", "Token mixing without weights (FNet, Lee-Thorp et al. 2021): the real part of a Fourier transform over "
                  "T and D. Every token sees every other, so it is not causal.", IN, OUT, {}, _fourier_mix_infer))
