"""Linear and feed-forward layers."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, register
from ..shapes import ShapeError, SymbolEnv, TensorType
from ._checks import (
    IN,
    OUT,
    need,
    need_channels,
    need_float,
    need_last_dim,
    need_rank,
    need_rank_at_least,
)


def _linear_infer(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_last_dim(x, params["in"], "in", env, "in")
    return {"out": TensorType(list(x.shape[:-1]) + [params["out"]], x.dtype)}


def _linear_weights(p: Params) -> dict[str, int]:
    w = {"weight": 0 if p.get("tie_to") else p["in"] * p["out"]}  # a tied weight is counted on its owner
    if p.get("bias", True):
        w["bias"] = p["out"]
    return w


register(
    NodeType(
        "Linear",
        "layers",
        "y = x Wᵀ + b over the last dimension.",
        IN,
        OUT,
        {
            "in": Param(None, "int", required=True, size_of="in[-1]"),
            "out": Param(None, "int", required=True),
            "bias": Param(True, "bool"),
            "tie_to": Param(None, "str", doc="Share the weight of an Embedding node (e.g. an LM head tied to the input embedding)"),
        },
        _linear_infer,
        _linear_weights,
        lambda p: {"weight": (p["in"], p["out"])},
        lambda p: p["out"],
    )
)


def _mlp_infer(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_last_dim(x, params["dim"], "in", env, "dim")
    out = params.get("out") or params["dim"]
    return {"out": TensorType(list(x.shape[:-1]) + [out], x.dtype)}


def _mlp_weights(p: Params) -> dict[str, int]:
    d, h, o = p["dim"], p["hidden"], p.get("out") or p["dim"]
    return {"fc1.weight": d * h, "fc1.bias": h, "fc2.weight": h * o, "fc2.bias": o}


register(
    NodeType(
        "MLP",
        "layers",
        "Two-layer feed-forward: fc2(act(fc1(x))).",
        IN,
        OUT,
        {
            "dim": Param(None, "int", required=True, size_of="in[-1]"),
            "hidden": Param(None, "int", required=True),
            "out": Param(None, "int", doc="Defaults to dim"),
            "act": Param("gelu", "choice", choices=["gelu", "gelu_tanh", "relu", "silu", "tanh"]),
            "dropout": Param(0.0, "float"),
        },
        _mlp_infer,
        _mlp_weights,
        lambda p: {"fc1": (p["dim"], p["hidden"]), "fc2": (p["hidden"], p.get("out") or p["dim"])},
        lambda p: p.get("out") or p["dim"],
    )
)


def _gated_weights(p: Params) -> dict[str, int]:
    d, h, o = p["dim"], p["hidden"], p.get("out") or p["dim"]
    w = {"gate_proj.weight": d * h, "up_proj.weight": d * h, "down_proj.weight": h * o}
    if p.get("bias"):
        w |= {"gate_proj.bias": h, "up_proj.bias": h, "down_proj.bias": o}
    return w


register(
    NodeType(
        "GatedMLP",
        "layers",
        "Gated feed-forward (SwiGLU): down(act(gate(x)) · up(x)).",
        IN,
        OUT,
        {
            "dim": Param(None, "int", required=True, size_of="in[-1]"),
            "hidden": Param(None, "int", required=True),
            "out": Param(None, "int", doc="Defaults to dim"),
            "act": Param("silu", "choice", choices=["silu", "gelu"]),
            "bias": Param(False, "bool"),
        },
        _mlp_infer,
        _gated_weights,
        lambda p: {"gate_proj": (p["dim"], p["hidden"]), "up_proj": (p["dim"], p["hidden"]), "down_proj": (p["hidden"], p.get("out") or p["dim"])},
        lambda p: p.get("out") or p["dim"],
    )
)


def _moe_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_last_dim(x, p["dim"], "in", env, "dim")
    if not 1 <= p["top_k"] <= p["num_experts"]:
        raise ShapeError(f"top_k={p['top_k']} must be in 1..num_experts={p['num_experts']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


def _moe_weights(p: Params) -> dict[str, int]:
    d, h, e = p["dim"], p["hidden"], p["num_experts"]
    w = {"router.weight": d * e, "experts.gate_up_proj": e * d * 2 * h, "experts.down_proj": e * h * d}
    if p.get("shared_hidden"):
        s = p["shared_hidden"]
        w |= {"shared_expert.gate_proj.weight": d * s, "shared_expert.up_proj.weight": d * s, "shared_expert.down_proj.weight": s * d}
    return w


register(
    NodeType(
        "MoE",
        "layers",
        "Mixture of SwiGLU experts. softmax: top-k weights renormalised over the output (Mixtral); "
        "sigmoid: the score scales the expert's input (Llama 4). Optional always-on shared expert.",
        IN,
        OUT,
        {"dim": Param(None, "int", required=True, size_of="in[-1]"), "hidden": Param(None, "int", required=True), "num_experts": Param(8, "int"),
         "top_k": Param(2, "int"), "router": Param("softmax", "choice", choices=["softmax", "sigmoid"]),
         "shared_hidden": Param(0, "int", doc="Shared expert width (0 = none)"),
         "balance": Param("none", "choice", choices=["none", "bias"],
                          doc="bias: auxiliary-loss-free balancing (DeepSeek-V3), a per-expert bias on routing only, nudged toward even load each step")},
        _moe_infer,
        _moe_weights,
        lambda p: {"router": (p["dim"], p["num_experts"])},
        lambda p: p["dim"],
    )
)


def _se_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank_at_least(x, 3, "in", env)
    need_channels(x, p["channels"], env, "channels")
    return {"out": TensorType(list(x.shape), x.dtype)}


def _se_hidden(p: Params) -> int:
    return max(1, p["channels"] // p["reduction"])


register(NodeType("SqueezeExcite", "layers", "Channel attention: global pool → bottleneck MLP → sigmoid gate per channel (SENet, EfficientNet).", IN, OUT,
                  {"channels": Param(None, "int", required=True, size_of="in[1]"), "reduction": Param(4, "int")}, _se_infer,
                  lambda p: {"fc1.weight": p["channels"] * _se_hidden(p), "fc1.bias": _se_hidden(p), "fc2.weight": _se_hidden(p) * p["channels"], "fc2.bias": p["channels"]}))


def _bitlinear_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_last_dim(x, p["in"], "in", env, "in")
    return {"out": TensorType([*x.shape[:-1], p["out"]], x.dtype)}


register(NodeType("BitLinear", "layers", "Ternary linear layer (BitNet b1.58): weights quantised to {−1, 0, +1}·scale and activations "
                  "to 8 bits in the forward pass, full-precision gradients through a straight-through estimator.", IN, OUT,
                  {"in": Param(None, "int", required=True, size_of="in[-1]"), "out": Param(None, "int", required=True), "bias": Param(False, "bool")},
                  _bitlinear_infer, lambda p: {"weight": p["in"] * p["out"], **({"bias": p["out"]} if p.get("bias") else {})},
                  out_features=lambda p: p["out"]))


def _kan_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    if p["grid"] < 2:
        raise ShapeError("grid needs at least 2 basis functions", "in")
    return _linear_infer(p, ins, env)


register(NodeType("KANLinear", "layers", "Kolmogorov-Arnold layer (Liu et al. 2024): each input-output pair has its own learned 1-D function, "
                  "a sum of Gaussian bumps on [-range, range] plus a SiLU term.", IN, OUT,
                  {"in": Param(None, "int", required=True, size_of="in[-1]"), "out": Param(None, "int", required=True),
                   "grid": Param(8, "int", doc="Gaussian bumps per function"),
                   "range": Param(2.0, "float", doc="Inputs outside ±range see only the SiLU term; normalise before this layer")},
                  _kan_infer, lambda p: {"base": p["in"] * p["out"], "coef": p["in"] * p["out"] * p["grid"]}, out_features=lambda p: p["out"]))


def _eca_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    if p["kernel"] % 2 == 0:
        raise ShapeError(f"kernel={p['kernel']} must be odd", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("ECA", "layers", "Efficient channel attention (Wang et al. 2020): a sigmoid gate per channel from a 1-D convolution over "
                  "the pooled channels. No bottleneck, only kernel weights.", IN, OUT, {"kernel": Param(3, "int")}, _eca_infer,
                  lambda p: {"conv.weight": p["kernel"]}))
