"""Activations."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, register
from ..shapes import ShapeError, SymbolEnv, TensorType, dim_div
from ._checks import (
    IN,
    OUT,
    last_dim_kept,
    need,
    need_channels,
    need_float,
    need_rank_at_least,
    same_float,
)

for _act, _doc in [
    ("ReLU", "max(0, x)."),
    ("SiLU", "x · sigmoid(x)."),
    ("Tanh", "Hyperbolic tangent."),
    ("Sigmoid", "Logistic sigmoid."),
]:
    register(NodeType(_act, "activation", _doc, IN, OUT, {}, same_float))

register(
    NodeType("Softmax", "activation", "Softmax along a dimension.", IN, OUT, {"dim": Param(-1, "int", signed=True)}, same_float)
)


def axis(d: int, rank: int) -> int:
    return d % rank if rank else 0


register(NodeType("GELU", "activation", "Gaussian error linear unit.", IN, OUT, {"approximate": Param("none", "choice", choices=["none", "tanh"])}, same_float))
register(NodeType("LeakyReLU", "activation", "max(x, slope·x).", IN, OUT, {"negative_slope": Param(0.01, "float")}, same_float))
register(NodeType("ELU", "activation", "Exponential linear unit.", IN, OUT, {"alpha": Param(1.0, "float")}, same_float))
register(NodeType("SELU", "activation", "Self-normalising ELU.", IN, OUT, {}, same_float))
register(NodeType("Mish", "activation", "x · tanh(softplus(x)).", IN, OUT, {}, same_float))
register(NodeType("Softplus", "activation", "log(1 + exp(β·x)) / β.", IN, OUT, {"beta": Param(1.0, "float")}, same_float))
register(NodeType("Hardswish", "activation", "Piecewise-linear swish (MobileNetV3).", IN, OUT, {}, same_float))
register(NodeType("LogSoftmax", "activation", "log(softmax(x)) along a dimension.", IN, OUT, {"dim": Param(-1, "int", signed=True)}, same_float))


def _glu_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    d = axis(p["dim"], len(x.shape))
    shape = env.resolve_shape(x.shape)
    try:
        shape[d] = dim_div(shape[d], 2)
    except ShapeError:
        raise ShapeError(f"dim {d} has odd size {shape[d]}", "in")
    return {"out": TensorType(shape, x.dtype)}


register(NodeType("GLU", "activation", "Gated linear unit: a · sigmoid(b) from the two halves of a dimension.", IN, OUT, {"dim": Param(-1, "int", signed=True)}, _glu_infer))
register(NodeType("ReLU6", "activation", "min(max(x, 0), 6) (MobileNet).", IN, OUT, {}, same_float))
register(NodeType("HardTanh", "activation", "Clips to [min, max] with a straight-through gradient inside.", IN, OUT, {"min": Param(-1.0, "float"), "max": Param(1.0, "float")}, same_float))
register(NodeType("Hardsigmoid", "activation", "Piecewise-linear sigmoid (MobileNetV3 gates).", IN, OUT, {}, same_float))
register(NodeType("Softsign", "activation", "x / (1 + |x|).", IN, OUT, {}, same_float))
register(NodeType("Swish", "activation", "x · sigmoid(β·x) with a learned β per channel (β = 1 is SiLU).", IN, OUT, {"dim": Param(None, "int", required=True, size_of="in[-1]")}, last_dim_kept, lambda p: {"beta": p["dim"]}))


def _prelu_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    if p["channels"] != 1:
        need_rank_at_least(x, 2, "in", env)
        need_channels(x, p["channels"], env, "channels")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("PReLU", "activation", "Leaky ReLU with a learned slope, one per channel (dim 1) or one shared (channels = 1).", IN, OUT,
                  {"channels": Param(1, "int", size_of="in[1]"), "init": Param(0.25, "float")}, _prelu_infer, lambda p: {"weight": p["channels"]}))

register(NodeType("GumbelSoftmax", "activation", "Differentiable sample from a categorical over the last dim (hard: one-hot forward, soft gradient).", IN, OUT,
                  {"tau": Param(1.0, "float"), "hard": Param(False, "bool")}, same_float))


def _topk_act_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank_at_least(x, 1, "in", env)
    last = env.resolve(x.shape[-1])
    if p["k"] < 1 or (isinstance(last, int) and p["k"] > last):
        raise ShapeError(f"k={p['k']} must be in 1..{last}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("KeepTopK", "activation", "Keeps the k largest values of the last dim and zeros the rest (TopK sparse autoencoders).",
                  IN, OUT, {"k": Param(32, "int")}, _topk_act_infer))

register(NodeType("SquaredReLU", "activation", "max(0, x)² (Primer, So et al. 2021).", IN, OUT, {}, same_float))
