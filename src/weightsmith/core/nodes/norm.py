"""Normalisation and conditional modulation."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import ShapeError, SymbolEnv, TensorType, fmt_shape
from ._checks import (
    IN,
    OUT,
    last_dim_kept,
    need,
    need_channels,
    need_float,
    need_last_dim,
    need_rank,
    need_rank_at_least,
    same_float,
)

register(
    NodeType(
        "LayerNorm",
        "norm",
        "Layer normalisation over the last dimension.",
        IN,
        OUT,
        {"dim": Param(None, "int", required=True, size_of="in[-1]"), "eps": Param(1e-5, "float")},
        last_dim_kept,
        lambda p: {"weight": p["dim"], "bias": p["dim"]},
        out_features=lambda p: p["dim"],
    )
)

register(
    NodeType(
        "RMSNorm",
        "norm",
        "Root-mean-square normalisation over the last dimension.",
        IN,
        OUT,
        {"dim": Param(None, "int", required=True, size_of="in[-1]"), "eps": Param(1e-6, "float")},
        last_dim_kept,
        lambda p: {"weight": p["dim"]},
        out_features=lambda p: p["dim"],
    )
)


def _bn(nd: int):
    def infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
        x = need(ins, "in")
        need_float(x, "in")
        ok = len(x.shape) in ((2, 3) if nd == 1 else (4,))
        if not ok:
            raise ShapeError(f"expects {'B×C or B×C×L' if nd == 1 else 'B×C×H×W'}, got {fmt_shape(env.resolve_shape(x.shape))}", "in")
        need_channels(x, p["features"], env, "features")
        return {"out": TensorType(list(x.shape), x.dtype)}

    return infer


_BN_PARAMS = {"features": Param(None, "int", required=True, size_of="in[1]"), "eps": Param(1e-5, "float"), "momentum": Param(0.1, "float")}
register(NodeType("BatchNorm1d", "norm", "Batch normalisation over B×C or B×C×L.", IN, OUT, dict(_BN_PARAMS), _bn(1), lambda p: {"weight": p["features"], "bias": p["features"]}))
register(NodeType("BatchNorm2d", "norm", "Batch normalisation over B×C×H×W.", IN, OUT, dict(_BN_PARAMS), _bn(2), lambda p: {"weight": p["features"], "bias": p["features"]}))


def _groupnorm_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank_at_least(x, 2, "in", env)
    need_channels(x, p["channels"], env, "channels")
    if p["channels"] % p["groups"]:
        raise ShapeError(f"groups={p['groups']} must divide channels={p['channels']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(
    NodeType("GroupNorm", "norm", "Group normalisation over channel groups.", IN, OUT,
             {"groups": Param(32, "int"), "channels": Param(None, "int", required=True, size_of="in[1]"), "eps": Param(1e-5, "float")},
             _groupnorm_infer, lambda p: {"weight": p["channels"], "bias": p["channels"]})
)


def _instnorm_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    need_channels(x, p["features"], env, "features")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(
    NodeType("InstanceNorm2d", "norm", "Per-sample, per-channel normalisation (style transfer, GANs).", IN, OUT,
             {"features": Param(None, "int", required=True, size_of="in[1]"), "affine": Param(False, "bool"), "eps": Param(1e-5, "float")},
             _instnorm_infer, lambda p: {"weight": p["features"], "bias": p["features"]} if p.get("affine") else {})
)

register(NodeType("L2Normalize", "norm", "Scales vectors to unit length along a dimension (embeddings).", IN, OUT, {"dim": Param(-1, "int", signed=True)}, same_float))


def _bn3_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 5, "in", env, "B×C×D×H×W")
    need_channels(x, p["features"], env, "features")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("BatchNorm3d", "norm", "Batch normalisation over B×C×D×H×W.", IN, OUT, dict(_BN_PARAMS), _bn3_infer,
                  lambda p: {"weight": p["features"], "bias": p["features"]}))

register(NodeType("DyT", "norm", "Dynamic Tanh, a normalisation-free LayerNorm replacement: γ · tanh(α·x) + β (Zhu et al. 2025).", IN, OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "init_alpha": Param(0.5, "float")}, last_dim_kept,
                  lambda p: {"alpha": 1, "weight": p["dim"], "bias": p["dim"]}))


def _adaln_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x, c = need(ins, "in"), need(ins, "cond")
    need_float(x, "in")
    need_float(c, "cond")
    need_rank_at_least(x, 2, "in", env)
    need_rank(c, 2, "cond", env, "B×C")
    need_last_dim(x, p["dim"], "in", env, "dim")
    need_last_dim(c, p["cond_dim"], "cond", env, "cond_dim")
    if not env.unify(x.shape[0], c.shape[0]):
        raise ShapeError("batch of cond differs from input", "cond")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("AdaLN", "norm", "Adaptive LayerNorm (DiT adaLN-Zero, FiLM): LN(x) · (1 + scale) + shift, scale and shift from a condition vector.",
                  [Port("in"), Port("cond", doc="Condition B×C (timestep, class, style embedding)")], OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "cond_dim": Param(None, "int", required=True, size_of="cond[-1]"), "eps": Param(1e-6, "float"),
                   "zero_init": Param(True, "bool", doc="Start as plain LN: the condition projection is initialised to zero")},
                  _adaln_infer, lambda p: {"proj.weight": 2 * p["dim"] * p["cond_dim"], "proj.bias": 2 * p["dim"]}))


def _ln2d_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    need_channels(x, p["channels"], env, "channels")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("LayerNorm2d", "norm", "LayerNorm over the channels of a B×C×H×W map at each position (ConvNeXt).", IN, OUT,
                  {"channels": Param(None, "int", required=True, size_of="in[1]"), "eps": Param(1e-6, "float")}, _ln2d_infer,
                  lambda p: {"weight": p["channels"], "bias": p["channels"]}))


def _film_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x, c = need(ins, "in"), need(ins, "cond")
    need_float(x, "in")
    need_float(c, "cond")
    need_rank(c, 2, "cond", env, "B×C")
    need_last_dim(c, p["cond_dim"], "cond", env, "cond_dim")
    if p["axis"] == "last":
        need_rank_at_least(x, 2, "in", env)
        need_last_dim(x, p["dim"], "in", env, "dim")
    else:
        need_rank_at_least(x, 3, "in", env)
        need_channels(x, p["dim"], env, "dim")
    if not env.unify(x.shape[0], c.shape[0]):
        raise ShapeError("batch of cond differs from input", "cond")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("FiLM", "norm", "Feature-wise linear modulation (Perez et al. 2018): x · (1 + γ) + β with γ, β projected from a "
                  "condition vector; starts as identity.", [Port("in"), Port("cond", doc="Condition B×C")], OUT,
                  {"dim": Param(None, "int", required=True), "cond_dim": Param(None, "int", required=True, size_of="cond[-1]"),
                   "axis": Param("last", "choice", choices=["last", "channel"], doc="Modulate the last dim (tokens) or dim 1 (B×C×… maps)")},
                  _film_infer, lambda p: {"proj.weight": p["cond_dim"] * 2 * p["dim"], "proj.bias": 2 * p["dim"]}))


def _grn_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    need_channels(x, p["channels"], env, "channels")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("GRN", "norm", "Global response normalisation (ConvNeXt V2, Woo et al. 2023): scales each channel by its norm relative to the "
                  "other channels. Starts as the identity.", IN, OUT, {"channels": Param(None, "int", required=True, size_of="in[1]")}, _grn_infer,
                  lambda p: {"gamma": p["channels"], "beta": p["channels"]}))
