"""Reusable blocks and the residual streams around them."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import ShapeError, SymbolEnv, TensorType, fmt_shape
from ._checks import IN, OUT, last_dim_kept, need, need_float, need_last_dim, need_rank_at_least

# Ports and shapes of these depend on graph context; validate.py resolves them.
register(
    NodeType(
        "Subgraph",
        "residual",
        "Instance of a reusable block, optionally repeated N× with weight tying.",
        [],
        [],
        {
            "graph": Param(None, "str", required=True),
            "repeat": Param(1, "int"),
            "tie_weights": Param(False, "bool", doc="All repeats share one set of weights"),
            "inject": Param(False, "bool", doc="Looped transformer: from the second repeat on, each input is the previous output plus the original input"),
            "repeat_train": Param(None, "json", doc="Recurrent depth (Geiping et al. 2025): [min, max] repeats drawn per training step; "
                                  "repeat is the count at inference, and may exceed max. Needs tie_weights"),
            "grad_last": Param(0, "int", doc="Backpropagate through only the last k repeats (0 = all); earlier ones run without gradients"),
            "exit_tol": Param(0.0, "float", doc="Inference: stop repeating once the output moves by less than this fraction of its norm (0 = never)"),
            "capacity": Param(1.0, "float", doc="Mixture-of-Depths: share of tokens a learned router sends through the block; "
                              "the rest skip it (1 = all). Top-k over the sequence sees later tokens"),
            "args": Param({}, "json", doc="Values for the block's $parameters, e.g. {\"C\": 128}"),
        },
    )
)

register(NodeType("LayerScale", "residual", "Learned per-channel scale on a residual branch (CaiT, ConvNeXt), starts small.", IN, OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "init": Param(1e-5, "float")}, last_dim_kept, lambda p: {"gamma": p["dim"]}))


def _expand_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_rank_at_least(x, 2, "in", env)
    return {"out": TensorType([*x.shape[:-1], p["streams"], x.shape[-1]], x.dtype)}


def _stream(s: TensorType, p: Params, env: SymbolEnv, port: str) -> None:
    need_float(s, port)
    need_rank_at_least(s, 3, port, env)
    need_last_dim(s, p["dim"], port, env, "dim")
    if not env.unify(s.shape[-2], p["streams"]):
        raise ShapeError(f"expects …×streams×dim with streams={p['streams']}, got {fmt_shape(env.resolve_shape(s.shape))}", port)


def _read_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    s = need(ins, "in")
    _stream(s, p, env, "in")
    return {"out": TensorType([*s.shape[:-2], s.shape[-1]], s.dtype)}


def _write_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    s, b = need(ins, "stream"), need(ins, "branch")
    _stream(s, p, env, "stream")
    env.unify_shapes(b.shape, [*s.shape[:-2], s.shape[-1]], "branch", "branch vs stream without its streams dim ")
    return {"out": TensorType(list(s.shape), s.dtype)}


def _hyper(port: str) -> dict[str, Param]:
    return {"dim": Param(None, "int", required=True, size_of=f"{port}[-1]"), "streams": Param(4, "int", size_of=f"{port}[-2]")}



register(NodeType("HyperExpand", "residual", "Hyper-connections: widen the residual stream to n copies, …×D → …×n×D. "
                  "Read and write it with HyperRead / HyperWrite; collapse it at the end with Reduce (sum over the streams dim).",
                  IN, OUT, {"streams": Param(4, "int")}, _expand_infer))

register(NodeType("HyperRead", "residual", "Hyper-connections: the layer input, a learned input-dependent mix of the n streams "
                  "(mHC, DeepSeek-V4: weights in (0, 1) through a sigmoid), …×n×D → …×D.", IN, OUT, dict(_hyper("in")), _read_infer,
                  lambda p: {"proj.weight": p["streams"] * p["dim"] * p["streams"], "bias": p["streams"], "alpha": 1}))

register(NodeType("HyperWrite", "residual", "Hyper-connections: mixes the n streams with a doubly stochastic matrix (Sinkhorn, so the "
                  "signal neither grows nor fades with depth) and adds the layer output to each stream with a learned weight.",
                  [Port("stream", doc="The widened residual stream …×n×D"), Port("branch", doc="The layer's output …×D")], OUT, dict(_hyper("stream")), _write_infer,
                  lambda p: {"res_proj.weight": p["streams"] * p["dim"] * p["streams"] ** 2, "res_bias": p["streams"] ** 2,
                             "post_proj.weight": p["streams"] * p["dim"] * p["streams"], "post_bias": p["streams"], "alpha_res": 1, "alpha_post": 1}))
