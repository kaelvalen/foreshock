"""Graph neural networks."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import ShapeError, SymbolEnv, TensorType, fmt_shape
from ._checks import IN, OUT, need, need_float, need_last_dim, need_rank


def _gconv_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x, a = need(ins, "x"), need(ins, "adj")
    need_float(x, "x")
    need_rank(x, 3, "x", env, "B×N×F")
    need_last_dim(x, p["in"], "x", env, "in")
    need_rank(a, 3, "adj", env, "B×N×N")
    n = x.shape[1]
    if not env.unify(a.shape[0], x.shape[0]) or not env.unify(a.shape[1], n) or not env.unify(a.shape[2], n):
        raise ShapeError(f"adj must be B×N×N for x {fmt_shape(env.resolve_shape(x.shape))}, got {fmt_shape(env.resolve_shape(a.shape))}", "adj")
    return {"out": TensorType([x.shape[0], n, p["out"]], x.dtype)}


register(NodeType("GraphConv", "graph", "Graph convolution (Kipf & Welling): Â·X·W with a symmetric-normalised adjacency plus self loops.",
                  [Port("x", doc="Node features B×N×F"), Port("adj", doc="Adjacency B×N×N (0/1 or weights)")], OUT,
                  {"in": Param(None, "int", required=True, size_of="x[-1]"), "out": Param(None, "int", required=True), "bias": Param(True, "bool")}, _gconv_infer,
                  lambda p: {"lin.weight": p["in"] * p["out"], **({"lin.bias": p["out"]} if p["bias"] else {})},
                  lambda p: {"lin": (p["in"], p["out"])}, lambda p: p["out"]))


def _gpool_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_rank(x, 3, "in", env, "B×N×F")
    return {"out": TensorType([x.shape[0], x.shape[2]], x.dtype)}


register(NodeType("GraphPool", "graph", "Readout: mean, sum or max over the nodes of each graph, B×N×F → B×F.", IN, OUT,
                  {"op": Param("mean", "choice", choices=["mean", "sum", "max"])}, _gpool_infer))


def _graph_ins(p: Params, ins: Ins, env: SymbolEnv) -> TensorType:
    x, a = need(ins, "x"), need(ins, "adj")
    need_float(x, "x")
    need_rank(x, 3, "x", env, "B×N×F")
    need_last_dim(x, p["in"], "x", env, "in")
    need_rank(a, 3, "adj", env, "B×N×N")
    n = x.shape[1]
    if not env.unify(a.shape[0], x.shape[0]) or not env.unify(a.shape[1], n) or not env.unify(a.shape[2], n):
        raise ShapeError(f"adj must be B×N×N for x {fmt_shape(env.resolve_shape(x.shape))}, got {fmt_shape(env.resolve_shape(a.shape))}", "adj")
    return x


def _gat_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _graph_ins(p, ins, env)
    return {"out": TensorType([x.shape[0], x.shape[1], p["heads"] * p["out"] if p["concat"] else p["out"]], x.dtype)}


def _gin_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _graph_ins(p, ins, env)
    return {"out": TensorType([x.shape[0], x.shape[1], p["out"]], x.dtype)}


_GPORTS = [Port("x", doc="Node features B×N×F"), Port("adj", doc="Adjacency B×N×N (0/1)")]

register(NodeType("GAT", "graph", "Graph attention (Veličković et al. 2018): each node attends over its neighbours (and itself), "
                  "several heads concatenated or averaged.", _GPORTS, OUT,
                  {"in": Param(None, "int", required=True, size_of="x[-1]"), "out": Param(None, "int", required=True), "heads": Param(4, "int"),
                   "concat": Param(True, "bool", doc="Concatenate heads (else average them)")},
                  _gat_infer,
                  lambda p: {"lin.weight": p["in"] * p["heads"] * p["out"], "att_src": p["heads"] * p["out"], "att_dst": p["heads"] * p["out"],
                             "bias": p["heads"] * p["out"] if p["concat"] else p["out"]}))

register(NodeType("GIN", "graph", "Graph isomorphism network layer (Xu et al. 2019): MLP((1 + ε)·x + Σ neighbours), as expressive "
                  "as the Weisfeiler-Lehman test.", _GPORTS, OUT,
                  {"in": Param(None, "int", required=True, size_of="x[-1]"), "out": Param(None, "int", required=True), "hidden": Param(None, "int", doc="defaults to out")},
                  _gin_infer,
                  lambda p: {"fc1.weight": p["in"] * (p.get("hidden") or p["out"]), "fc1.bias": p.get("hidden") or p["out"],
                             "fc2.weight": (p.get("hidden") or p["out"]) * p["out"], "fc2.bias": p["out"], "eps": 1}))
