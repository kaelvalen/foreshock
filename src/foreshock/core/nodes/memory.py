"""Trainable lookup memories."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import INT_DTYPES, ShapeError, SymbolEnv, TensorType
from ._checks import IN, OUT, need, need_float, need_last_dim, need_rank_at_least, need_seq


def _orders(p: Params) -> list[int]:
    o = p["orders"]
    if not (isinstance(o, list) and o and all(isinstance(n, int) and n >= 1 for n in o)):
        raise ShapeError("orders must be a list of n-gram lengths, e.g. [2, 3]", "ids")
    return o


def _ngram_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x, ids = need(ins, "in"), need(ins, "ids")
    need_seq(x, p["dim"], env)
    if ids.dtype not in INT_DTYPES:
        raise ShapeError(f"ids must be token ids (i64), got {ids.dtype}", "ids")
    env.unify_shapes(ids.shape, x.shape[:2], "ids", "ids vs in[:2] ")
    _orders(p)
    return {"out": TensorType(list(x.shape), x.dtype)}


def _ngram_primes(limit: int, count: int) -> list[int]:
    def is_prime(v: int) -> bool:
        if v < 2:
            return False
        if v % 2 == 0:
            return v == 2
        d = 3
        while d * d <= v:
            if v % d == 0:
                return False
            d += 2
        return True

    out: list[int] = []
    cand = limit - 1
    while len(out) < count and cand >= 2:
        if is_prime(cand):
            out.append(cand)
        cand -= 1
    cand = max(limit, 2)
    while len(out) < count:
        if is_prime(cand):
            out.append(cand)
        cand += 1
    return out


def _ngram_weights(p: Params) -> dict[str, int]:
    n = len(_orders(p)) * p["heads"]
    rows = sum(_ngram_primes(p["table"], n))
    return {"tables.weight": rows * p["mem_dim"], "k_proj.weight": n * p["mem_dim"] * p["dim"], "v_proj.weight": n * p["mem_dim"] * p["dim"]}


register(NodeType("NGramMemory", "memory", "Conditional memory (DeepSeek Engram): the last n tokens are hashed into large embedding "
                  "tables, an O(1) lookup, and the result is gated by the hidden state. Output is the memory branch; add it to the stream.",
                  [Port("in", doc="Hidden state B×T×D, decides how much memory to let in"), Port("ids", doc="Token ids B×T")], OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "orders": Param([2, 3], "json", doc="n-gram lengths to look up"),
                   "heads": Param(4, "int", doc="Hash functions per order (fewer collisions)"), "table": Param(4096, "int", doc="Rows per hash table"),
                   "mem_dim": Param(32, "int", doc="Width of one table row")},
                  _ngram_infer, _ngram_weights, out_features=lambda p: p["dim"]))


def _pkm_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank_at_least(x, 2, "in", env)
    need_last_dim(x, p["dim"], "in", env, "dim")
    if p["key_dim"] % 2:
        raise ShapeError("key_dim must be even (it splits into two sub-keys)", "in")
    if not 1 <= p["topk"] <= p["keys"]:
        raise ShapeError(f"topk={p['topk']} must be in 1..keys={p['keys']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("ProductKeyMemory", "memory", "Product-key memory (Lample et al. 2019): keys² value slots searched through two "
                  "half-size key sets, top-k slots mixed by softmax. A large, sparsely read feed-forward replacement.", IN, OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "keys": Param(64, "int", doc="Sub-keys per half; keys² slots"),
                   "key_dim": Param(64, "int"), "topk": Param(8, "int"), "heads": Param(1, "int")},
                  _pkm_infer,
                  lambda p: {"query.weight": p["dim"] * p["heads"] * p["key_dim"], "keys": p["heads"] * p["keys"] * p["key_dim"],
                             "values.weight": p["keys"] ** 2 * p["dim"]},
                  lambda p: {"query": (p["dim"], p["heads"] * p["key_dim"])}, lambda p: p["dim"]))
