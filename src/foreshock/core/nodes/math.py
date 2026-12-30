"""Element-wise math, matrix products and reductions."""

from __future__ import annotations

import re

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import ShapeError, SymbolEnv, TensorType, fmt_shape
from ._checks import AB, IN, OUT, need, need_float, need_rank_at_least, same, same_float


def broadcast(a: TensorType, b: TensorType, env: SymbolEnv) -> TensorType:
    sa, sb = env.resolve_shape(a.shape), env.resolve_shape(b.shape)
    n = max(len(sa), len(sb))
    sa = [1] * (n - len(sa)) + sa
    sb = [1] * (n - len(sb)) + sb
    out = []
    for x, y in zip(sa, sb):
        if x == 1:
            out.append(y)
        elif y == 1:
            out.append(x)
        elif env.unify(x, y):
            out.append(env.resolve(x))
        else:
            raise ShapeError(f"cannot broadcast {fmt_shape(sa)} with {fmt_shape(sb)}", "b")
    if a.dtype != b.dtype:
        raise ShapeError(f"dtype mismatch {a.dtype} vs {b.dtype}", "b")
    return TensorType(out, a.dtype)


def binary(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    return {"out": broadcast(need(ins, "a"), need(ins, "b"), env)}


register(NodeType("Add", "math", "Element-wise a + b (broadcasting). Residual connections.", [Port("a"), Port("b")], OUT, {}, binary))
register(NodeType("Mul", "math", "Element-wise a · b (broadcasting). Gating.", [Port("a"), Port("b")], OUT, {}, binary))


def _meanpool_infer(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    d = params["dim"] % max(len(x.shape), 1)
    if len(x.shape) < 2:
        raise ShapeError("expects rank ≥ 2", "in")
    return {"out": TensorType([s for i, s in enumerate(x.shape) if i != d], x.dtype)}


register(NodeType("MeanPool", "math", "Mean over one dimension (e.g. the sequence).", IN, OUT, {"dim": Param(1, "int", signed=True)}, _meanpool_infer))
register(NodeType("Sub", "math", "Element-wise a − b (broadcasting).", [Port("a"), Port("b")], OUT, {}, binary))


def _reduce_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    if len(s) < 1:
        raise ShapeError("cannot reduce a scalar", "in")
    d = p["dim"] % len(s)
    m = ins.get("mask")
    if m is not None:
        if len(m.shape) > len(s) or len(m.shape) <= d:
            raise ShapeError(f"mask {fmt_shape(env.resolve_shape(m.shape))} must cover the leading dims up to dim {d}", "mask")
        env.unify_shapes(m.shape, x.shape[: len(m.shape)], "mask", "mask vs input ")
    out = s[:d] + ([1] if p["keepdim"] else []) + s[d + 1 :]
    return {"out": TensorType(out, x.dtype)}


register(NodeType("Reduce", "math", "mean, sum or max over one dimension (pooling over tokens); padding positions excluded when a mask is connected.",
                  [Port("in"), Port("mask", optional=True, doc="1 = keep, 0 = padding; covers the leading dims (e.g. B×T)")], OUT,
                  {"op": Param("mean", "choice", choices=["mean", "sum", "max"]), "dim": Param(1, "int", signed=True), "keepdim": Param(False, "bool")}, _reduce_infer))


def _matmul_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    a, b = need(ins, "a"), need(ins, "b")
    if len(a.shape) < 2 or len(b.shape) < 2:
        raise ShapeError("both operands need rank ≥ 2", "b")
    if not env.unify(a.shape[-1], b.shape[-2]):
        raise ShapeError(f"inner dims differ: {env.resolve(a.shape[-1])} vs {env.resolve(b.shape[-2])}", "b")
    batch = broadcast(TensorType(a.shape[:-2], a.dtype), TensorType(b.shape[:-2], a.dtype), env).shape
    return {"out": TensorType(batch + [a.shape[-2], b.shape[-1]], a.dtype)}


register(NodeType("MatMul", "math", "Batched matrix product a @ b.", [Port("a"), Port("b")], OUT, {}, _matmul_infer))
register(NodeType("Scale", "math", "Multiplies by a constant.", IN, OUT, {"factor": Param(1.0, "float")}, same))
MATH_OPS = ["abs", "exp", "log", "log1p", "sqrt", "rsqrt", "square", "neg", "reciprocal", "sin", "cos", "sign", "erf"]
register(NodeType("Math", "math", "Element-wise function: abs, exp, log, sqrt, square, sin, …", IN, OUT, {"op": Param("exp", "choice", choices=MATH_OPS)}, same_float))
register(NodeType("Clamp", "math", "Limits values to [min, max] (either may be empty).", IN, OUT, {"min": Param(None, "float"), "max": Param(None, "float")}, same))
register(NodeType("Pow", "math", "x ** exponent.", IN, OUT, {"exponent": Param(2.0, "float")}, same_float))
register(NodeType("AddConst", "math", "x + value (shifts, epsilons).", IN, OUT, {"value": Param(1.0, "float")}, same))
register(NodeType("Div", "math", "Element-wise a / b (broadcasting).", AB, OUT, {}, binary))
register(NodeType("Maximum", "math", "Element-wise max(a, b).", AB, OUT, {}, binary))
register(NodeType("Minimum", "math", "Element-wise min(a, b).", AB, OUT, {}, binary))


def _einsum_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    eq = p["equation"].replace(" ", "")
    m = re.fullmatch(r"([a-zA-Z]+)(?:,([a-zA-Z]+))?->([a-zA-Z]*)", eq)
    if not m:
        raise ShapeError(f"equation {p['equation']!r} must look like 'bij,bjk->bik' (letters only)", "a")
    sizes: dict[str, object] = {}
    for port, letters in (("a", m.group(1)), ("b", m.group(2))):
        if letters is None:
            if ins.get("b") is not None:
                raise ShapeError("the equation names one operand, but b is connected", "b")
            continue
        x = need(ins, port)
        if len(x.shape) != len(letters):
            raise ShapeError(f"{port} has rank {len(x.shape)}, the equation gives it {len(letters)} ({letters})", port)
        for ch, d in zip(letters, env.resolve_shape(x.shape)):
            if ch in sizes and not env.unify(sizes[ch], d):
                raise ShapeError(f"index {ch}: {env.resolve(sizes[ch])} ≠ {d}", port)
            sizes.setdefault(ch, d)
    out = m.group(3)
    missing = [c for c in out if c not in sizes]
    if missing:
        raise ShapeError(f"output index {''.join(missing)} appears in no input", "a")
    a = need(ins, "a")
    return {"out": TensorType([env.resolve(sizes[c]) for c in out], a.dtype)}


register(NodeType("Einsum", "math", "torch.einsum over one or two operands, e.g. 'bhqd,bhkd->bhqk'.", [Port("a"), Port("b", optional=True)], OUT,
                  {"equation": Param("bij,bjk->bik", "str")}, _einsum_infer))


def _cumsum_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_rank_at_least(x, 1, "in", env)
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("Cumsum", "math", "Running sum along a dimension.", IN, OUT, {"dim": Param(1, "int", signed=True)}, _cumsum_infer))


def _compare_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    a, b = need(ins, "a"), ins.get("b")
    return {"out": TensorType(broadcast(a, b, env).shape if b is not None else list(a.shape), "bool")}


register(NodeType("Compare", "math", "Element-wise comparison → bool mask. With b unconnected, a is compared with value.",
                  [Port("a"), Port("b", optional=True)], OUT,
                  {"op": Param("gt", "choice", choices=["gt", "ge", "lt", "le", "eq", "ne"]), "value": Param(0.0, "float")}, _compare_infer))


def _where_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    c = need(ins, "cond")
    if c.dtype != "bool":
        raise ShapeError(f"expects a bool mask (from Compare), got {c.dtype}", "cond")
    ab = broadcast(need(ins, "a"), need(ins, "b"), env)
    return {"out": TensorType(broadcast(ab, TensorType(c.shape, ab.dtype), env).shape, ab.dtype)}


register(NodeType("Where", "math", "Takes a where cond is true and b elsewhere (broadcasting).", [Port("cond"), *AB], OUT, {}, _where_infer))


def _vnorm_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    need_float(need(ins, "in"), "in")
    return _reduce_infer(p, ins, env)


register(NodeType("VectorNorm", "math", "Length of the vectors along a dimension: (Σ|x|^ord)^(1/ord).", IN, OUT,
                  {"dim": Param(-1, "int", signed=True), "ord": Param(2.0, "float"), "keepdim": Param(False, "bool")}, _vnorm_infer))
