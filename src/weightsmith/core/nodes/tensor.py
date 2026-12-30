"""Reshaping, slicing, indexing and constants."""

from __future__ import annotations

import math

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import (
    INT_DTYPES,
    ShapeError,
    SymbolEnv,
    TensorType,
    dim_add,
    dim_div,
    dim_mul,
    fmt_shape,
    numel,
)
from ._checks import AB, IN, OUT, need, need_rank, same


def _concat_infer(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    a, b = need(ins, "a"), need(ins, "b")
    if len(a.shape) != len(b.shape):
        raise ShapeError(f"rank mismatch {fmt_shape(a.shape)} vs {fmt_shape(b.shape)}", "b")
    d = params["dim"] % len(a.shape)
    out = []
    for i, (x, y) in enumerate(zip(a.shape, b.shape)):
        if i == d:
            out.append(dim_add(env.resolve(x), env.resolve(y)))
        elif env.unify(x, y):
            out.append(env.resolve(x))
        else:
            raise ShapeError(f"dim {i} mismatch {env.resolve(x)} vs {env.resolve(y)}", "b")
    return {"out": TensorType(out, a.dtype)}


register(NodeType("Concat", "tensor", "Concatenate a and b along a dimension.", [Port("a"), Port("b")], OUT, {"dim": Param(-1, "int", signed=True)}, _concat_infer))


def _reshape_infer(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    target = list(params["shape"])
    if target.count(-1) > 1:
        raise ShapeError("at most one -1 in reshape", "in")
    a = numel(env.resolve_shape(x.shape[1:]))
    rest = [d for d in target[1:] if d != -1]
    b = numel(rest)
    if -1 in target:
        if a is not None and b:
            if a % b:
                raise ShapeError(f"cannot reshape {fmt_shape(env.resolve_shape(x.shape))} into {fmt_shape(target)}", "in")
            target[target.index(-1)] = a // b
        else:
            target[target.index(-1)] = dim_mul(env.resolve_shape(x.shape[1:]))
    elif a is not None and b is not None and a != b:
        raise ShapeError(f"cannot reshape {fmt_shape(env.resolve_shape(x.shape))} into {fmt_shape(target)}", "in")
    if target and not env.unify(x.shape[0], target[0]):
        raise ShapeError("reshape must keep the batch dimension", "in")
    return {"out": TensorType(target, x.dtype)}


register(NodeType("Reshape", "tensor", "Reshape, keeping the leading batch dimension.", IN, OUT, {"shape": Param(["B", -1], "shape", required=True)}, _reshape_infer))


def _flatten_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    shape = env.resolve_shape(x.shape)
    n = len(shape)
    s, e = p["start_dim"] % n if n else 0, p["end_dim"] % n if n else 0
    if s > e:
        raise ShapeError(f"start_dim={p['start_dim']} is after end_dim={p['end_dim']} for {fmt_shape(shape)}", "in")
    return {"out": TensorType(shape[:s] + [dim_mul(shape[s : e + 1])] + shape[e + 1 :], x.dtype)}


register(NodeType("Flatten", "tensor", "Merges dims start_dim..end_dim into one.", IN, OUT, {"start_dim": Param(1, "int", signed=True), "end_dim": Param(-1, "int", signed=True)}, _flatten_infer))


def _unflatten_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    shape = env.resolve_shape(x.shape)
    d = p["dim"] % len(shape)
    sizes = list(p["sizes"])
    if sizes.count(-1) > 1:
        raise ShapeError("at most one -1 in sizes", "in")
    known = math.prod(s for s in sizes if s != -1)
    if -1 in sizes:
        sizes[sizes.index(-1)] = dim_div(shape[d], known)
    elif isinstance(shape[d], int) and shape[d] != known:
        raise ShapeError(f"cannot split {shape[d]} into {sizes}", "in")
    return {"out": TensorType(shape[:d] + sizes + shape[d + 1 :], x.dtype)}


register(NodeType("Unflatten", "tensor", "Splits one dim into several (one size may be -1).", IN, OUT, {"dim": Param(1, "int", signed=True), "sizes": Param([-1, 2], "shape", required=True)}, _unflatten_infer))


def _transpose_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    a, b = p["dim0"] % len(s), p["dim1"] % len(s)
    s[a], s[b] = s[b], s[a]
    return {"out": TensorType(s, x.dtype)}


register(NodeType("Transpose", "tensor", "Swaps two dimensions.", IN, OUT, {"dim0": Param(1, "int", signed=True), "dim1": Param(2, "int", signed=True)}, _transpose_infer))


def _permute_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    dims = list(p["dims"])
    if sorted(d % len(s) for d in dims) != list(range(len(s))):
        raise ShapeError(f"dims {dims} is not a permutation of {len(s)} dimensions", "in")
    return {"out": TensorType([s[d] for d in dims], x.dtype)}


register(NodeType("Permute", "tensor", "Reorders all dimensions.", IN, OUT, {"dims": Param([0, 2, 1], "shape", required=True)}, _permute_infer))


def _select_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    d = p["dim"] % len(s)
    if isinstance(s[d], int) and not -s[d] <= p["index"] < s[d]:
        raise ShapeError(f"index {p['index']} out of range for size {s[d]}", "in")
    return {"out": TensorType(s[:d] + s[d + 1 :], x.dtype)}


register(NodeType("Select", "tensor", "Picks one index along a dimension, removing it ([CLS] token, last step).", IN, OUT, {"dim": Param(1, "int", signed=True), "index": Param(0, "int", signed=True)}, _select_infer))


def _slice_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    d = p["dim"] % len(s)
    start, end = p["start"], p.get("end")
    if isinstance(s[d], int):
        stop = s[d] if end is None else min(end if end >= 0 else s[d] + end, s[d])
        s[d] = max(0, stop - start)
    elif end is not None and end >= 0:
        s[d] = end - start
    else:
        s[d] = f"{s[d]}-{start}" if start else s[d]
    return {"out": TensorType(s, x.dtype)}


register(NodeType("Slice", "tensor", "x[start:end] along a dimension.", IN, OUT, {"dim": Param(1, "int", signed=True), "start": Param(0, "int", signed=True), "end": Param(None, "int", signed=True)}, _slice_infer))


def _unsqueeze_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    d = p["dim"] % (len(s) + 1)
    return {"out": TensorType(s[:d] + [1] + s[d:], x.dtype)}


register(NodeType("Unsqueeze", "tensor", "Inserts a size-1 dimension.", IN, OUT, {"dim": Param(1, "int", signed=True)}, _unsqueeze_infer))


def _chunk_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    d = p["dim"] % len(s)
    try:
        s[d] = dim_div(s[d], 2)
    except ShapeError:
        raise ShapeError(f"dim {d} has odd size {s[d]}", "in")
    return {"a": TensorType(list(s), x.dtype), "b": TensorType(list(s), x.dtype)}


register(NodeType("Chunk", "tensor", "Splits a dimension into two equal halves a and b.", IN, [Port("a"), Port("b")], {"dim": Param(-1, "int", signed=True)}, _chunk_infer))
register(NodeType("Identity", "tensor", "Passes the input through (placeholders, ablations).", IN, OUT, {}, same))


def _stack_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    a, b = need(ins, "a"), need(ins, "b")
    env.unify_shapes(b.shape, a.shape, "b", "b vs a ")
    s = env.resolve_shape(a.shape)
    d = p["dim"] % (len(s) + 1)
    return {"out": TensorType(s[:d] + [2] + s[d:], a.dtype)}


register(NodeType("Stack", "tensor", "Stacks a and b along a new dimension.", AB, OUT, {"dim": Param(1, "int", signed=True)}, _stack_infer))


def _squeeze_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    if not s:
        raise ShapeError("cannot squeeze a scalar", "in")
    d = p["dim"] % len(s)
    if s[d] != 1 and isinstance(s[d], int):
        raise ShapeError(f"dim {d} has size {s[d]}, not 1", "in")
    return {"out": TensorType(s[:d] + s[d + 1 :], x.dtype)}


register(NodeType("Squeeze", "tensor", "Removes a size-1 dimension.", IN, OUT, {"dim": Param(1, "int", signed=True)}, _squeeze_infer))


def _pad_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    pad = list(p["pad"])
    if len(pad) % 2 or len(pad) // 2 > len(s):
        raise ShapeError(f"pad {pad} needs (left, right) pairs for at most {len(s)} trailing dims", "in")
    for i in range(len(pad) // 2):
        d = len(s) - 1 - i
        if pad[2 * i] + pad[2 * i + 1]:
            s[d] = dim_add(s[d], pad[2 * i] + pad[2 * i + 1])
    return {"out": TensorType(s, x.dtype)}


register(NodeType("Pad", "tensor", "F.pad: (left, right) pairs from the last dim backwards, e.g. [1, 1, 2, 2] pads W by 1 and H by 2.", IN, OUT,
                  {"pad": Param([1, 1], "shape", required=True), "mode": Param("constant", "choice", choices=["constant", "reflect", "replicate", "circular"]),
                   "value": Param(0.0, "float")}, _pad_infer))


def _repeat_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    reps = list(p["repeats"])
    if len(reps) != len(s):
        raise ShapeError(f"repeats {reps} needs one entry per dim of {fmt_shape(s)}", "in")
    return {"out": TensorType([d if r == 1 else dim_mul([r, d]) for d, r in zip(s, reps)], x.dtype)}


register(NodeType("Repeat", "tensor", "Tiles the tensor: repeats[i] copies along dim i.", IN, OUT, {"repeats": Param([1, 2], "shape", required=True)}, _repeat_infer))


def _topk_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    if not s:
        raise ShapeError("cannot take top-k of a scalar", "in")
    d = p["dim"] % len(s)
    if isinstance(s[d], int) and p["k"] > s[d]:
        raise ShapeError(f"k={p['k']} > size {s[d]}", "in")
    s[d] = p["k"]
    return {"values": TensorType(list(s), x.dtype), "indices": TensorType(list(s), "i64")}


register(NodeType("TopK", "tensor", "The k largest values along a dimension and their indices.", IN, [Port("values"), Port("indices")],
                  {"k": Param(1, "int"), "dim": Param(-1, "int", signed=True)}, _topk_infer))


def _argmax_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    s = env.resolve_shape(x.shape)
    if not s:
        raise ShapeError("cannot argmax a scalar", "in")
    d = p["dim"] % len(s)
    return {"out": TensorType(s[:d] + ([1] if p["keepdim"] else []) + s[d + 1 :], "i64")}


register(NodeType("ArgMax", "tensor", "Index of the largest value along a dimension (i64; not differentiable).", IN, OUT,
                  {"dim": Param(-1, "int", signed=True), "keepdim": Param(False, "bool")}, _argmax_infer))


def _onehot_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    if x.dtype not in INT_DTYPES:
        raise ShapeError(f"expects class ids (i64), got {x.dtype}", "in")
    return {"out": TensorType(list(x.shape) + [p["classes"]], "f32")}


register(NodeType("OneHot", "tensor", "Class ids → one-hot float vectors (adds a last dim of size classes).", IN, OUT, {"classes": Param(None, "int", required=True)}, _onehot_infer))


def _cast_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    return {"out": TensorType(list(x.shape), p["dtype"])}


register(NodeType("Cast", "tensor", "Changes the dtype (f32 for math on ids, i64 for indices).", IN, OUT,
                  {"dtype": Param("f32", "choice", choices=["f32", "f16", "bf16", "i64", "i32"])}, _cast_infer))

register(NodeType("StopGradient", "tensor", "Passes values through, blocks gradients (x.detach(): targets, EMA teachers).", IN, OUT, {}, same))


def _param_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    shape = list(p["shape"])
    if not shape or not all(isinstance(d, int) and d > 0 for d in shape):
        raise ShapeError(f"shape {shape} must be positive integers", None)
    return {"out": TensorType(shape, "f32")}


register(NodeType("Parameter", "tensor", "A learned tensor with no input (queries, prompts, latents); broadcasts against the batch.", [], OUT,
                  {"shape": Param([1, 16], "shape", required=True), "init": Param("normal", "choice", choices=["normal", "zeros", "ones"]),
                   "std": Param(0.02, "float")}, _param_infer, lambda p: {"weight": math.prod(p["shape"])}))


def _gather_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x, i = need(ins, "in"), need(ins, "index")
    need_rank(x, 3, "in", env, "B×T×D")
    need_rank(i, 2, "index", env, "B×K")
    if i.dtype != "i64":
        raise ShapeError(f"index must be i64, got {i.dtype}", "index")
    if not env.unify(x.shape[0], i.shape[0]):
        raise ShapeError("batch of index differs from input", "index")
    return {"out": TensorType([x.shape[0], i.shape[1], x.shape[2]], x.dtype)}


register(NodeType("Gather", "tensor", "Picks K tokens of each sequence by position: B×T×D and B×K indices → B×K×D (masked autoencoders, token pruning).",
                  [Port("in"), Port("index")], OUT, {}, _gather_infer))


def _along_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    n = len(x.shape)
    if not -n <= p["dim"] < n:
        raise ShapeError(f"dim={p['dim']} is out of range for rank {n}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("Roll", "tensor", "Shifts along a dimension; what leaves one end returns at the other.", IN, OUT,
                  {"shift": Param(1, "int", signed=True), "dim": Param(1, "int", signed=True)}, _along_infer))
register(NodeType("Flip", "tensor", "Reverses a dimension.", IN, OUT, {"dim": Param(1, "int", signed=True)}, _along_infer))
