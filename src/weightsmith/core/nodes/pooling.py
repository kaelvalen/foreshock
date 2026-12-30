"""Pooling and resampling."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import ShapeError, SymbolEnv, TensorType, conv_out, dim_div, dim_mul, fmt_shape
from ._checks import IN, OUT, need, need_float, need_rank, need_seq


def _pool(nd: int):
    layout = {1: "B×C×L", 2: "B×C×H×W"}[nd]

    def infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
        x = need(ins, "in")
        need_rank(x, nd + 2, "in", env, layout)
        k, pad = p["kernel_size"], p["padding"]
        s = p.get("stride") or k
        sp = [conv_out(env.resolve(d), k, s, pad) for d in x.shape[2:]]
        return {"out": TensorType([x.shape[0], x.shape[1], *sp], x.dtype)}

    return infer


_POOL_PARAMS = {"kernel_size": Param(2, "int"), "stride": Param(None, "int", doc="Defaults to kernel_size"), "padding": Param(0, "int")}

for _nd in (1, 2):
    register(NodeType(f"MaxPool{_nd}d", "pooling", f"Max pooling over {'L' if _nd == 1 else 'H×W'}.", IN, OUT, dict(_POOL_PARAMS), _pool(_nd)))
    register(NodeType(f"AvgPool{_nd}d", "pooling", f"Average pooling over {'L' if _nd == 1 else 'H×W'}.", IN, OUT, dict(_POOL_PARAMS), _pool(_nd)))


def _adaptive(nd: int):
    def infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
        x = need(ins, "in")
        need_rank(x, nd + 2, "in", env, "B×C×L" if nd == 1 else "B×C×H×W")
        o = p["output_size"]
        return {"out": TensorType([x.shape[0], x.shape[1], *([o] * nd)], x.dtype)}

    return infer


register(NodeType("AdaptiveAvgPool1d", "pooling", "Average pooling to a fixed length.", IN, OUT, {"output_size": Param(1, "int")}, _adaptive(1)))
register(NodeType("AdaptiveAvgPool2d", "pooling", "Average pooling to a fixed H×W (1 = global average pooling).", IN, OUT, {"output_size": Param(1, "int")}, _adaptive(2)))


def _upsample_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    s = p["scale_factor"]
    return {"out": TensorType([x.shape[0], x.shape[1], dim_mul([s, env.resolve(x.shape[2])]), dim_mul([s, env.resolve(x.shape[3])])], x.dtype)}


register(
    NodeType("Upsample", "pooling", "Nearest or bilinear upsampling by an integer factor.", IN, OUT,
             {"scale_factor": Param(2, "int"), "mode": Param("nearest", "choice", choices=["nearest", "bilinear"])}, _upsample_infer)
)


def _pixelshuffle_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    r = p["upscale_factor"]
    try:
        c = dim_div(env.resolve(x.shape[1]), r * r)
    except ShapeError:
        raise ShapeError(f"channels {env.resolve(x.shape[1])} not divisible by upscale_factor²={r * r}", "in")
    return {"out": TensorType([x.shape[0], c, dim_mul([r, env.resolve(x.shape[2])]), dim_mul([r, env.resolve(x.shape[3])])], x.dtype)}


register(NodeType("PixelShuffle", "pooling", "Rearranges C·r² channels into an r× larger image.", IN, OUT, {"upscale_factor": Param(2, "int")}, _pixelshuffle_infer))


def _pool3_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_rank(x, 5, "in", env, "B×C×D×H×W")
    k, pad = p["kernel_size"], p["padding"]
    st = p.get("stride") or k
    return {"out": TensorType([x.shape[0], x.shape[1], *[conv_out(env.resolve(d), k, st, pad) for d in x.shape[2:]]], x.dtype)}


register(NodeType("MaxPool3d", "pooling", "3-D max pooling over B×C×D×H×W (video, volumes).", IN, OUT, dict(_POOL_PARAMS), _pool3_infer))
register(NodeType("AvgPool3d", "pooling", "3-D average pooling over B×C×D×H×W.", IN, OUT, dict(_POOL_PARAMS), _pool3_infer))


def _amax_infer(nd: int):
    def infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
        x = need(ins, "in")
        need_rank(x, nd + 2, "in", env, "B×C×L" if nd == 1 else "B×C×H×W")
        return {"out": TensorType([x.shape[0], x.shape[1]] + [p["output_size"]] * nd, x.dtype)}

    return infer


register(NodeType("AdaptiveMaxPool1d", "pooling", "Max pooling to a fixed length.", IN, OUT, {"output_size": Param(1, "int")}, _amax_infer(1)))
register(NodeType("AdaptiveMaxPool2d", "pooling", "Max pooling to a fixed H×W.", IN, OUT, {"output_size": Param(1, "int")}, _amax_infer(2)))


def _interp_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    s = env.resolve_shape(x.shape)
    if len(s) < 3:
        raise ShapeError(f"expects B×C×spatial…, got {fmt_shape(s)}", "in")
    size = list(p["size"])
    if len(size) != len(s) - 2:
        raise ShapeError(f"size {size} needs one entry per spatial dim ({len(s) - 2})", "in")
    return {"out": TensorType(s[:2] + size, x.dtype)}


register(NodeType("Interpolate", "pooling", "Resizes the spatial dims to an exact size (nearest, bilinear, …).", IN, OUT,
                  {"size": Param([16, 16], "shape", required=True), "mode": Param("nearest", "choice", choices=["nearest", "linear", "bilinear", "bicubic", "trilinear", "area"])},
                  _interp_infer))


def _attnpool_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_seq(x, p["dim"], env)
    if p["dim"] % p["heads"]:
        raise ShapeError(f"dim={p['dim']} is not divisible by heads={p['heads']}", "in")
    if ins.get("mask") is not None:
        env.unify_shapes(ins["mask"].shape, x.shape[:2], "mask", "mask vs B×T ")
    return {"out": TensorType([x.shape[0], x.shape[2]], x.dtype)}


register(NodeType("AttentionPool", "pooling", "Pools a sequence with one learned query: B×T×D → B×D (the MAP head of SigLIP and Set Transformer).",
                  [Port("in"), Port("mask", optional=True, doc="B×T, nonzero = keep")], OUT,
                  {"dim": Param(None, "int", required=True, size_of="in[-1]"), "heads": Param(8, "int")}, _attnpool_infer,
                  lambda p: {"query": p["dim"], "kv.weight": 2 * p["dim"] ** 2, "kv.bias": 2 * p["dim"], "proj.weight": p["dim"] ** 2, "proj.bias": p["dim"]},
                  out_features=lambda p: p["dim"]))


def _gem_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    return {"out": TensorType(x.shape[:2], x.dtype)}


register(NodeType("GeM", "pooling", "Generalised mean over H×W with a learned exponent (image retrieval): 1 is the average, large p approaches the maximum.",
                  IN, OUT, {"p": Param(3.0, "float", doc="Initial exponent")}, _gem_infer, lambda p: {"p": 1}))


def _blur_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    return {"out": TensorType([*x.shape[:2], *(conv_out(env.resolve(d), 3, p["stride"], 1) for d in x.shape[2:])], x.dtype)}


register(NodeType("BlurPool", "pooling", "Anti-aliased downsampling (Zhang 2019): a fixed 3×3 binomial blur, then the stride. Put it where a strided "
                  "convolution or max pooling would alias.", IN, OUT, {"stride": Param(2, "int")}, _blur_infer))
