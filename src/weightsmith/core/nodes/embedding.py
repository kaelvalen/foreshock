"""Token, patch, position and time embeddings."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, register
from ..shapes import (
    INT_DTYPES,
    ShapeError,
    SymbolEnv,
    TensorType,
    conv_out,
    dim_add,
    dim_mul,
    fmt_shape,
)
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


def _embedding_infer(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    if x.dtype not in INT_DTYPES:
        raise ShapeError(f"expects integer token ids, got {x.dtype}", "in")
    return {"out": TensorType(list(x.shape) + [params["dim"]], "f32")}


register(
    NodeType(
        "Embedding",
        "embedding",
        "Lookup table: integer ids → vectors.",
        IN,
        OUT,
        {"num": Param(None, "int", required=True, doc="Vocabulary size"), "dim": Param(None, "int", required=True)},
        _embedding_infer,
        lambda p: {"weight": p["num"] * p["dim"]},
        out_features=lambda p: p["dim"],
    )
)


def _posemb_infer(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    if len(x.shape) != 3:
        raise ShapeError(f"expects B×T×D, got {fmt_shape(env.resolve_shape(x.shape))}", "in")
    need_last_dim(x, params["dim"], "in", env, "dim")
    t = env.resolve(x.shape[1])
    if isinstance(t, int) and t + params.get("offset", 0) > params["max_len"]:
        raise ShapeError(f"sequence length {t} + offset {params.get('offset', 0)} > max_len={params['max_len']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(
    NodeType(
        "PositionalEmbedding",
        "embedding",
        "Adds a learned position vector to each step of B×T×D.",
        IN,
        OUT,
        {"max_len": Param(512, "int"), "dim": Param(None, "int", required=True, size_of="in[-1]"),
         "offset": Param(0, "int", doc="First position id (RoBERTa/MPNet start at 2)")},
        _posemb_infer,
        lambda p: {"weight": p["max_len"] * p["dim"]},
        out_features=lambda p: p["dim"],
    )
)


def _sinus_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 3, "in", env, "B×T×D")
    need_last_dim(x, p["dim"], "in", env, "dim")
    if p["dim"] % 2:
        raise ShapeError("dim must be even", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("SinusoidalPositional", "embedding", "Adds fixed sine/cosine position encodings (no parameters).", IN, OUT, {"dim": Param(None, "int", required=True, size_of="in[-1]")}, _sinus_infer))


def _cls_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 3, "in", env, "B×T×D")
    need_last_dim(x, p["dim"], "in", env, "dim")
    return {"out": TensorType([x.shape[0], dim_add(env.resolve(x.shape[1]), 1), x.shape[2]], x.dtype)}


register(NodeType("ClassToken", "embedding", "Prepends a learned [CLS] token: B×T×D → B×(T+1)×D.", IN, OUT, {"dim": Param(None, "int", required=True, size_of="in[-1]")}, _cls_infer, lambda p: {"token": p["dim"]}))


def _patch_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    need_channels(x, p["in_channels"], env)
    ps = p["patch"]
    h, w = conv_out(env.resolve(x.shape[2]), ps, ps, 0), conv_out(env.resolve(x.shape[3]), ps, ps, 0)
    return {"out": TensorType([x.shape[0], dim_mul([h, w]), p["dim"]], x.dtype)}


register(
    NodeType("PatchEmbed", "embedding", "Image → sequence of patch embeddings (ViT): B×C×H×W → B×(H/p·W/p)×D.", IN, OUT,
             {"in_channels": Param(3, "int"), "dim": Param(None, "int", required=True), "patch": Param(16, "int")},
             _patch_infer, lambda p: {"proj.weight": p["dim"] * p["in_channels"] * p["patch"] ** 2, "proj.bias": p["dim"]},
             lambda p: {"proj": (p["in_channels"] * p["patch"] ** 2, p["dim"])}, lambda p: p["dim"])
)


def _relbias_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_rank_at_least(x, 2, "in", env)
    t = env.resolve(x.shape[1])
    return {"out": TensorType([p["heads"], t, t], "f32")}


register(
    NodeType("RelativePositionBias", "embedding", "Bucketed relative position bias (T5/MPNet), one table shared by all layers: → heads×T×T.", IN, OUT,
             {"heads": Param(None, "int", required=True), "buckets": Param(32, "int"), "max_distance": Param(128, "int"), "bidirectional": Param(True, "bool")},
             _relbias_infer, lambda p: {"table.weight": p["buckets"] * p["heads"]})
)


def _timestep_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    t = need(ins, "in")
    if len(t.shape) != 1:
        raise ShapeError(f"expects one timestep per sample (B), got {fmt_shape(env.resolve_shape(t.shape))}", "in")
    if p["dim"] % 2:
        raise ShapeError("dim must be even", "in")
    return {"out": TensorType([t.shape[0], p["dim"]], "f32")}


def _ts_hidden(p: Params) -> int:
    return p.get("hidden") or 4 * p["dim"]


register(NodeType("TimestepEmbedding", "embedding", "Diffusion timestep t (B) → sinusoidal features → MLP → B×dim.", IN, OUT,
                  {"dim": Param(None, "int", required=True), "hidden": Param(None, "int", doc="Defaults to 4·dim"), "max_period": Param(10000.0, "float")},
                  _timestep_infer,
                  lambda p: {"fc1.weight": p["dim"] * _ts_hidden(p), "fc1.bias": _ts_hidden(p), "fc2.weight": _ts_hidden(p) * p["dim"], "fc2.bias": p["dim"]}))


def _fourier_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_last_dim(x, p["in"], "in", env, "in")
    if p["out"] % 2:
        raise ShapeError(f"out={p['out']} must be even (half sine, half cosine)", "in")
    return {"out": TensorType([*x.shape[:-1], p["out"]], x.dtype)}


register(NodeType("FourierFeatures", "embedding", "Coordinates → sines and cosines of random projections (Tancik et al. 2020), so an MLP can fit "
                  "high frequencies. The projection is fixed and saved with the model.", IN, OUT,
                  {"in": Param(None, "int", required=True, size_of="in[-1]"), "out": Param(256, "int"),
                   "scale": Param(10.0, "float", doc="Standard deviation of the frequencies: higher fits finer detail")}, _fourier_infer))
