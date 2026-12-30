"""Sampling, quantisation and diffusion."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import ShapeError, SymbolEnv, TensorType
from ._checks import IN, OUT, need, need_float, need_last_dim, need_rank_at_least


def _reparam_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    mu, lv = need(ins, "mu"), need(ins, "logvar")
    env.unify_shapes(mu.shape, lv.shape, "logvar", "logvar vs mu ")
    return {"out": TensorType(list(mu.shape), mu.dtype)}


register(NodeType("Reparameterize", "generative", "VAE sampling z = μ + ε·exp(½·log σ²) (returns μ at eval).", [Port("mu"), Port("logvar")], OUT, {}, _reparam_infer))


def _vq_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_last_dim(x, p["dim"], "in", env, "dim")
    return {"out": TensorType(list(x.shape), x.dtype), "indices": TensorType(list(x.shape[:-1]), "i64"), "commit": TensorType([], "f32")}


register(NodeType("VectorQuantizer", "generative", "VQ-VAE codebook: snaps each vector to its nearest code (straight-through); "
                  "commit is the codebook + β·commitment loss, wire it into an AuxLoss.", IN,
                  [Port("out"), Port("indices"), Port("commit")],
                  {"codes": Param(512, "int"), "dim": Param(None, "int", required=True, size_of="in[-1]"), "beta": Param(0.25, "float")}, _vq_infer,
                  lambda p: {"codebook.weight": p["codes"] * p["dim"]}))


def _diffuse_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank_at_least(x, 2, "in", env)
    return {"noisy": TensorType(list(x.shape), x.dtype), "t": TensorType([x.shape[0]], "i64"), "noise": TensorType(list(x.shape), x.dtype)}


register(NodeType("DiffusionForward", "generative", "DDPM forward process: random step t per sample, x_t = √ᾱ_t·x + √(1−ᾱ_t)·ε. "
                  "Train a denoiser on (noisy, t) to predict noise.", IN, [Port("noisy"), Port("t"), Port("noise")],
                  {"steps": Param(1000, "int"), "schedule": Param("linear", "choice", choices=["linear", "cosine"]),
                   "beta_start": Param(1e-4, "float"), "beta_end": Param(0.02, "float")}, _diffuse_infer))


def _flow_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank_at_least(x, 2, "in", env)
    return {"noisy": TensorType(list(x.shape), x.dtype), "t": TensorType([x.shape[0]], x.dtype), "velocity": TensorType(list(x.shape), x.dtype)}


register(NodeType("FlowMatching", "generative", "Rectified flow (Liu et al. 2022, Stable Diffusion 3): noisy = (1 − t)·x + t·ε with a random t per sample. "
                  "Train a model on (noisy, t) to predict velocity = ε − x.", IN, [Port("noisy"), Port("t"), Port("velocity")],
                  {"time": Param("logit_normal", "choice", choices=["logit_normal", "uniform"], doc="logit_normal draws the middle of the path more often"),
                   "t_scale": Param(1000.0, "float", doc="The t output is t × t_scale, the range TimestepEmbedding expects")}, _flow_infer))


def _fsq_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    levels = p["levels"]
    if not (isinstance(levels, list) and levels and all(isinstance(n, int) and n >= 2 for n in levels)):
        raise ShapeError("levels must be a list of integers of at least 2, e.g. [8, 5, 5, 5]", "in")
    need_last_dim(x, len(levels), "in", env, "len(levels)")
    return {"out": TensorType(list(x.shape), x.dtype), "indices": TensorType(list(x.shape[:-1]), "i64")}


register(NodeType("FSQ", "generative", "Finite scalar quantisation (Mentzer et al. 2023): rounds each channel to a few levels, straight-through. "
                  "A codebook of Π levels entries with nothing to learn and no commitment loss.", IN, [Port("out"), Port("indices")],
                  {"levels": Param([8, 5, 5, 5], "json", doc="Levels per channel; the input's last dim is their count")}, _fsq_infer))
