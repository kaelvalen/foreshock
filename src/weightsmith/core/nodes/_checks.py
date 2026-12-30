"""Checks and shape rules that several node families share."""

from __future__ import annotations

from typing import Any

from ..registry import Ins, Outs, Params, Port
from ..shapes import FLOAT_DTYPES, ShapeError, SymbolEnv, TensorType, fmt_shape


def need(ins: Ins, port: str) -> TensorType:
    t = ins.get(port)
    if t is None:
        raise ShapeError("input not connected", port)
    return t


def need_float(t: TensorType, port: str) -> None:
    if t.dtype not in FLOAT_DTYPES:
        raise ShapeError(f"expects a float tensor, got {t.dtype}", port)


def need_rank_at_least(t: TensorType, n: int, port: str, env: SymbolEnv) -> None:
    if len(t.shape) < n:
        raise ShapeError(f"expects rank ≥ {n}, got {fmt_shape(env.resolve_shape(t.shape))}", port)


def need_last_dim(t: TensorType, size: Any, port: str, env: SymbolEnv, pname: str) -> None:
    need_rank_at_least(t, 1, port, env)
    if not env.unify(t.shape[-1], size):
        raise ShapeError(
            f"last dim {env.resolve(t.shape[-1])} ≠ {pname}={size} (input {fmt_shape(env.resolve_shape(t.shape))})",
            port,
        )


def same(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


def same_float(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


IN = [Port("in")]
OUT = [Port("out")]


def need_rank(x: TensorType, n: int, port: str, env: SymbolEnv, what: str) -> None:
    if len(x.shape) != n:
        raise ShapeError(f"expects {what}, got {fmt_shape(env.resolve_shape(x.shape))}", port)


def need_channels(x: TensorType, c, env: SymbolEnv, pname: str = "in_channels") -> None:
    if not env.unify(x.shape[1], c):
        raise ShapeError(f"channels {env.resolve(x.shape[1])} ≠ {pname}={c}", "in")


def last_dim_kept(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_last_dim(x, p["dim"], "in", env, "dim")
    return {"out": TensorType(list(x.shape), x.dtype)}


AB = [Port("a"), Port("b")]


def need_seq(x: TensorType, dim: int, env: SymbolEnv, port: str = "in") -> None:
    need_float(x, port)
    need_rank(x, 3, port, env, "B×T×D")
    need_last_dim(x, dim, port, env, "dim")
