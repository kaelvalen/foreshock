"""Graph inputs and outputs."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import SymbolEnv, TensorType
from ._checks import OUT


def _input_infer(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    return {"out": TensorType(list(params["shape"]), params.get("dtype", "f32"))}


register(
    NodeType(
        "Input",
        "io",
        "Graph input. Bound to a dataset field at training time.",
        [],
        OUT,
        {
            "shape": Param(["B", 784], "shape", required=True, doc="Leading B is the batch dimension"),
            "dtype": Param("f32", "choice", choices=["f32", "f16", "bf16", "i64", "i32", "bool"]),
            "field": Param("x", "str", doc="Dataset field fed into this input"),
        },
        _input_infer,
    )
)

register(
    NodeType(
        "Output",
        "io",
        "Named graph output. Marks a tensor the model returns.",
        [Port("in")],
        [],
        {},
        lambda p, ins, env: {},
    )
)
