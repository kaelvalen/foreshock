"""Node type registry: what a node type declares, and the table of all of them.

The definitions live in core/nodes/, one module per family; importing weightsmith.core
registers them. The canvas mirrors the shape rules (web/src/ir/rules/) for instant feedback,
and both sides are checked against the same fixtures (tests/test_cross_ts.py, web/src/ir/cross.test.ts).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .shapes import SymbolEnv, TensorType

Params = dict[str, Any]


Ins = dict[str, TensorType | None]


Outs = dict[str, TensorType]


@dataclass
class Port:
    name: str
    optional: bool = False
    doc: str = ""


@dataclass
class Param:
    default: Any = None
    kind: str = "int"  # int | float | bool | str | shape | choice | code | json
    required: bool = False
    choices: list[Any] | None = None
    doc: str = ""
    # the input dimension this parameter must equal, e.g. "in[-1]"; the canvas fills it in on connect
    size_of: str | None = None
    signed: bool = False  # an int that may be negative (dimensions counted from the end)


@dataclass
class NodeType:
    name: str
    category: str
    doc: str
    inputs: list[Port]
    outputs: list[Port]
    params: dict[str, Param] = field(default_factory=dict)
    infer: Callable[[Params, Ins, SymbolEnv], Outs] | None = None
    # parameter name -> element count, named exactly as the generated nn.Module names them
    weights: Callable[[Params], dict[str, int]] = lambda p: {}
    # LoRA-able linear sub-modules: target -> (in_features, out_features)
    linear_targets: Callable[[Params], dict[str, tuple[int, int]]] = lambda p: {}
    # output feature size, for bottleneck adapters
    out_features: Callable[[Params], int | None] = lambda p: None
    loss: bool = False


REGISTRY: dict[str, NodeType] = {}


def register(t: NodeType) -> NodeType:
    if t.name in REGISTRY:
        raise ValueError(f"node type {t.name} is registered twice")
    REGISTRY[t.name] = t
    return t


def get(type_name: str) -> NodeType | None:
    return REGISTRY.get(type_name)


def expand_defaults(type_name: str, params: Params) -> Params:
    t = REGISTRY.get(type_name)
    out = dict(params)
    if t is None:
        return out
    for k, p in t.params.items():
        if k not in out and not p.required:
            out[k] = p.default
    return out


def catalog() -> list[dict[str, Any]]:
    """Registry as JSON, served to the canvas."""
    out = []
    for t in REGISTRY.values():
        out.append(
            {
                "type": t.name,
                "category": t.category,
                "doc": t.doc,
                "inputs": [{"name": p.name, "optional": p.optional, "doc": p.doc} for p in t.inputs],
                "outputs": [{"name": p.name, "optional": p.optional} for p in t.outputs],
                "params": {
                    k: {"default": p.default, "kind": p.kind, "required": p.required, "choices": p.choices, "doc": p.doc, "size_of": p.size_of, "signed": p.signed}
                    for k, p in t.params.items()
                },
                "loss": t.loss,
            }
        )
    return out
