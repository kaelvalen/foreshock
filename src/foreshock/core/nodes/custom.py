"""Your own PyTorch module."""

from __future__ import annotations

from ..registry import NodeType, Param, register

register(
    NodeType(
        "PythonModule",
        "custom",
        "Escape hatch: your own nn.Module plus an infer_shape contract.",
        [],
        [],
        {
            "code": Param("", "code", required=True),
            "class_name": Param("Block", "str"),
            "init": Param({}, "json", doc="Keyword arguments for the constructor"),
            "signature": Param(None, "json", doc="Cached port signature from the daemon"),
        },
    )
)
