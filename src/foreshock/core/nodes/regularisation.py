"""Dropout and stochastic depth."""

from __future__ import annotations

from ..registry import NodeType, Param, register
from ._checks import IN, OUT, same, same_float

register(NodeType("Dropout", "regularisation", "Zeroes elements with probability p during training.", IN, OUT, {"p": Param(0.1, "float")}, same))
register(NodeType("DropPath", "regularisation", "Stochastic depth: drops the whole residual branch per sample.", IN, OUT, {"p": Param(0.1, "float")}, same))
register(NodeType("Dropout2d", "regularisation", "Drops whole channels of B×C×H×W.", IN, OUT, {"p": Param(0.1, "float")}, same))
register(NodeType("GaussianNoise", "regularisation", "Adds N(0, std²) noise during training, nothing at inference.", IN, OUT, {"std": Param(0.1, "float")}, same_float))
