"""Source of the classes that generated models are built from, one module per node family.

Only the blocks a graph uses are written into its model.py, so the file runs without Weightsmith
installed. They are plain PyTorch, meant to be read. Parameter names match the registry's `weights`,
so the analyzer's counts equal what PyTorch builds.
"""

from . import (
    activation,
    adapters,
    attention,
    audio,
    convolution,
    embedding,
    generative,
    graph,
    layers,
    loss,
    memory,
    norm,
    pooling,
    regularisation,
    residual,
    sequence,
    tensor,
)

# block name → source, in the order model.py lists them
BLOCKS: dict[str, str] = {}
for _family in (adapters, layers, convolution, pooling, attention, sequence, memory, embedding, norm, activation, regularisation, residual, tensor, graph, audio, generative, loss):
    BLOCKS |= _family.BLOCKS
