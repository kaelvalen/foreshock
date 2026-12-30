"""Every node type, one module per family. Importing this package fills the registry.

Adding a node: docs/architecture.md, "Adding a node".
"""

from . import (  # noqa: F401
    activation,
    attention,
    audio,
    convolution,
    custom,
    embedding,
    generative,
    graph,
    io,
    layers,
    loss,
    math,
    memory,
    norm,
    pooling,
    regularisation,
    residual,
    sequence,
    tensor,
)

# family → title, in the order the library shows them
FAMILIES = {
    "io": "Input / output",
    "layers": "Layers",
    "convolution": "Convolution",
    "pooling": "Pooling & resampling",
    "attention": "Attention",
    "sequence": "Sequence",
    "memory": "Memory",
    "embedding": "Embedding & position",
    "norm": "Normalisation",
    "activation": "Activation",
    "regularisation": "Dropout & stochastic depth",
    "residual": "Blocks & residual streams",
    "math": "Math",
    "tensor": "Tensor ops",
    "graph": "Graph neural nets",
    "audio": "Audio",
    "generative": "Generative",
    "loss": "Loss",
    "custom": "Custom",
}
