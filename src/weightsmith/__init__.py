"""Weightsmith: a graph IR, the PyTorch it compiles to, and the daemon that trains it."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("weightsmith-studio")
except PackageNotFoundError:  # run from a source tree that was never installed
    __version__ = "0"
