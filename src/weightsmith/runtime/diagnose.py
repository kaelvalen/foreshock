"""Which node broke first, from the flight recording trainscope makes when a run fails.

trainscope names a layer (a module). Nodes such as GELU or Add have no module, so when a layer was
handed a bad value that none of the layers before it produced, the graph says which node made it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trainscope.core.flight import what_broke_first

from ..codegen.emit import py_name


def _makers(graph: dict, node: str, measured: set[str]) -> list[str]:
    """The nodes between `node` and the measured ones before it, nearest first."""
    found: list[str] = []
    queue = [node]
    while queue:
        at = queue.pop(0)
        for src, dst in graph["edges"]:
            before = src.rsplit(".", 1)[0]
            if dst.rsplit(".", 1)[0] == at and before not in measured and before not in found:
                found.append(before)
                queue.append(before)
    inputs = {n["id"] for n in graph["nodes"] if n["type"] == "Input"}
    return [n for n in found if n not in inputs]


def first_broken(flight: dict[str, Any], graph: dict) -> dict[str, Any] | None:
    """`what_broke_first` in terms of the graph: adds `nodes`, the nodes that can be at fault, most
    likely first. Empty for the batch and for a jump of all weights at once (`where` tells which)."""
    found = what_broke_first(flight)
    if found is None:
        return None
    of = {py_name(n["id"]): n["id"] for n in graph["nodes"]}
    if found["layer"] is None:
        # a block can hold most of a model's weights: all of them jumping still points at one node
        hit = {of.get(name.split(".")[0]) for name in found["jumped"]}
        one = hit.pop() if len(hit) == 1 else None
        return {**found, "nodes": [one] if one else [], "where": "node" if one else "every layer"}
    if not found["layer"]:
        return {**found, "nodes": [], "where": "batch"}
    node = of.get(found["layer"].split(".")[0])
    nodes = [node] if node else []
    # inside a block the layer before it is in the block too, so the block is the answer
    if node and found["kind"] == "input" and "." not in found["layer"]:
        measured = {of.get(name.split(":")[0].split(".")[0], "") for name in flight["activation"] if name.endswith(":output")}
        nodes = _makers(graph, node, measured) or nodes
    return {**found, "nodes": nodes, "where": "node"}


def _fold(factor: float) -> str:
    return f"{factor:.2g}-fold" if factor < 10 else f"{factor:,.0f}-fold"


def sentence(d: dict[str, Any], lr: float | None = None) -> str:
    """The finding in words, with the setting to look at."""
    size = "became NaN or infinite" if d["factor"] is None else f"changed {_fold(d['factor'])}"
    at = f"at step {d['step']}"
    if d["where"] == "batch":
        return f"The batch {at} came first: its values {size}. Look at the data, or normalise it."
    if d["where"] == "every layer":
        rate = f" ({lr:g})" if lr else ""
        return f"Most layers' weights jumped together {at}, so no single node is to blame. Lower the learning rate{rate} or clip the gradient."
    node, others = d["nodes"][0], d["nodes"][1:]
    inside = f", in {d['layer']}" if d["layer"] and "." in d["layer"].rsplit(".", 1)[0] else ""
    if d["kind"] == "weight" or d["layer"] is None:
        return f"{node} broke first{inside}: its weights {size} in one update, {at}. Give it a smaller learning rate, or clip the gradient."
    maybe = f" ({' or '.join(others)} can also be the cause; they are not measured apart)" if others else ""
    return f"{node} broke first{inside}: its output {size} {at}, while its weights and every layer before it were normal{maybe}."


def diagnose(run_dir: Path) -> list[dict[str, Any]]:
    """One entry per recorded failure of a run, oldest first."""
    files = sorted((run_dir / "scope" / "flight").glob("*.json"), key=lambda f: int(f.stem))
    if not files:
        return []
    graph = json.loads((run_dir / "graph.json").read_text())
    config = json.loads((run_dir / "job.json").read_text()) if (run_dir / "job.json").exists() else {}
    lr = ((config.get("train") or {}).get("optimizer") or {}).get("lr")
    out = []
    for f in files:
        found = first_broken(json.loads(f.read_text()), graph)
        if found:
            out.append({"failure": int(f.stem), **found, "text": sentence(found, lr)})
    return out
