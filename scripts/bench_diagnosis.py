"""How often does the diagnosis name the node that was broken on purpose?

Each run trains a small model, breaks one node at a known step, and compares the node the diagnosis
names with the broken one. `--seed` picks the runs, so a rule tuned on one seed can be measured on another.

    uv run python scripts/bench_diagnosis.py [--runs 60] [--seed 0] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

STEPS = 240
FAULTS = ("weights", "learning rate", "output", "nan", "batch", "global learning rate", "none")


def _mlp():
    n = [("x", "Input", {"shape": ["B", 16]})]
    dims = [16, 48, 48, 32]
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        n += [(f"fc{i}", "Linear", {"in": a, "out": b}), (f"norm{i}", "LayerNorm", {"dim": b}), (f"act{i}", "GELU", {})]
    return _chain(n + [("head", "Linear", {"in": 32, "out": 4}), ("loss", "CrossEntropy", {})])


def _residual():
    nodes = [{"id": "x", "type": "Input", "params": {"shape": ["B", 16]}}, {"id": "stem", "type": "Linear", "params": {"in": 16, "out": 32}}]
    edges, last = [["x.out", "stem.in"]], "stem"
    for i in range(3):
        ids = [f"up{i}", f"act{i}", f"down{i}", f"add{i}"]
        nodes += [{"id": ids[0], "type": "Linear", "params": {"in": 32, "out": 64}}, {"id": ids[1], "type": "GELU"},
                  {"id": ids[2], "type": "Linear", "params": {"in": 64, "out": 32}}, {"id": ids[3], "type": "Add"}]
        edges += [[f"{last}.out", f"{ids[0]}.in"], [f"{ids[0]}.out", f"{ids[1]}.in"], [f"{ids[1]}.out", f"{ids[2]}.in"],
                  [f"{last}.out", f"{ids[3]}.a"], [f"{ids[2]}.out", f"{ids[3]}.b"]]
        last = ids[3]
    nodes += [{"id": "head", "type": "Linear", "params": {"in": 32, "out": 4}}, {"id": "loss", "type": "CrossEntropy"}]
    return {"schema": 1, "name": "residual", "nodes": nodes, "edges": edges + [[f"{last}.out", "head.in"], ["head.out", "loss.logits"]]}


def _conv():
    return _chain([("x", "Input", {"shape": ["B", 1, 12, 12]}), ("conv0", "Conv2d", {"in_channels": 1, "out_channels": 12, "kernel": 3, "padding": 1}), ("act0", "GELU", {}),
                   ("pool", "MaxPool2d", {"kernel": 2}), ("conv1", "Conv2d", {"in_channels": 12, "out_channels": 16, "kernel": 3, "padding": 1}), ("act1", "GELU", {}),
                   ("flat", "Flatten", {}), ("fc", "Linear", {"in": 576, "out": 32}), ("act2", "GELU", {}), ("head", "Linear", {"in": 32, "out": 4}),
                   ("loss", "CrossEntropy", {})])


def _chain(items):
    from weightsmith.core.registry import REGISTRY

    def port(i, ports):
        return f"{items[i][0]}.{[p.name for p in ports if not p.optional][0]}"

    nodes = [{"id": i, "type": t, "params": p} for i, t, p in items]
    edges = [[port(k, REGISTRY[items[k][1]].outputs), port(k + 1, REGISTRY[items[k + 1][1]].inputs)] for k in range(len(items) - 1)]
    return {"schema": 1, "name": "chain", "nodes": nodes, "edges": edges}


def _transformer():
    examples = json.loads((Path(__file__).parent.parent / "web/src/ir/examples.json").read_text())
    return next(e["graph"] for e in examples if e["name"].startswith("Tiny Transformer"))


MODELS = {"mlp": _mlp, "residual": _residual, "conv": _conv, "transformer": _transformer}


def by_gradient(scope_dir: Path, of: dict) -> str | None:
    """The rule used until 0.1.0, for comparison: the layer whose recorded gradient first left its range by 3 sigma."""
    import asyncio

    from trainscope.analysis import get_spike_steps, read_arrow_sync
    from trainscope.layer_matrix import build_layer_matrix

    spikes = asyncio.run(get_spike_steps(scope_dir))
    if not spikes:
        return None
    series = {f.stem: [(r["step"], r["grad_l2_norm"]) for r in read_arrow_sync(f)] for f in (scope_dir / "layers").glob("*.arrow")}
    m = build_layer_matrix(series, first_spike=min(spikes))
    best = None
    for layer, z, values in zip(m["layers"], m["z"], m["values"]):
        at = next((s for s, v in zip(m["bucket_starts"], z) if v is not None and v >= 3), None)
        if at is not None and any(values) and (best is None or at < best[0]):
            best = (at, of.get(layer.split(".")[0]))
    return best and best[1]


def run(spec: dict) -> dict:
    import torch
    from trainscope.core.config import load_config

    from trainscope import TrainScope
    from weightsmith.codegen.emit import compile_graph, py_name
    from weightsmith.runtime.diagnose import first_broken

    torch.set_num_threads(1)
    logging.disable(logging.WARNING)  # a warning per step once the loss is NaN
    rng = random.Random(spec["seed"])
    torch.manual_seed(spec["seed"])
    graph, fault = MODELS[spec["model"]](), spec["fault"]
    compiled = compile_graph(graph)
    tokens = graph["nodes"][0]["params"].get("dtype") == "i64"
    shape = [d for d in graph["nodes"][0]["params"]["shape"] if isinstance(d, int)]
    state: dict = {"step": -1, "break": None}

    def broken(node, value):
        if fault not in ("output", "nan") or node != state["break"] or not torch.is_grad_enabled():
            return value
        if fault == "output" and state["step"] >= spec["at"]:
            return value * spec["size"]
        if fault == "nan" and state["step"] == spec["at"]:
            hole = torch.zeros_like(value)
            hole.view(-1)[rng.randrange(hole.numel())] = math.nan
            return value + hole
        return value

    # a node without a module breaks in its line of forward(), the others inside their module
    src = re.sub(r"^(        )(\w+) = (.+?)(  # node: (\w+).*)$", lambda m: f"{m[1]}{m[2]} = broken('{m[5]}', {m[3]}){m[4]}"
                 if not m[3].startswith("self.") else m[0], compiled.model_py, flags=re.M)
    space = {"broken": broken, "__name__": "bench_model"}
    exec(compile(src, "model.py", "exec"), space)
    model = space["Model"]()
    for n in graph["nodes"]:
        if hasattr(model, py_name(n["id"])):
            part = getattr(model, py_name(n["id"]))
            (part[rng.randrange(len(part))] if isinstance(part, torch.nn.ModuleList) else part).register_forward_hook(lambda _m, _a, out, node=n["id"]: broken(node, out))
    inner = [n["id"] for n in graph["nodes"] if n["type"] not in ("Input", "CrossEntropy")]
    trained = [n for n in inner if any(k.split(".")[0] == py_name(n) for k, _ in model.named_parameters())]
    if fault in ("weights", "learning rate"):
        state["break"] = rng.choice(trained)
    elif fault in ("output", "nan"):
        state["break"] = rng.choice(inner)

    groups = [{"params": [p for k, p in model.named_parameters() if k.split(".")[0] == py_name(n)], "node": n} for n in trained]
    opt = torch.optim.AdamW(groups, lr=3e-3)
    proj = torch.randn(math.prod(shape), 4)
    with tempfile.TemporaryDirectory() as tmp:
        scope = TrainScope(model, opt, load_config({"profile": "weightsmith", "run_dir": tmp, "run_name": "scope"})).attach()
        for step in range(STEPS):
            state["step"] = step
            x = torch.randint(16, (32, *shape)) if tokens else torch.randn(32, *shape)
            y = x.flip(1) if tokens else (x.flatten(1) @ proj).argmax(1)
            if step == spec["at"]:
                if fault == "batch":
                    x = x * spec["size"]
                if fault == "weights":
                    layers = [m for k, m in model.named_modules() if k.split(".")[0] == py_name(state["break"]) and list(m.parameters(recurse=False))]
                    with torch.no_grad():
                        for p in rng.choice(layers).parameters(recurse=False):
                            p *= spec["size"]
                for g in opt.param_groups:
                    if fault == "global learning rate" or (fault == "learning rate" and g["node"] == state["break"]):
                        g["lr"] *= 100
            opt.zero_grad()
            loss = model(x=x, y=y)["loss"]
            loss.backward()
            scope.step(loss.item(), batch_index=step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scope.detach()
        old = by_gradient(Path(tmp) / "scope", {py_name(n["id"]): n["id"] for n in graph["nodes"]})
        files = sorted((Path(tmp) / "scope" / "flight").glob("*.json"), key=lambda f: int(f.stem))
        # a spike in the noise before the fault is a false alarm of the detector, counted apart
        early = [f for f in files if int(f.stem) < spec["at"]]
        files = [f for f in files if int(f.stem) >= spec["at"]]
        found = first_broken(json.loads(files[0].read_text()), graph) if files else None

    truth = {"batch": "batch", "global learning rate": "every layer", "none": None}.get(fault, state["break"])
    named = None
    if found:
        named = found["nodes"][0] if found["nodes"] else found["where"]
    return {**spec, "truth": truth, "named": named, "noticed": bool(files), "early": len(early), "old": old, "found": found, "loss": loss.item()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=84)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    # a batch of tokens has no size to get wrong
    specs = [{"seed": rng.randrange(1 << 30), "fault": (f := FAULTS[i % len(FAULTS)]), "model": rng.choice([m for m in MODELS if (f, m) != ("batch", "transformer")]), "at": rng.randrange(80, 200),
              "size": rng.choice([10, 30, 100])} for i in range(a.runs)]
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(run, specs))
    table: dict = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        t = table[r["fault"]]
        t[0] += 1
        t[1] += r["noticed"]
        t[2] += r["noticed"] and r["named"] == r["truth"]
        t[3] += r["noticed"] and r["old"] == r["truth"]
        if a.v and r["noticed"] and r["named"] != r["truth"]:
            print(f"  {r['model']:9}{r['fault']:22}size {r['size']:<4} at {r['at']}: broke {r['truth']}, named {r['named']}  {r['found']}", file=sys.stderr)
    print(f"{'fault':22}{'runs':>6}{'noticed':>9}{'right':>7}{'old rule':>10}")
    for f in FAULTS:
        print(f"{f:22}{table[f][0]:>6}{table[f][1]:>9}{table[f][2]:>7}{table[f][3]:>10}")
    hit = [table[f] for f in FAULTS if f != "none"]
    print(f"{'all faults':22}{sum(h[0] for h in hit):>6}{sum(h[1] for h in hit):>9}{sum(h[2] for h in hit):>7}{sum(h[3] for h in hit):>10}")
    print(f"false alarms before the fault: {sum(r['early'] > 0 for r in rows)} of {len(rows)} runs")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
