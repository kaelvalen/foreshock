"""A project file can come from someone else. Nothing in its graph except a Python node's own code may
end up as code in the generated model.py, which the daemon imports to check it."""

import copy
import io
import tokenize

import pytest
from node_cases import cases

from weightsmith.codegen.emit import CodegenError, compile_graph
from weightsmith.core.registry import REGISTRY

EVIL = "print('owned')"


def runs_evil(graph) -> bool:
    try:
        src = compile_graph(graph).model_py
    except Exception:  # refused, whatever the reason
        return False
    try:
        return any(t.type == tokenize.NAME and t.string == "print" for t in tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, SyntaxError):
        return True  # the string broke out of its literal


def poisoned(value, kind):
    if kind == "shape":
        for i in range(len(value)):
            yield from (value[:i] + [e] + value[i + 1 :] for e in (EVIL, f"1\n{EVIL}", f"B\n{EVIL}"))
    elif kind == "json":
        yield from (EVIL, [EVIL], {"a": EVIL}, {f"a={EVIL}, b": 1})
    else:
        yield from (EVIL, f"x\n{EVIL}", f"${EVIL}", f"y, {EVIL}")


def spots():
    """Every (node type, parameter) once, at the top level and inside a block, with a graph that holds it."""
    seen = set()
    for _, g in cases():
        for name in ("", *(g.get("subgraphs") or {})):
            for i, n in enumerate((g["subgraphs"][name] if name else g)["nodes"]):
                for k, p in REGISTRY[n["type"]].params.items():
                    spot = (n["type"], k, bool(name))
                    if spot not in seen:
                        seen.add(spot)
                        yield g, name, i, k, p, n.get("params", {}).get(k, p.default)


def test_no_parameter_reaches_the_code():
    leaks = []
    for g, name, i, k, p, value in spots():
        for v in poisoned(value or [1], p.kind):
            h = copy.deepcopy(g)
            node = (h["subgraphs"][name] if name else h)["nodes"][i]
            node.setdefault("params", {})[k] = v
            if runs_evil(h):
                leaks.append((node["type"], k, v))
    assert not leaks


def test_an_unconnected_target_names_a_plain_field():
    g = {"schema": 1, "nodes": [{"id": "x", "type": "Input", "params": {"shape": ["B", 3]}}, {"id": "l", "type": "MSE", "params": {"target_field": f"y, {EVIL}"}}],
         "edges": [["x.out", "l.pred"]]}
    with pytest.raises(CodegenError, match="must be a Python identifier"):
        compile_graph(g)


def _named(**extra):
    g = {"schema": 1, "nodes": [{"id": "x", "type": "Input", "params": {"shape": ["B", 3]}}, {"id": "f", "type": "Linear", "params": {"in": 3, "out": 3}},
                                {"id": "o", "type": "Output"}], "edges": [["x.out", "f.in"], ["f.out", "o.in"]]}
    g.update(extra)
    return g


@pytest.mark.parametrize("name", [f'"""\n{EVIL}\n"""', f'a\\"""\n{EVIL}\n"""', 'ends with a quote"', "ends with a backslash\\"])
def test_the_graph_name_stays_in_the_docstring(name):
    g = _named(name=name)
    assert not runs_evil(g)
    compile(compile_graph(g).model_py, "model.py", "exec")


def test_ids_output_names_and_adapters():
    for poison in (f"o\n{EVIL}", f"o, {EVIL}"):
        g = _named()
        g["nodes"][2]["params"] = {"name": poison}
        assert not runs_evil(g)
        g = _named()
        g["nodes"][1]["id"], g["edges"] = poison, [["x.out", f"{poison}.in"], [f"{poison}.out", "o.in"]]
        assert not runs_evil(g)
        g = _named()
        g["nodes"][1]["frozen_params"] = [poison]
        assert not runs_evil(g)
        for key in ("r", "alpha", "dropout", "target", "bottleneck"):
            for kind in ("lora", "adapter"):
                g = _named()
                g["nodes"][1]["adapt"] = [{"kind": kind, "target": "weight", "r": 2, "alpha": 4, "bottleneck": 2, key: poison}]
                assert not runs_evil(g), (kind, key)
