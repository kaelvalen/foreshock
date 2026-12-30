"""A node type is spread over the registry, code generation, the canvas's rules and the test cases.
These checks name the place that was forgotten when a node is added."""

import re

import pytest
from conftest import ROOT
from node_cases import cases

from weightsmith.codegen.blocks import BLOCKS
from weightsmith.codegen.node_code import module_ctor
from weightsmith.core.nodes import FAMILIES
from weightsmith.core.registry import REGISTRY, NodeType, register

# resolved by the validator and by emit.py instead of a rule and a template
GRAPH_LEVEL = {"Subgraph", "PythonModule"}


def test_every_node_belongs_to_a_listed_family():
    assert {t.category for t in REGISTRY.values()} == set(FAMILIES)


@pytest.mark.parametrize("family", FAMILIES)
def test_canvas_rules_cover_the_family(family):
    src = (ROOT / "web/src/ir/rules" / f"{family}.ts").read_text()
    mirrored = set(re.findall(r"^  (\w+): ", src.split("export const rules")[1], re.M))
    assert mirrored == {t.name for t in REGISTRY.values() if t.category == family}


def test_every_node_has_a_forward_case():
    used = {n["type"] for _, graph, *_ in cases() for body in (graph, *graph.get("subgraphs", {}).values()) for n in body["nodes"]}
    assert set(REGISTRY) - GRAPH_LEVEL - used == set()


def test_needed_blocks_exist():
    for _, graph, *_ in cases():
        for n in graph["nodes"]:
            t = REGISTRY[n["type"]]
            params = {k: p.default for k, p in t.params.items()} | n.get("params", {})
            if n["type"] not in GRAPH_LEVEL and not t.loss:
                assert module_ctor(n["type"], params)[1] <= set(BLOCKS)


def test_a_name_cannot_be_registered_twice():
    with pytest.raises(ValueError, match="Linear is registered twice"):
        register(NodeType("Linear", "layers", "", [], []))
