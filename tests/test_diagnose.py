"""A run with a node that breaks on purpose: the diagnosis names it, from the recording to the sentence."""

import json

from conftest import tiny_classifier
from fastapi.testclient import TestClient
from test_runtime import submit, wait

from weightsmith.runtime.cli import main
from weightsmith.runtime.diagnose import diagnose, first_broken, sentence
from weightsmith.runtime.server import create_app

BREAKS = '''
class Breaks(nn.Module):
    """Passes its input on, and multiplies it by 1000 from the 60th training batch."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += self.training
        return x * 1000 if self.calls >= 60 else x

    @staticmethod
    def infer_shape(inputs):
        return {"out": inputs["x"]}
'''


def graph(kind, **params):
    return {"schema": 1, "name": "breaks", "nodes": [
        {"id": "x", "type": "Input", "params": {"shape": ["B", 8]}}, {"id": "fc1", "type": "Linear", "params": {"in": 8, "out": 16}},
        {"id": "mid", "type": kind, "params": params}, {"id": "act", "type": "GELU"},
        {"id": "fc2", "type": "Linear", "params": {"in": 16, "out": 3}}, {"id": "loss", "type": "CrossEntropy"}],
        "edges": [["x.out", "fc1.in"], ["fc1.out", "mid.x" if kind == "PythonModule" else "mid.in"], ["mid.out", "act.in"], ["act.out", "fc2.in"], ["fc2.out", "loss.logits"]]}


def test_a_broken_node_is_named(tmp_path, capsys):
    with TestClient(create_app(tmp_path / "ws", web_dist=tmp_path / "nodist")) as client:
        job = {**tiny_classifier(epochs=6), "graph": graph("PythonModule", code=BREAKS, class_name="Breaks")}
        rec = submit(client, job)
        assert wait(client, rec["id"])["status"] == "completed"
        found = client.get(f"/api/runs/{rec['id']}/diagnosis").json()
        assert found[0]["nodes"] == ["mid"]
        assert found[0]["text"].startswith("mid broke first: its output changed ")
        assert client.get("/api/runs/nope/diagnosis").status_code == 404
    assert main(["--workspace", str(tmp_path / "ws"), "why", rec["id"]]) == 0
    assert "mid broke first" in capsys.readouterr().out


def flight(jumping, weights=()):
    names = ["fc1:output", "fc2:input", "fc2:output"]
    row = lambda name, on: [1.0, 1.1, 0.9, 1.0, 1.05, 0.95, 1.0, 50.0 if name in on else 1.0]  # noqa: E731
    return {"steps": list(range(8)), "loss": [1.0] * 8, "activation": {n: row(n, jumping) for n in names},
            "weight": {n: [1.0] * 7 + [2.0 if n in weights else 1.0] for n in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")}}


def test_nodes_without_a_module_are_found_through_the_graph():
    g = graph("Scale")
    found = first_broken(flight({"fc2:input", "fc2:output"}), g)
    assert found["nodes"] == ["act", "mid"]  # neither is measured: both are possible, the nearer one first
    assert "(mid can also be the cause" in sentence(found)
    assert first_broken(flight({"fc1:output", "fc2:input", "fc2:output"}), g)["nodes"] == ["fc1"]


def test_weights():
    g = graph("Scale")
    one = first_broken(flight((), {"fc2.weight"}), g)
    assert one["nodes"] == ["fc2"] and "its weights changed 2-fold in one update" in sentence(one)
    every = first_broken(flight((), {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}), g)
    assert every["nodes"] == [] and "Lower the learning rate (0.1)" in sentence(every, 0.1)


def test_a_run_without_a_recording_has_no_findings(tmp_path):
    assert diagnose(tmp_path) == []
    (tmp_path / "scope" / "flight").mkdir(parents=True)
    (tmp_path / "graph.json").write_text(json.dumps(graph("Scale")))
    (tmp_path / "scope" / "flight" / "7.json").write_text(json.dumps(flight(())))
    assert diagnose(tmp_path) == []
