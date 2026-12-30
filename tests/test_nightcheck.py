"""goodnight before a long run: real probes on a tiny CPU job, and the report read back onto the graph."""

import threading
import time

import pytest
from conftest import tiny_classifier
from fastapi.testclient import TestClient

from weightsmith.runtime import nightcheck
from weightsmith.runtime.server import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(nightcheck, "BUDGET", "45s")
    with TestClient(create_app(tmp_path / "ws", web_dist=tmp_path / "nodist")) as c:
        yield c


def test_a_healthy_job_is_checked_and_leaves_no_run(client):
    r = client.post("/api/goodnight", json={**tiny_classifier(epochs=20), "steps": 300})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["error"] is None and out["verdict"] in ("ok", "warn"), out
    assert not any(f["id"] == "step_gated" for f in out["findings"])  # only the template's unused options
    assert client.get("/api/runs").json() == []


def test_a_diverging_job_is_not_safe(client):
    job = tiny_classifier(epochs=20, optimizer={"name": "sgd", "lr": 1e6}, grad_clip=None, scheduler={"name": "constant"})
    out = client.post("/api/goodnight", json=job).json()
    assert out["verdict"] in ("warn", "fail"), out


def test_a_nan_is_traced_to_its_node(client):
    job = tiny_classifier(epochs=20, optimizer={"name": "sgd", "lr": 1e30}, grad_clip=None, scheduler={"name": "constant"})
    out = client.post("/api/goodnight", json=job).json()
    assert out["verdict"] == "fail"
    nan = next(f for f in out["findings"] if f["id"] == "nonfinite")
    assert nan["node"] in {"fc1", "act", "fc2", "loss"}, nan


def test_a_run_waits_for_the_check_and_stop_ends_it(client):
    out = {}
    t = threading.Thread(target=lambda: out.update(client.post("/api/goodnight", json=tiny_classifier(epochs=20)).json()))
    t.start()
    jobs = client.app.state.jobs
    while jobs._check is None and t.is_alive():
        time.sleep(0.01)
    rid = client.post("/api/runs", json={**tiny_classifier(), "project": "t"}).json()["id"]
    time.sleep(1)
    assert client.get(f"/api/runs/{rid}").json()["status"] == "queued"
    assert client.post("/api/goodnight", json=tiny_classifier()).status_code == 409  # a queued run goes first
    client.delete("/api/goodnight")
    t.join(20)
    assert out["verdict"] == "stopped"
    t0 = time.time()
    while client.get(f"/api/runs/{rid}").json()["status"] != "completed" and time.time() - t0 < 60:
        time.sleep(0.2)
    assert client.get(f"/api/runs/{rid}").json()["status"] == "completed"


def test_findings_name_nodes_and_drop_the_templates_own_branches():
    def f(id, where, *evidence):
        return {"level": "UNSEEN", "id": id, "title": id, "where": where, "evidence": list(evidence)}

    report = {"findings": [
        f("nonfinite", "model.py:12"),
        f("step_gated", "train.py:675", "train.py:698 if scaler is not None: also never ran"),
        f("step_gated", "train.py:675", "model.py:30 if self.step > 1500: also never ran"),
        f("loss", None),
    ]}
    out = nightcheck.findings(report, {12: "fc1", 30: "block/gate"})
    assert [(x["id"], x["node"]) for x in out] == [("nonfinite", "fc1"), ("step_gated", "block/gate"), ("loss", None)]
