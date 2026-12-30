"""Periodic checkpoints: a run that dies loses minutes, and resuming it ends where the uninterrupted run ends."""

import os
import shutil
import signal
import subprocess
import sys

import torch
from fastapi.testclient import TestClient

from conftest import tiny_classifier
from test_runtime import submit, wait
from weightsmith_codegen import project
from weightsmith_runtime.server import create_app


def _run(d, **train):
    job = tiny_classifier(diagnostics={"trainscope": False, "node_profile": False}, **train)
    project.write_run(job, d)
    return _train(d)


def _train(d, *args):
    r = subprocess.run([sys.executable, "train.py", *args], cwd=d, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_a_resumed_run_ends_with_the_same_ema_weights(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, ema=0.9, checkpoint={"every_steps": 7, "keep": 0})
    assert torch.load(a / "checkpoints/step_7.pt", weights_only=False)["ema"]["n_averaged"] == 7
    shutil.copytree(a, b)
    (b / "model.pt").unlink()
    _train(b, "--resume", "checkpoints/step_7.pt")
    want, got = torch.load(a / "model.pt"), torch.load(b / "model.pt")
    assert all(torch.equal(want[k], got[k]) for k in want)


def test_checkpoints_follow_the_clock_unless_steps_are_given(tmp_path):
    _run(tmp_path / "clock", checkpoint={"every_minutes": 1e-6})
    assert len(list((tmp_path / "clock/checkpoints").glob("step_*.pt"))) == 2  # keep
    _run(tmp_path / "short")  # 15 minutes by default: a run of seconds writes none
    assert not (tmp_path / "short/checkpoints").exists()


def test_a_failed_save_does_not_end_the_training(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    (d / "checkpoints").write_text("in the way")
    assert "checkpoint: not saved at step 7" in _run(d, checkpoint={"every_steps": 7})
    assert (d / "model.pt").exists()


def test_running_a_killed_job_again_resumes_it(tmp_path):
    with TestClient(create_app(tmp_path / "ws", web_dist=tmp_path / "nodist")) as client:
        job = tiny_classifier(max_steps=10**7, checkpoint={"every_steps": 20})
        rid = submit(client, job)["id"]
        wait(client, rid, ("running",))
        while not client.get(f"/api/runs/{rid}/events", params={"types": "checkpoint"}).json():
            pass
        pid = next(e["pid"] for e in client.get(f"/api/runs/{rid}/events", params={"types": "status"}).json() if "pid" in e)
        os.kill(pid, signal.SIGKILL)
        assert wait(client, rid, ("failed",))["error"]["class"] == "crash"
        assert submit(client, job)["existing"]
        wait(client, rid, ("running",))
        logs = client.get(f"/api/runs/{rid}/events", params={"types": "log"}).json()
        assert any("resumed from" in e["message"] for e in logs)
        client.post(f"/api/runs/{rid}/control", json={"cmd": "stop"})
        wait(client, rid, ("stopped",))
