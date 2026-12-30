"""goodnight on a job: a few minutes of the generated train.py under probes, before the long run.

The job is compiled into a temporary folder, so a check leaves nothing in the experiment store.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any

from weightsmith.codegen import project as codegen

BUDGET = "5m"
_MODEL_LINE = re.compile(r"\bmodel\.py:(\d+)")


def findings(report: dict[str, Any], line_map: dict[int, str]) -> list[dict[str, Any]]:
    """goodnight's findings, each with the graph node its model.py line belongs to."""
    out = []
    for f in report["findings"]:
        if f["id"] == "step_gated":
            # train.py is the same template for every job: its unused options (ema, kl, resume) say nothing about this one
            lines = [e for e in f["evidence"] if _MODEL_LINE.search(e)]
            if not _MODEL_LINE.search(f.get("where") or ""):
                if not lines:
                    continue
                f = {**f, "title": "Model code that never ran", "where": None}
            f = {**f, "evidence": lines}
        text = " ".join([f.get("where") or "", *f["evidence"]])
        node = next((line_map[int(n)] for n in _MODEL_LINE.findall(text) if int(n) in line_map), None)
        out.append({**f, "node": node})
    return out


def _kill(pid: int) -> None:
    """goodnight starts each probe in a session of its own, so killing goodnight alone would leave one training."""
    # shortcut: /proc is Linux only; elsewhere a stopped check's current probe runs to its last step
    with contextlib.suppress(OSError):
        for child in Path(f"/proc/{pid}/task/{pid}/children").read_text().split():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(int(child), signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


async def run(job: dict[str, Any], steps: int | None, env: dict[str, str], python=None) -> dict[str, Any]:
    job = codegen.normalize_job(job)
    # trainscope writes through Arrow, past goodnight's file protection; the node profiler only costs time here
    job["train"]["diagnostics"] = {"trainscope": False, "node_profile": False}
    top = Path(tempfile.mkdtemp(prefix="weightsmith-check-"))
    proc = None
    try:
        d = top / "job"
        compiled = await asyncio.to_thread(codegen.write_run, job, d, None, python)
        args = ["--budget", BUDGET, "--python", sys.executable, *(["--steps", str(steps)] if steps else []), "train.py"]
        # goodnight's temporary files (redirected checkpoints) go under `top`, so a stopped check leaves none behind
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "goodnight.cli", *args, cwd=d, env={**env, "TMPDIR": str(top)},
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        _, err = await proc.communicate()
        try:
            report = json.loads((d / "goodnight-report.json").read_text())
        except (OSError, ValueError):
            tail = err.decode(errors="replace").strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
            raise RuntimeError(f"goodnight did not finish: {tail[0]}") from None
        found = findings(report, compiled.line_map)
        levels = {f["level"] for f in found}
        error = report.get("goodnight_error")
        return {
            "verdict": "unchecked" if error else "fail" if "FAIL" in levels else "warn" if "WARN" in levels else "ok",
            "error": error,
            "findings": found,
            "eta_s": (report.get("forecast") or {}).get("eta_s"),
        }
    finally:
        if proc and proc.returncode is None:
            _kill(proc.pid)
            await proc.wait()
        shutil.rmtree(top, ignore_errors=True)
