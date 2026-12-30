"""`weightsmith remote` against a stand-in for ssh that runs the command here and forwards the port."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

FAKE_SSH = r'''
import socket, subprocess, sys, threading
args = sys.argv[1:]
if "-L" not in args:
    sys.exit(subprocess.run(["sh", "-c", " ".join(args[1:])]).returncode)
_, local, _, remote = args[args.index("-L") + 1].split(":")
server = socket.create_server(("127.0.0.1", int(local)))
def pump(a, b):
    try:
        while data := a.recv(65536):
            b.sendall(data)
    except OSError:
        pass
    b.close()
while True:
    a, _ = server.accept()
    try:
        b = socket.create_connection(("127.0.0.1", int(remote)))
    except OSError:
        a.close()
        continue
    threading.Thread(target=pump, args=(a, b), daemon=True).start()
    threading.Thread(target=pump, args=(b, a), daemon=True).start()
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as r:
            return json.load(r)
    except OSError:
        return None


@pytest.fixture
def env(tmp_path):
    (tmp_path / "ssh.py").write_text(FAKE_SSH)
    bin_dir = Path(sys.executable).parent
    return {**os.environ, "HOME": str(tmp_path), "WEIGHTSMITH_HOME": str(tmp_path / "ws"), "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "WEIGHTSMITH_SSH": f"{sys.executable} {tmp_path / 'ssh.py'}", "PYTHONUNBUFFERED": "1"}


def test_the_daemon_outlives_the_connection_and_stops_on_request(env, tmp_path):
    cmd, port, local = [sys.executable, "-m", "weightsmith.runtime.cli", "remote", "box"], free_port(), free_port()
    p = subprocess.Popen([*cmd, "--port", str(port), "--local-port", str(local), "--no-open"], env=env, stdout=subprocess.PIPE, text=True)
    try:
        lines = []
        while not lines or " is at " not in lines[-1]:
            line = p.stdout.readline()
            assert line, lines
            lines.append(line)
        url = lines[-1].split()[-1]
        assert health(int(url.rsplit(":", 1)[1]))["workspace"] == str(tmp_path / "ws")
        p.send_signal(signal.SIGTERM)
        assert p.wait(10) == 0
        assert health(port), "the daemon stopped with the connection"
    finally:
        p.kill()
        stopped = subprocess.run([*cmd, "--port", str(port), "--stop"], env=env, capture_output=True, text=True)
    assert stopped.stdout.strip() == "stopped", stopped.stderr
    deadline = time.time() + 15
    while health(port) and time.time() < deadline:
        time.sleep(0.2)
    assert health(port) is None
    again = subprocess.run([*cmd, "--port", str(port), "--stop"], env=env, capture_output=True, text=True)
    assert again.returncode == 1 and "no daemon was started" in again.stderr


def test_an_option_is_not_a_host():
    r = subprocess.run([sys.executable, "-m", "weightsmith.runtime.cli", "remote", "--", "-oProxyCommand=x"], capture_output=True, text=True)
    assert r.returncode == 1 and "not a host name" in r.stderr
