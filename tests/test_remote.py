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
_, local, remote = args[args.index("-L") + 1].split(":")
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
        b = socket.socket(socket.AF_UNIX)
        b.connect(remote)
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


def answers(sock):
    with socket.socket(socket.AF_UNIX) as s:
        return s.connect_ex(str(sock)) == 0


def test_the_daemon_outlives_the_connection_and_stops_on_request(env, tmp_path):
    cmd, sock = [sys.executable, "-m", "weightsmith.runtime.cli"], tmp_path / "ws" / "remote" / "daemon.sock"
    p = subprocess.Popen([*cmd, "remote", "box", "--local-port", str(free_port()), "--no-open"], env=env, stdout=subprocess.PIPE, text=True)
    try:
        lines = []
        while not lines or " is at " not in lines[-1]:
            line = p.stdout.readline()
            assert line, lines
            lines.append(line)
        url = lines[-1].split()[-1]
        assert health(int(url.rsplit(":", 1)[1]))["workspace"] == str(tmp_path / "ws")
        # other users of the machine cannot reach the socket
        assert sock.parent.stat().st_mode & 0o777 == 0o700 and sock.stat().st_mode & 0o777 == 0o600
        second = subprocess.run([*cmd, "serve", "--port", str(free_port())], env=env, capture_output=True, text=True, timeout=60)
        assert second.returncode == 1 and "already uses" in second.stderr
        p.send_signal(signal.SIGTERM)
        assert p.wait(10) == 0
        assert answers(sock), "the daemon stopped with the connection"
    finally:
        p.kill()
        stopped = subprocess.run([*cmd, "remote", "box", "--stop"], env=env, capture_output=True, text=True)
    assert stopped.stdout.strip() == "stopped", stopped.stderr
    deadline = time.time() + 15
    while answers(sock) and time.time() < deadline:
        time.sleep(0.2)
    assert not answers(sock)
    again = subprocess.run([*cmd, "remote", "box", "--stop"], env=env, capture_output=True, text=True)
    assert again.returncode == 1 and "no daemon was started" in again.stderr


def test_an_option_is_not_a_host():
    r = subprocess.run([sys.executable, "-m", "weightsmith.runtime.cli", "remote", "--", "-oProxyCommand=x"], capture_output=True, text=True)
    assert r.returncode == 1 and "not a host name" in r.stderr


def test_a_path_that_ssh_would_expand_is_refused(env, tmp_path):
    env["WEIGHTSMITH_HOME"] = str(tmp_path / "${SECRET}")
    r = subprocess.run([sys.executable, "-m", "weightsmith.runtime.cli", "remote", "box", "--no-open"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "cannot forward" in r.stderr
