"""`weightsmith remote HOST`: the daemon on a machine with a GPU, the canvas in the browser here.

Everything goes through the system's ssh, so keys, ports and jump hosts come from ~/.ssh/config.
The remote daemon listens on its own loopback only and keeps running when the connection drops:
a run goes on while this machine sleeps. Projects and runs live on the remote machine.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

from .. import __version__

# Finds weightsmith on the remote machine, or lets uv fetch it, and starts the daemon in its own
# session. Everything the daemon prints goes to a log, so a failed start can be shown.
_START = """
PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
home="${{WEIGHTSMITH_HOME:-$HOME/.weightsmith}}"
mkdir -p "$home"
if command -v weightsmith >/dev/null; then set -- weightsmith
elif command -v uvx >/dev/null; then set -- uvx --from {package} weightsmith
else echo "neither weightsmith nor uv is installed there; install uv: https://docs.astral.sh/uv/" >&2; exit 3
fi
detach=; if command -v setsid >/dev/null; then detach=setsid; fi
nohup $detach "$@" serve --port {port} >"$home/daemon-{port}.log" 2>&1 </dev/null &
echo $! >"$home/daemon-{port}.pid"
"""
_LOG = 'tail -n 5 "${{WEIGHTSMITH_HOME:-$HOME/.weightsmith}}/daemon-{port}.log"'
_STOP = """
pid="${{WEIGHTSMITH_HOME:-$HOME/.weightsmith}}/daemon-{port}.pid"
[ -f "$pid" ] || {{ echo "no daemon was started there by weightsmith remote" >&2; exit 1; }}
p=$(cat "$pid")
case "$(ps -o args= -p "$p" 2>/dev/null)" in
  *weightsmith*) pkill -TERM -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; echo stopped ;;
  *) echo "it was not running" ;;
esac
rm -f "$pid"
"""


def _ssh(*args: str) -> list[str]:
    return [*shlex.split(os.environ.get("WEIGHTSMITH_SSH", "ssh")), *args]


def _on(host: str, script: str) -> subprocess.CompletedProcess:
    return subprocess.run(_ssh(host, "sh", "-s"), input=script, text=True, capture_output=True)


def _free_port(wanted: int) -> int:
    for port in range(wanted, wanted + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit(f"no free port between {wanted} and {wanted + 49}")


def _health(port: int) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


# -q: until the daemon answers, ssh would report every refused connection
def _tunnel(host: str, local: int, remote: int) -> subprocess.Popen:
    return subprocess.Popen(_ssh("-qN", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-L", f"127.0.0.1:{local}:127.0.0.1:{remote}", host),
                            stdin=subprocess.DEVNULL)


def stop(host: str, port: int) -> int:
    r = _on(host, _STOP.format(port=port))
    print((r.stdout or r.stderr).strip(), file=sys.stdout if r.returncode == 0 else sys.stderr)
    return r.returncode


def connect(host: str, port: int, local: int, open_browser: bool, package: str, wait: float = 1800) -> int:
    # asks for a password or a new host key now, and says at once when the host cannot be reached
    if subprocess.run(_ssh(host, "true")).returncode != 0:
        return 1
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # a plain kill closes the tunnel too
    local = _free_port(local)
    tunnel = _tunnel(host, local, port)
    try:
        time.sleep(1)
        health = _health(local)
        if health is None:
            print(f"starting the daemon on {host}; the first time this downloads PyTorch there")
            r = _on(host, _START.format(port=port, package=shlex.quote(package)))
            if r.returncode != 0:
                print(r.stderr.strip(), file=sys.stderr)
                return 1
            shown, since = "", time.time()
            while (health := _health(local)) is None:
                if tunnel.poll() is not None:
                    tunnel = _tunnel(host, local, port)
                log = _on(host, _LOG.format(port=port)).stdout.strip()
                if log and log != shown:
                    print(log.splitlines()[-1])
                    shown = log
                alive = _on(host, f'kill -0 "$(cat "${{WEIGHTSMITH_HOME:-$HOME/.weightsmith}}/daemon-{port}.pid")"').returncode == 0
                if not alive or time.time() - since > wait:
                    print(f"the daemon on {host} did not start:\n{log}", file=sys.stderr)
                    return 1
                time.sleep(2)
        if health.get("version") != __version__:
            print(f"note: {host} runs weightsmith {health.get('version', '0.1.0')}, this is {__version__}")
        url = f"http://127.0.0.1:{local}"
        print(f"{host} is at {url}\nCtrl+C closes the connection; runs there go on. "
              f"Stop the daemon with: weightsmith remote {host}{f' --port {port}' if port != 7860 else ''} --stop")
        if open_browser:
            webbrowser.open(url)
        while True:
            tunnel.wait()
            print("connection lost, trying again")
            time.sleep(3)
            tunnel = _tunnel(host, local, port)
    except KeyboardInterrupt:
        return 0
    finally:
        tunnel.terminate()
