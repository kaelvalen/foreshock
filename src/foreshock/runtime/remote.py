"""`foreshock remote HOST`: the daemon on a machine with a GPU, the canvas in the browser here.

Everything goes through the system's ssh, so keys, ports and jump hosts come from ~/.ssh/config.
The remote daemon listens on a socket in a directory only its user can open, since it runs code and
anyone on a shared machine can reach a loopback port. It keeps running when the connection drops: a
run goes on while this machine sleeps. Projects and runs live on the remote machine.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

from .. import __version__

_RELEASE = f"https://github.com/richoch-et/foreshock/releases/download/v{__version__}"

# Finds foreshock on the remote machine, or lets uv fetch it, and starts the daemon in its own
# session. Everything the daemon prints goes to a log, so a failed start can be shown.
_DIR = """
home="$HOME/.foreshock"  # the same choice as store.default_root
if [ -d "$HOME/.weightsmith" ] && [ ! -d "$home" ]; then home="$HOME/.weightsmith"; fi
dir="${FORESHOCK_HOME:-$home}/remote"
"""
_PREPARE = _DIR + 'mkdir -p "$dir" && chmod 700 "$dir" && cd "$dir" && pwd -P'
_START = _DIR + """
PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if command -v foreshock >/dev/null; then set -- foreshock
elif command -v uvx >/dev/null; then set -- uvx $package foreshock
else echo "neither foreshock nor uv is installed there; install uv: https://docs.astral.sh/uv/" >&2; exit 3
fi
detach=; if command -v setsid >/dev/null; then detach=setsid; fi
nohup $detach "$@" serve --socket "$dir/daemon.sock" >"$dir/daemon.log" 2>&1 </dev/null &
echo $! >"$dir/daemon.pid"
"""
_LOG = _DIR + 'tail -n 5 "$dir/daemon.log"'
_ALIVE = _DIR + 'kill -0 "$(cat "$dir/daemon.pid")"'
_STOP = _DIR + """
pid="$dir/daemon.pid"
[ -f "$pid" ] || { echo "no daemon was started there by foreshock remote" >&2; exit 1; }
p=$(cat "$pid")
case "$(ps -o args= -p "$p" 2>/dev/null)" in
  *foreshock*) pkill -TERM -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; echo stopped ;;
  *) echo "it was not running" ;;
esac
rm -f "$pid"
"""


def _ssh(*args: str) -> list[str]:
    return [*shlex.split(os.environ.get("FORESHOCK_SSH", "ssh")), *args]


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
def _tunnel(host: str, local: int, remote: str) -> subprocess.Popen:
    return subprocess.Popen(_ssh("-qN", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-L", f"127.0.0.1:{local}:{remote}", host),
                            stdin=subprocess.DEVNULL)


def stop(host: str) -> int:
    r = _on(host, _STOP)
    print((r.stdout or r.stderr).strip(), file=sys.stdout if r.returncode == 0 else sys.stderr)
    return r.returncode


def _uvx_args(package: str | None) -> str:
    """What uvx installs on a machine without foreshock: this version's release, or the package given."""
    if package:
        return f"--from {shlex.quote(package)}"
    recorder = f"trainscope-{importlib.metadata.version('trainscope')}-py3-none-any.whl"
    return f"--with {_RELEASE}/{recorder} --from {_RELEASE}/foreshock-{__version__}-py3-none-any.whl"


def connect(host: str, local: int, open_browser: bool, package: str | None, wait: float = 1800) -> int:
    # asks for a password or a new host key now, and says at once when the host cannot be reached
    if subprocess.run(_ssh(host, "true")).returncode != 0:
        return 1
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # a plain kill closes the tunnel too
    r = _on(host, _PREPARE)
    if r.returncode != 0:
        print(r.stderr.strip(), file=sys.stderr)
        return 1
    remote = (r.stdout.strip().splitlines() or [""])[-1] + "/daemon.sock"
    if not re.fullmatch(r"/[\w./@+ -]+", remote):  # ssh expands ${VARIABLES} and splits at ":" in this argument
        print(f"cannot forward to {remote!r}; set FORESHOCK_HOME there to a path of letters, digits and ./@+-_", file=sys.stderr)
        return 1
    local = _free_port(local)
    tunnel = _tunnel(host, local, remote)
    try:
        time.sleep(1)
        health = _health(local)
        if health is None:
            print(f"starting the daemon on {host}; the first time this downloads PyTorch there")
            r = _on(host, _START.replace("$package", _uvx_args(package)))
            if r.returncode != 0:
                print(r.stderr.strip(), file=sys.stderr)
                return 1
            shown, since = "", time.time()
            while (health := _health(local)) is None:
                if tunnel.poll() is not None:
                    tunnel = _tunnel(host, local, remote)
                log = _on(host, _LOG).stdout.strip()
                if log and log != shown:
                    print(log.splitlines()[-1])
                    shown = log
                alive = _on(host, _ALIVE).returncode == 0
                if not alive or time.time() - since > wait:
                    print(f"the daemon on {host} did not start:\n{log}", file=sys.stderr)
                    return 1
                time.sleep(2)
        if health.get("version") != __version__:
            print(f"note: {host} runs foreshock {health.get('version', '0.1.0')}, this is {__version__}")
        url = f"http://127.0.0.1:{local}"
        print(f"{host} is at {url}\nCtrl+C closes the connection; runs there go on. "
              f"Stop the daemon with: foreshock remote {host} --stop")
        if open_browser:
            webbrowser.open(url)
        while True:
            tunnel.wait()
            print("connection lost, trying again")
            time.sleep(3)
            tunnel = _tunnel(host, local, remote)
    except KeyboardInterrupt:
        return 0
    finally:
        tunnel.terminate()
