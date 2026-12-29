"""Reap abandoned local SWE sandboxes, including failed Docker creates (Linux)."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[3] / ".swe"
START = re.compile(rb"remote_runtime\.py:\d+ - \[runtime session_id=([a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}-[a-f0-9]{16}) runtime_id=unknown\] Starting remote runtime")
LOG = re.compile(r"[0-9a-f]{32}\.log")


def docker(*args):
    return subprocess.check_output(
        [ROOT / "docker-bin/docker", "--host", f"unix://{ROOT}/run/docker.sock", *args],
        env={**os.environ, "DOCKER_CONFIG": str(ROOT / "docker-config")},
        timeout=45, text=True,
    )


def closed(path):
    # Both the Ray worker and episode subprocess hold this unique log open for
    # writing for the full episode. Linux refuses a read lease if ANY writer exists.
    try:
        with path.open("rb") as log:
            fcntl.fcntl(log, fcntl.F_SETLEASE, fcntl.F_RDLCK)
            fcntl.fcntl(log, fcntl.F_SETLEASE, fcntl.F_UNLCK)
        return True
    except OSError:
        return False


def pressure():
    try:
        for line in Path("/proc/key-users").read_text().splitlines():
            fields = line.split()
            if fields[0] == f"{os.getuid()}:":
                used, limit = map(int, fields[3].split("/"))
                return used >= limit * .85
    except (OSError, ValueError, IndexError):
        pass
    return False


class Collector:
    def __init__(self):
        self.owners = {}
        self.sizes = {}
        self.dirs = {}
        self.pending = set()
        self.since = {}

    def index(self):
        for directory in (ROOT / "runs").iterdir():
            if directory.is_symlink() or not directory.is_dir():
                continue
            stamp = directory.stat().st_mtime_ns
            if self.dirs.get(directory) != stamp:
                self.dirs[directory] = stamp
                self.pending.update(p for p in directory.iterdir()
                                    if LOG.fullmatch(p.name) and p not in self.sizes)
        for p in list(self.pending):
            try:
                if p.is_symlink():
                    continue
                stat = p.stat()
                if self.sizes.get(p) != stat.st_size:
                    with p.open("rb") as f:
                        for m in START.finditer(f.read()):
                            self.owners["openhands-runtime-" + m[1].decode()] = p
                    self.sizes[p] = stat.st_size
                if time.time() - stat.st_mtime > 60 and closed(p):
                    self.pending.discard(p)
            except FileNotFoundError:
                self.pending.discard(p)

    def sweep(self, apply):
        self.index()
        rows = docker("ps", "-a", "--no-trunc", "--filter", "name=openhands-runtime-",
                      "--format", "{{.ID}} {{.State}} {{.Names}}").splitlines()
        now = time.monotonic()
        urgent = pressure()
        waiting = {}
        counts = Counter()
        remove = []
        for row in rows:
            cid, state, name = row.split()
            p = self.owners.get(name)
            if not p or state not in ("running", "created", "exited"):
                continue
            if not closed(p):
                counts["protected"] += 1
                continue
            waiting[cid] = self.since.get(cid, now)
            if now - waiting[cid] < (10 if urgent else 60):
                counts["grace"] += 1
                continue
            counts[state] += 1
            if not apply:
                continue
            if state == "running" and counts[state] <= 12 and closed(p):
                print("stop", cid, name, p, flush=True)
                try:
                    docker("stop", "--timeout", "3", cid)
                except subprocess.SubprocessError as e:
                    print("stop failed", e, flush=True)
            elif state in ("created", "exited") and len(remove) < 64:
                remove.append(cid)
        self.since = waiting
        print(time.strftime("%F %T"), "pressure", urgent, dict(counts), "remove", len(remove), flush=True)
        if remove:
            # Never force removal. Docker refuses if the container is now running.
            print(docker("rm", *remove), flush=True)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--apply", action="store_true")
    args.add_argument("--parent", type=int, required=True)
    opts = args.parse_args()
    signal.signal(signal.SIGIO, signal.SIG_IGN)
    gc = Collector()
    deadline = None
    while True:
        if not Path(f"/proc/{opts.parent}").exists():
            if deadline is None:
                deadline = time.monotonic() + 180
            if time.monotonic() > deadline:
                return
        try:
            with (ROOT / "run/swe-cleanup.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                gc.sweep(opts.apply)
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            print("cleanup retry", e, flush=True)
        time.sleep(10 if pressure() else 20)


if __name__ == "__main__":
    main()

