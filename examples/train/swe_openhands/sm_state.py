"""Single-writer schedule shared with the four training and four inference processes."""

import json
import time

FULL = 78


def publish(root, state):
    tmp = root / "allocation.tmp"
    tmp.write_text(json.dumps(state, separators=(",", ":"), allow_nan=False))
    tmp.replace(root / "allocation.json")


def append(path, event):
    with path.open("a") as f:
        f.write(json.dumps(dict(event, time=time.time()), separators=(",", ":"), allow_nan=False) + "\n")


class StateReader:
    """Use no restrictions when the driver is between rounds or its state is stale."""

    def __init__(self, root):
        self.path = root / "allocation.json"
        self.last = -1.0
        self.cached = None

    def sample(self, now=None):
        if now is None:
            now = time.monotonic()
        if now - self.last >= 0.2:
            try:
                self.cached = json.loads(self.path.read_bytes())
            except FileNotFoundError:
                self.cached = None
            self.last = now
        if self.cached is not None and 0 <= now - self.cached["stamp"] <= 5:
            return self.cached
        return dict(actor=FULL, engine=FULL, step=0, hold=False, reason="inactive", stamp=0.0)


def train_width(requested, i, n):
    if not 0 <= i < n or requested not in (56, FULL):
        raise ValueError("Invalid microbatch or training stream")
    return requested if 0 < i < n - 1 else FULL


def check_placement(owners, devices, clients):
    """Require exactly one client of each role on each assigned UUID."""
    expected = {(role, gpu) for role in ("actor", "engine") for gpu in devices}
    pids = {r["pid"] for r in owners}
    if (
        len(devices) != 4
        or len(owners) != 8
        or len(pids) != 8
        or not pids <= clients
        or any(r["count"] != FULL for r in owners)
        or {(r["role"], r["device"]) for r in owners} != expected
    ):
        raise RuntimeError("Incomplete four-card MPS residency")
