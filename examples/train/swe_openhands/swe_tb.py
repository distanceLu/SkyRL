"""Mirror the driver logs to TensorBoard, including time spent waiting for rollouts."""
import json
import os
import threading
import time
import traceback
from urllib.request import ProxyHandler, build_opener
from prometheus_client.parser import text_string_to_metric_families
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


def publish_engines(urls):
    # Ray knows the real backend ports only after both servers have started.
    path = Path(os.environ["SWE_RUN"]) / "engines.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(list(urls)))
    tmp.replace(path)


def engine_metrics(text, now, previous):
    names = {
        "vllm:num_requests_running": "running_requests",
        "vllm:num_requests_waiting": "waiting_requests",
        "vllm:kv_cache_usage_perc": "kv_cache_usage_pct",
        "vllm:num_preemptions_total": "preemptions_total",
        "vllm:generation_tokens_total": "tokens",
        "vllm:e2e_request_latency_seconds_count": "requests",
        "vllm:e2e_request_latency_seconds_sum": "seconds",
    }
    counts = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            key = names.get(sample.name)
            if key:
                counts[key] = counts.get(key, 0) + sample.value
    values = {k: v for k, v in counts.items() if k not in ("tokens", "requests", "seconds")}
    if "kv_cache_usage_pct" in values:
        values["kv_cache_usage_pct"] *= 100
    values["metrics_up"] = int(len(counts) == len(names))
    if not values["metrics_up"]:
        return values, None
    if previous:
        then, old = previous
        delta = {k: counts[k] - old[k] for k in ("tokens", "requests", "seconds", "preemptions_total")}
        if now > then and min(delta.values()) >= 0:
            values["generated_tokens_per_s"] = delta["tokens"] / (now - then)
            values["preemptions_interval"] = delta["preemptions_total"]
            if delta["requests"]:
                values["mean_request_latency_s"] = delta["seconds"] / delta["requests"]
    return values, (now, counts)


class SweEvents:
    def __init__(self, run, output):
        self.run, self.output = run, output
        self.offsets, self.writers = {}, {}
        self.window = deque(maxlen=128)
        self.group = []
        self.tokens = self.count = self.successes = self.groups = 0
        self.start = None
        self.last_group = 0
        self.gpu = {}
        self.previous = {}
        self.opener = build_opener(ProxyHandler({}))

    def poll_engines(self):
        path = self.run / "engines.json"
        if self.start is None or not path.exists():
            return
        values = {}
        for i, url in enumerate(json.loads(path.read_text())):
            try:
                with self.opener.open(url.rstrip("/") + "/metrics", timeout=1) as response:
                    text = response.read().decode()
                sample, self.previous[url] = engine_metrics(text, time.monotonic(), self.previous.get(url))
            except Exception:
                self.previous.pop(url, None)
                sample = {"metrics_up": 0}
            values.update({f"engine_{i}/{k}": v for k, v in sample.items()})
        now = time.time()
        if values:
            self.emit("inference", int(now - self.start), now, values)

    def emit(self, axis, step, timestamp, values):
        if axis not in self.writers:
            self.writers[axis] = EventFileWriter(str(self.output / axis), flush_secs=5)
        scalars = [Summary.Value(tag=k, simple_value=float(v)) for k, v in values.items()
                   if isinstance(v, (int, float))]
        self.writers[axis].add_event(Event(wall_time=timestamp, step=step, summary=Summary(value=scalars)))

    def lines(self, name):
        path = self.run / name
        if not path.exists():
            return
        with path.open('rb') as f:
            f.seek(self.offsets.get(name, 0))
            for line in iter(f.readline, b''):
                if not line.endswith(b'\n'):
                    break
                self.offsets[name] = f.tell()
                yield line.decode().strip()

    def episode(self, row):
        self.group.append(row)
        if len(self.group) < row.get("group_size", 8):
            return
        rows, self.group = self.group, []
        now = max(self.last_group, max(r["time"] for r in rows))
        self.last_group = now
        self.window.extend(rows)
        self.tokens += sum(r["tokens"] for r in rows)
        self.successes += sum(r["reward"] for r in rows)
        self.count += len(rows)
        avg = lambda fn: sum(fn(r) for r in self.window) / len(self.window)
        rewards = {"reward/last_128": avg(lambda r: r["reward"]),
                   "reward/cumulative": self.successes / self.count}
        elapsed = max(1, now - (self.start or now))
        self.emit("generated_tokens", self.tokens, now, rewards)
        self.emit("episodes", self.count, now, {
            **rewards, "rollout/patch_rate": avg(lambda r: not r["no_patch"]),
            "rollout/loop_rate": avg(lambda r: "AgentStuckInLoopError" in r["error"]),
            "rollout/max_turn_rate": avg(lambda r: "maximum iteration" in r["error"]),
            "rollout/turns": avg(lambda r: r["turns"]),
            "rollout/seconds": avg(lambda r: r["seconds"]),
            "rollout/generated_tokens": self.tokens,
            "rollout/tokens_per_episode": avg(lambda r: r["tokens"]),
            "throughput/completed_tokens_per_s": self.tokens / elapsed,
            "throughput/episodes_per_hour": self.count * 3600 / elapsed,
            "rollout/successes": self.successes, "run/elapsed_hours": elapsed / 3600})

    def batch(self, row):
        if row["event"] == "group_decision":
            self.groups += 1
            counts = row["selection"]
            total = sum(counts[k] for k in ("mixed_groups", "all_success_groups", "all_failure_groups"))
            self.emit("groups", self.groups, row["time"], {
                **{"selection/" + k: v for k, v in counts.items()},
                "selection/keep_rate": counts["mixed_groups"] / total})
        if row["event"] != "completed":
            return
        timings = row["timings_s"]
        values = {**row.get("metrics", {}), **{"timing/" + k: v for k, v in timings.items()}}
        for key in ("tokens_before_merge", "sequences_before_merge", "sequences_after_merge",
                    "train_tokens", "loss_tokens", "max_sequence_tokens"):
            if key in row:
                values["swe/" + key] = row[key]
        for phase in ("run_training", "step"):
            if timings.get(phase):
                for k in ("loss_tokens", "train_tokens"):
                    if k in row:
                        values[f"throughput/{phase}_{k}_per_s"] = row[k] / timings[phase]
        self.emit("updates", row["step"], row["time"], values)

    def poll(self):
        for line in self.lines("gpu.csv"):
            stamp, idx, util, mem, watts = map(str.strip, line.split(","))
            now = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
            self.start = self.start or now
            self.gpu[idx] = (float(util), float(mem), float(watts))
            if len(self.gpu) == 4:
                values = {f"gpu_{i}/{k}": v for i, sample in self.gpu.items()
                          for k, v in zip(("util_pct", "memory_MiB", "power_W"), sample)}
                values["gpu/all_idle"] = int(not any(x[0] for x in self.gpu.values()))
                self.emit("seconds", int(now - self.start), now, values)
                self.gpu.clear()
        for name in ("episodes", "batches", "infra_failures", "image_failures"):
            for line in self.lines(name + ".jsonl"):
                row = json.loads(line)
                if name == "episodes":
                    self.episode(row)
                elif name == "batches":
                    self.batch(row)
                else:
                    number = getattr(self, name, 0) + 1
                    setattr(self, name, number)
                    self.emit("seconds", int(row["time"] - (self.start or row["time"])), row["time"],
                              {"infra/" + name: number})
        for writer in self.writers.values():
            writer.flush()

    def close(self):
        for writer in self.writers.values():
            writer.close()


@contextmanager
def record_swe():
    run = Path(os.environ["SWE_RUN"])
    out = run.parent.parent / "tensorboard" / run.name / time.strftime("%Y%m%d-%H%M%S")
    (run / "engines.json").unlink(missing_ok=True)
    events = SweEvents(run, out)
    stop = threading.Event()

    def follow():
        try:
            while not stop.is_set():
                events.poll()
                try:
                    events.poll_engines()
                except Exception:
                    traceback.print_exc()
                stop.wait(5)
            events.poll()
        except Exception:
            traceback.print_exc()
        finally:
            events.close()

    print(f"TensorBoard: {out}", flush=True)
    thread = threading.Thread(target=follow, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=10)
