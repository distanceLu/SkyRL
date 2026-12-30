"""Bounded wall-clock experiment with a continuous supply of real task groups.

Each virtual row has a distinct dataset index. Only the original training
instances are reused, with their reference fixes removed. No labels, sampler
outputs or prompts are written into the local task schedule.
"""

import datetime
import json
import random


def cutoff(text):
    if not text:
        return None
    stamp = datetime.datetime.fromisoformat(text)
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("A wall-clock stop requires a date, time and explicit UTC offset")
    return stamp.timestamp()


def end_after(config, step, stop, now):
    """Let the native loop finish, publish and save the first step past the stop."""
    if stop is None or now < stop:
        return False
    config.max_training_steps = step
    return True


def regime(step):
    """Counterbalance trigger occupancy (16/32) and release group (3/4)."""
    if step < 1:
        raise ValueError("Expected a one-based policy step")
    choices = ((32, 3), (16, 3), (16, 4), (32, 4))
    # Williams balanced crossover, four blocks of four updates.
    i = (step - 1) % 16
    return choices[((0, 1, 3, 2)[i % 4] + i // 4) % 4]


def make_stream(ids, cycles, seed, spacing):
    if not 1 <= spacing <= len(ids) or len(ids) != len(set(ids)) or cycles < 1:
        raise ValueError("Task names must be unique and support the requested spacing")
    rng = random.Random(seed)
    order = list(ids)
    last = {uid: i for i, uid in enumerate(order)}
    for _ in range(cycles - 1):
        remaining = list(ids)
        while remaining:
            nxt = rng.choice([u for u in remaining if len(order) - last[u] >= spacing])
            last[nxt] = len(order)
            order.append(nxt)
            remaining.remove(nxt)
    return order


def arrange(rows, order, positions):
    if len(order) != len(positions) or set(positions) != set(range(len(order))):
        raise ValueError("Need a permutation of the virtual training indices")
    out = [None] * len(order)
    for uid, i in zip(order, positions, strict=True):
        # PromptDataset.__getitem__ pops fields, so every slot needs its own row.
        out[i] = dict(rows[uid])
        out[i]["instance"] = dict(rows[uid]["instance"], patch="")
    return out


def expand(dataset, run, seed, workers, cycles=256):
    """Invert the first epoch permutation once. The native sampler and loss are unchanged."""
    import torch

    def indices(n):
        # The pinned multiprocess StatefulDataLoader constructs an eager
        # sampler, consumes a base seed and resets the sampler before use.
        # Cross-check this sequence against the real loader in the tests.
        generator = torch.Generator().manual_seed(seed)
        torch.randperm(n, generator=generator)
        torch.empty((), dtype=torch.int64).random_(generator=generator)
        return torch.randperm(n, generator=generator).tolist()

    rows = {x["instance"]["instance_id"]: x for x in dataset.dataframe}
    if len(rows) != len(dataset.dataframe) or not rows:
        raise ValueError("A validated, unique panel must precede expansion")
    ids = list(rows)
    first = [ids[j] for j in indices(len(ids))]
    order = make_stream(first, cycles, seed, workers)
    dataset.dataframe = arrange(rows, order, indices(len(order)))
    with (run / "stream.json").open("x") as w:
        json.dump(
            dict(
                seed=seed,
                workers=workers,
                cycles=cycles,
                uids=[r["instance"]["instance_id"] for r in dataset.dataframe],
                dispatch=order,
            ),
            w,
        )
    return dataset


def window(step, seed):
    """One warmup, then one primary-only control per eight lending updates.

    Each block of nine contains two observations per lending condition.
    Move the primary-only control through the seven interior positions in
    an order fixed by seed, independent of runtime, results or queue size.
    """
    if step < 1:
        raise ValueError("Expected a one-based step")
    if step == 1:
        return 32, 3
    block, offset = divmod(step - 2, 9)
    cycle, within = divmod(block, 7)
    control = random.Random(seed + cycle).sample(range(1, 8), 7)[within]
    if offset == control:
        return 0, 0
    return regime(1 + block * 8 + offset - int(offset > control))
