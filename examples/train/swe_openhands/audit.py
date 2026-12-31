"""Replay one real FSDP batch before clipping. No change to optimizer or scheduler count."""

import math

import torch


def gradients(model):
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            raise RuntimeError(f"Missing gradient for {name}")
        data = parameter.grad.detach()
        if hasattr(data, "to_local"):
            data = data.to_local()
        yield name, data


def score(model, reference):
    """Compare every element of the rank's pre-clip shard to the same actor at full width."""
    total = changed = 0
    maximum = delta_sq = ref_sq = 0.0
    seen = set()
    for name, data in gradients(model):
        prev = reference[name]
        if prev.shape != data.shape or data.dtype != prev.dtype:
            raise RuntimeError("Gradient shape or precision changed")
        current = data.cpu().reshape(-1)
        prev = prev.reshape(-1)
        total += prev.numel()
        seen.add(name)
        for left, right in zip(prev.split(1 << 21), current.split(1 << 21), strict=True):
            if not left.numel():
                continue
            diff = right.float() - left.float()
            changed += int(diff.count_nonzero())
            maximum = max(maximum, float(diff.abs().max()))
            delta_sq += float(diff.square().sum(dtype=torch.float64))
            ref_sq += float(left.float().square().sum(dtype=torch.float64))
    if not total or seen != set(reference) or not math.isfinite(delta_sq + ref_sq) or ref_sq <= 0:
        raise RuntimeError("Incomplete or nonfinite gradient comparison")
    return dict(
        values=total,
        tensors=len(seen),
        max_abs=maximum,
        changed=changed,
        delta_sq=delta_sq,
        ref_sq=ref_sq,
        relative_l2=math.sqrt(delta_sq / ref_sq),
    )


def repeat_backward(model, optimizer, run, device):
    """Keep only the last gradient. The second full-width pass measures replay noise."""
    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device) if device is not None else None
    run("base")
    ref = {name: g.to("cpu", copy=True) for name, g in gradients(model)}
    checks = {}
    for phase in ("repeat", "green"):
        optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng)
        if device is not None:
            torch.cuda.set_rng_state(gpu_rng, device)
            torch.cuda.empty_cache()
        result = run(phase)
        checks[phase] = score(model, ref)
    return result, checks
