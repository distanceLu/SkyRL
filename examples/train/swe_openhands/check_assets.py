"""Inspect local SWE-Gym splits and Qwen3 shard metadata without loading the full model."""

import hashlib
import json
import os
import struct
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer


def splits(root):
    """Read both splits and fail on duplicate or overlapping instance IDs."""
    seen = set()
    summary = {}
    for split, expected in (("train", 293), ("validation", 23)):
        path = root / "data" / f"{split}.parquet"
        rows = pq.read_table(path, columns=["instance"]).column("instance").to_pylist()
        ids = {r["instance_id"] for r in rows}
        if len(ids) != expected or len(rows) != expected or not all(ids) or ids & seen:
            raise ValueError(f"Unexpected or overlapping SWE-Gym split: {split}")
        seen.update(ids)
        summary[split] = dict(
            instances=len(ids),
            repos=len({r["repo"] for r in rows}),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    return summary


def model_info(model):
    """Validate all offsets and shapes, and sample the first and last tensor per file."""
    index = json.loads((model / "model.safetensors.index.json").read_bytes())
    weights = index["weight_map"]
    names = sorted(set(weights.values()))
    total = 0
    for name in names:
        path = model / name
        if path.resolve().parent != model.resolve():
            raise ValueError("Unexpected model shard directory")
        with path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            if header_len > 100_000_000:
                raise ValueError("Unexpected shard header length")
            header = json.loads(f.read(header_len))
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            keys = sorted(k for k, v in weights.items() if v == name)
            size = max(header[k]["data_offsets"][1] for k in keys)
            if set(keys) != set(reader.keys()) or size + 8 + header_len != path.stat().st_size:
                raise ValueError(f"Incorrect index or size for {name}")
            if any(reader.get_slice(k).get_shape() != header[k]["shape"] for k in keys):
                raise ValueError(f"Incorrect tensor shape in {name}")
            for key in (keys[0], keys[-1]):
                if not torch.isfinite(reader.get_slice(key)[:1].float()).all():
                    raise ValueError(f"Nonfinite weights in {name}")
            total += size
    if len(names) != 5 or total != index["metadata"]["total_size"]:
        raise ValueError("Unexpected Qwen3 shard count or size")
    cfg = AutoConfig.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    chat = tok.apply_chat_template(
        [{"role": "user", "content": "Inspect the codebase."}],
        add_generation_prompt=True,
        enable_thinking=True,
        tokenize=True,
        return_dict=False,
    )
    if not chat or cfg.model_type != "qwen3":
        raise ValueError("Check the shared Qwen3 model and tokenizer")
    return dict(type=cfg.model_type, shards=len(names), tensors=len(weights), weight_bytes=total, chat_tokens=len(chat))


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run the CPU check with CUDA_VISIBLE_DEVICES empty")
    root = Path(".swe")
    result = splits(root)
    result["model"] = model_info(root / "model")
    result["cuda_initialized"] = torch.cuda.is_initialized()
    if result["cuda_initialized"]:
        raise RuntimeError("CPU check initialized CUDA")
    print(json.dumps(result, indent=2))
