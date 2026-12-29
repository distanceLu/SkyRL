#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export LD_PRELOAD="/mnt/data/lcx4/miniforge3/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export PATH="/mnt/data/lcx4/miniforge3/envs/why_vllm2/bin:$PATH"
export UV_CACHE_DIR="$PWD/.swe/uv-cache" CUDA_VISIBLE_DEVICES=""
mkdir -p .swe/tensorboard
exec uv run --isolated --offline --project .swe/train --python 3.12 --frozen --extra fsdp tensorboard \
  --logdir "$PWD/.swe/tensorboard" --host 127.0.0.1 --port "${TB_PORT:-16067}" --reload_interval 5
