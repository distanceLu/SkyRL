#!/usr/bin/env bash
# CPU-only checks for the two TP=2 settings on a host with a read-only r13 cache.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
shared=$(realpath -e "${SWE_SHARED_ROOT:?Set SWE_SHARED_ROOT to the shared .swe directory}")
if [[ -L .swe || "$shared" == "$PWD/.swe" ]]; then
    echo 'Use an independent checkout with a private .swe output directory' >&2
    exit 2
fi
for path in data model router uv-cache/archive-v0; do
    test -r "$shared/$path" && test -x "$shared/$path" || { echo "Unreadable $path" >&2; exit 2; }
done
mkdir -p .swe/{train,validation,tmp,local-cache/home,locked-cache/{archive-v0,sdists-v9}}
link() {
    if [[ ! -e "$2" && ! -L "$2" ]]; then ln -s "$1" "$2"; fi
    [[ "$(realpath -e "$2")" == "$(realpath -e "$1")" ]] || { echo "Unexpected target $2" >&2; exit 2; }
}
for d in model data router; do link "$shared/$d" ".swe/$d"; done
for d in pyproject.toml README.md skyrl skyrl-gym skyrl-agent; do
    link "$PWD/$d" ".swe/train/$d"
done
# Match prepare.sh's separately packaged router on this host.
sed '/^    { name = "vllm-router",/d' uv.lock > .swe/validation/train.lock
if [[ ! -e .swe/train/uv.lock ]]; then
    test ! -L .swe/train/uv.lock
    cp .swe/validation/train.lock .swe/train/uv.lock
fi
cmp .swe/validation/train.lock .swe/train/uv.lock
export CUDA_VISIBLE_DEVICES="" CHECK_ONLY=1 RAY_ADDRESS=local
export PATH="/mnt/data/lcx4/miniforge3/envs/why_vllm2/bin:$PATH"
export UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=symlink
export SWE_TRAIN_CACHE="$PWD/.swe/locked-cache" UV_CACHE_DIR="$PWD/.swe/locked-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.swe/local-cache" HF_HOME="$PWD/.swe/local-cache/hf"
export TMPDIR="$PWD/.swe/tmp" HOME="$PWD/.swe/local-cache/home"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export MODEL="$PWD/.swe/model" LD_PRELOAD="/mnt/data/lcx4/miniforge3/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
# UV needs private directories for builds and wheel installation. Only link
# dependency files. Never use editable installs of another SkyRL checkout.
for d in simple-v21 wheels-v6 sdists-v9/pypi; do link "$shared/uv-cache/$d" "$UV_CACHE_DIR/$d"; done
for d in "$shared"/uv-cache/archive-v0/*; do
    if compgen -G "$d/skyrl*.dist-info" >/dev/null; then continue; fi
    if [[ ! -d "$UV_CACHE_DIR/archive-v0/${d##*/}" ]]; then
        cp --recursive --symbolic-link "$d" "$UV_CACHE_DIR/archive-v0/"
    fi
done
export PYTHONPATH="$PWD/.swe/router:$PWD:$PWD/skyrl-gym"
out=$(mktemp -d "$PWD/.swe/validation/cpu.XXXXXXXX")
echo "Local check logs: $out"
git rev-parse HEAD > "$out/commit"
uv run --isolated --project .swe/train --frozen --python 3.12 --extra fsdp \
    python -B examples/train/swe_openhands/check_assets.py > "$out/assets.json" 2> "$out/assets.log"
cat "$out/assets.json"
for n in 16 32; do
    RUN_NAME="check-${out##*/}-$n" bash examples/train/swe_openhands/run.sh \
        "generator.inference_engine.max_num_seqs=$n" > "$out/check-$n.log" 2>&1
    grep -F 'Inference engines 1 TP 2 context 32768' "$out/check-$n.log"
    grep -F "Router round_robin max_num_seqs $n " "$out/check-$n.log"
    grep -F 'SkyRL config validated' "$out/check-$n.log"
done
