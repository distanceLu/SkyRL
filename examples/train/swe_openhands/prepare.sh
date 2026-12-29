#!/usr/bin/env bash
# From an unmodified SkyRL 2215194 checkout on this host.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
if [[ -L .swe/model || -L .swe/data || -L .swe/router ]]; then
    echo "Shared assets detected. Use check_shared.sh to validate the read-only setup." >&2
    exit 2
fi
export PATH="/mnt/data/lcx4/miniforge3/envs/why_vllm2/bin:$PATH"
export UV_CACHE_DIR=$PWD/.swe/uv-cache UV_HTTP_TIMEOUT=600
export LD_PRELOAD="/mnt/data/lcx4/miniforge3/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
mkdir -p .swe/{legacy/SkyRL-OpenHands,agent,train,data,router,docker-bin}
grep -qxF '/.swe/' .git/info/exclude || echo '/.swe/' >> .git/info/exclude
archive() {
    curl -fsSL --retry 3 "$1" | tar -xz --strip-components=1 -C "$2"
}
old=a0d50c482436af7fac8caffa4533616a78431d66
oh=6f3ba323d8ad7d17891c1d171abc9eaf8baae252
data=25f0e2f3b982d8dd0c1e59979341e5297e5aee31
[[ -f .swe/legacy/uv.lock ]] || archive "https://codeload.github.com/skyrl-project/SkyRL/tar.gz/$old" .swe/legacy
[[ -f .swe/legacy/SkyRL-OpenHands/pyproject.toml ]] || archive "https://codeload.github.com/NovaSky-AI/SkyRL-OpenHands/tar.gz/$oh" .swe/legacy/SkyRL-OpenHands
for split in train validation; do
    [[ -s .swe/data/$split.parquet ]] || curl -fsSL --retry 3 "https://huggingface.co/datasets/NovaSky-AI/SkyRL-v0-293-data/resolve/$data/$split.parquet" -o .swe/data/$split.parquet
done
if [[ ! -x .swe/docker-bin/dockerd-rootless.sh ]]; then
    for name in docker docker-rootless-extras; do
        archive "https://download.docker.com/linux/static/stable/x86_64/$name-28.5.2.tgz" .swe/docker-bin
    done
fi
export DOCKER_CONFIG="$PWD/.swe/docker-config"
mkdir -p "$DOCKER_CONFIG/cli-plugins"
plugin="$DOCKER_CONFIG/cli-plugins/docker-buildx"
if [[ ! -x $plugin ]]; then
    curl -fsSL --retry 3 https://github.com/docker/buildx/releases/download/v0.28.0/buildx-v0.28.0.linux-amd64 -o "$plugin"
    echo "696bc104bac3bb708eff1af3f8bbc09fda0fd88f5757c1f9b404a35117889224  $plugin" | sha256sum -c
    chmod +x "$plugin"
fi
# The upstream wheel has a manylinux_2_35 tag. Check its ABI on this glibc 2.32 host.
if [[ ! -s .swe/router.zip ]]; then
    curl -fsSL --retry 3 https://github.com/SumanthRH/router/releases/download/0.1.14.post1/vllm_router-0.1.14.post1-cp38-abi3-manylinux_2_35_x86_64.whl -o .swe/router.zip
fi
digest=$(sha256sum .swe/router.zip | cut -d' ' -f1)
grep -q "sha256:$digest" uv.lock
unzip -oq .swe/router.zip -d .swe/router
cp pyproject.toml README.md .swe/train/
for d in skyrl skyrl-gym skyrl-agent skyrl-train skyrl-tx; do ln -sfn "../../$d" .swe/train/$d; done
sed '/^    { name = "vllm-router",/d' uv.lock >.swe/train/uv.lock
# Keep v0's CPU harness and verifier. Exclude its SGLang/vLLM training stack.
(
    cd .swe/agent
    for d in SkyRL-OpenHands verl; do ln -sfn ../legacy/$d "$d"; done
    cp ../legacy/{pyproject.toml,README.md,setup.py} .
    awk '/^name = "verl"/{root=1} root && /^\]/{root=0}
        root && /    \{ name =/ && !/"(accelerate|datasets|dill|hydra-core|numpy|openhands-ai|pandas|pyarrow|ray|swegym|tensordict|transformers|whatthepatch)"/ {next} 1' ../legacy/uv.lock > uv.lock
)
uv run --isolated --no-project --python 3.12 --with pyarrow --with huggingface_hub hf download Qwen/Qwen3-8B \
    --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir .swe/model --max-workers 3
(
    export UV_CACHE_DIR=$PWD/.swe/agent-cache
    cd .swe/agent
    uv run --isolated --frozen --python 3.12 python -c 'from verl.workers.agentic.codeact import CodeActAgentGroup'
)
CHECK_ONLY=1 bash examples/train/swe_openhands/run.sh
