#!/usr/bin/env bash
# Run the upstream runtime on loopback. Credentials are not sent to the agent containers.
set -euo pipefail
export LD_PRELOAD="/mnt/data/lcx4/miniforge3/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
umask 077
cd "$(dirname "$0")/../../.."
export PATH="$PWD/.swe/docker-bin:/mnt/data/lcx4/miniforge3/envs/why_vllm2/bin:$PATH"
export XDG_RUNTIME_DIR="$PWD/.swe/run"
export DOCKER_CONFIG="$PWD/.swe/docker-config"
mkdir -p "$XDG_RUNTIME_DIR"
if [[ -z ${DOCKER_HOST:-} ]]; then
    export DOCKER_HOST=unix://$XDG_RUNTIME_DIR/docker.sock
    if ! docker info >/dev/null 2>&1; then
        DOCKERD_ROOTLESS_ROOTLESSKIT_NET=vpnkit dockerd-rootless.sh --host="$DOCKER_HOST" \
            --ip=127.0.0.1 --data-root="$PWD/.swe/docker-data" >.swe/docker.log 2>&1 &
        daemon=$!
        trap 'kill "$daemon" 2>/dev/null || true' EXIT
        for i in {1..60}; do
            if ! kill -0 "$daemon" 2>/dev/null; then tail -5 .swe/docker.log; exit 1; fi
            if docker info >/dev/null 2>&1; then break; fi
            sleep 1
        done
    fi
fi
docker info >/dev/null
if [[ ! -s .swe/runtime.env ]]; then
    printf 'export ALLHANDS_API_KEY=%s\nexport SANDBOX_REMOTE_RUNTIME_API_URL=http://127.0.0.1:30417\n' \
        "$(openssl rand -hex 32)" > .swe/runtime.env
fi
source .swe/runtime.env
export OPENHANDS_API_KEY=$ALLHANDS_API_KEY PUBLIC_HOST=127.0.0.1 PORT=30417
# Avoid the host ephemeral client port range (32768-60999).
export EXECUTION_SERVER_PORT_RANGE="[17000,19999]" VSCODE_PORT_RANGE="[20000,22999]"
export APP_PORT_RANGE_1="[23000,25999]" APP_PORT_RANGE_2="[26000,28999]"
export UV_CACHE_DIR=$PWD/.swe/agent-cache
cd .swe/agent
uv run --isolated --frozen --python 3.12 uvicorn openhands.runtime.remote_runtime_server.main:app \
    --host 127.0.0.1 --port 30417 > ../runtime.log 2>&1
