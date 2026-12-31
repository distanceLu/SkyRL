#!/usr/bin/env bash
set -euo pipefail
umask 077
export LD_PRELOAD="/mnt/data/lcx4/miniforge3/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
cd "$(dirname "$0")/../../.."
# Restrict both the startup gate and utilization logging to the assigned quartet.
if [[ -n ${SWE_PANEL:-} ]]; then
    if [[ -n ${SWE_SMOKE_CASE:-} || ! -r "$SWE_PANEL" || -z ${RUN_NAME:-} || -z ${SWE_GPU_IDS:-} ]]; then
        echo 'Provide a readable SWE_PANEL, distinct RUN_NAME and assigned SWE_GPU_IDS without SWE_SMOKE_CASE' >&2
        exit 2
    fi
    export SWE_TRACE_TIMES=1
fi
gpu_ids="${SWE_GPU_IDS:-0,1,2,3}"
if [[ ! $gpu_ids =~ ^[0-9]+(,[0-9]+){3}$ ]] || [[ $(tr ',' '\n' <<< "$gpu_ids" | sort -nu | wc -l) -ne 4 ]]; then
    echo 'SWE_GPU_IDS must contain four distinct GPU indices' >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="$gpu_ids" RAY_ADDRESS=local
if [[ ${SWE_USE_MPS:-0} == 1 && ${CHECK_ONLY:-0} != 1 ]]; then
    [[ ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE:-} == 100 && -d ${CUDA_MPS_PIPE_DIRECTORY:?} ]]
    # MPS may renumber devices. Preserve the physical UUID mapping in the children.
    SWE_GPU_UUIDS=$(nvidia-smi -i "$gpu_ids" --query-gpu=uuid --format=csv,noheader | paste -sd, -)
    [[ $(tr ',' '\n' <<< "$SWE_GPU_UUIDS" | grep -Ec '^GPU-[a-fA-F0-9-]{36}$') == 4 ]]
    export SWE_GPU_UUIDS CUDA_VISIBLE_DEVICES="$SWE_GPU_UUIDS"
fi
if [[ ${CHECK_ONLY:-0} == 1 ]]; then export CUDA_VISIBLE_DEVICES=""; fi
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export PATH="/mnt/data/lcx4/miniforge3/envs/why_vllm2/bin:$PATH"
export UV_CACHE_DIR="${SWE_TRAIN_CACHE:-$PWD/.swe/uv-cache}"
export MODEL="${MODEL:-$PWD/.swe/model}" LEGACY_ROOT="$PWD/.swe/legacy"
export SWE_RUN="$PWD/.swe/runs/${RUN_NAME:-qwen3-8b-think-b4-g8-e128-tp2}"
mkdir -p "$SWE_RUN"
if [[ -z ${AGENT_PYTHON:-} ]]; then exec > >(tee -a "$SWE_RUN/train.log") 2>&1; fi
date -Is
git rev-parse HEAD
if [[ ${CHECK_ONLY:-0} != 1 ]]; then
    if [[ -z ${SANDBOX_REMOTE_RUNTIME_API_URL:-} && -s .swe/runtime.env ]]; then source .swe/runtime.env; fi
    blocked=0
    if ! nvidia-smi -i "$gpu_ids" --query-gpu=index,name,memory.used --format=csv,noheader,nounits |
        awk -F, '{print; if ($3+0 > 1024) busy=1} END{exit (busy || NR != 4)}'; then
        echo "GPUs $gpu_ids unavailable or occupied"; blocked=1
    fi
    if [[ -z ${SANDBOX_REMOTE_RUNTIME_API_URL:-} || -z ${ALLHANDS_API_KEY:-} ]]; then
        echo 'Missing OpenHands Runtime URL/key'; blocked=1
    elif ! printf 'X-API-Key: %s\n' "$ALLHANDS_API_KEY" | curl -fsS --max-time 10 -H @- "${SANDBOX_REMOTE_RUNTIME_API_URL%/}/registry_prefix" >/dev/null; then
        echo 'Runtime preflight failed'; blocked=1
    fi
    for file in "$MODEL"/{tokenizer.json,model.safetensors.index.json,model-0000{1..5}-of-00005.safetensors} .swe/data/{train,validation}.parquet; do
        if [[ ! -s $file ]]; then echo "Missing $file"; blocked=1; fi
    done
    (( blocked == 0 )) || exit 2
    if [[ -z ${AGENT_PYTHON:-} ]]; then
        # Keep uv’s isolated environment alive for the whole training run.
        export UV_CACHE_DIR=$PWD/.swe/agent-cache
        exec uv run --isolated --project .swe/agent --frozen --python 3.12 bash -c 'export AGENT_PYTHON="$(command -v python)"; exec bash examples/train/swe_openhands/run.sh "$@"' _ "$@"
    fi
fi
if [[ ${CHECK_ONLY:-0} != 1 ]]; then
    nvidia-smi -i "$gpu_ids" --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 2 >>"$SWE_RUN/gpu.csv" &
    monitor=$!
    if [[ -S .swe/run/docker.sock && -x .swe/docker-bin/docker ]]; then
        setsid "$AGENT_PYTHON" -u examples/train/swe_openhands/sandbox_gc.py --apply --parent "$$" </dev/null >>"$SWE_RUN/cleanup.log" 2>&1 &
    fi
    export EPISODES=128 BUILD_WORKERS=8
    export SWE_IMAGES=$(mktemp -d "$SWE_RUN/images.XXXXXXXX")
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    if [[ -n ${SWE_PANEL:-} ]]; then
        export DOCKER_HOST="unix://$PWD/.swe/run/docker.sock" DOCKER_CONFIG="$PWD/.swe/docker-config"
        CUDA_VISIBLE_DEVICES="" "$AGENT_PYTHON" -B examples/train/swe_openhands/panel.py
    elif [[ -n ${SWE_SMOKE_CASE:-} ]]; then
        export DOCKER_HOST="unix://$PWD/.swe/run/docker.sock" DOCKER_CONFIG="$PWD/.swe/docker-config"
        CUDA_VISIBLE_DEVICES="" "$AGENT_PYTHON" -B examples/train/swe_openhands/single_case.py
    else
        CUDA_VISIBLE_DEVICES="" uv run --isolated --project .swe/train --python 3.12 --frozen --extra fsdp examples/train/swe_openhands/preview.py >>"$SWE_RUN/images.log" 2>&1
        build_swe_images() {
            CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$LEGACY_ROOT" exec "$AGENT_PYTHON" -u examples/train/swe_openhands/images.py >>"$SWE_RUN/images.log" 2>&1
        }
        echo "Building images in the background while Ray starts. See $SWE_RUN/images.log"
        build_swe_images &
        builder=$!
        trap 'kill "$monitor" "$builder" 2>/dev/null || true' EXIT
    fi
fi
if [[ -n ${SWE_SMOKE_CASE:-} ]]; then
    export EPISODES=8 SWE_TRACE_TIMES=1
    set -- "$@" trainer.train_batch_size=1 trainer.policy_mini_batch_size=1 \
        trainer.fully_async.num_parallel_generation_workers=1 trainer.epochs=2 trainer.max_training_steps=1 \
        trainer.policy.optimizer_config.num_warmup_steps=0 trainer.policy.optimizer_config.scheduler=constant_with_warmup
fi
penalty=${REPETITION_PENALTY:-1.0}
echo "SWE context=append_only repetition_penalty=$penalty prebuild=${SWE_PREBUILD:-0}"
export SKYRL_PYTHONPATH_EXPORT=1
export SWE_SHARED_QUEUE="${SWE_SHARED_QUEUE:-0}"
echo "SWE_SHARED_QUEUE=$SWE_SHARED_QUEUE (0=SkyRL router, 1=experimental shared queue)"
export PYTHONPATH="$PWD/.swe/router:$PWD"
uv run --isolated --project .swe/train --python 3.12 --frozen --extra fsdp -m examples.train.swe_openhands.main \
  "data.train_data=['$PWD/.swe/data/train.parquet']" "data.val_data=['$PWD/.swe/data/validation.parquet']" \
  trainer.fully_async.enabled=true trainer.fully_async.sample_full_batch=true trainer.algorithm.zero_variance_filter=true trainer.fully_async.max_staleness_steps=24 \
  trainer.fully_async.num_parallel_generation_workers=32 trainer.placement.colocate_all=false \
  trainer.placement.policy_num_gpus_per_node=2 trainer.placement.ref_num_gpus_per_node=0 trainer.placement.colocate_policy_ref=false \
  trainer.placement.critic_num_gpus_per_node=2 trainer.strategy=fsdp trainer.policy.model.path="$MODEL" \
  trainer.algorithm.advantage_estimator=grpo trainer.algorithm.policy_loss_type=swe_rollout_dual_clip \
  trainer.algorithm.eps_clip_low=0.2 trainer.algorithm.eps_clip_high=0.2 \
  trainer.algorithm.clip_ratio_c=3.0 trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.use_kl_loss=false trainer.algorithm.use_kl_in_reward=false trainer.algorithm.kl_loss_coef=0.0 \
  trainer.algorithm.use_entropy_loss=true trainer.algorithm.entropy_loss_coef=0.0 \
  trainer.policy.optimizer_config.lr=1e-6 trainer.policy.optimizer_config.scheduler=cosine \
  trainer.policy.optimizer_config.num_warmup_steps=10 trainer.policy.optimizer_config.offload_after_step=false \
  trainer.policy.fsdp_config.cpu_offload=false \
  trainer.gradient_checkpointing=true trainer.flash_attn=true trainer.remove_microbatch_padding=true trainer.balance_dp_tokens=true \
  trainer.max_tokens_per_microbatch=8192 trainer.train_batch_size=4 trainer.policy_mini_batch_size=4 \
  trainer.epochs=100 trainer.max_training_steps=500 trainer.update_epochs_per_batch=1 trainer.max_prompt_length=28672 \
  trainer.eval_before_train=false trainer.eval_interval=-1 trainer.logger=console trainer.enable_ray_gpu_monitor=false \
  trainer.ckpt_path="$SWE_RUN/ckpts" trainer.ckpt_interval=1 trainer.hf_save_interval=-1 \
  trainer.max_ckpts_to_keep=1 trainer.resume_mode=latest trainer.run_name="$(basename "$SWE_RUN")" \
  generator.inference_engine.backend=vllm generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.max_num_seqs=16 generator.inference_engine.enable_ray_prometheus_stats=false \
  'generator.inference_engine.router_init_kwargs={"policy":"round_robin"}' \
  generator.inference_engine.num_engines=1 generator.inference_engine.tensor_parallel_size=2 'generator.inference_engine.engine_init_kwargs={"max_model_len":32768}' \
  generator.inference_engine.weight_sync_backend=nccl generator.inference_engine.gpu_memory_utilization=0.8 \
  generator.n_samples_per_prompt=8 'generator.chat_template_kwargs={"enable_thinking":true}' generator.batched=false generator.max_turns=25 \
  generator.max_input_length=28672 generator.step_wise_trajectories=false generator.merge_stepwise_output=false \
  generator.sampling_params.max_generate_length=4096 generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 generator.sampling_params.top_k=-1 \
  "generator.sampling_params.repetition_penalty=$penalty" "generator.sampling_params.additional_kwargs={\"repetition_penalty\":$penalty}" generator.sampling_params.logprobs=1 \
  environment.env_class=swegym "$@"
