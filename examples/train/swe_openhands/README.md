# SWE-Gym on SkyRL 2215194

Run from the SkyRL root on this machine. All generated files, downloads and logs stay under `.swe/` except the uv-managed Python installation and normal tool caches.

1. `bash examples/train/swe_openhands/prepare.sh` prepares the two locked environments and validates the trainer configuration. Repeat to resume incomplete downloads.
2. `bash examples/train/swe_openhands/runtime.sh` starts the loopback runtime in a separate terminal. This needs a working rootless Docker installation with subordinate UID/GID mappings. An existing runtime can instead supply `SANDBOX_REMOTE_RUNTIME_API_URL` and `ALLHANDS_API_KEY` through the environment. Never commit the key.
3. `bash examples/train/swe_openhands/run.sh` uses GPUs 0–3 by default (override with `SWE_GPU_IDS`) and resumes the latest checkpoint in `.swe/runs/qwen3-8b-async-b4-e128/ckpts`. The startup check refuses occupied devices. Set a different RUN_NAME for a new experiment. CHECK_ONLY=1 validates configuration without launching Ray.

The primary series is the mean binary reward over newly completed episodes. Use `swe/episode_reward_mean` for training batches. Each record in episodes.jsonl includes completion time, number of generated tokens, turns, duration and verifier diagnostics. The trajectory log is named after the record ID. train.log includes trainer throughput, policy entropy and async staleness. The validation set is retained for offline analysis. Online evaluation is disabled.

The 32 async generation workers schedule GRPO groups of eight. EPISODES (128) limits concurrent agent processes across groups. Each turn retains the exact prompt tokens, response tokens and behavior logprobs. The bridge emits one sequence and one terminal reward per episode. GRPO trains on the masked assistant tokens. A fresh CPU subprocess isolates v0 OpenHands per episode. Startup overhead counts towards end-to-end time.

Two GPUs train the policy and two GPUs serve vLLM. Both KL paths are disabled, so no reference worker is created. Async Dual-Clip PPO uses the recorded rollout probabilities and no geometric sequence mask. The 8192-token microbatch budget is per GPU. A longer individual sequence is processed alone without truncation. The first 10 updates (out of at most 500) warm up to 1e-6. The cosine schedule then targets zero at the nominal horizon. The five-hour timer uses elapsed monotonic training time, restarts on resume and saves at the next completed update. Upstream final and forced saves remain enabled. Retention is one checkpoint. Treat the v0 numbers as external references for this modified fully async baseline.

Each update consumes four mixed-reward GRPO groups of eight episodes. The producer releases capacity immediately for a uniform group before enqueueing. It keeps scalar counts for metrics. The staleness budget is 24 updates (100 groups including current work). Completion of an episode frees its slot immediately. A group still needs all eight trajectories before the trainer can consume it. An empty patch earns zero without starting a verifier.

The CPU builder previews the first epoch with a separate seeded multi-worker loader and looks ahead by 24 tasks. Actual requests take priority over queued predictions. Up to eight different images can build concurrently. A per-task file lock and Docker cache lookup guard builds. Every group waits for image readiness before taking episode slots. Per-launch image state lives in images.XXXXXXXX. See images.log for preparation errors and gpu.csv for two-second samples of time, GPU index, utilization percent, memory MiB and watts. For throughput count generated tokens from completed episodes once per episode and report the measurement interval. Trainer token rates can include repeated context.

Before the first model response, an unexpected agent exit triggers up to four retries with exponential backoff. Retries use fresh sandbox sessions and separate logs. A failed sandbox after startup retries, a lost episode, or an unavailable verifier invalidates its whole group. Errors in model generation or data alignment still propagate.

## Batch metrics

The bridge directly assembles one row per episode before token-balanced DP partitioning. Both step-wise output and post-hoc merging are disabled. Check the observed reduction in `$SWE_RUN/batches.jsonl`. The file contains cumulative snapshots for each unique `batch_id` at preparation, policy forward completion, and batch completion or failure. Use the last line for each ID and filter for `event == "completed"` when computing throughput. A failed step can share its step number with a later retry. An abrupt process kill can leave just an intermediate snapshot.

- `sequences_before_merge` counts model calls. `sequences_after_merge` counts real episode rows before DP padding.
- `tokens_before_merge` counts original prompts and actions. `train_tokens` counts the post-merge attention mask, including context and observations, excluding padding, once per real sequence. `loss_tokens` counts the collated loss mask before any policy-dependent clipping or weighting. `max_sequence_tokens` is the longest unpadded sequence.
- `elapsed_s` measures time since the batch began waiting for groups. `timings_s` includes SkyRL's timers for buffer wait, conversion, logprobs, advantages, policy training, sync and optional checkpointing. Separate driver timers measure `policy_forward`, `policy_forward_backward` and `policy_optimizer`. These nest inside the parent timers. Do not sum parent and child durations. An absent phase has not completed or was skipped. Buffer wait can overlap rollout work for other batches.

See [algorithm changes](ALGORITHM_CHANGES.md) for terminal group filtering, reference removal and rollout accounting.

## r6 on this host

Check `systemctl --user status skyrl-swe-runtime skyrl-swe-train-r6` before
starting another job. Logs are in `.swe/runs/qwen3-8b-async-b4-e64-r6/`.
The actual start commands from the repository root are shown below. Wait
for the loopback runtime to serve requests before starting the trainer.

```bash
systemd-run --user --collect --property=WorkingDirectory=/mnt/data/lcx/SkyRL --property=RuntimeMaxSec=infinity --property=TimeoutStopSec=180 --setenv=PATH=/mnt/data/lcx4/miniforge3/envs/why_vllm2/bin:/mnt/data/lcx4/miniforge3/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/sbin:/usr/bin:/bin --unit=skyrl-swe-runtime /bin/bash examples/train/swe_openhands/runtime.sh
systemd-run --user --collect --property=WorkingDirectory=/mnt/data/lcx/SkyRL --property=RuntimeMaxSec=infinity --property=TimeoutStopSec=180 --setenv=PATH=/mnt/data/lcx4/miniforge3/envs/why_vllm2/bin:/mnt/data/lcx4/miniforge3/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/sbin:/usr/bin:/bin --unit=skyrl-swe-train-r6 --property=LimitNOFILE=65536 --setenv=RUN_NAME=qwen3-8b-async-b4-e64-r6 /bin/bash examples/train/swe_openhands/run.sh
```

## Infrastructure failures

An image has one initial attempt and three retries after 5, 15 and 45 seconds. A known remote job is polled by ID until terminal or missing. A final failure leaves a per-launch .error marker. Subsequent requests in that launch skip the task. A fresh launch allows another attempt. See image_failures.jsonl for individual attempts, infra_failures.jsonl for skipped groups and images.log for job IDs.

The fully async producer rejects the group before enqueue, releases its staleness slot, marks the UID filtered for this epoch and requests the next prompt. This requires sample_full_batch. Pending images do not take an episode semaphore slot. Active episode count is bounded by 64 and can fall below that during image waits, backpressure or epoch drain. Only complete groups enter episodes.jsonl and reward metrics. Use the per-episode time field for completion order. The token total there excludes work abandoned in invalid groups.

No patch, a non-applying patch and a valid negative report still score zero. A loop or iteration limit alone is a normal agent outcome. A verifier timeout or missing report is unscored. Environment failures and reward-based zero-variance filtering are counted separately.

## Launch options for the revised SWE adapter

- Ray starts while the builder runs in the background. SWE_PREBUILD=1 queues the full dataset for background preparation. SWE_PREBUILD=0 (default) looks ahead 24 tasks. Actual requests have priority in both modes. Cold builds can still delay individual rollouts.
- REPETITION_PENALTY sets both the SkyRL sampling field and the vLLM additional argument, default 1.0. CHECK_ONLY=1 prints the effective vLLM value. Set the same value for any paired comparison.
- A newly started driver passes SWE_EPISODE_V2=1 to its children. This selects compact empty thinking blocks for follow-up turns, fixes busy-shell interruption at patch collection, and retries verifier startup up to twice on the missing runtime ID cleanup error. Existing drivers retain their original behavior.

## TensorBoard

From the SkyRL root run `bash examples/train/swe_openhands/tensorboard.sh`. It listens on loopback port 16067. Override TB_PORT for a different port. Training automatically mirrors numeric metrics to .swe/tensorboard/<run>/<launch> every five seconds and retains console and raw JSONL logs.

Each launch reads the run history from the beginning. Use a new RUN_NAME for fresh weights. The updates view uses optimizer steps, groups tracks selection progress, and seconds tracks GPU samples and infrastructure failures. The episodes and generated_tokens views report identical unfiltered valid-group rewards on two axes. Choose Wall in TensorBoard for clock time. Rolling metrics cover the last 128 completed valid episodes in group delivery order. Generated token counts exclude abandoned invalid groups. Cumulative rollout rates use elapsed time since GPU monitoring began, including image preparation and any resume downtime. Training rates use actual unpadded attention and loss tokens divided by training or full step time. Online evaluation remains disabled.

## Offline checks against shared r13 assets

Use one Git checkout per developer. Pin the commit and set a distinct RUN_NAME
for each run. On the shared host, point SWE_SHARED_ROOT at the read-only
directory containing data, model, router and the primed uv-cache. Keep the
checkout on a writable data disk. Do not use the download-oriented prepare.sh
on a shared setup.

```bash
export SWE_SHARED_ROOT=/path/to/read-only/.swe
export SWE_GPU_IDS=4,5,6,7
bash examples/train/swe_openhands/check_shared.sh
```

This CPU-only command uses the checkout's own SkyRL and skyrl-gym, the
frozen FSDP lock, local UV build directories and linked dependency files.
It reads both Parquet splits, checks instance IDs, inspects all five model
shards, samples tensor values and exercises the Qwen3 thinking template.
It runs the existing configuration validator with one TP=2 engine and
max_num_seqs set to 16 and 32. It starts no Ray cluster, Docker or GPU job.
The validated configs and commit ID are saved under .swe/validation/.
The directory and logs are excluded from Git.

A live comparison also needs an isolated OpenHands agent environment and an
authorized Runtime. Keep Runtime credentials outside Git. Use four assigned
idle cards. The same SWE_GPU_IDS controls CUDA visibility, occupancy checks
and GPU logging. Omitting it retains the original GPU 0–3 setting. For a
host using the linked training cache, set SWE_TRAIN_CACHE to
`$PWD/.swe/locked-cache`, UV_LINK_MODE to symlink and UV_OFFLINE to 1.
Use new run names, disable resume for a fresh comparison and keep everything
except the sequence cap fixed. For a short run the following launch shape
takes three updates and saves its final state.

```bash
export SWE_TRAIN_CACHE="$PWD/.swe/locked-cache"
export UV_LINK_MODE=symlink UV_OFFLINE=1
n=16  # repeat separately with n=32 on the same initial weights
RUN_NAME="swe-cap-${n}-$(date +%Y%m%d-%H%M%S)" bash examples/train/swe_openhands/run.sh \
    trainer.resume_mode=none trainer.max_training_steps=3 \
    "generator.inference_engine.max_num_seqs=$n"
```

Compare time to the fourth mixed group and total wall time per update,
including initialization, training, weight publication and any checkpoint.
A three-step run covers only part of the ten-update warmup and cannot
establish final task quality.

## Verify one cached task

Use the isolated CPU agent environment from this checkout. The Runtime and its
private Docker daemon should already be running. Select a task from the training
split and the matching local runtime image. Use fresh output directories under
your own data disk. Keep runtime.env, logs and image receipts outside Git.

```bash
set -eu
umask 077
source .swe/runtime.env
export SKYRL_REPO="$PWD" SWE_CASE=iterative__dvc-1651
export SWE_IMAGE=docker.io/xingyaoww/runtime:oh_v0.25.0_dmwno02kc2qokomj
export SWE_RUN="$(mktemp -d "$PWD/.swe/runs/control.XXXXXXXX")"
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/.swe/legacy:$PWD" UV_CACHE_DIR="$PWD/.swe/agent-cache" \
  uv run --isolated --project .swe/agent --python 3.12 --frozen \
  python -B examples/train/swe_openhands/smoke_verifier.py
```

The two controls use independent containers. A marker-only patch forces test
execution on unchanged logic. A truly empty patch would bypass verification.
The known fix is evaluated separately. Both runs must see the expected base
commit, a parsed report and the required test outcomes.

For a one-update GPU check, set SWE_IMAGE_RECEIPT to a private JSON file with
instance_id, tag (without the docker.io/ prefix) and the trusted image_id
(including sha256:). The launcher compares it with the local Docker ID. The
normal 24-task image preview is disabled only in this mode. Use an unused run
name and the four GPU IDs allocated to you.

```bash
export SWE_SMOKE_CASE="$SWE_CASE"
export SWE_IMAGE_RECEIPT=/path/to/verified-image.json
export SWE_GPU_IDS=4,5,6,7
export RUN_NAME="single-case-$(date +%Y%m%d-%H%M%S)"
SWE_TRAIN_CACHE="$PWD/.swe/locked-cache" bash examples/train/swe_openhands/run.sh
```

This check selects one prompt from the existing data in memory and clears the
reference patch. It requests eight independent model rollouts, allows up to two
epochs to find a mixed reward group, and stops after one optimizer update.
A uniform group is still filtered. It uses constant learning rate without
warmup so a single step can move weights. A successful process exit by itself
does not establish that a mixed group trained. Check batches.jsonl for a
completed event and optimizer and weight sync times. The diagnostic run does
not measure model quality or reproduce the full r13 workload.

With SWE_TRACE_TIMES=1, turns.jsonl records per-request timestamps, token
counts and a digest of generated IDs and logprobs. Match these to episodes.jsonl
by id. Request round trips include queueing and generation. Gaps between
requests can include tool execution, serialization and agent work. The scheduled
step is the version at dispatch and cannot identify every generation's weights.
The single-case run enables this tracing automatically.

## Compare vLLM sequence limits on a bounded task panel

Prepare a UTF-8 file with one training instance ID per line. For each ID, the
same directory must contain a verified local receipt named ID.image.json in
the single-case format. All receipts are checked against Docker before Ray
starts. No image builder runs in panel mode. Never set SWE_SMOKE_CASE and
SWE_PANEL together. Supply a separate RUN_NAME and the assigned GPU set.
The sample below assumes a prepared read-only training cache.

```bash
export SWE_GPU_IDS=4,5,6,7
export SWE_PANEL="$PWD/.swe/runs/261230-multi/tasks.txt"
export SWE_TRAIN_CACHE="$PWD/.swe/locked-cache"
cap=16
export RUN_NAME="panel-$cap-$(date +%Y%m%d-%H%M%S)"
bash examples/train/swe_openhands/run.sh \
    generator.inference_engine.max_num_seqs="$cap" \
    trainer.fully_async.num_parallel_generation_workers=12 \
    trainer.epochs=2 trainer.max_training_steps=1 trainer.ckpt_interval=-1 \
    trainer.policy.optimizer_config.num_warmup_steps=0 \
    trainer.policy.optimizer_config.scheduler=constant_with_warmup
```

For a matched run, change only cap to 32 and use a fresh run name. The panel
is selected in memory before shuffling and the reference fix is blanked.
Keep four mixed groups of eight samples per step. Two epochs allow another
attempt if the first pass produces too few groups. This short timing test
disables checkpoints and uses a constant learning rate from the first step.

Check panel.json for task order and image identities. Use stages.jsonl to join
turns to attempts and groups via id and group_id even when a group is never
delivered. A terminal event means the child exited and produced a score.
Cancellation, timeout and infrastructure errors do not represent negative
rewards. Read episodes.jsonl and batches.jsonl to identify which complete
groups actually entered the loss. Compare group readiness and wall times
alongside request throughput. Changing the concurrency limit can change the
sampled outputs and completion order.

## Borrow the waiting policy pair

The optional SWE_BORROW=1 run uses the same four GPU IDs as the fixed-panel
benchmark. It requires a fresh model and two training GPUs, a primary TP2
vLLM engine with max_num_seqs=32, and a private, unused RUN_NAME.
Use the checkout's read-only asset setup, launcher and Runtime described above.
Check that only the job owns the allocated devices. The launcher refuses
occupied GPUs and the replica verifies the device pair after the primary starts.

```bash
export SWE_GPU_IDS=4,5,6,7
export SWE_TRAIN_CACHE="$PWD/.swe/locked-cache"
export SWE_PANEL="$PWD/.swe/runs/261230-multi/refill/tasks.txt"
export SWE_BORROW=1 SWE_BORROW_KV_GIB=40
export RUN_NAME="borrow-$(date +%Y%m%d-%H%M%S)"
bash examples/train/swe_openhands/run.sh \
  generator.inference_engine.max_num_seqs=32 trainer.fully_async.num_parallel_generation_workers=12 \
  trainer.epochs=2 trainer.max_training_steps=1 trainer.ckpt_interval=-1 \
  trainer.resume_mode=none trainer.hf_export_dtype=bfloat16 trainer.seed=42 \
  trainer.policy.optimizer_config.num_warmup_steps=0 trainer.policy.optimizer_config.scheduler=constant_with_warmup
```

Set SWE_BORROW=0 with a different run name for the control. Both use the same
training loss and group acceptance rules. A second TP2 service loads the same
model on the training pair while the FSDP workers initialize. It uses a private
Unix socket inside the run directory. Do not expose the development APIs on
a network interface. It is prepared in parallel with the first collection,
checks a fixed greedy response against the primary and sleeps at level 1.
Pending primary RPCs continue while it prepares. The next turn after 32
concurrent primary RPCs triggers a wake. Admission stops when the third
mixed group is received. Already issued turns finish on the same replica.
The policy cannot train until all borrowed calls have drained and the
replica has confirmed sleep. Generation input IDs, response IDs and
processed log probabilities use the original SkyRL generation client.

The second inference seed is offset by 10,000 to avoid duplicate random
streams on equal prompts. Expect trajectory lengths and accepted tasks to
vary. loan.jsonl records startup, probes, routing hashes, engine load,
draining, device memory, the optimizer barrier and publication. Each
response digest can be paired with turns.jsonl. Count all startup and
inter-epoch time separately from the native step timer.

For a two-step diagnostic set trainer.max_training_steps=2. Between steps
the primary uses the original NCCL publication. The auxiliary service
reloads a temporary BF16 snapshot exported under the private run directory,
sleeps again and must pass the next version check. The export and reload
are charged to the run. The final publication does not need a replica reload.
Do not use this experiment for resumed training.

## Sustained wall-clock scheduling experiment

Use the same 24 cached training tasks, selected in a verified SWE_PANEL, as
a systems workload. The task IDs repeat and the model evolves. Do not use
the result as a held-out success rate or a fixed-policy comparison.

Set SWE_BORROW=1, SWE_BORROW_KV_GIB=40 and SWE_UNTIL to a future ISO-8601
timestamp with UTC offset, for example 2026-12-31T10:00:00+08:00. Use a new
private run directory and set these overrides on the original run.sh.

```bash
trainer.seed=42 generator.inference_engine.max_num_seqs=32 \
trainer.fully_async.num_parallel_generation_workers=16 \
trainer.epochs=1 trainer.max_training_steps=512 trainer.ckpt_interval=1 \
trainer.resume_mode=none trainer.hf_export_dtype=bfloat16 \
trainer.policy.optimizer_config.num_warmup_steps=0 \
trainer.policy.optimizer_config.scheduler=constant_with_warmup
```

The first 24 dispatches follow the native shuffled panel. The next 255
blocks use balanced, deterministic permutations with at least 16 positions
between occurrences of the same task. A new virtual row has a distinct
index and the reference fix removed. Shared inputs are read in place.
Compare stream.json with real worker starts. A straggler can still be
running when its task recurs. Workers and issued requests are different
units. Each endpoint allows up to 32 sequences.

After one warmup update, each block of nine assigns one primary-only
control at a precomputed interior position. It omits the replica reload
and never wakes the old snapshot. The next lending window must refresh
from a full BF16 export and pass parity before admission. Count elapsed
time between successive primary publications so each observation includes
its own preparation and any overlapped work carried over from prior updates.
The sleeping server context remains resident even in a primary-only window.

The loan controller tests 16 or 32 outstanding primary turns to wake and
the third or fourth accepted mixed group to recall. Four groups of eight
are always required to train. A 16-loan Williams schedule balances position
and predecessors within four consecutive blocks of four lending updates.
Ignore intervening controls only for the purpose of choosing the loan setting.
A failed policy probe never admits work. The timed run retries once while eligible, then
continues on the primary for that window if still unmatched. Count those
windows and windows with no loan in the assigned condition.

The first successful policy publication at or after SWE_UNTIL ends the
run through the native stop path, with the regular final checkpoint.
Allow time for that update and teardown. The dataset size and 512 steps
are safety limits. Setting no SWE_UNTIL retains the short diagnostic mode.

## Independent SWE scheduling trials

Set SWE_TRIAL to static, fixed or demand, use the same SWE_PANEL and a fresh
run directory for every arm and seed, and leave SWE_UNTIL unset. Use
SWE_BORROW=0 for static and 1 for the other two arms. The independent stream
uses the same shuffle and spacing as the sustained trial. Required overrides
include 16 generation workers, one epoch, 32 slots, a fresh start, a finite
step count and bfloat16 weight export. Use identical optimizer and checkpoint
settings on all arms.

Fixed uses a threshold of 16 and returns on group four. Demand reads the
post-filter queue on publication. It skips reload with a full queue, or
with three ready groups plus a live mixed group at seven terminals. It
also recalls on group three when the fourth is buffered or near. This is
a heuristic, not an estimate of causal benefit. Consecutive holds never
relabel a snapshot. The next full refresh must catch up to the current
primary and pass the unchanged parity guard before serving.

The primary records vLLM version spans on the raw endpoint. It tags weights
while paused before resume. The independent secondary tags its own model
after loading both shards. versions.jsonl joins by session and the response
digest, and uses half-open offsets. KV reuse remains a separate setting.
trial.jsonl records queue decisions. Keep raw training artifacts private.

### Four-GPU separate controls

For a fixed-length panel run, set `SWE_TRIAL=static SWE_BORROW=0 SWE_SHARED_QUEUE=0`.
Use the continuous stream settings above. With a single TP2 engine and two policy
GPUs, vary `generator.inference_engine.max_num_seqs` across 16, 32 and 64.
For three TP1 engines, set `generator.inference_engine.num_engines=3`,
`generator.inference_engine.tensor_parallel_size=1` and
`trainer.placement.policy_num_gpus_per_node=1`. Record CPU offload separately.
These use SkyRL's separate placement and NCCL path with the shared SWE adapter,
including its reward filtering, loss and version instrumentation.

### Four-GPU time sharing and overlap

All SWE trials use one panel per seed. The generator samples eight episodes per
task. Four complete mixed-reward groups form an update. The same append-only
agent, verifier and behavior-logprob loss are used throughout. There is no loan
replica, file refresh or parity-based routing in these modes. Set
`SWE_BORROW=0 SWE_SHARED_QUEUE=0`, with the usual panel and a new run name.

| SWE_TRIAL | Trainer | GPU sharing |
| --- | --- | --- |
| static | FullyAsyncRayPPOTrainer | Separate GPUs, NCCL |
| sync | RayPPOTrainer | Synchronous groups, native dynamic sampling filter, engines asleep for training |
| partial | PartialRolloutRayPPOTrainer with a no-save SWE adapter | In-flight calls paused throughout training, KV moved to host |
| resident | FullyAsyncRayPPOTrainer | Four FSDP ranks and two live TP2 engines, MPS at 100% |
| scheduled | Same resident placement | WEAVER Green streams and post-filter group admission |

For the shared placements use `trainer.placement.colocate_all=true`, four
policy GPUs, two TP2 engines, and the native sticky least-loaded router.
SkyRL resolves its default `weight_sync_backend=nccl` to CUDA IPC on shared
devices. For sync, turn off `trainer.fully_async.enabled` and
`trainer.fully_async.sample_full_batch`, and use
`trainer.algorithm.dynamic_sampling.type=filter`. The adapter gives OpenHands
one image per group, preserves input order at the barrier, and records any
over-target groups that the upstream filter truncates. For partial, the SWE
subclass allows full-batch filtering only with epoch-end checkpoint and HF
exports disabled. Unmodified partial rollout rejects this combination by
default because inference is still active when a filtered epoch runs short.

For the resident runs additionally set `trainer.placement.resident_async=true`,
`SWE_USE_MPS=1`, the site's existing private MPS pipe and log directory, and
`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=100`. Do not reconfigure a shared MPS
server. The actor and vLLM must fit concurrently. Budget conservatively for
a full-length sequence even if the nominal token budget is smaller. Use
`trainer.policy.sequence_parallel_size=2` for the initial memory probe.
Keep both models and the optimizer resident. Pause in-flight requests only
through a successful weight publication. On transfer failure, leave the
generation side paused and fail the run. Generation-version annotations
cover decoded tokens. Preserved KV can still come from earlier versions.

The scheduled run requires `SWE_WEAVER_PACE` to reference the pinned WEAVER
`weaver_run/reference_site/rlinf_compact/pace.py` at commit
`5e6e1bd6f8e40af2f7e4dc19c973aa634b4a5129`. The checked adapter uses
Torch 2.14's keyword constructor and WEAVER's stream handshake and driver
query. On H20-3e each client must report 78 SMs. A half-second control loop
uses actual pending turns and the post-filter queue. During a deficit it can
send interior policy microbatches to a 56-SM stream. When inference is light
or ready groups accumulate, it can submit full CUDA graph replays on 48- or
24-SM streams. New groups can wait at the usual admission boundary. No
in-flight group is dropped by this controller. The first and last policy
microbatches, optimizer, publication, and eager prefill use their usual
streams. Stream widths do not certify disjoint physical SMs across processes.
Use `decisions.jsonl`, `actor-*.jsonl`, `engine-*.jsonl`, and
`residency.jsonl` to distinguish decisions from observed launches.

`SWE_AUDIT=1` is for short diagnostics. It compares the two live TP2
parameter and buffer digests after IPC. In the scheduled diagnostic, the
first input is replayed at full, full, then restricted width. Fresh gradients
are compared across the local shards before clipping. Only the last pass
reaches the optimizer. Exclude diagnostic runs from speed comparisons.

### Held-out evaluation

If `SWE_HOLDOUT` points to a verified task list with the same image-receipt
format, check the 23-task validation split against the training panel. Run
one greedy episode per task on a fixed TP2 server per task after the last
publication with the KV cache cleared. Keep the final policy fixed and
require that every response is tagged with its version. Only the grader
sees the test patch and test names. Never pass the reference solution to
the episode. The grader checks the entire output file against the
sandbox digest. Terminal scrollback can lose the beginning of long logs.

Read results in the run's `validation/` directory. Infrastructure failures
are retried separately from solved/unsolved judgments. Report unscored
tasks explicitly. Include their uncertainty in comparisons and retain
image manifests, testbed revisions and independent control outcomes outside
Git. The update wall clock ends before validation.

For scheduled runs, SWE_CONTROL defaults to both directions and admission
(`both`). Use `compute` for the same two stream controls without admission,
`gate` for admission alone, or `actor` and `engine` for one direction alone.
A gate still held at the end of training opens on the new policy step. The
update and publication path is unchanged. An individual width is a request
to a CUDA stream and does not assert GPU-wide isolation.
