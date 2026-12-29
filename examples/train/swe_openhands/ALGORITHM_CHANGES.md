# SWE-Gym algorithm changes, 2026-12-15

Baseline for this note is the fully asynchronous SkyRL SWE-Gym run
`qwen3-8b-async-b4-e64-r2` at SkyRL 221519405. The following choices affect
the learning objective or the distribution of updates and should be reported separately.

## Reference regularization

The previous run used a frozen reference model with KL loss coefficient 0.001.
The new recipe turns off both KL loss and KL reward shaping and allocates no
reference workers. The terminal verifier still gives binary rewards.
The policy uses rollout_is with the same geometric sequence mask [0.99, 1.01].
The trainer still computes pre-update policy log probabilities for that mask.
The sampling policy may be older than this pre-update policy.

## GRPO group selection

Enable trainer.fully_async.sample_full_batch and trainer.algorithm.zero_variance_filter.
For each completed group of eight episodes from one prompt, keep the whole group
if 1–7 episodes succeeded. Skip groups with zero or eight successes before
training input construction. Only terminal rows determine success. Intermediate
rows have zero reward even for successful episodes. SkyRL returns skipped capacity
to the producer and consumes the UID. The next available groups fill the batch
until four mixed groups are ready. At epoch exhaustion an incomplete batch is
discarded. This can reduce total optimizer steps. The 365-step warmup and cosine
schedule have not been retuned. The nominal 7300 steps are an upper bound.

## Accounting

Each group_decision in batches.jsonl contains the group's UID, successes and keep
decision. The selection object is cumulative within batch_id. Use its final snapshot
once per batch_id, including epoch_exhausted or failed attempts. generated_tokens
and episodes include skipped groups. discarded_tokens also includes the unused
partial batch on exhaustion. For the complete rollout population including
unconsumed buffered episodes, use episodes.jsonl. Use that population for reward
curves, generated tokens and wall-clock comparisons. Kept-only reward is selected
by construction. Filtering saves trainer work but still incurs rollout cost.

The earlier run completed 19 groups, 17 with zero successes and two with 6/8
and 4/8 successes. This retrospective count does not measure the speed of the new run.

## Execution changes

The merged sequence representation and DP token balancing remain enabled.
The per-GPU microbatch token budget decreases from 32768 to 8192. A single
over-budget sequence still runs alone. The context limit, episode concurrency,
group size, verifier and sampling settings are unchanged.

### Execution follow-up on 2026-12-15

- r4 enabled non-reentrant gradient checkpointing after r3 exhausted memory
  in the policy MLP. The model still receives up to 31232 prompt tokens
  (the OpenHands guard stops at equality) and generates at most 1536
  tokens per call, for at most 25 agent iterations. The training row
  limit is 32768. Repeated histories contribute repeatedly to train_tokens.
- r4 finished one optimizer step at learning rate zero and synchronized weights.
  Its 37 sampled groups contained four mixed groups, 32 training episodes,
  337 rows before and after exact prefix merging, 4702589 attention tokens
  and 20055 loss tokens. No checkpoint was saved before a remote image
  polling timeout interrupted batch two.
- r5 starts from the initial weights. Image preparation keeps remote job IDs
  under .swe/runs/.image-jobs. If the OpenHands client reaches 30 minutes,
  the driver polls the same job for up to another two hours. Image requests
  have a four-hour limit including queue time. A real build failure still
  raises an error. These changes leave rewards and training selection unchanged.

### r6 single-sequence rollout and process lifetime

The previous SWE adapter re-rendered history after every action and enabled
step-wise output. An exact token prefix was required to merge turns. In r4
none of the 337 turn rows merged. In r6 both step_wise_trajectories and
merge_stepwise_output are false. The bridge emits one episode per row.

The initial prompt still uses the Qwen3 non-thinking template. For later
turns we preserve the exact input and sampled action IDs, then append new
non-assistant messages from the OpenHands CodeAct history and the generation
header. The action parser and tool execution still use the decoded output.
This changes the context seen on subsequent turns compared with re-rendering
previous tool calls. The adapter assumes Qwen3 ChatML, the NoOp condenser
and chronological message history. Other templates and any history rewriting
require separate validation. The sampled IDs and their rollout logprobs are
paired in order. Environment tokens and synthetic boundaries carry zero
loss and placeholder logprobs. A mismatching prefix or batch row count
raises an error. One scalar terminal reward supplies GRPO for each episode.
For before/after measurements, original turn counts and total turn lengths
are recorded before the generator returns the episode rows.

Both runtime and training now use independent transient user systemd units
with RuntimeMaxSec=infinity. They outlive the launching terminal while the
user manager runs. This does not guarantee survival across reboot or final
logout. No system-wide settings were changed. The 100-epoch training
schedule and five-hour checkpoint timer are unchanged.

## Unscorable SWE groups

Exclude groups with infrastructure failures before reward statistics and GRPO selection. Drop all eight siblings to retain group size and avoid copying samples. Draw a different prompt from the epoch. This may change task coverage if difficult environments fail more often. Report skipped tasks and groups alongside raw reward. Training hyperparameters are unchanged.

## Follow-up turn template experiment

The first Qwen3 prompt stays unchanged. On later model calls, the empty thinking block uses adjacent opening and closing tags, followed by two newlines. Only the newly appended generation header changes. No previous token is re-encoded. This differs from both v0 full-history rendering and the r6-r8 append-only template. The exact response IDs, sampled log probabilities, one-row representation and loss mask are preserved. Use the same generation header in a paired AcceRL run.

CPU BF16 teacher forcing on conan-io__conan-15699 with fixed synthetic observations measured the probability of a fourth identical complete tool call after three repeats. For ls, find and grep the previous template gave 0.596314, 0.037282 and 0.775066. Compact follow-ups gave 0.413359, 0.026213 and 0.509492. These are selected diagnostic cases. No overall task reward or throughput improvement has yet been established. Repetition penalty stays at 1.0 by default.

## 2026-12-16 · r10 OpenHands shell transport correction

New episode processes launched after the timestamp in r10/bash-fix.log
quote a literal escaped semicolon terminating find -exec at the remote
transport boundary. OpenHands v0.25 otherwise doubles its backslash and
can break pipelines. The sampled action, loss mask and reward rule are
unchanged. The episode log marker SWE_FIND_TERMINATOR_FIXED records each
application. Existing workers keep their previous behavior until exit.
Separate the two intervals when comparing harness results.

## 2026-12-16 · r11 async PPO and schedule

The first two complete r10 epochs produced 4 and 6 updates. Use 500 updates
as a conservative cosine horizon over 100 epochs. The third epoch produced
7 updates. SkyRL stops at the earlier of epoch 100 and update 500. Warm up
for 10 updates to 1e-6. Start with a fresh run name to avoid restoring the
previous optimizer and scheduler.

Keep GRPO, 4 mixed groups of 8, one optimizer step per batch, no cross-epoch
carry, and 2 inference plus 2 FSDP devices. The SWE-only registered loss calls
SkyRL's dual_clip with v0's epsilon 0.2, negative-advantage cap 3 and token
mean. The denominator is the recorded behavior probability per token, as
required for a rollout-anchored asynchronous comparison. v0 recomputed the
old log probabilities with its synchronized trainer. Remove the r10 geometric
sequence mask and skip the unused pre-update policy forward. Reference KL
remains disabled. Report this distinction in comparisons with v0.

## SWE producer-side selection, 128 episodes

Run 32 group workers with eight samples per prompt and a shared limit of
128 concurrent episodes. Max staleness 12 admits up to 52 outstanding
groups including the current update. For SWE full-batch filtering only,
a uniform group transitions directly from running to filtered, releasing
its slot before the next prompt. A failed sandbox remains a rejection.
Only mixed groups enter the training queue. Incomplete epoch tails are
still discarded. Accepted groups can arrive in a different order from r10.

The per-episode log, selection totals, pass@8 and headline reward include
all scorable groups. Scalar decisions are attributed in completion order
when the trainer drains each batch. The training-side generation length
and timing distributions now describe retained groups. Use episodes.jsonl
for all groups. No discarded token buffers are retained for metrics.

## Optional SWE request scheduling (disabled by default)

With SWE_SHARED_QUEUE=1 the SWE driver admits 32 concurrent generation calls across two local engines,
16 each. Each turn takes the least busy available endpoint, rotating on ties.
The shared queue bypasses power_of_two for SWE generation only. Weight sync
and pause/resume still use the original SkyRL client. Leave SWE_SHARED_QUEUE=0 (default)
to reproduce r12 routing. Per-engine prefix reuse can decrease. There is no
change to group membership, capacity accounting, epoch boundaries or stale
data handling. This is a local scheduling experiment.

## After r12 — 16 samples per prompt

The next default run collects 16 episodes per prompt and keeps four mixed
groups per optimizer step (64 episodes). The 128 concurrent episode limit
is unchanged. This changes sampling cost and gradient batch size. The separate
Thinking probe does not switch the training template to Thinking.

## Thinking with one TP=2 engine (supersedes the 16-sample default)

The launcher now samples eight episodes per prompt, four mixed groups per update,
with one two-GPU inference engine and two training GPUs. Each model call has
4096 output tokens reserved in a 32768-token context. CodeAct stops before a
call when the prompt reaches 28672 tokens. The full sampled reasoning remains
in the append-only model history and policy loss. Only the answer after the
reasoning block is sent to the tool parser. This differs from the short probe,
which re-rendered history without prior reasoning and allowed 3072 output tokens.
Rewards remain binary, with no length penalty.
