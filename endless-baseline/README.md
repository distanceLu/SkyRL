# SkyRL baseline on Endless Terminals

Use this branch as the `SkyRL/` checkout in the prepared Endless workspace. Copy `SkyRL/endless-baseline/baseline/` to the workspace root so the launcher can find its sibling checkouts and runtime inputs. The launcher expects the task checkout in `endless-terminals/`, public task sources in `public-tasks/`, the Python environment in `.venv/`, and frozen benchmark inputs in `data/`. This branch starts from SkyRL tag `skyrl_train-v0.4.0`. The task revisions are Endless Terminals `cb0ae750acfc83dc8a6e88f003d7fd90e0406014` and public tasks `obiwan96/endless-terminals@26ecf78458e7f756e4d06780d5fbf3dd78e91815`.

The trainer and worker changes are included in this branch. From the workspace root, verify the native patch before launching.

```bash
git -C SkyRL apply --reverse --check ../baseline/patches/skyrl-sync.patch
```

Use `baseline/bootstrap.sh` to set up Python and Apptainer, `baseline/prepare.py` or `baseline/build-sifs.sh` to build and freeze benchmark inputs, and `baseline/container_smoke.py` to verify the prepared runtime. Set `ENDLESS_UV_BIN` and `ENDLESS_MODEL_PATH` to the local uv binary and Qwen2.5-7B-Instruct snapshot when the defaults do not match your host.

Start training from the workspace root. The train mode uses SkyRL's native latest-checkpoint resume by default. Pass `--checkpoint /absolute/path/to/global_step_N` after the run name to select a specific checkpoint. The launcher accepts `ENDLESS_RAY_TMP_ROOT` to put Ray's session directory on a disk with space.

```bash
ENDLESS_GPU_IDS=0,1,2,3 bash baseline/tmux-train.sh endless-ppo-550
```

The baseline targets 550 rollout steps with a checkpoint every 10 steps and validation every 50 steps. Each rollout step samples 256 episodes. The native patch records PPO old–new K3 and preserves the dataloader cursor in the checkpoint.
