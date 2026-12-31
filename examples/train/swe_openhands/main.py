import os
import sys
import time

import ray

from skyrl.backends.skyrl_train.inference_servers.utils import resolve_policy_model_name
from skyrl.backends.skyrl_train.utils.off_policy_correction_utils import (
    off_policy_correction_enabled,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import PolicyLossRegistry
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp, validate_cfg
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer
from skyrl.train.partial_rollout_trainer import PartialRolloutRayPPOTrainer
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import initialize_ray

from .batch_metrics import BatchMetricsMixin
from .borrow_mixin import BorrowMixin
from .bridge import OpenHandsGenerator, SaveTimer
from .ppo_clip import LOSS_NAME, rollout_dual_clip
from .sync_groups import SyncGroups
from .trial import TrialMixin, validate_trial

PolicyLossRegistry.register(LOSS_NAME, rollout_dual_clip)


class SwePolicy:
    async def _after_training_loop(self):
        if os.environ.get("SWE_AUDIT") == "1" and self.cfg.trainer.placement.resident_async:
            from .residency import compare_idle

            await compare_idle(self)
        if os.environ.get("SWE_HOLDOUT"):
            from .holdout import evaluate

            await evaluate(self)
        await super()._after_training_loop()

    def _skip_policy_forward(self, training_input):
        algo = self.cfg.trainer.algorithm
        if algo.policy_loss_type != LOSS_NAME:
            return super()._skip_policy_forward(training_input)
        if training_input.get("rollout_logprobs") is None:
            raise ValueError("Missing behavior log probabilities for async PPO")
        return not (algo.use_kl_in_reward or off_policy_correction_enabled(algo.off_policy_correction))

    def build_models(self, *args, **kwargs):
        super().build_models(*args, **kwargs)
        self.instrument_dispatch()

    async def train(self):
        self.timer = SaveTimer(time.monotonic())
        return await super().train()

    async def _save_step_checkpoints(self, force_save, is_epoch_end):
        # Suppress upstream epoch/step saves. Keep the upstream final checkpoint.
        if self.timer.due(time.monotonic()) or force_save:
            await super()._save_step_checkpoints(True, is_epoch_end)
            self.timer.mark(time.monotonic())


class TimedTrainer(SwePolicy, TrialMixin, BorrowMixin, BatchMetricsMixin, FullyAsyncRayPPOTrainer):
    pass


class SwePartialTrainer(SwePolicy, TrialMixin, BorrowMixin, BatchMetricsMixin, PartialRolloutRayPPOTrainer):
    def _can_discard_filtered_tail(self):
        t = self.cfg.trainer
        return t.ckpt_interval <= 0 and t.hf_save_interval <= 0 and not t.update_ref_every_epoch


class SweSyncTrainer(SwePolicy, SyncGroups, TrialMixin, BatchMetricsMixin, RayPPOTrainer):
    pass


class JointTrainer(TimedTrainer):
    def build_models(self, PolicyWorker, CriticWorker, RefWorker):
        from .joint_policy import JointWorker

        return super().build_models(JointWorker, CriticWorker, RefWorker)


class ScheduledTrainer(JointTrainer):
    def _build_admission_controller(self):
        from .schedule import Admission

        return Admission(self.num_parallel_generation_workers, self.mini_batch_size, self.max_staleness_steps)

    def _fire(self, event_name, **fields):
        if event_name == "on_log" and "trainer/global_step" in fields["logs"]:
            logs = fields["logs"]
            self.previous_receipt = {
                k: float(logs.get(k, 0)) for k in ("async/staleness_mean", "policy/loss_metrics/clip_ratio")
            }
        return super()._fire(event_name, **fields)

    async def _run_training(self, training_input):
        from pathlib import Path

        from .schedule import Controller

        ie = self.cfg.generator.inference_engine
        loop = Controller(Path(os.environ["SWE_RUN"]), self, ie.num_engines * ie.max_num_seqs)
        await loop.start()
        publishing = False
        try:
            result = await super()._run_training(training_input)
            publishing = True
            return result
        finally:
            await loop.stop(publishing=publishing)


def swe_trainer(cfg):
    if not cfg.trainer.fully_async.enabled:
        return SweSyncTrainer
    if cfg.trainer.placement.colocate_all and not cfg.trainer.placement.resident_async:
        return SwePartialTrainer
    if cfg.trainer.placement.resident_async:
        return ScheduledTrainer if os.environ.get("SWE_TRIAL") == "scheduled" else JointTrainer
    return TimedTrainer


class Experiment(BasePPOExp):
    def get_train_dataset(self):
        dataset = super().get_train_dataset()
        if os.environ.get("SWE_PANEL"):
            import json
            from pathlib import Path

            from .panel import load_panel, select_panel

            ids = load_panel(os.environ["SWE_PANEL"])
            manifest = json.loads((Path(os.environ["SWE_RUN"]) / "panel.json").read_bytes())
            if ids != manifest["tasks"] or len(ids) < self.cfg.trainer.train_batch_size:
                raise ValueError("Image receipts do not cover this training panel")
            print("SWE panel tasks", len(ids), "manifest", manifest["source_sha256"], flush=True)
            dataset = select_panel(dataset, ids)
            if os.environ.get("SWE_UNTIL") or os.environ.get("SWE_TRIAL"):
                from .steady import expand

                if self.cfg.data.dataloader.num_workers < 1:
                    raise ValueError("A sustained stream requires the tested multi-worker loader")
                return expand(
                    dataset,
                    Path(os.environ["SWE_RUN"]),
                    self.cfg.trainer.seed,
                    self.cfg.trainer.fully_async.num_parallel_generation_workers,
                )
            return dataset
        instance_id = os.environ.get("SWE_SMOKE_CASE")
        if instance_id:
            from .single_case import select_instance

            return select_instance(dataset, instance_id)
        return dataset

    def get_inference_client(self):
        client = super().get_inference_client()
        if os.environ.get("SWE_TRIAL"):
            from .tagged import tag_client

            return tag_client(client)
        return client

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        from .swe_tb import publish_engines

        publish_engines(inference_engine_client.server_urls)
        client = inference_engine_client
        if os.environ.get("SWE_SHARED_QUEUE", "0") == "1":
            from .dispatch import TurnDispatcher

            client = TurnDispatcher(client, cfg.generator.inference_engine.max_num_seqs)
            print(
                "SWE shared turn queue",
                client.urls,
                "slots per engine",
                cfg.generator.inference_engine.max_num_seqs,
                flush=True,
            )
        return OpenHandsGenerator(
            client,
            resolve_policy_model_name(cfg),
            thinking=cfg.generator.chat_template_kwargs.get("enable_thinking", False),
            response_limit=cfg.generator.sampling_params.max_generate_length,
        )

    def get_trainer(self, **kwargs):
        return swe_trainer(kwargs["cfg"])(**kwargs)


@ray.remote(num_cpus=1)
def launch(cfg):
    Experiment(cfg).run()


if __name__ == "__main__":
    cfg = SkyRLTrainConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    validate_trial(cfg)
    if cfg.trainer.placement.resident_async:
        if os.environ.get("SWE_TRIAL") not in ("resident", "scheduled") or os.environ.get("SWE_USE_MPS") != "1":
            raise ValueError("Resident SWE requires a resident or scheduled MPS trial")
        cfg.generator.inference_engine.engine_init_kwargs["worker_extension_cls"] = (
            "examples.train.swe_openhands.swe_worker.SweWorkerExtension"
        )
    if os.environ.get("SWE_UNTIL") and os.environ.get("SWE_BORROW") != "1":
        raise ValueError("The timed stress run requires SWE_BORROW=1")
    if os.environ.get("SWE_BORROW") == "1":
        from .replica import validate

        validate(cfg)
    gen = cfg.generator
    ie = gen.inference_engine
    if (ie.router_init_kwargs or {}).get("policy") == "power_of_two" and ie.num_engines * ie.data_parallel_size < 2:
        raise ValueError("power_of_two needs two inference endpoints. Use round_robin for a single TP engine.")
    limit = gen.sampling_params.max_generate_length
    if (
        not 0 < limit < 32768
        or cfg.trainer.max_prompt_length != gen.max_input_length
        or gen.max_input_length + limit != 32768
    ):
        raise ValueError("SWE requires aligned prompt limits and a total context of 32768")
    print(
        "SWE template",
        gen.chat_template_kwargs,
        "group",
        gen.n_samples_per_prompt,
        "prompt",
        gen.max_input_length,
        "response",
        limit,
        flush=True,
    )
    if os.environ.get("CHECK_ONLY") == "1":
        from skyrl.backends.skyrl_train.inference_servers.engine_utils import (
            get_vllm_sampling_params,
        )
        from skyrl.backends.skyrl_train.inference_servers.utils import (
            build_router_args,
            build_vllm_cli_args,
        )

        router = build_router_args(
            cfg.generator.inference_engine,
            server_urls=[f"http://127.0.0.1:{8000+i}" for i in range(gen.inference_engine.num_engines)],
        )
        engine = build_vllm_cli_args(cfg)
        print(
            "Inference engines",
            cfg.generator.inference_engine.num_engines,
            "TP",
            engine.tensor_parallel_size,
            "context",
            engine.max_model_len,
        )
        print(
            "Router",
            router.policy,
            "max_num_seqs",
            engine.max_num_seqs,
            "disable_log_stats",
            engine.disable_log_stats,
            "ray_stats",
            cfg.generator.inference_engine.enable_ray_prometheus_stats,
        )
        sampling = cfg.generator.sampling_params
        penalty = get_vllm_sampling_params(sampling)["repetition_penalty"]
        assert penalty == sampling.repetition_penalty
        print(
            "SWE loss",
            cfg.trainer.algorithm.policy_loss_type,
            cfg.trainer.algorithm.loss_reduction,
            "warmup",
            cfg.trainer.policy.optimizer_config.num_warmup_steps,
            "total",
            cfg.trainer.max_training_steps,
        )
        print("vLLM repetition penalty", penalty)
        print("SkyRL config validated", cfg.trainer.fully_async)
        print(
            "microbatch_tokens",
            cfg.trainer.max_tokens_per_microbatch,
            "reference_enabled",
            cfg.trainer.algorithm.use_kl_loss or cfg.trainer.algorithm.use_kl_in_reward,
            "sequence_mask",
            cfg.trainer.algorithm.off_policy_correction.sequence_mask_metric,
        )
    else:
        initialize_ray(cfg)
        from .swe_tb import record_swe

        with record_swe():
            ray.get(launch.remote(cfg))
