"""Use the pinned vLLM raw-token protocol to attribute each decoded token to a policy."""

import hashlib
import json
import os
import time
from dataclasses import fields
from pathlib import Path

from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
    RemoteGenerateClient,
    RemoteInferenceClient,
)

from .trial import validate_spans


class TaggedGenerateClient(RemoteGenerateClient):
    role = 0
    required_version = None
    log_dir = None

    async def generate(self, *args, **kwargs):
        result = await super().generate(*args, **kwargs)
        sid = kwargs.get("session_id")
        if sid and sid != "swe-check":
            ids = result.response_ids
            spans = result.raw_response["choices"][0].get("weight_versions")
            ranges = validate_spans(spans, len(ids))
            if self.required_version is not None and any(v != self.required_version for _, _, v in ranges):
                raise RuntimeError("Unexpected policy version in held-out generation")
            trace = dict(
                time=time.time(),
                id=sid,
                aux=self.role,
                spans=ranges,
                sha=hashlib.sha256(
                    json.dumps([ids, result.response_logprobs], separators=(",", ":")).encode()
                ).hexdigest(),
            )
            directory = self.log_dir or Path(os.environ["SWE_RUN"])
            with (directory / "versions.jsonl").open("a") as f:
                f.write(json.dumps(trace, separators=(",", ":")) + "\n")
        return result


class TaggedClient(RemoteInferenceClient):
    inflight = 0

    async def generate(self, *args, **kwargs):
        self.inflight += 1
        try:
            return await super().generate(*args, **kwargs)
        finally:
            self.inflight -= 1

    def _get_generate_client(self):
        if self._generate_client is None:
            self._generate_client = TaggedGenerateClient(proxy_url=self.proxy_url)
        return self._generate_client

    async def wake_up(self, tags=None):
        result = await super().wake_up(tags=tags)
        # A normal colocated wake does not call resume_generation. At this
        # barrier there are no live requests until dispatch returns.
        if tags == ["kv_cache"]:
            await self._call_all_servers("/update_weight_version", json={"new_version": str(self.weight_version + 1)})
        return result

    async def resume_generation(self):
        if os.environ.get("SWE_TRIAL") in ("resident", "scheduled"):
            from .residency import before_resume

            await before_resume(self)
        # Dispatch increments the client version after resuming the engines.
        await self._call_all_servers("/update_weight_version", json={"new_version": str(self.weight_version + 1)})
        return await super().resume_generation()


def tag_client(client):
    if type(client) is not RemoteInferenceClient or client.weight_version != 0:
        raise ValueError("Expected the new SkyRL remote client before initial weight broadcast")
    return TaggedClient(
        **{f.name: getattr(client, f.name) for f in fields(client) if f.init and f.name != "_generate_client"}
    )
