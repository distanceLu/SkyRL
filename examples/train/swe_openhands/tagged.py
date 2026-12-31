"""Use the pinned vLLM raw-token protocol to attribute each decoded token to a policy."""

from dataclasses import fields
import json
import hashlib
import os
from pathlib import Path
import time

from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
    RemoteGenerateClient,
    RemoteInferenceClient,
)
from .trial import validate_spans


class TaggedGenerateClient(RemoteGenerateClient):
    role = 0

    async def generate(self, *args, **kwargs):
        result = await super().generate(*args, **kwargs)
        sid = kwargs.get("session_id")
        if sid and sid != "swe-check":
            ids = result.response_ids
            spans = result.raw_response["choices"][0].get("weight_versions")
            ranges = validate_spans(spans, len(ids))
            trace = dict(
                time=time.time(),
                id=sid,
                aux=self.role,
                spans=ranges,
                sha=hashlib.sha256(
                    json.dumps([ids, result.response_logprobs], separators=(",", ":")).encode()
                ).hexdigest(),
            )
            with (Path(os.environ["SWE_RUN"]) / "versions.jsonl").open("a") as f:
                f.write(json.dumps(trace, separators=(",", ":")) + "\n")
        return result


class TaggedClient(RemoteInferenceClient):
    def _get_generate_client(self):
        if self._generate_client is None:
            self._generate_client = TaggedGenerateClient(proxy_url=self.proxy_url)
        return self._generate_client

    async def resume_generation(self):
        # Non-colocated NCCL: dispatch resumes after loading, then increments its Python counter.
        await self._call_all_servers("/update_weight_version", json={"new_version": str(self.weight_version + 1)})
        return await super().resume_generation()


def tag_client(client):
    if type(client) is not RemoteInferenceClient or client.weight_version != 0:
        raise ValueError("Expected the new SkyRL remote client before initial weight broadcast")
    return TaggedClient(
        **{f.name: getattr(client, f.name) for f in fields(client) if f.init and f.name != "_generate_client"}
    )
