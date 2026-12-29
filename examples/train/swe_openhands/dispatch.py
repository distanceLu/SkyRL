"""One shared pool of inference slots for SWE turns on local TP=1 engines."""
import asyncio
from copy import copy


class TurnDispatcher:
    def __init__(self, client, per_engine):
        self.client = client
        self.urls = tuple(client.server_urls)
        if not self.urls or per_engine < 1 or len(set(self.urls)) != len(self.urls):
            raise ValueError("Expected distinct inference endpoints and a positive capacity")
        self.slots = asyncio.Semaphore(len(self.urls) * per_engine)
        self.active = [0] * len(self.urls)
        self.cursor = 0

    async def generate(self, batch, model):
        if len(batch["prompt_token_ids"]) != 1:
            raise ValueError("Expected one SWE turn per request")
        async with self.slots:
            # No await between selecting and reserving on the controller event loop.
            n = len(self.urls)
            i = min(range(n), key=lambda j: (self.active[j], (j - self.cursor) % n))
            self.cursor = (i + 1) % n
            self.active[i] += 1
            try:
                # Bind just this request to a backend. Snapshot the current weight
                # version after admission and share the original HTTP session pool.
                view = copy(self.client)
                view.proxy_url = self.urls[i]
                view._generate_client = copy(self.client._get_generate_client())
                view._generate_client.proxy_url = self.urls[i]
                return await view.generate(batch, model=model)
            finally:
                self.active[i] -= 1
