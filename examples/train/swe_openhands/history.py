"""Append Qwen3 observations without re-encoding previous sampled actions."""


class EpisodeHistory:
    def __init__(self, tokenizer, *, revised=False):
        self.tokenizer = tokenizer
        self.end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.revised = revised
        if revised:
            self.standard = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
            self.compact = tokenizer.encode("<think></think>\n\n", add_special_tokens=False)
        self.prefix = []
        self.prompt = None
        self.messages_seen = 0

    def apply_chat_template(self, messages, **kwargs):
        kwargs["return_dict"] = False
        if not self.prefix:
            ids = self.tokenizer.apply_chat_template(messages, **kwargs)
        else:
            # CodeAct uses NoOpCondenser. Its converter rewrites assistant tool calls
            # and maps observations to user messages. Keep only newly arrived inputs.
            new = messages[self.messages_seen:]
            observations = [m for m in new if m["role"] != "assistant"]
            # Render a fixed assistant boundary with the current template.
            # Everything following it (including the next header) is environment input.
            tail = self.tokenizer.apply_chat_template(
                [{"role": "assistant", "content": "boundary"}, *observations], **kwargs
            )
            cut = tail.index(self.end) + int(self.prefix[-1] == self.end)
            # Keep the first prompt identical to v0. Only shorten the NEW
            # generation header. Never rewrite a sampled token or observation.
            if self.revised and not kwargs.get("enable_thinking", False):
                if tail[-len(self.standard):] != self.standard:
                    raise ValueError("Expected a Qwen3 non-thinking generation header")
                tail = tail[:-len(self.standard)] + self.compact
            ids = self.prefix + tail[cut:]
        self.messages_seen = len(messages)
        self.prompt = list(ids)
        return ids

    def commit(self, response):
        self.prefix = self.prompt + response
