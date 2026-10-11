"""Thin native Ollama adapter; the model policy stays outside the environment."""

import os
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass(frozen=True)
class ModelConnection:
    model: str
    base_url: str = "http://127.0.0.1:11434"

    @classmethod
    def from_environment(cls):
        return cls(
            model=os.getenv("WORKSHOP_AGENT_MODEL", "").strip(),
            base_url=os.getenv("WORKSHOP_AGENT_BASE_URL", "").strip() or "http://127.0.0.1:11434",
        )

    def validate(self):
        if not self.model:
            raise ValueError("Set WORKSHOP_AGENT_MODEL in .env, then relaunch Workshop.")
        if self.base_url:
            parsed = urlparse(self.base_url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError("API base URL must be an HTTP or HTTPS endpoint.")
            if parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError(
                    "Use a plain Ollama server URL without credentials or query strings."
                )

    def build(self):
        from langchain_ollama import ChatOllama

        self.validate()
        return ChatOllama(
            model=self.model,
            base_url=self.base_url,
            temperature=0,
            reasoning=False,
            num_predict=2048,
            num_ctx=16384,
            # A local model's first load/prefill can exceed 30 seconds. The
            # runtime still enforces the whole run's deadline and cancellation.
            client_kwargs={"timeout": 90, "trust_env": False},
        )
