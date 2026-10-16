"""Native model adapters; provider configuration stays outside the environment."""

import os
from dataclasses import dataclass, field
from urllib.parse import urlparse


@dataclass(frozen=True)
class ModelConnection:
    model: str
    base_url: str = "http://127.0.0.1:11434"
    provider: str = "ollama"
    api_key: str = field(default="", repr=False)

    @property
    def label(self):
        return "OpenRouter" if self.provider == "openrouter" else "Ollama"

    @classmethod
    def from_environment(cls):
        return cls(
            model=os.getenv("WORKSHOP_AGENT_MODEL", "").strip(),
            base_url=os.getenv("WORKSHOP_AGENT_BASE_URL", "").strip() or "http://127.0.0.1:11434",
            provider=os.getenv("WORKSHOP_AGENT_PROVIDER", "ollama").strip().lower(),
            api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        )

    def validate(self):
        if self.provider not in ("ollama", "openrouter"):
            raise ValueError("Choose Ollama or OpenRouter as the model provider.")
        if not self.model:
            raise ValueError("Choose a model in Model setup or set WORKSHOP_AGENT_MODEL in .env.")
        if self.provider == "openrouter":
            if not self.api_key:
                raise ValueError("Enter an OpenRouter API key or set OPENROUTER_API_KEY in .env.")
            return
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("API base URL must be an HTTP or HTTPS endpoint.")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Use a plain Ollama server URL without credentials or query strings.")

    def build(self):
        self.validate()
        if self.provider == "openrouter":
            from langchain_openrouter import ChatOpenRouter
            from openrouter import OpenRouter

            return ChatOpenRouter(
                model=self.model,
                api_key=self.api_key,
                base_url="https://openrouter.ai/api/v1",
                temperature=0,
                max_tokens=2048,
                timeout=90_000,
                max_retries=0,
                # Explicitly disable SDK retries as well as adapter retries.
                client=OpenRouter(
                    api_key=self.api_key,
                    server_url="https://openrouter.ai/api/v1",
                    timeout_ms=90_000,
                    retry_config=None,
                    x_open_router_title="Workshop",
                ),
            )

        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=self.model,
            base_url=self.base_url,
            temperature=0,
            reasoning=False,
            num_predict=2048,
            num_ctx=16384,
            client_kwargs={"timeout": 90, "trust_env": False},
        )
