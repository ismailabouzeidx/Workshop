"""Native model adapters; provider configuration stays outside the environment."""

import os
from dataclasses import dataclass, field
from urllib.parse import quote, urlparse

from . import mcp_clients

# A request with a top-level cache_control caches the transcript so far on Claude models;
# OpenRouter moves the breakpoint to the last block itself. An hour-long entry outlives a
# long build between two turns, where the five-minute default would expire.
CACHED = {"cache_control": {"type": "ephemeral", "ttl": "1h"}}


@dataclass(frozen=True)
class ModelConnection:
    model: str
    base_url: str = "http://127.0.0.1:11434"
    provider: str = "openrouter"
    api_key: str = field(default="", repr=False)
    # OpenRouter only: the one serving provider to use (an endpoint tag such as "anthropic" or
    # "deepseek"), with no fallback to another. None lets OpenRouter route each request.
    serving_provider: str | None = None

    @property
    def label(self):
        if self.hosts_agent:
            return mcp_clients.CLIENTS[self.provider].label
        return "OpenRouter" if self.provider == "openrouter" else "Ollama"

    @property
    def hosts_agent(self):
        """A command-line agent on the user's own plan (Claude Code, Codex) drives the tools
        over MCP; Workshop has no model of its own to call."""
        return self.provider in mcp_clients.CLIENTS

    @classmethod
    def from_environment(cls):
        return cls(
            model=os.getenv("WORKSHOP_AGENT_MODEL", "").strip(),
            base_url=os.getenv("WORKSHOP_AGENT_BASE_URL", "").strip() or "http://127.0.0.1:11434",
            provider=os.getenv("WORKSHOP_AGENT_PROVIDER", "openrouter").strip().lower(),
            api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
            serving_provider=os.getenv("WORKSHOP_OPENROUTER_PROVIDER", "").strip() or None,
        )

    def validate(self):
        if self.hosts_agent:
            client = mcp_clients.CLIENTS[self.provider]
            if mcp_clients.find(self.provider) is None:
                raise ValueError(
                    f"{client.label} is not installed: {client.executable} is not on PATH. "
                    f"Install it ({client.install}) or choose another provider."
                )
            return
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

    def vision(self) -> bool:
        """Whether the model accepts images. Probed on the agent thread, never the GUI."""
        override = os.getenv("WORKSHOP_AGENT_VISION", "").strip().lower()
        if override in ("1", "true", "yes"):
            return True
        if override in ("0", "false", "no"):
            return False
        key = (self.provider, self.model, self.base_url)
        if key not in _VISION:
            try:
                _VISION[key] = probe_vision(*key)
            except (OSError, ValueError, KeyError, TypeError):
                return False  # Unknown: send text only; retry on the next run.
        return _VISION[key]

    def build(self):
        self.validate()
        if self.hosts_agent:
            raise ValueError(f"{self.label} is its own agent; Workshop has no model to call.")
        if self.provider == "openrouter":
            from langchain_openrouter import ChatOpenRouter
            from openrouter import OpenRouter

            return ChatOpenRouter(
                model=self.model,
                api_key=self.api_key,
                base_url="https://openrouter.ai/api/v1",
                # Each reply arrives as it is written, so the Agent panel can show it; the
                # stream ends with the same usage and cost a whole reply reports.
                streaming=True,
                temperature=0,
                # Whole-scene Blender scripts are long, and a reasoning model spends part
                # of this on its thinking before the call; tokens are billed as used.
                max_tokens=32000,
                # Long scene scripts stream for minutes.
                timeout=600_000,
                max_retries=0,
                model_kwargs=CACHED if "anthropic/" in self.model else {},
                # LangChain's own provider routing: pinned to one serving provider when set.
                openrouter_provider={"order": [self.serving_provider], "allow_fallbacks": False}
                if self.serving_provider
                else None,
                # Explicitly disable SDK retries as well as adapter retries.
                client=OpenRouter(
                    api_key=self.api_key,
                    server_url="https://openrouter.ai/api/v1",
                    timeout_ms=600_000,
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
            num_predict=8192,
            num_ctx=16384,
            client_kwargs={"timeout": 600, "trust_env": False},
        )


_VISION: dict[tuple[str, str, str], bool] = {}


def probe_vision(provider, model, base_url) -> bool:
    import httpx

    try:
        return _probe_vision(httpx, provider, model, base_url)
    except httpx.HTTPError as error:
        raise ValueError(f"Could not read model capabilities: {error}") from error


def _probe_vision(httpx, provider, model, base_url) -> bool:
    if provider == "openrouter":
        # Public model metadata; no API key or task content is sent.
        response = httpx.get(
            f"https://openrouter.ai/api/v1/models/{quote(model, safe='/')}/endpoints",
            headers={"User-Agent": "Workshop/1.0"},
            timeout=10,
        )
        response.raise_for_status()
        return "image" in response.json()["data"]["architecture"]["input_modalities"]
    response = httpx.post(f"{base_url.rstrip('/')}/api/show", json={"model": model}, timeout=10)
    response.raise_for_status()
    return "vision" in response.json().get("capabilities", [])
