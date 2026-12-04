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
                temperature=0,
                # Whole-scene Blender scripts are long, and a reasoning model spends part
                # of this on its thinking before the call; tokens are billed as used.
                max_tokens=32000,
                # Long scene scripts stream for minutes.
                timeout=600_000,
                max_retries=0,
                model_kwargs=CACHED if "anthropic/" in self.model else {},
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

    def prices(self) -> "PriceList | None":
        """What the model's providers list per token on OpenRouter; None where nothing is
        listed (Ollama, a hosting agent, or the listing cannot be read). Probed on the agent
        thread, never the GUI."""
        if self.provider != "openrouter" or not self.model:
            return None
        try:
            return PriceList.from_listing(_listing(self.model))
        except (OSError, ValueError, KeyError, TypeError):
            return None  # Unknown: the budget guard falls back to the last call's cost.


@dataclass(frozen=True)
class Rates:
    """USD per token. `input` is input the provider does not read from its prompt cache,
    including a cache write where one costs more; `call` is a fee per request."""

    input: float
    cached: float
    output: float
    call: float = 0.0


@dataclass(frozen=True)
class PriceList:
    """Each provider endpoint's price tiers, (fewest prompt tokens, rates), by provider name, as
    OpenRouter lists them. Prices differ widely between providers: DeepSeek V4.1 Flash's
    endpoints listed $0.02-0.60 per million input tokens on 4 Dec, and pricing every call at the
    dearest closed every $0.005 run at once (Failure Matrix F13)."""

    endpoints: tuple[tuple[str, tuple[tuple[int, Rates], ...]], ...]

    def rates(self, prompt_tokens: float, provider: str | None) -> Rates | None:
        """What `provider` charges for a prompt of this size, at its dearest endpoint when it
        lists several; None when it is not listed."""
        name = (provider or "").casefold()
        chosen = [
            max((tier for tier in tiers if prompt_tokens >= tier[0]), key=lambda t: t[0])[1]
            for listed, tiers in self.endpoints
            if name and listed.casefold() == name
        ]
        if not chosen:
            return None
        fields = ("input", "cached", "output", "call")
        return Rates(*(max(getattr(rates, field) for rates in chosen) for field in fields))

    @classmethod
    def from_listing(cls, listing: dict) -> "PriceList":
        endpoints = []
        for endpoint in listing["endpoints"]:
            pricing = endpoint["pricing"]
            # A long prompt can cost more: Claude Haiku's rates rise fivefold from 100,000
            # prompt tokens.
            tiers = [(0, _rates(pricing))] + [
                (int(o["min_prompt_tokens"]), _rates({**pricing, **o}))
                for o in pricing.get("overrides") or ()
                if "min_prompt_tokens" in o
            ]
            endpoints.append((str(endpoint.get("provider_name") or ""), tuple(tiers)))
        if not endpoints:
            raise ValueError("No endpoints are listed.")
        return cls(tuple(endpoints))


def _rates(pricing: dict) -> Rates:
    def price(key):
        value = pricing.get(key)
        return float(value) if value not in (None, "") else None

    prompt = price("prompt") or 0.0
    # Workshop asks Claude models for an hour-long cache entry (CACHED), whose write costs
    # twice the input price; new input is priced at the dearest way in.
    uncached = max(prompt, price("input_cache_write") or 0.0, price("input_cache_write_1h") or 0.0)
    cached = price("input_cache_read")
    return Rates(
        input=uncached,
        cached=prompt if cached is None else cached,
        output=max(price("completion") or 0.0, price("internal_reasoning") or 0.0),
        call=price("request") or 0.0,
    )


_VISION: dict[tuple[str, str, str], bool] = {}
_LISTINGS: dict[str, dict] = {}


def _listing(model: str) -> dict:
    """OpenRouter's public listing of a model's endpoints: capabilities and prices. No API key
    or task content is sent. Kept for the process once read."""
    if model not in _LISTINGS:
        import httpx

        try:
            response = httpx.get(
                f"https://openrouter.ai/api/v1/models/{quote(model, safe='/')}/endpoints",
                headers={"User-Agent": "Workshop/1.0"},
                timeout=10,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise ValueError(f"Could not read the model listing: {error}") from error
        _LISTINGS[model] = response.json()["data"]
    return _LISTINGS[model]


def probe_vision(provider, model, base_url) -> bool:
    import httpx

    if provider == "openrouter":
        return "image" in _listing(model)["architecture"]["input_modalities"]
    try:
        response = httpx.post(f"{base_url.rstrip('/')}/api/show", json={"model": model}, timeout=10)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise ValueError(f"Could not read model capabilities: {error}") from error
    return "vision" in response.json().get("capabilities", [])
