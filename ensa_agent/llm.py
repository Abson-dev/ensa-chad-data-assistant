"""The model provider: one call that takes the system prompt, the messages, the tool definitions and a token limit,
and returns a normalised reply (text, tool calls, stop reason, token usage). The agent's tool loop (agent.py) runs
the tools and keeps the limits; a provider only talks to the model.

Two providers:
  anthropic           the Anthropic Messages API, as before (default)
  openai_compatible   Chat Completions with tools over HTTP, for a local server (Ollama, llama.cpp server, vLLM) or
                      any service that speaks that API, at a configurable base URL

Configuration, by environment variables:
  ENSA_AGENT_PROVIDER     anthropic (default) or openai_compatible
  ENSA_AGENT_MODEL        model id; default claude-opus-5-5 for anthropic, required for openai_compatible
  ENSA_AGENT_BASE_URL     address of the API; required for openai_compatible, optional for anthropic (a proxy)
  ENSA_AGENT_API_KEY_VAR  name of the variable that holds the API key; default ANTHROPIC_API_KEY for anthropic,
                          ENSA_AGENT_API_KEY for openai_compatible (a local server usually needs none)
  ENSA_AGENT_TIMEOUT      seconds for one model call; default the time allowed for a question (limits.json)
  ENSA_AGENT_EFFORT       anthropic only: low to max (default high)

Messages use each provider's own format: the agent starts them as plain {"role", "content"} strings, which both
accept, and adds the model's turns and the tool results through the provider (assistant_message, tool_results).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

PROVIDERS = ("anthropic", "openai_compatible")
DEFAULT_MODEL = {"anthropic": "claude-opus-5-5"}
DEFAULT_KEY_VAR = {"anthropic": "ANTHROPIC_API_KEY", "openai_compatible": "ENSA_AGENT_API_KEY"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
ANTHROPIC_HOST = "api.anthropic.com"


class ProviderError(RuntimeError):
    """The provider could not answer: configuration, network, timeout or a malformed reply."""


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    base_url: str
    api_key_var: str
    timeout: float
    effort: str

    @property
    def host(self) -> str:
        """The host the model calls go to."""
        if self.base_url:
            return (urlparse(self.base_url).hostname or "").lower()
        return ANTHROPIC_HOST if self.provider == "anthropic" else ""


def settings(default_timeout: float = 180) -> Settings:
    """The provider configuration from the environment. Raises ProviderError if it is incomplete."""
    provider = os.environ.get("ENSA_AGENT_PROVIDER", "anthropic").strip().lower() or "anthropic"
    if provider not in PROVIDERS:
        raise ProviderError(f"ENSA_AGENT_PROVIDER must be one of {', '.join(PROVIDERS)}, not '{provider}'.")
    model = os.environ.get("ENSA_AGENT_MODEL", "").strip() or DEFAULT_MODEL.get(provider, "")
    base_url = os.environ.get("ENSA_AGENT_BASE_URL", "").strip().rstrip("/")
    if provider == "openai_compatible" and not (model and base_url):
        raise ProviderError("The openai_compatible provider needs ENSA_AGENT_MODEL and ENSA_AGENT_BASE_URL.")
    try:
        timeout = float(os.environ.get("ENSA_AGENT_TIMEOUT", "") or default_timeout)
    except ValueError as exc:
        raise ProviderError("ENSA_AGENT_TIMEOUT must be a number of seconds.") from exc
    return Settings(provider, model, base_url, os.environ.get("ENSA_AGENT_API_KEY_VAR", "").strip()
                    or DEFAULT_KEY_VAR[provider], timeout, os.environ.get("ENSA_AGENT_EFFORT", "high"))


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    error: str = ""  # set when the model's arguments could not be read: the call is not run


@dataclass
class Usage:
    input_tokens: int = 0  # all input, including the cache reads and writes
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


@dataclass
class Reply:
    """stop_reason: end_turn, tool_use, max_tokens, refusal, pause_turn (send the turn back to be continued) or
    another value of the provider, treated as the end of the turn."""
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    usage: Usage
    raw: Any = field(default=None, repr=False)  # the provider's own message, to send back with the history


@dataclass
class ToolResult:
    call: ToolCall
    content: str
    is_error: bool = False


def tool_definitions(tools: list) -> list[dict]:
    """{name, description, input_schema} of each tool of the agent."""
    return [t.to_dict() for t in tools]


# ---- Anthropic ----------------------------------------------------------------------------------------------------

class AnthropicProvider:
    """The Anthropic Messages API, with the request the agent always sent: the system prompt cached, the effort,
    and the server-side fallback model when a request is declined."""

    name = "anthropic"

    def __init__(self, cfg: Settings, client: Any = None):
        self.cfg, self.model = cfg, cfg.model
        if client is None:
            import anthropic

            kw: dict[str, Any] = {"timeout": cfg.timeout}
            if cfg.base_url:
                kw["base_url"] = cfg.base_url
            if cfg.api_key_var != DEFAULT_KEY_VAR["anthropic"]:
                kw["api_key"] = os.environ.get(cfg.api_key_var)
            client = anthropic.Anthropic(**kw)
        self.client = client

    def complete(self, system: str, messages: list, tools: list[dict], max_tokens: int) -> Reply:
        m = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            # The fixed system prompt (and the tool definitions before it) is cached across questions.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            tools=tools,
            messages=messages,
            output_config={"effort": self.cfg.effort},
            # The whole request is cached too, not only the instructions: each round of the tool loop sends the
            # earlier rounds again, and they are then read from the cache (0.05 times the input price on Opus 5.5).
            cache_control={"type": "ephemeral"},
            # Thinking is always on for Claude Opus 5.5. A thinking block the API cannot match to this conversation,
            # such as one the fallback model wrote after a refusal, is dropped instead of failing the request.
            thinking={"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
            # If the model declines a request, the API retries it on a fallback model automatically.
            betas=["server-side-fallback-2026-07-01", "thinking-binding-controls-2026-08-01"],
            fallbacks="default",
        )
        u = m.usage
        read, write = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        calls = [ToolCall(b.id, b.name, dict(b.input or {})) for b in m.content if b.type == "tool_use"]
        return Reply("\n".join(b.text for b in m.content if b.type == "text").strip(), calls, m.stop_reason or "end_turn",
                     Usage(u.input_tokens + read + write, u.output_tokens, read, write), m)

    def assistant_message(self, reply: Reply) -> list[dict]:
        return [{"role": "assistant", "content": reply.raw.content}]

    def tool_results(self, results: list[ToolResult]) -> list[dict]:
        return [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": r.call.id, "content": r.content,
                                               **({"is_error": True} if r.is_error else {})} for r in results]}]


# ---- OpenAI-compatible Chat Completions -------------------------------------------------------------------------------

FINISH = {"stop": "end_turn", "tool_calls": "tool_use", "function_call": "tool_use", "length": "max_tokens",
          "content_filter": "refusal"}


class OpenAICompatibleProvider:
    """Chat Completions with tools, over HTTP with httpx, to ENSA_AGENT_BASE_URL (for example a local server at
    http://localhost:<port>/v1). Prompt caching and effort are the server's business and are not sent."""

    name = "openai_compatible"

    def __init__(self, cfg: Settings, transport: Any = None):
        import httpx

        self.cfg, self.model = cfg, cfg.model
        key = os.environ.get(cfg.api_key_var, "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = httpx.Client(base_url=cfg.base_url, headers=headers, timeout=cfg.timeout, transport=transport)

    def complete(self, system: str, messages: list, tools: list[dict], max_tokens: int) -> Reply:
        import httpx

        body = {"model": self.model, "max_tokens": max_tokens, "messages": [{"role": "system", "content": system}, *messages],
                "tools": [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                            "parameters": t["input_schema"]}} for t in tools]}
        try:
            r = self.http.post("/chat/completions", json=body)
        except httpx.TimeoutException as exc:
            raise ProviderError(f"The model server did not answer within {self.cfg.timeout:g} seconds.") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not reach the model server: {type(exc).__name__}.") from exc
        if r.status_code >= 400:
            raise ProviderError(f"The model server answered HTTP {r.status_code}.")
        try:
            data = r.json()
            choice = data["choices"][0]
            msg = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("The model server sent a reply that is not a Chat Completion.") from exc
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            call = ToolCall(str(tc.get("id") or f"call_{i}"), str(fn.get("name") or ""), {})
            try:
                args = fn.get("arguments") or "{}"
                args = json.loads(args) if isinstance(args, str) else args
                if not isinstance(args, dict):
                    raise ValueError("not an object")
                call.arguments = args
            except ValueError as exc:
                call.error = f"Error: the arguments of {call.name or 'this call'} are not a JSON object ({exc}). Call it again with valid JSON."
            calls.append(call)
        stop = FINISH.get(choice.get("finish_reason") or "stop", choice.get("finish_reason"))
        if calls and stop == "end_turn":
            stop = "tool_use"  # some local servers end a tool turn with "stop"
        u = data.get("usage") or {}
        cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        raw = {"role": "assistant", "content": msg.get("content")}
        if msg.get("tool_calls"):
            raw["tool_calls"] = [{**tc, "id": c.id} for tc, c in zip(msg["tool_calls"], calls, strict=True)]
        return Reply((msg.get("content") or "").strip(), calls, stop,
                     Usage(int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0), cached, 0), raw)

    def assistant_message(self, reply: Reply) -> list[dict]:
        return [reply.raw]

    def tool_results(self, results: list[ToolResult]) -> list[dict]:
        return [{"role": "tool", "tool_call_id": r.call.id, "content": r.content} for r in results]


def make_provider(cfg: Settings | None = None, client: Any = None, transport: Any = None):
    """The provider of the configuration. client: an Anthropic client (tests pass a scripted one); transport: an
    httpx transport for the openai_compatible provider (tests pass a mock one)."""
    cfg = cfg or settings()
    if cfg.provider == "anthropic":
        return AnthropicProvider(cfg, client)
    return OpenAICompatibleProvider(cfg, transport)


def is_local(cfg: Settings, listed_hosts: list[str] | tuple = ()) -> bool:
    """True when the model calls stay on premises: an openai_compatible base URL on localhost or on a host listed in
    the agreement."""
    listed = {h.strip().lower() for h in listed_hosts if str(h).strip()}
    return cfg.provider == "openai_compatible" and bool(cfg.host) and (cfg.host in LOCAL_HOSTS or cfg.host in listed)
