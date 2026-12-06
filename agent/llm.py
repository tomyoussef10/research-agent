"""LLM wrappers behind one interface:

    create(system, messages, tools, force_answer=False) -> LLMReply

Messages use Anthropic-style dicts. Each wrapper converts them to its own API.
"""

from __future__ import annotations

import itertools
import sys
import time
from dataclasses import dataclass, field

import httpx
from google import genai
from google.genai import errors, types

try:
    import httpx2
    NETWORK_ERRORS: tuple[type[Exception], ...] = (httpx.TransportError, httpx2.TransportError)
except ImportError:
    NETWORK_ERRORS = (httpx.TransportError,)

RETRY_CODES = {429, 500, 502, 503, 504}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    llm_seconds: float = 0.0
    retry_wait_seconds: float = 0.0
    model_used: str = ""

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls
        self.llm_seconds += other.llm_seconds
        self.retry_wait_seconds += other.retry_wait_seconds
        self.model_used = other.model_used or self.model_used

    def cost(self, price_in: float, price_out: float) -> float:
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1_000_000


@dataclass
class LLMReply:
    blocks: list[dict]
    stop_reason: str = ""
    usage: Usage = field(default_factory=lambda: Usage(calls=1))

    @property
    def tool_calls(self) -> list[dict]:
        return [b for b in self.blocks if b["type"] == "tool_use"]

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.blocks if b["type"] == "text").strip()


class GeminiLLM:
    """Retries busy or rate-limited models, then moves down the model list and stays on the one that works.

    Model turns are sent back as the SDK's own Content objects, which keeps Gemini's thought signatures.
    """

    def __init__(self, api_key: str, models: list[str], thinking_level: str = "", retries: int = 1,
                 backoff_seconds: float = 2.0, timeout_ms: int = 30_000, client=None, sleep=time.sleep):
        if client is None:
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))
        self.client = client
        self.models = list(dict.fromkeys(models))
        self.thinking_level = thinking_level
        self.retries = retries
        self.backoff = backoff_seconds
        self.sleep = sleep
        self._active = 0
        self._ids = itertools.count(1)

    def create(self, system: str, messages: list[dict], tools: list[dict], force_answer: bool = False) -> LLMReply:
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=8192,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["input_schema"]) for t in tools])],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode="NONE" if force_answer else "AUTO")),
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level) if self.thinking_level else None,
        )
        usage = Usage(calls=1)
        start = time.perf_counter()
        resp = self._generate(_gemini_contents(messages), config, usage)
        usage.llm_seconds = time.perf_counter() - start
        if meta := resp.usage_metadata:
            usage.input_tokens = meta.prompt_token_count or 0
            usage.output_tokens = (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)

        raw = resp.candidates[0].content if resp.candidates else None
        blocks: list[dict] = []
        for part in (raw.parts or []) if raw else []:
            if part.function_call:
                blocks.append({"type": "tool_use", "id": part.function_call.id or f"call_{next(self._ids)}",
                               "name": part.function_call.name, "input": dict(part.function_call.args or {})})
            elif part.text and not part.thought:
                blocks.append({"type": "text", "text": part.text})
        if raw is not None:
            blocks.append({"type": "raw", "content": raw})
        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
        return LLMReply(blocks, stop, usage)

    def _generate(self, contents: list, config, usage: Usage):
        error: Exception | None = None
        for model in self.models[self._active:] + self.models[:self._active]:
            if error:
                print(f"  [switching to {model}]", file=sys.stderr)
            for attempt in range(self.retries + 1):
                if attempt:
                    wait = self.backoff * 2 ** (attempt - 1)
                    print(f"  [{model}: {getattr(error, 'code', None) or type(error).__name__}; "
                          f"retrying in {wait:.0f} s]", file=sys.stderr)
                    usage.retry_wait_seconds += wait
                    self.sleep(wait)
                try:
                    resp = self.client.models.generate_content(model=model, contents=contents, config=config)
                except Exception as e:
                    if not _transient(e):
                        raise
                    error = e
                    continue
                self._active = self.models.index(model)
                usage.model_used = model
                return resp
        raise error


def _transient(e: Exception) -> bool:
    return isinstance(e, NETWORK_ERRORS) or isinstance(e, errors.APIError) and e.code in RETRY_CODES


def _gemini_contents(messages: list[dict]) -> list:
    tool_name_by_id: dict[str, str] = {}
    model_ids: set[str] = set()  # call ids Gemini issued itself; responses must echo them
    contents = []
    for msg in messages:
        content = msg["content"]
        if msg["role"] == "assistant":
            tool_name_by_id |= {b["id"]: b["name"] for b in content if b["type"] == "tool_use"}
            raw = next(b["content"] for b in content if b["type"] == "raw")
            model_ids |= {p.function_call.id for p in raw.parts or [] if p.function_call and p.function_call.id}
            contents.append(raw)
        elif isinstance(content, str):
            contents.append(types.Content(role="user", parts=[types.Part(text=content)]))
        else:
            parts = []
            for b in content:
                if b["type"] == "text":
                    parts.append(types.Part(text=b["text"]))
                    continue
                tid = b["tool_use_id"]
                parts.append(types.Part(function_response=types.FunctionResponse(
                    id=tid if tid in model_ids else None, name=tool_name_by_id[tid],
                    response={"error" if b.get("is_error") else "result": b["content"]})))
            contents.append(types.Content(role="user", parts=parts))
    return contents


class AnthropicLLM:
    def __init__(self, api_key: str, model: str, max_tokens: int = 1500, client=None):
        if client is None:
            import anthropic

            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set (see .env.example)")
            client = anthropic.Anthropic(api_key=api_key, max_retries=2, timeout=60)
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    def create(self, system: str, messages: list[dict], tools: list[dict], force_answer: bool = False) -> LLMReply:
        start = time.perf_counter()
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system, messages=messages, tools=tools,
            tool_choice={"type": "none" if force_answer else "auto"})
        usage = Usage(input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens, calls=1,
                      llm_seconds=time.perf_counter() - start, model_used=self.model)
        blocks = [{"type": "text", "text": b.text} if b.type == "text"
                  else {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
                  for b in resp.content if b.type in ("text", "tool_use")]
        return LLMReply(blocks, resp.stop_reason or "", usage)


def make_llm(cfg) -> GeminiLLM | AnthropicLLM:
    if cfg.provider == "gemini":
        return GeminiLLM(cfg.gemini_api_key, [cfg.model, *cfg.fallback_models], cfg.thinking_level)
    if cfg.provider == "anthropic":
        return AnthropicLLM(cfg.anthropic_api_key, cfg.model)
    raise RuntimeError(f"Unknown LLM_PROVIDER '{cfg.provider}' (use 'gemini' or 'anthropic')")
