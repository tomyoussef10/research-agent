from __future__ import annotations

import itertools
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

from .llm import LLMReply, Usage, make_llm
from .tools import Source, ToolError, ToolOutput, ToolSpec, build_tools

ROOT = Path(__file__).resolve().parent.parent


def _load_env(path: Path) -> None:
    for line in path.read_text().splitlines() if path.exists() else []:
        key, sep, value = line.partition("=")
        if sep and not key.strip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _env_list(name: str, default: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in os.getenv(name, default).split(",") if item.strip())


_load_env(ROOT / ".env")


@dataclass
class Config:
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").lower())
    model: str = field(default_factory=lambda: os.getenv("AGENT_MODEL", ""))
    fallback_models: tuple[str, ...] = field(
        default_factory=lambda: _env_list("AGENT_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.5-flash")
    )
    thinking_level: str = field(default_factory=lambda: os.getenv("AGENT_THINKING_LEVEL", ""))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))
    max_tool_calls: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_TOOL_CALLS", "6")))
    retries: int = field(default_factory=lambda: int(os.getenv("AGENT_RETRIES", "2")))
    backoff_seconds: float = field(default_factory=lambda: float(os.getenv("AGENT_BACKOFF_SECONDS", "1.0")))
    python_timeout: int = field(default_factory=lambda: int(os.getenv("AGENT_PYTHON_TIMEOUT", "10")))
    paper_max_unknown: float = field(default_factory=lambda: float(os.getenv("AGENT_PAPER_MAX_UNKNOWN", "0.4")))
    paper_db: Path = ROOT / "data" / "papers.sqlite"
    pdf_dir: Path = ROOT / "data" / "papers"
    trace_dir: Path = ROOT / "traces"
    price_in_per_mtok: float = field(default_factory=lambda: float(os.getenv("PRICE_IN_PER_MTOK", "0")))
    price_out_per_mtok: float = field(default_factory=lambda: float(os.getenv("PRICE_OUT_PER_MTOK", "0")))
    fail_tools: frozenset[str] = field(default_factory=lambda: frozenset(_env_list("AGENT_FAIL_TOOLS", "")))

    def __post_init__(self):
        self.model = self.model or ("claude-sonnet-5-5" if self.provider == "anthropic" else "gemini-3.5-flash-lite")


class SourceRegistry:
    def __init__(self):
        self.sources: list[Source] = []
        self._ids: dict[str, int] = {}

    def register(self, sources: list[Source]) -> list[int]:
        for s in sources:
            if s.location not in self._ids:
                self.sources.append(s)
                self._ids[s.location] = len(self.sources)
        return [self._ids[s.location] for s in sources]

    def render(self, out: ToolOutput) -> tuple[str, list[int]]:
        if not out.passages:
            return out.text, []
        ids = self.register(out.sources)
        text = "\n\n".join(f"[{n}] {p.source.label}\n{p.text}" for n, p in zip(ids, out.passages))
        return text, list(dict.fromkeys(ids))


Status = Literal["ok", "fallback", "empty", "error", "rejected"]


@dataclass
class Step:
    n: int
    tool: str
    args: dict
    status: Status
    output: str
    sources: list[int] = field(default_factory=list)
    note: str = ""
    attempts: int = 1
    seconds: float = 0.0


@dataclass
class RunTrace:
    steps: list[Step] = field(default_factory=list)
    sources: SourceRegistry = field(default_factory=SourceRegistry)
    usage: Usage = field(default_factory=Usage)
    started: float = field(default_factory=time.time)
    tool_seconds: float = 0.0
    seconds: float = 0.0

    def add(self, **fields) -> Step:
        self.steps.append(Step(n=len(self.steps) + 1, **fields))
        return self.steps[-1]

    def tools_used(self) -> list[str]:
        return [s.tool for s in self.steps if s.status in ("ok", "fallback")]

    def unavailable_tools(self) -> list[str]:
        worked = {s.tool for s in self.steps if s.status in ("ok", "fallback", "empty")}
        return list(dict.fromkeys(s.tool for s in self.steps if s.status == "error" and s.tool not in worked))

    def save(self, trace_dir: Path, question: str, answer: str, cost_usd: float) -> Path:
        trace_dir.mkdir(parents=True, exist_ok=True)
        path = trace_dir / f"trace-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
        path.write_text(json.dumps({
            "question": question,
            "answer": answer,
            "steps": [asdict(s) for s in self.steps],
            "sources": [{"id": n, **asdict(s)} for n, s in enumerate(self.sources.sources, 1)],
            "tools_used": self.tools_used(),
            "seconds": round(self.seconds, 2),
            "tool_seconds": round(self.tool_seconds, 2),
            "usage": asdict(self.usage) | {"cost_usd": round(cost_usd, 4)},
        }, indent=2))
        return path


_CITATION = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")


def extract_cited_ids(answer: str) -> list[int]:
    """Citation numbers in order of first use. Understands [1], [1, 2], and [1-3]."""
    ids: list[int] = []
    for group in _CITATION.findall(answer):
        for part in group.split(","):
            bounds = [int(b) for b in re.split(r"[-–]", part)]
            span = range(bounds[0], bounds[-1] + 1)
            ids.extend(span if 0 < len(span) <= 50 else bounds)
    return list(dict.fromkeys(ids))


SOURCES_HEADING = "\n\nSources:"


def format_final_answer(answer: str, trace: RunTrace) -> str:
    text = answer.lower()
    unmentioned = [t for t in trace.unavailable_tools() if t not in text and t.replace("_", " ") not in text]
    if unmentioned:
        answer += f"\n\nNote: {', '.join(unmentioned)} failed during this run, so this answer may be incomplete."
    sources = trace.sources.sources
    cited = sorted(n for n in extract_cited_ids(answer) if 1 <= n <= len(sources))
    if cited:
        answer += SOURCES_HEADING + "\n" + "\n".join(f"[{n}] {sources[n - 1].label}" for n in cited)
    return answer


MAX_BAD_ARGS = 2
BLANK_REPLY_ATTEMPTS = 2


@dataclass
class Attempt:
    tool: str
    output: ToolOutput | None
    error: str = ""
    attempts: int = 1
    seconds: float = 0.0


def _attempt_call(spec: ToolSpec, arg: str, broken: frozenset[str], cfg: Config, sleep) -> Attempt:
    if spec.name in broken:
        return Attempt(spec.name, None, f"skipped: '{spec.name}' already failed in this run", attempts=0)
    start = time.perf_counter()
    for attempt in itertools.count(1):
        try:
            if spec.name in cfg.fail_tools:
                raise ToolError(f"injected failure for testing ({spec.name})", retryable=spec.retryable)
            return Attempt(spec.name, spec.fn(arg), attempts=attempt, seconds=time.perf_counter() - start)
        except ToolError as e:
            if not e.retryable or attempt > cfg.retries:
                return Attempt(spec.name, None, str(e), attempt, time.perf_counter() - start)
            sleep(cfg.backoff_seconds * 2 ** (attempt - 1))


def _execute_call(spec: ToolSpec, fallback: ToolSpec | None, arg: str, broken: frozenset[str],
                  cfg: Config, sleep) -> list[Attempt]:
    first = _attempt_call(spec, arg, broken, cfg, sleep)
    if first.output is not None or fallback is None:
        return [first]
    return [first, _attempt_call(fallback, arg, broken, cfg, sleep)]


class ToolRunner:
    def __init__(self, tools: dict[str, ToolSpec], cfg: Config, trace: RunTrace, sleep=time.sleep):
        self.tools = tools
        self.cfg = cfg
        self.trace = trace
        self.sleep = sleep
        self._seen: set[tuple[str, str]] = set()
        self._bad_args: dict[str, int] = {}
        self._broken: set[str] = set()

    def run(self, calls: list[dict], on_step: Callable[[Step], None] | None = None) -> list[dict]:
        """Returns one tool_result block per call, in call order."""
        start, first_step = time.perf_counter(), len(self.trace.steps)
        problems = [self._check(call) for call in calls]
        broken = frozenset(self._broken)
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            jobs = []
            for call, problem in zip(calls, problems):
                if problem:
                    jobs.append(None)
                    continue
                spec = self.tools[call["name"]]
                fallback = self.tools[spec.fallback] if spec.fallback else None
                jobs.append(pool.submit(_execute_call, spec, fallback, self._arg(call), broken, self.cfg, self.sleep))
            results = []
            for call, problem, job in zip(calls, problems, jobs):
                if problem:
                    self.trace.add(tool=call["name"], args=call["input"], status="rejected", output=problem)
                    content, is_error = problem, True
                else:
                    content, is_error = self._record(self.tools[call["name"]], self._arg(call), job.result())
                results.append({"type": "tool_result", "tool_use_id": call["id"], "content": content,
                                "is_error": is_error})
        self.trace.tool_seconds += time.perf_counter() - start
        for step in self.trace.steps[first_step:] if on_step else []:
            on_step(step)
        return results

    def _arg(self, call: dict) -> str:
        return call["input"][self.tools[call["name"]].arg_name]

    def _check(self, call: dict) -> str | None:
        name, args = call["name"], call["input"]
        spec = self.tools.get(name)
        if spec is None:
            return f"unknown tool '{name}'. Available: {', '.join(self.tools)}."
        if self._bad_args.get(name, 0) >= MAX_BAD_ARGS:
            return f"'{name}' was called with bad arguments too many times; use another tool or answer."
        value = args.get(spec.arg_name) if len(args) == 1 else None
        if not isinstance(value, str) or not value.strip():
            self._bad_args[name] = self._bad_args.get(name, 0) + 1
            return (f"invalid arguments for '{name}': expected {{\"{spec.arg_name}\": \"<non-empty text>\"}}. "
                    "Fix them and try once more.")
        key = (name, " ".join(value.lower().split()))
        if key in self._seen:
            return "you already made this exact call; its result is above. Use it or try a different query."
        self._seen.add(key)
        return None

    def _record(self, spec: ToolSpec, arg: str, attempts: list[Attempt]) -> tuple[str, bool]:
        note = f"'{spec.name}' was unavailable, so '{spec.fallback}' was used instead."
        for i, a in enumerate(attempts):
            tool = self.tools[a.tool]
            if a.output is None:
                status, text, ids = "error", a.error, []
                if tool.fallback:
                    self._broken.add(a.tool)
            else:
                text, ids = self.trace.sources.render(a.output)
                status = "empty" if a.output.empty else "fallback" if i else "ok"
            self.trace.add(tool=a.tool, args={tool.arg_name: arg}, status=status, output=text, sources=ids,
                           note=note if i else "", attempts=a.attempts, seconds=round(a.seconds, 2))

        last = attempts[-1]
        if last.output is not None:
            prefix = f"NOTE: {note}\n\n" if len(attempts) > 1 else ""
            return prefix + text, last.output.empty
        if len(attempts) > 1:
            return (f"'{spec.name}' and its fallback '{last.tool}' both failed ({last.error}). "
                    "Answer with what you have and say what is missing."), True
        return f"Tool error: {last.error}", True


SYSTEM = """You are a research assistant that answers multi-step technical questions.
Never answer facts from memory. Gather evidence with the tools:
- search_papers: facts, numbers, and methods from our 10 local AI/ML papers (Transformer, BERT, GPT-3, ResNet, LoRA, Adam, Chinchilla, ReAct, Toolformer, RAG).
- web_search: recent or external facts that are not in those 10 papers.
- run_python: any arithmetic, ratio, percentage, or conversion.

When a question needs more than one lookup, make the independent search calls in parallel in a single turn.
For facts from the 10 local papers, refine search_papers keywords if the first query misses; only use web_search for external facts or when search_papers is unavailable.
Never do arithmetic in your head: call run_python once you have the numbers.
Tool results label every source with an ID like [3]. Cite each fact inline with exactly those IDs.
You have at most {max_calls} tool calls.

When you have enough evidence, or cannot get more, stop calling tools and write the final answer: the direct
answer first, then at most one short supporting paragraph. Give the inputs of any Python calculation. If a tool
was unavailable or no tool returned a needed fact, do NOT supply that fact from memory; state clearly what is
missing or unverified."""

OUT_OF_CALLS = "You have used all your tool calls. Write the final answer now from the evidence above."


@dataclass
class AgentResult:
    question: str
    answer: str
    trace: RunTrace
    cost_usd: float
    hit_step_limit: bool
    trace_path: Path | None = None


class Agent:
    def __init__(self, cfg: Config | None = None, llm=None, tools: dict[str, ToolSpec] | None = None,
                 sleep=time.sleep):
        self.cfg = cfg or Config()
        self.llm = llm or make_llm(self.cfg)
        self.tools = build_tools(self.cfg) if tools is None else tools
        self.sleep = sleep

    def ask(self, question: str, on_step: Callable[[Step], None] | None = None,
            save_trace: bool = True) -> AgentResult:
        trace = RunTrace()
        runner = ToolRunner(self.tools, self.cfg, trace, self.sleep)
        system = SYSTEM.format(max_calls=self.cfg.max_tool_calls)
        schemas = [t.schema() for t in self.tools.values()]
        messages: list[dict] = [{"role": "user", "content": question}]
        calls = 0
        while True:
            out_of_calls = calls >= self.cfg.max_tool_calls
            reply = self._reply(system, messages, schemas, out_of_calls, trace.usage)
            if out_of_calls or not reply.tool_calls:
                break
            batch = reply.tool_calls[:self.cfg.max_tool_calls - calls]
            calls += len(batch)
            results = runner.run(batch, on_step)
            results += [{"type": "tool_result", "tool_use_id": c["id"], "content": OUT_OF_CALLS, "is_error": True}
                        for c in reply.tool_calls[len(batch):]]
            if calls >= self.cfg.max_tool_calls:
                results.append({"type": "text", "text": OUT_OF_CALLS})
            messages += [{"role": "assistant", "content": reply.blocks}, {"role": "user", "content": results}]

        answer = format_final_answer(reply.text, trace)
        trace.seconds = time.time() - trace.started
        cost = trace.usage.cost(self.cfg.price_in_per_mtok, self.cfg.price_out_per_mtok)
        path = trace.save(self.cfg.trace_dir, question, answer, cost) if save_trace else None
        return AgentResult(question, answer, trace, cost, out_of_calls, path)

    def _reply(self, system: str, messages: list[dict], schemas: list[dict], force_answer: bool,
               usage: Usage) -> LLMReply:
        for _ in range(BLANK_REPLY_ATTEMPTS):
            reply = self.llm.create(system, messages, schemas, force_answer)
            usage.add(reply.usage)
            if reply.tool_calls or reply.text:
                break
        return reply


def ask(question: str, cfg: Config | None = None, **kwargs) -> AgentResult:
    return Agent(cfg).ask(question, **kwargs)
