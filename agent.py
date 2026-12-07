import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import httpx2
import requests
from google import genai
from google.genai import errors, types

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "papers.sqlite"
SOURCES_HEADING = "\n\nSources:"


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.strip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _csv_env(name: str, default: str) -> tuple[str, ...]:
    items = (os.getenv(name) or default).split(",")
    return tuple(item.strip() for item in items if item.strip())


_load_dotenv(ROOT / ".env")


class ToolError(Exception):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


STOPWORDS = frozenset("""a about according an and are as at be been by can could did do does for from had has have
how i in into is it its many more much of on or paper per than that the their there these this those times to used
using was were what when where which who why will with would you""".split())
GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "eta": "η", "theta": "θ",
         "lambda": "λ", "mu": "μ", "sigma": "σ"}
WORD = re.compile(r"[^\W_]+(?:[-_.][^\W_]+)*")


def _fts_terms(text: str) -> list[str]:
    terms = []
    for word in WORD.findall(text.lower()):
        if word in STOPWORDS:
            continue
        parts = re.split(r"[-_.]", word)
        forms = {" ".join(parts), "".join(parts)}
        if match := re.fullmatch(r"([a-z]+)(\d*)", word):
            forms.add(GREEK.get(match[1], match[1]) + match[2])
        terms.append("(" + " OR ".join(f'"{form}"' for form in sorted(forms)) + ")")
    return list(dict.fromkeys(terms))


def build_index(db_path: Path, rows) -> int:
    tmp = db_path.with_name(db_path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    with closing(sqlite3.connect(tmp)) as db:
        db.execute("CREATE VIRTUAL TABLE chunks USING fts5(title, page UNINDEXED, text, tokenize='porter unicode61')")
        db.executemany("INSERT INTO chunks VALUES (?, ?, ?)", rows)
        db.execute("INSERT INTO chunks(chunks) VALUES ('optimize')")
        db.commit()
        count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    os.replace(tmp, db_path)
    return count


def search_papers(query: str, db_path: Path = DEFAULT_DB, k: int = 4,
                  max_unknown: float = 0.4) -> list[tuple[str, str, str]]:
    terms = _fts_terms(query)
    try:
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            total = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
            hits = [{rowid for (rowid,) in db.execute("SELECT rowid FROM chunks WHERE chunks MATCH ?", (term,))}
                    for term in terms]
            weights = [math.log((total + 1) / (len(rowids) + 0.5)) for rowids in hits]
            total_weight = sum(weights)
            unknown_weight = sum(weight for weight, rowids in zip(weights, hits) if not rowids)
            if not weights or unknown_weight >= max_unknown * total_weight:
                return []
            coverage = Counter()
            for weight, rowids in zip(weights, hits):
                coverage.update(dict.fromkeys(rowids, weight / total_weight))
            bm25 = dict(db.execute("SELECT rowid, -bm25(chunks, 2.0, 0.0, 1.0) FROM chunks WHERE chunks MATCH ?",
                                   (" OR ".join(terms),)))
            def rank_key(rowid: int) -> tuple[float, float]:
                coverage_bucket = round(coverage[rowid], 2)
                return coverage_bucket, bm25[rowid]
            best = sorted(bm25, key=rank_key, reverse=True)[:k]
            id_list = ",".join(map(str, best))
            chunks = {rowid: (title, page, text) for rowid, title, page, text in db.execute(
                f"SELECT rowid, title, page, text FROM chunks WHERE rowid IN ({id_list})")}
    except sqlite3.Error as e:
        raise ToolError(f"paper index unavailable ({e}); run scripts/ingest_papers.py") from e
    ranked = [chunks[rowid] for rowid in best]
    return [(title, f"{title}, p. {page}", text) for title, page, text in ranked]


def web_search(query: str, api_key: str, max_results: int = 4, timeout: float = 15.0) -> list[tuple[str, str, str]]:
    if not api_key:
        raise ToolError("TAVILY_API_KEY is not set")
    try:
        response = requests.post("https://api.tavily.com/search", headers={"Authorization": f"Bearer {api_key}"},
                                 json={"query": query, "max_results": max_results}, timeout=timeout)
    except requests.RequestException as e:
        raise ToolError(f"web search request failed: {e}", retryable=True) from e
    if response.status_code != 200:
        raise ToolError(f"web search returned HTTP {response.status_code}: {response.text[:200]}",
                        retryable=response.status_code == 429 or response.status_code >= 500)
    try:
        payload = response.json()
    except ValueError:
        payload = None
    results = payload.get("results", []) if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise ToolError("web search returned malformed JSON", retryable=True)
    return [(item.get("title") or item["url"], item["url"], item["content"][:1200])
            for item in results if isinstance(item, dict) and item.get("url") and item.get("content")]


NO_NETWORK = (
    "import socket as _s\n"
    "def _b(*a, **k): raise OSError('network access is disabled in the sandbox')\n"
    "_s.socket = _s.create_connection = _b\n"
)


def run_python(code: str, timeout: float = 10) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "snippet.py"
        script.write_text(NO_NETWORK + code)
        try:
            proc = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp, capture_output=True, text=True,
                                  timeout=timeout, env={"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"})
        except subprocess.TimeoutExpired as e:
            raise ToolError(f"code ran longer than {timeout} s and was stopped") from e
    if proc.returncode != 0:
        raise ToolError("code raised an error:\n" + "\n".join(proc.stderr.strip().splitlines()[-6:]))
    output = proc.stdout.strip()
    return output[:4000] + ("\n...[output truncated]" if len(output) > 4000 else "")


class ToolSpec(NamedTuple):
    param: str
    description: str
    empty_message: str


TOOL_SPECS = {
    "search_papers": ToolSpec("query", "Search the 10 local AI/ML papers by keywords, e.g. 'BERT-base parameters'.",
                              "No passages in the local papers match this query."),
    "web_search": ToolSpec("query", "Search the web for recent or external facts. Returns results with URL and text.",
                           "No web results found."),
    "run_python": ToolSpec("code",
                           "Run a short Python 3 program (stdlib, no network, time-limited) that print()s its result.",
                           "The code ran but printed nothing. Use print() for the result."),
}
FALLBACKS = {"web_search": "search_papers", "search_papers": "web_search"}

CITATION = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
MAX_CITATION_RANGE = 50
USAGE_FIELDS = ("input_tokens", "output_tokens", "calls", "llm_seconds", "retry_wait_seconds", "model_used")


def source_label(title: str, location: str) -> str:
    return location if location.startswith(title) else f"{title} - {location}"


def extract_cited_ids(answer: str) -> list[int]:
    ids: list[int] = []
    for group in CITATION.findall(answer):
        for part in group.split(","):
            bounds = [int(bound) for bound in re.split(r"[-–]", part)]
            start = bounds[0]
            end = bounds[-1]
            if 0 <= end - start < MAX_CITATION_RANGE:
                ids.extend(range(start, end + 1))
            else:
                ids.extend(bounds)
    return list(dict.fromkeys(ids))


@dataclass
class RunResult:
    question: str
    answer: str = ""
    steps: list[dict] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    tool_seconds: float = 0.0
    llm_seconds: float = 0.0
    retry_wait_seconds: float = 0.0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model_used: str = ""
    hit_step_limit: bool = False
    trace_path: Path | None = None

    def record(self, attempts: list[dict]) -> tuple[str, bool]:
        id_by_location = {source["location"]: n for n, source in enumerate(self.sources, 1)}
        for attempt in attempts:
            output = attempt["output"]
            ids = []
            if isinstance(output, list):
                lines = []
                for title, location, body in output:
                    if location not in id_by_location:
                        self.sources.append({"title": title, "location": location})
                        id_by_location[location] = len(self.sources)
                    source_id = id_by_location[location]
                    ids.append(source_id)
                    lines.append(f"[{source_id}] {source_label(title, location)}\n{body}")
                output = "\n\n".join(lines)
                ids = list(dict.fromkeys(ids))
            self.steps.append({"n": len(self.steps) + 1, **attempt, "output": output, "sources": ids})
        first = attempts[0]
        last = attempts[-1]
        last_output = self.steps[-1]["output"]
        if last["status"] in ("ok", "fallback", "empty"):
            note = f"NOTE: {last['note']}\n\n" if last["note"] else ""
            return note + last_output, last["status"] == "empty"
        if last is not first:
            return (f"'{first['tool']}' and its fallback '{last['tool']}' both failed ({last_output}). "
                    "Answer with what you have and say what is missing."), True
        if last["status"] == "rejected":
            return last_output, True
        return f"Tool error: {last_output}", True

    def tools_used(self) -> list[str]:
        return [step["tool"] for step in self.steps if step["status"] in ("ok", "fallback")]

    def finish(self, answer: str, trace_dir: Path) -> None:
        worked = {step["tool"] for step in self.steps if step["status"] in ("ok", "fallback", "empty")}
        failed = dict.fromkeys(step["tool"] for step in self.steps
                               if step["status"] == "error" and step["tool"] not in worked)
        lower = answer.lower()
        missing = [tool for tool in failed if tool not in lower and tool.replace("_", " ") not in lower]
        if missing:
            answer += f"\n\nNote: {', '.join(missing)} failed during this run, so this answer may be incomplete."
        cited = sorted(n for n in extract_cited_ids(answer) if 1 <= n <= len(self.sources))
        if cited:
            answer += SOURCES_HEADING + "\n" + "\n".join(f"[{n}] {source_label(**self.sources[n - 1])}" for n in cited)
        self.answer = answer
        trace_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = trace_dir / f"trace-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
        trace = {
            "question": self.question,
            "answer": self.answer,
            "steps": self.steps,
            "sources": [{"id": n, **source} for n, source in enumerate(self.sources, 1)],
            "tools_used": self.tools_used(),
            "seconds": round(self.seconds, 2),
            "tool_seconds": round(self.tool_seconds, 2),
            "usage": {name: getattr(self, name) for name in USAGE_FIELDS},
        }
        self.trace_path.write_text(json.dumps(trace, indent=2))


RETRY_CODES = {429, 500, 502, 503, 504}
LLM_RETRY_DELAY = 2.0
SYSTEM = """You are a research assistant. Never answer facts from memory; gather evidence with the tools.
Emit independent search calls in parallel in one turn. You have at most {max_calls} tool calls.
For facts from the 10 local papers (Transformer, BERT, GPT-3, ResNet, LoRA, Adam, Chinchilla, ReAct, Toolformer, RAG),
refine search_papers keywords if a query misses; use web_search only for external facts or when search_papers fails.
Never do arithmetic in your head: call run_python and report its inputs. Cite inline with exact [N] IDs from tool
outputs. Direct answer first, then at most one short paragraph. If a tool failed or returned no fact, do NOT supply
it from memory; say what is unverified."""
OUT_OF_CALLS = "You have used all your tool calls. Write the final answer now from the evidence above."


def _function_response(call: types.FunctionCall, text: str, is_error: bool) -> types.Part:
    return types.Part(function_response=types.FunctionResponse(
        id=call.id, name=call.name, response={"error" if is_error else "result": text}))


def _injected_failure(tool_name: str):
    def fail(_arg: str):
        raise ToolError(f"injected failure for testing ({tool_name})", retryable=tool_name == "web_search")
    return fail


class Agent:
    def __init__(self, *, api_key=None, tavily_key=None, model=None, fallback_models=None, max_tool_calls=None,
                 retries=2, backoff=1.0, python_timeout=10, max_unknown=0.4, fail_tools=None,
                 paper_db=DEFAULT_DB, trace_dir=ROOT / "traces", client=None, tools=None, sleep=time.sleep):
        if tavily_key is None:
            tavily_key = os.getenv("TAVILY_API_KEY", "")
        if fallback_models is None:
            fallback_models = _csv_env("AGENT_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.5-flash")
        main_model = model or os.getenv("AGENT_MODEL") or "gemini-3.5-flash-lite"
        if max_tool_calls is None:
            max_tool_calls = int(os.getenv("AGENT_MAX_TOOL_CALLS") or 6)
        if fail_tools is None:
            fail_tools = _csv_env("AGENT_FAIL_TOOLS", "")
        if tools is None:
            resolved_tools = {
                "search_papers": lambda query: search_papers(query, paper_db, max_unknown=max_unknown),
                "web_search": lambda query: web_search(query, tavily_key),
                "run_python": lambda code: run_python(code, python_timeout),
            }
        else:
            resolved_tools = dict(tools)
        for name in fail_tools:
            if name in resolved_tools:
                resolved_tools[name] = _injected_failure(name)
        self.models = list(dict.fromkeys([main_model, *fallback_models]))
        self.max_tool_calls = max_tool_calls
        self.retries = retries
        self.backoff = backoff
        self.trace_dir = trace_dir
        self.sleep = sleep
        self.tools = resolved_tools
        self._active = 0
        declarations = [
            types.FunctionDeclaration(name=name, description=spec.description, parameters_json_schema={
                "type": "object", "properties": {spec.param: {"type": "string"}}, "required": [spec.param]})
            for name, spec in TOOL_SPECS.items() if name in self.tools
        ]
        self._tool_cfg = [types.Tool(function_declarations=declarations)]
        if client is None:
            if api_key is None:
                api_key = os.getenv("GEMINI_API_KEY", "")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))
        self.client = client

    def ask(self, question: str, on_step=None) -> RunResult:
        start = time.perf_counter()
        result = RunResult(question)
        seen = set()
        used = 0
        contents = [types.Content(role="user", parts=[types.Part(text=question)])]
        while True:
            result.hit_step_limit = used >= self.max_tool_calls
            response = self._generate_nonempty(contents, result, result.hit_step_limit)
            calls = response.function_calls or []
            if result.hit_step_limit or not calls:
                break
            batch = calls[:self.max_tool_calls - used]
            used += len(batch)
            parts = self._run_tools(batch, seen, result, on_step)
            parts += [_function_response(call, OUT_OF_CALLS, True) for call in calls[len(batch):]]
            if used >= self.max_tool_calls:
                parts.append(types.Part(text=OUT_OF_CALLS))
            contents += [response.candidates[0].content, types.Content(role="user", parts=parts)]
        result.seconds = time.perf_counter() - start
        result.finish((response.text or "").strip(), self.trace_dir)
        return result

    def _check(self, call: types.FunctionCall, seen: set[tuple[str, str]]) -> str | None:
        if call.name not in self.tools:
            return f"unknown tool '{call.name}'. Available: {', '.join(self.tools)}."
        param = TOOL_SPECS[call.name].param
        args = call.args or {}
        value = args.get(param) if len(args) == 1 else None
        if not isinstance(value, str) or not value.strip():
            return f"invalid arguments for '{call.name}': expected {{\"{param}\": \"<non-empty text>\"}}. Fix them."
        key = (call.name, " ".join(value.lower().split()))
        if key in seen:
            return "you already made this exact call; its result is above. Use it or try a different query."
        seen.add(key)
        return None

    def _run_tools(self, calls, seen, result: RunResult, on_step) -> list[types.Part]:
        start = time.perf_counter()
        first_new_step = len(result.steps)
        problems = [self._check(call, seen) for call in calls]
        broken = frozenset(step["tool"] for step in result.steps
                           if step["status"] == "error" and step["tool"] in FALLBACKS)
        parts = []
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            jobs = []
            for call, problem in zip(calls, problems):
                if problem:
                    jobs.append(None)
                else:
                    arg_value = call.args[TOOL_SPECS[call.name].param]
                    jobs.append(pool.submit(self._call_with_fallback, call.name, arg_value, broken))
            for call, problem, job in zip(calls, problems, jobs):
                if job is None:
                    attempts = [{"tool": call.name, "args": dict(call.args or {}), "status": "rejected",
                                 "output": problem, "note": "", "attempts": 1, "seconds": 0.0}]
                else:
                    attempts = job.result()
                parts.append(_function_response(call, *result.record(attempts)))
        result.tool_seconds += time.perf_counter() - start
        if on_step:
            for step in result.steps[first_new_step:]:
                on_step(step)
        return parts

    def _call_with_fallback(self, tool_name: str, arg_value: str, broken: frozenset[str]) -> list[dict]:
        first = self._run_one_tool(tool_name, arg_value, broken)
        fallback = FALLBACKS.get(tool_name)
        if first["status"] != "error" or fallback not in self.tools:
            return [first]
        backup = self._run_one_tool(fallback, arg_value, broken)
        status = "fallback" if backup["status"] == "ok" else backup["status"]
        note = f"'{tool_name}' was unavailable, so '{fallback}' was used instead."
        return [first, backup | {"status": status, "note": note}]

    def _run_one_tool(self, tool_name: str, arg_value: str, broken: frozenset[str]) -> dict:
        spec = TOOL_SPECS[tool_name]
        step = {"tool": tool_name, "args": {spec.param: arg_value}, "status": "error",
                "output": f"skipped: '{tool_name}' already failed in this run", "note": "", "attempts": 0,
                "seconds": 0.0}
        if tool_name in broken:
            return step
        start = time.perf_counter()
        for attempt in range(1, self.retries + 2):
            try:
                output = self.tools[tool_name](arg_value)
                if output:
                    step |= {"status": "ok", "output": output}
                else:
                    step |= {"status": "empty", "output": spec.empty_message}
                break
            except ToolError as e:
                step |= {"status": "error", "output": str(e)}
                if not e.retryable or attempt > self.retries:
                    break
                self.sleep(self.backoff * 2 ** (attempt - 1))
        return step | {"attempts": attempt, "seconds": round(time.perf_counter() - start, 2)}

    def _generate_nonempty(self, contents: list[types.Content], result: RunResult, force_answer: bool):
        response = self._generate(contents, result, force_answer)
        if response.function_calls or (response.text or "").strip():
            return response
        return self._generate(contents, result, force_answer)

    def _generate(self, contents: list[types.Content], result: RunResult, force_answer: bool):
        mode = "NONE" if force_answer else "AUTO"
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM.format(max_calls=self.max_tool_calls),
            max_output_tokens=8192,
            tools=self._tool_cfg,
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=mode)),
        )
        start = time.perf_counter()
        error = None
        for model in self.models[self._active:] + self.models[:self._active]:
            for attempt in range(2):
                if attempt > 0:
                    result.retry_wait_seconds += LLM_RETRY_DELAY
                    self.sleep(LLM_RETRY_DELAY)
                try:
                    response = self.client.models.generate_content(model=model, contents=contents, config=config)
                except (httpx2.TransportError, errors.APIError) as e:
                    if isinstance(e, errors.APIError) and e.code not in RETRY_CODES:
                        raise
                    error = e
                    continue
                self._active = self.models.index(model)
                result.model_used = model
                usage = response.usage_metadata or types.GenerateContentResponseUsageMetadata()
                result.calls += 1
                result.llm_seconds += time.perf_counter() - start
                result.input_tokens += usage.prompt_token_count or 0
                result.output_tokens += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
                return response
        raise error
