"""Research agent: Gemini plans tool calls, tools run in parallel, and every fact cites a numbered source."""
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

import httpx2
import requests
from google import genai
from google.genai import errors, types

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "papers.sqlite"
RETRY_CODES = {429, 500, 502, 503, 504}
SOURCES_HEADING = "\n\nSources:"
USAGE_FIELDS = ("input_tokens", "output_tokens", "calls", "llm_seconds", "retry_wait_seconds", "model_used")

for _line in (ROOT / ".env").read_text().splitlines() if (ROOT / ".env").exists() else []:
    _k, _sep, _v = _line.partition("=")
    if _sep and not _k.strip().startswith("#"):
        os.environ.setdefault(_k.strip(), _v.strip().strip("'\""))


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
CITATION = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")


def _fts_terms(text: str) -> list[str]:
    terms = []
    for word in WORD.findall(text.lower()):
        if word in STOPWORDS:
            continue
        parts = re.split(r"[-_.]", word)
        forms = {" ".join(parts), "".join(parts)}
        if m := re.fullmatch(r"([a-z]+)(\d*)", word):
            forms.add(GREEK.get(m[1], m[1]) + m[2])
        terms.append("(" + " OR ".join(f'"{f}"' for f in sorted(forms)) + ")")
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
            hits = [{r for (r,) in db.execute("SELECT rowid FROM chunks WHERE chunks MATCH ?", (t,))} for t in terms]
            weights = [math.log((total + 1) / (len(h) + 0.5)) for h in hits]
            if not weights or sum(w for w, h in zip(weights, hits) if not h) >= max_unknown * sum(weights):
                return []
            coverage = Counter()
            for w, rowids in zip(weights, hits):
                coverage.update(dict.fromkeys(rowids, w / sum(weights)))
            bm25 = dict(db.execute("SELECT rowid, -bm25(chunks, 2.0, 0.0, 1.0) FROM chunks WHERE chunks MATCH ?",
                                   (" OR ".join(terms),)))
            best = sorted(bm25, key=lambda r: (round(coverage[r], 2), bm25[r]), reverse=True)[:k]
            rows = {r: (t, p, txt) for r, t, p, txt in db.execute(
                f"SELECT rowid, title, page, text FROM chunks WHERE rowid IN ({','.join(map(str, best))})")}
    except sqlite3.Error as e:
        raise ToolError(f"paper index unavailable ({e}); run scripts/ingest_papers.py") from e
    return [(t, f"{t}, p. {p}", txt) for t, p, txt in map(rows.get, best)]


def web_search(query: str, api_key: str, max_results: int = 4, timeout: float = 15.0) -> list[tuple[str, str, str]]:
    if not api_key:
        raise ToolError("TAVILY_API_KEY is not set")
    try:
        resp = requests.post("https://api.tavily.com/search", headers={"Authorization": f"Bearer {api_key}"},
                             json={"query": query, "max_results": max_results}, timeout=timeout)
    except requests.RequestException as e:
        raise ToolError(f"web search request failed: {e}", retryable=True) from e
    if resp.status_code != 200:
        raise ToolError(f"web search returned HTTP {resp.status_code}: {resp.text[:200]}",
                        retryable=resp.status_code == 429 or resp.status_code >= 500)
    try:
        payload = resp.json()
    except ValueError:
        payload = None
    results = payload.get("results", []) if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise ToolError("web search returned malformed JSON", retryable=True)
    return [(r.get("title") or r["url"], r["url"], r["content"][:1200])
            for r in results if isinstance(r, dict) and r.get("url") and r.get("content")]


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
    out = proc.stdout.strip()
    return out[:4000] + ("\n...[output truncated]" if len(out) > 4000 else "")


TOOL_SPECS = {
    "search_papers": ("query", "Search the 10 local AI/ML papers by keywords, e.g. 'BERT-base parameters'.",
                      "No passages in the local papers match this query."),
    "web_search": ("query", "Search the web for recent or external facts. Returns results with URL and text.",
                   "No web results found."),
    "run_python": ("code", "Run a short Python 3 program (stdlib, no network, time-limited) that print()s its result.",
                   "The code ran but printed nothing. Use print() for the result."),
}
FALLBACKS = {"web_search": "search_papers", "search_papers": "web_search"}
SYSTEM = """You are a research assistant. Never answer facts from memory; gather evidence with the tools.
Emit independent search calls in parallel in one turn. You have at most {max_calls} tool calls.
For facts from the 10 local papers (Transformer, BERT, GPT-3, ResNet, LoRA, Adam, Chinchilla, ReAct, Toolformer, RAG),
refine search_papers keywords if a query misses; use web_search only for external facts or when search_papers fails.
Never do arithmetic in your head: call run_python and report its inputs. Cite inline with exact [N] IDs from tool
outputs. Direct answer first, then at most one short paragraph. If a tool failed or returned no fact, do NOT supply
it from memory; say what is unverified."""
OUT_OF_CALLS = "You have used all your tool calls. Write the final answer now from the evidence above."


def source_label(title: str, location: str) -> str:
    return location if location.startswith(title) else f"{title} - {location}"


def extract_cited_ids(answer: str) -> list[int]:
    ids: list[int] = []
    for group in CITATION.findall(answer):
        for part in group.split(","):
            bounds = [int(b) for b in re.split(r"[-–]", part)]
            ids.extend(range(bounds[0], bounds[-1] + 1) if 0 <= bounds[-1] - bounds[0] < 50 else bounds)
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
        index = {s["location"]: n for n, s in enumerate(self.sources, 1)}
        for a in attempts:
            out, ids = a["output"], []
            if isinstance(out, list):
                lines = []
                for title, loc, body in out:
                    if loc not in index:
                        self.sources.append({"title": title, "location": loc})
                        index[loc] = len(self.sources)
                    n = index[loc]
                    ids.append(n)
                    lines.append(f"[{n}] {source_label(title, loc)}\n{body}")
                out, ids = "\n\n".join(lines), list(dict.fromkeys(ids))
            self.steps.append({"n": len(self.steps) + 1, **a, "output": out, "sources": ids})
        first, last = attempts[0], attempts[-1]
        if last["status"] in ("ok", "fallback", "empty"):
            return (f"NOTE: {last['note']}\n\n" if last["note"] else "") + out, last["status"] == "empty"
        if last is not first:
            return (f"'{first['tool']}' and its fallback '{last['tool']}' both failed ({out}). "
                    "Answer with what you have and say what is missing."), True
        return out if last["status"] == "rejected" else f"Tool error: {out}", True

    def tools_used(self) -> list[str]:
        return [s["tool"] for s in self.steps if s["status"] in ("ok", "fallback")]

    def finish(self, answer: str, trace_dir: Path) -> None:
        worked = {s["tool"] for s in self.steps if s["status"] in ("ok", "fallback", "empty")}
        failed = dict.fromkeys(s["tool"] for s in self.steps if s["status"] == "error" and s["tool"] not in worked)
        lower = answer.lower()
        missing = [t for t in failed if t not in lower and t.replace("_", " ") not in lower]
        if missing:
            answer += f"\n\nNote: {', '.join(missing)} failed during this run, so this answer may be incomplete."
        cited = sorted(n for n in extract_cited_ids(answer) if 1 <= n <= len(self.sources))
        if cited:
            answer += SOURCES_HEADING + "\n" + "\n".join(f"[{n}] {source_label(**self.sources[n - 1])}" for n in cited)
        self.answer = answer
        trace_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = trace_dir / f"trace-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
        self.trace_path.write_text(json.dumps({
            "question": self.question, "answer": self.answer, "steps": self.steps,
            "sources": [{"id": n, **s} for n, s in enumerate(self.sources, 1)],
            "tools_used": self.tools_used(), "seconds": round(self.seconds, 2),
            "tool_seconds": round(self.tool_seconds, 2),
            "usage": {k: getattr(self, k) for k in USAGE_FIELDS},
        }, indent=2))


def _attempt(tools, tool, arg, broken, fail_tools, retries, backoff, sleep) -> dict:
    step = {"tool": tool, "args": {TOOL_SPECS[tool][0]: arg}, "status": "error",
            "output": f"skipped: '{tool}' already failed in this run", "note": "", "attempts": 0, "seconds": 0.0}
    if tool in broken:
        return step
    start = time.perf_counter()
    for attempt in range(1, retries + 2):
        try:
            if tool in fail_tools:
                raise ToolError(f"injected failure for testing ({tool})", retryable=tool == "web_search")
            out = tools[tool](arg)
            step |= {"status": "ok", "output": out} if out else {"status": "empty", "output": TOOL_SPECS[tool][2]}
            break
        except ToolError as e:
            step |= {"status": "error", "output": str(e)}
            if not e.retryable or attempt > retries:
                break
            sleep(backoff * 2 ** (attempt - 1))
    return step | {"attempts": attempt, "seconds": round(time.perf_counter() - start, 2)}


def _execute_call(tools, name, arg, broken, fail_tools, retries, backoff, sleep) -> list[dict]:
    attempts = [_attempt(tools, name, arg, broken, fail_tools, retries, backoff, sleep)]
    fb = FALLBACKS.get(name)
    if attempts[0]["status"] == "error" and fb in tools:
        backup = _attempt(tools, fb, arg, broken, fail_tools, retries, backoff, sleep)
        attempts.append(backup | {"status": "fallback" if backup["status"] == "ok" else backup["status"],
                                  "note": f"'{name}' was unavailable, so '{fb}' was used instead."})
    return attempts


def _part(call: types.FunctionCall, text: str, is_error: bool) -> types.Part:
    return types.Part(function_response=types.FunctionResponse(
        id=call.id, name=call.name, response={"error" if is_error else "result": text}))


class Agent:
    def __init__(self, *, api_key=None, tavily_key=None, model=None, fallback_models=None, max_tool_calls=None,
                 retries=2, backoff=1.0, python_timeout=10, max_unknown=0.4, fail_tools=None,
                 paper_db=DEFAULT_DB, trace_dir=ROOT / "traces", client=None, tools=None, sleep=time.sleep):
        csv_env = lambda k, d: tuple(x.strip() for x in (os.getenv(k) or d).split(",") if x.strip())
        tavily_key = os.getenv("TAVILY_API_KEY", "") if tavily_key is None else tavily_key
        fallbacks = csv_env("AGENT_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.5-flash") if fallback_models is None else fallback_models
        self.models = list(dict.fromkeys([model or os.getenv("AGENT_MODEL") or "gemini-3.5-flash-lite", *fallbacks]))
        self.max_tool_calls = int(os.getenv("AGENT_MAX_TOOL_CALLS") or 6) if max_tool_calls is None else max_tool_calls
        self.fail_tools = csv_env("AGENT_FAIL_TOOLS", "") if fail_tools is None else fail_tools
        self.retries, self.backoff, self.trace_dir, self.sleep, self._active = retries, backoff, trace_dir, sleep, 0
        self.tools = tools if tools is not None else {
            "search_papers": lambda q: search_papers(q, paper_db, max_unknown=max_unknown),
            "web_search": lambda q: web_search(q, tavily_key),
            "run_python": lambda code: run_python(code, python_timeout),
        }
        decls = [types.FunctionDeclaration(name=n, description=desc, parameters_json_schema={
            "type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]})
            for n, (arg, desc, _) in TOOL_SPECS.items() if n in self.tools]
        self._tool_cfg = [types.Tool(function_declarations=decls)]
        if client is None:
            key = os.getenv("GEMINI_API_KEY", "") if api_key is None else api_key
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
            client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30_000))
        self.client = client

    def ask(self, question: str, on_step=None) -> RunResult:
        start, result, seen, used = time.perf_counter(), RunResult(question), set(), 0
        contents = [types.Content(role="user", parts=[types.Part(text=question)])]
        while True:
            result.hit_step_limit = used >= self.max_tool_calls
            resp = self._generate(contents, result, result.hit_step_limit)
            if not (resp.function_calls or (resp.text or "").strip()):
                resp = self._generate(contents, result, result.hit_step_limit)
            calls = resp.function_calls or []
            if result.hit_step_limit or not calls:
                break
            batch = calls[:self.max_tool_calls - used]
            used += len(batch)
            parts = self._run_tools(batch, seen, result, on_step)
            parts += [_part(c, OUT_OF_CALLS, True) for c in calls[len(batch):]]
            if used >= self.max_tool_calls:
                parts.append(types.Part(text=OUT_OF_CALLS))
            contents += [resp.candidates[0].content, types.Content(role="user", parts=parts)]
        result.seconds = time.perf_counter() - start
        result.finish((resp.text or "").strip(), self.trace_dir)
        return result

    def _check(self, call: types.FunctionCall, seen: set[tuple[str, str]]) -> str | None:
        if call.name not in self.tools:
            return f"unknown tool '{call.name}'. Available: {', '.join(self.tools)}."
        arg, args = TOOL_SPECS[call.name][0], call.args or {}
        val = args.get(arg) if len(args) == 1 else None
        if not isinstance(val, str) or not val.strip():
            return f"invalid arguments for '{call.name}': expected {{\"{arg}\": \"<non-empty text>\"}}. Fix them."
        key = (call.name, " ".join(val.lower().split()))
        if key in seen:
            return "you already made this exact call; its result is above. Use it or try a different query."
        seen.add(key)
        return None

    def _run_tools(self, calls, seen, result: RunResult, on_step) -> list[types.Part]:
        start, first = time.perf_counter(), len(result.steps)
        problems = [self._check(c, seen) for c in calls]
        broken = frozenset(s["tool"] for s in result.steps if s["status"] == "error" and s["tool"] in FALLBACKS)
        opts = (broken, self.fail_tools, self.retries, self.backoff, self.sleep)
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            jobs = [None if p else pool.submit(_execute_call, self.tools, c.name, c.args[TOOL_SPECS[c.name][0]], *opts)
                    for c, p in zip(calls, problems)]
            parts = [_part(c, *result.record(job.result() if job else [{
                "tool": c.name, "args": dict(c.args or {}), "status": "rejected",
                "output": p, "note": "", "attempts": 1, "seconds": 0.0}]))
                for c, p, job in zip(calls, problems, jobs)]
        result.tool_seconds += time.perf_counter() - start
        for step in result.steps[first:] if on_step else []:
            on_step(step)
        return parts

    def _generate(self, contents: list[types.Content], result: RunResult, force_answer: bool):
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM.format(max_calls=self.max_tool_calls), max_output_tokens=8192,
            tools=self._tool_cfg, tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode="NONE" if force_answer else "AUTO")))
        start, error = time.perf_counter(), None
        for model in self.models[self._active:] + self.models[:self._active]:
            for retry in (False, True):
                if retry:
                    result.retry_wait_seconds += 2.0
                    self.sleep(2.0)
                try:
                    resp = self.client.models.generate_content(model=model, contents=contents, config=config)
                except (httpx2.TransportError, errors.APIError) as e:
                    if isinstance(e, errors.APIError) and e.code not in RETRY_CODES:
                        raise
                    error = e
                    continue
                self._active, result.model_used = self.models.index(model), model
                u = resp.usage_metadata or types.GenerateContentResponseUsageMetadata()
                result.calls += 1
                result.llm_seconds += time.perf_counter() - start
                result.input_tokens += u.prompt_token_count or 0
                result.output_tokens += (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
                return resp
        raise error
