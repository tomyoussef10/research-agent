"""Every tool takes one string argument and returns a ToolOutput, or raises ToolError."""

from __future__ import annotations

import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import requests


class ToolError(Exception):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class Source:
    title: str
    location: str

    @property
    def label(self) -> str:
        return self.location if self.location.startswith(self.title) else f"{self.title} - {self.location}"


@dataclass(frozen=True)
class Passage:
    source: Source
    text: str


@dataclass
class ToolOutput:
    text: str = ""
    passages: list[Passage] = field(default_factory=list)
    empty: bool = False

    @property
    def sources(self) -> list[Source]:
        return [p.source for p in self.passages]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    arg_name: str
    arg_desc: str
    fn: Callable[[str], ToolOutput]
    retryable: bool = False
    fallback: str | None = None

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {self.arg_name: {"type": "string", "description": self.arg_desc}},
                "required": [self.arg_name],
            },
        }


SCHEMA = "CREATE VIRTUAL TABLE chunks USING fts5(title, page UNINDEXED, text, tokenize='porter unicode61')"
STOPWORDS = frozenset("""
a about according an and are as at be been by can could did do does for from had has have how i in into is it
its many more much of on or paper per than that the their there these this those times to used using was were
what when where which who why will with would you
""".split())
GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "eta": "η", "theta": "θ",
         "lambda": "λ", "mu": "μ", "sigma": "σ"}
_WORD = re.compile(r"[^\W_]+(?:[-_.][^\W_]+)*")


def query_terms(text: str) -> list[str]:
    """One FTS5 expression per distinct word. Each word also matches how PDFs spell it:
    d_model -> dmodel, BERT-base -> BERTBASE, beta2 -> β2."""
    terms = []
    for word in _WORD.findall(text.lower()):
        if word in STOPWORDS:
            continue
        parts = re.split(r"[-_.]", word)
        forms = {" ".join(parts), "".join(parts)}
        if greek := re.fullmatch(r"([a-z]+)(\d*)", word):
            forms.add(GREEK.get(greek[1], greek[1]) + greek[2])
        terms.append("(" + " OR ".join(f'"{f}"' for f in sorted(forms)) + ")")
    return list(dict.fromkeys(terms))


class PaperIndex:
    """Ranks passages by how much of the query they cover, each word weighted by its rarity, then by BM25.
    A query that leans on words the papers never use (another model's name, say) comes back empty."""

    def __init__(self, db_path: Path, k: int = 4, max_unknown: float = 0.4):
        self.db_path = db_path
        self.k = k
        self.max_unknown = max_unknown

    @staticmethod
    def build(db_path: Path, rows: Iterable[tuple[str, int, str]]) -> int:
        """Write a fresh index of (title, page, text) rows and swap it in atomically. Returns the row count."""
        tmp = db_path.with_name(db_path.name + ".tmp")
        tmp.unlink(missing_ok=True)
        with closing(sqlite3.connect(tmp)) as db:
            db.execute(SCHEMA)
            db.executemany("INSERT INTO chunks VALUES (?, ?, ?)", rows)
            db.execute("INSERT INTO chunks(chunks) VALUES ('optimize')")
            db.commit()
            count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        os.replace(tmp, db_path)
        return count

    def search(self, query: str) -> ToolOutput:
        terms = query_terms(query)
        try:
            with closing(sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                passages = self._rank(db, terms) if terms else []
        except sqlite3.Error as e:
            raise ToolError(f"paper index unavailable ({e}); run scripts/ingest_papers.py") from e
        if not passages:
            return ToolOutput("No passages in the local papers match this query.", empty=True)
        return ToolOutput(passages=passages)

    def _rank(self, db: sqlite3.Connection, terms: list[str]) -> list[Passage]:
        total = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        hits = [{r for (r,) in db.execute("SELECT rowid FROM chunks WHERE chunks MATCH ?", (t,))} for t in terms]
        weights = [math.log((total + 1) / (len(h) + 0.5)) for h in hits]
        if sum(w for w, h in zip(weights, hits) if not h) >= self.max_unknown * sum(weights):
            return []
        coverage = Counter()
        for weight, rowids in zip(weights, hits):
            for r in rowids:
                coverage[r] += weight / sum(weights)
        bm25 = dict(db.execute("SELECT rowid, -bm25(chunks, 2.0, 0.0, 1.0) FROM chunks WHERE chunks MATCH ?",
                               (" OR ".join(terms),)))
        best = sorted(bm25, key=lambda r: (round(coverage[r], 2), bm25[r]), reverse=True)[:self.k]
        rows = {r: (title, page, text) for r, title, page, text in db.execute(
            f"SELECT rowid, title, page, text FROM chunks WHERE rowid IN ({','.join(map(str, best))})")}
        return [Passage(Source(title, f"{title}, p. {page}"), text) for title, page, text in map(rows.get, best)]


TAVILY_URL = "https://api.tavily.com/search"


def web_search(query: str, api_key: str, max_results: int = 4, timeout: float = 15.0) -> ToolOutput:
    if not api_key:
        raise ToolError("TAVILY_API_KEY is not set")
    try:
        resp = requests.post(TAVILY_URL, headers={"Authorization": f"Bearer {api_key}"},
                             json={"query": query, "max_results": max_results}, timeout=timeout)
    except requests.RequestException as e:
        raise ToolError(f"web search request failed: {e}", retryable=True) from e
    if resp.status_code == 429 or resp.status_code >= 500:
        raise ToolError(f"web search returned HTTP {resp.status_code}", retryable=True)
    if resp.status_code != 200:
        raise ToolError(f"web search returned HTTP {resp.status_code}: {resp.text[:200]}")
    try:
        payload = resp.json()
    except ValueError as e:
        raise ToolError("web search returned malformed JSON", retryable=True) from e
    results = payload.get("results", []) if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise ToolError("web search returned malformed JSON", retryable=True)
    passages = [Passage(Source(r.get("title") or r["url"], r["url"]), r["content"][:1200])
                for r in results if isinstance(r, dict) and r.get("url") and r.get("content")]
    if not passages:
        return ToolOutput("No web results found.", empty=True)
    return ToolOutput(passages=passages)


MAX_OUTPUT = 4000
_NO_NETWORK = """\
import socket as _s
def _blocked(*a, **k):
    raise OSError("network access is disabled in the sandbox")
_s.socket = _s.create_connection = _blocked
del _s
"""


def run_python(code: str, timeout: float = 10) -> ToolOutput:
    """A soft sandbox: isolated child interpreter, empty temp dir, time limit, no sockets."""
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "snippet.py"
        script.write_text(_NO_NETWORK + code)
        try:
            proc = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp, capture_output=True, text=True,
                                  timeout=timeout, env={"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"})
        except subprocess.TimeoutExpired as e:
            raise ToolError(f"code ran longer than {timeout} s and was stopped") from e
    if proc.returncode != 0:
        raise ToolError("code raised an error:\n" + "\n".join(proc.stderr.strip().splitlines()[-6:]))
    out = proc.stdout.strip()
    if not out:
        return ToolOutput("The code ran but printed nothing. Use print() for the result.", empty=True)
    return ToolOutput(out[:MAX_OUTPUT] + ("\n...[output truncated]" if len(out) > MAX_OUTPUT else ""))


def build_tools(cfg) -> dict[str, ToolSpec]:
    papers = PaperIndex(cfg.paper_db, max_unknown=cfg.paper_max_unknown)
    specs = [
        ToolSpec("search_papers",
                 "Search our local collection of AI/ML research papers (Transformer, BERT, GPT-3, ResNet, LoRA, "
                 "Adam, Chinchilla, ReAct, Toolformer, RAG). Use for facts, numbers, or methods stated in those "
                 "papers. Returns the best-matching passages with paper and page.",
                 "query", "Keywords to look for, e.g. 'BERT-base parameters'.", papers.search,
                 fallback="web_search"),
        ToolSpec("web_search",
                 "Search the web. Use for recent facts, releases, documentation, or anything not likely to be in "
                 "the local research papers. Returns the top results with URL and page text.",
                 "query", "A short, specific search query.",
                 lambda q: web_search(q, cfg.tavily_api_key), retryable=True, fallback="search_papers"),
        ToolSpec("run_python",
                 "Run a short Python 3 program and return what it prints. Use for arithmetic, ratios, "
                 "percentages, and unit conversions on numbers you found. Always print() the result. "
                 "Standard library only, no network, time-limited.",
                 "code", "Python code that prints its result.",
                 lambda code: run_python(code, cfg.python_timeout)),
    ]
    return {s.name: s for s in specs}
