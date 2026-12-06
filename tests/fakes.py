from __future__ import annotations

import copy

from agent import Config
from agent.llm import LLMReply
from agent.tools import Passage, Source, ToolError, ToolOutput, ToolSpec


def config(tmp_path, **overrides) -> Config:
    settings = {"trace_dir": tmp_path, "fail_tools": frozenset(), "max_tool_calls": 6, "retries": 2,
                "backoff_seconds": 1.0}
    return Config(**(settings | overrides))


class ScriptedLLM:
    """Replays turns in order. A turn is a list of (tool, args) calls made together, or a text answer.
    After the last turn, or when the agent forces an answer, it replies with `final`."""

    def __init__(self, *turns: list[tuple[str, dict]] | str, final: str = "final answer"):
        self.turns = list(turns)
        self.final = final
        self.requests: list[dict] = []
        self._n = 0

    def create(self, system, messages, tools, force_answer=False):
        self.requests.append({"messages": copy.deepcopy(messages), "force_answer": force_answer})
        turn = self.turns.pop(0) if self.turns else self.final
        if isinstance(turn, str) or force_answer:
            return LLMReply([{"type": "text", "text": turn if isinstance(turn, str) else self.final}], "end_turn")
        blocks = []
        for name, args in turn:
            self._n += 1
            blocks.append({"type": "tool_use", "id": f"t{self._n}", "name": name, "input": args})
        return LLMReply(blocks, "tool_use")

    def tool_results(self, turn: int) -> list[dict]:
        """The tool_result blocks the LLM received before making request number `turn` (0-based)."""
        return [b for b in self.requests[turn]["messages"][-1]["content"] if b["type"] == "tool_result"]


class FakeSearch:
    def __init__(self, name: str, fallback: str | None = None, fail_times: int = 0, retryable: bool = True,
                 empty: bool = False, sources: dict[str, list[str]] | None = None, before=None):
        self.name, self.fail_times, self.retryable, self.empty = name, fail_times, retryable, empty
        self.sources = sources or {}
        self.before = before
        self.queries: list[str] = []
        self.spec = ToolSpec(name, f"fake {name}", "query", "query", self.run, retryable=retryable,
                             fallback=fallback)

    def run(self, query: str) -> ToolOutput:
        self.queries.append(query)
        if self.before:
            self.before()
        if len(self.queries) <= self.fail_times:
            raise ToolError("simulated outage", retryable=self.retryable)
        if self.empty:
            return ToolOutput("nothing found", empty=True)
        urls = self.sources.get(query, [f"https://{self.name}.example/{query}"])
        return ToolOutput(passages=[Passage(Source(f"{self.name} page", url), f"{self.name} says {query}")
                                    for url in urls])


def toolset(*tools: FakeSearch | ToolSpec) -> dict[str, ToolSpec]:
    specs = [getattr(t, "spec", t) for t in tools]
    return {s.name: s for s in specs}
