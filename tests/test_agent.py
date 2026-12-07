import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import httpx2
import pytest
import requests
from google.genai import errors, types

from agent import Agent, ToolError, build_index, extract_cited_ids, run_python, search_papers, web_search

ATTN = "Attention Is All You Need"
BERT = "BERT: Pre-training of Deep Bidirectional Transformers"
ADAM = "Adam"
ROWS = [
    (ATTN, 3, "The encoder is composed of a stack of N = 6 identical layers."),
    (ATTN, 9, "Table 3: N dmodel dff h dk dv base 6 512 2048 8 64 64 big 6 1024 4096 16"),
    (BERT, 4, "We report results on two model sizes: BERTBASE (L=12, H=768, A=12, Total Parameters=110M)."),
    (ADAM, 2, "Good default settings are α = 0.001, β1 = 0.9, β2 = 0.999."),
    *[("Filler Paper", n, f"Unrelated text about optimization and training number {n}.") for n in range(20)],
]
NOTE = "'web_search' was unavailable, so 'search_papers' was used instead."


@pytest.fixture
def db(tmp_path):
    build_index(tmp_path / "papers.sqlite", ROWS)
    return tmp_path / "papers.sqlite"


@pytest.mark.parametrize("query,location,fact", [
    ("Transformer d_model base", f"{ATTN}, p. 9", "512"),
    ("BERT-base total parameters", f"{BERT}, p. 4", "110M"),
    ("Adam default beta2", f"{ADAM}, p. 2", "0.999"),
    ("How many layers are in the Transformer encoder?", f"{ATTN}, p. 3", "N = 6"),
    ('"BERT-base" AND NOT (OR) total:parameters', f"{BERT}, p. 4", "110M"),
])
def test_paper_search_finds_passage_and_page(db, query, location, fact):
    _, found_at, text = search_papers(query, db)[0]
    assert found_at == location
    assert fact in text


@pytest.mark.parametrize("query", ["all-MiniLM-L6-v2 training embedding dimension", "xqzv plorbt", "the of and"])
def test_paper_search_empty_for_out_of_corpus(db, query):
    assert search_papers(query, db) == []


def test_paper_index_rebuild_and_missing(db, tmp_path):
    assert build_index(db, ROWS[:2]) == 2
    assert search_papers("BERT-base parameters", db) == []
    with pytest.raises(ToolError, match="ingest_papers"):
        search_papers("BERT", tmp_path / "missing.sqlite")


def test_run_python_output_and_errors():
    assert run_python("print(175e9 / 340e6)").startswith("514.7")
    assert len(run_python("print('x' * 10_000)")) < 4100
    assert run_python("x = 2 + 2") == ""
    for code, message in [("print(", "SyntaxError"), ("print(1 / 0)", "ZeroDivisionError"),
                          ("while True: pass", "longer than 1 s"),
                          ("import socket\nsocket.create_connection(('example.org', 80))",
                           "network access is disabled")]:
        with pytest.raises(ToolError, match=message):
            run_python(code, timeout=1)


def http_reply(status=200, payload=None, text=""):
    if payload is None:
        parse_json = Mock(side_effect=ValueError("not JSON"))
    else:
        parse_json = Mock(return_value=payload)
    return Mock(status_code=status, text=text, json=parse_json)


def test_web_search_success_and_errors(monkeypatch):
    post = Mock(return_value=http_reply(payload={"results": [
        {"title": "MiniLM", "url": "https://hf.co/minilm", "content": "384-dim"},
        {"title": "empty", "url": "https://x"},
    ]}))
    monkeypatch.setattr(requests, "post", post)
    assert web_search("MiniLM dim", api_key="k") == [("MiniLM", "https://hf.co/minilm", "384-dim")]
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer k"
    post.return_value = http_reply(payload={"results": []})
    assert web_search("q", api_key="k") == []
    for failure, retryable in [(requests.Timeout("slow"), True), (requests.ConnectionError("down"), True),
                               (http_reply(503), True), (http_reply(429), True),
                               (http_reply(200, payload=None), True), (http_reply(200, payload=["list"]), True),
                               (http_reply(200, payload={"results": "bad"}), True),
                               (http_reply(401, text="bad key"), False)]:
        post.side_effect = [failure]
        with pytest.raises(ToolError) as error:
            web_search("q", api_key="k")
        assert error.value.retryable is retryable
    post.reset_mock(side_effect=True)
    with pytest.raises(ToolError, match="TAVILY_API_KEY") as error:
        web_search("q", api_key="")
    assert not error.value.retryable
    assert not post.called


def reply(*parts):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5, thoughts_token_count=2))


def busy(code):
    error_class = errors.ClientError if code < 500 else errors.ServerError
    return error_class(code, {"error": {"code": code}})


class FakeGemini:
    def __init__(self, *turns, final="final answer"):
        self.turns = list(turns)
        self.final = final
        self.requests = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.requests.append(SimpleNamespace(model=model, contents=list(contents), config=config))
        if config.tool_config.function_calling_config.mode == "NONE" or not self.turns:
            turn = self.final
        else:
            turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, str):
            return reply(types.Part(text=turn))
        if isinstance(turn, list):
            return reply(*[types.Part(function_call=types.FunctionCall(id=f"fc{n}", name=name, args=args))
                           for n, (name, args) in enumerate(turn)])
        return turn

    def results(self, request_index):
        parts = self.requests[request_index].contents[-1].parts
        return [part.function_response.response for part in parts if part.function_response]


class FakeTool:
    def __init__(self, name, fail_times=0, retryable=True, empty=False, sources=None, before=None):
        self.__name__ = name
        self.fail_times = fail_times
        self.retryable = retryable
        self.empty = empty
        self.sources = sources or {}
        self.before = before
        self.queries = []

    def __call__(self, query):
        self.queries.append(query)
        if self.before:
            self.before()
        if len(self.queries) <= self.fail_times:
            raise ToolError("simulated outage", retryable=self.retryable)
        urls = [] if self.empty else self.sources.get(query, [f"https://{self.__name__}.example/{query}"])
        return [(f"{self.__name__} page", url, f"{self.__name__} says {query}") for url in urls]


def make_agent(tmp_path, gemini, *tools, sleeps=None, **overrides):
    settings = {"trace_dir": tmp_path, "fail_tools": (), "max_tool_calls": 6, "retries": 2, "backoff": 1.0,
                "model": "main", "fallback_models": ("backup",)} | overrides
    sleep = sleeps.append if sleeps is not None else lambda seconds: None
    return Agent(client=gemini, tools={tool.__name__: tool for tool in tools}, sleep=sleep, **settings)


def test_parallel_calls_and_gemini_round_trip(tmp_path):
    barrier = threading.Barrier(2, timeout=5)
    papers = FakeTool("search_papers", before=barrier.wait)
    web = FakeTool("web_search", before=barrier.wait)
    calls = reply(
        types.Part(text="plan", thought=True),
        types.Part(function_call=types.FunctionCall(id="fc-1", name="search_papers", args={"query": "BERT"}),
                   thought_signature=b"signed"),
        types.Part(function_call=types.FunctionCall(name="web_search", args={"query": "MiniLM"})))
    gemini = FakeGemini(calls, final="BERT is 2x MiniLM [1, 2].")
    result = make_agent(tmp_path, gemini, papers, web).ask("ratio?")
    assert papers.queries == ["BERT"]
    assert web.queries == ["MiniLM"]
    assert len(gemini.requests) == 2
    assert gemini.requests[1].contents[1] is calls.candidates[0].content
    responses = [part.function_response for part in gemini.requests[1].contents[2].parts]
    assert [(response.id, response.name) for response in responses] == [("fc-1", "search_papers"), (None, "web_search")]
    assert result.answer.endswith("Sources:\n[1] search_papers page - https://search_papers.example/BERT\n"
                                  "[2] web_search page - https://web_search.example/MiniLM")
    assert (result.calls, result.input_tokens, result.output_tokens) == (2, 20, 14)


def test_canonical_citations_and_range_parsing(tmp_path):
    papers = FakeTool("search_papers", sources={"a": ["https://x/A", "https://x/B"],
                                                "b": ["https://x/B", "https://x/C"]})
    gemini = FakeGemini([("search_papers", {"query": "a"})], [("search_papers", {"query": "b"})],
                        final="C [3, 1]. [9].")
    result = make_agent(tmp_path, gemini, papers).ask("q")
    assert gemini.results(2)[0]["result"].startswith("[2] search_papers page - https://x/B")
    assert result.answer.endswith("Sources:\n[1] search_papers page - https://x/A\n"
                                  "[3] search_papers page - https://x/C")
    assert [step["sources"] for step in result.steps] == [[1, 2], [2, 3]]
    huge = 999999999999999999999999
    assert extract_cited_ids(f"x [1, 3] y [2-4] [5–6] [1-{huge}]") == [1, 3, 2, 4, 5, 6, huge]


def test_step_limit_and_agent_reuse_with_saved_trace(tmp_path):
    web = FakeTool("web_search")
    gemini = FakeGemini([("web_search", {"query": "q0"})], [("web_search", {"query": f"q{i}"}) for i in (1, 2, 3)],
                        final="best [1].")
    result = make_agent(tmp_path, gemini, web, max_tool_calls=3).ask("q")
    assert web.queries == ["q0", "q1", "q2"]
    assert result.hit_step_limit
    assert len(result.steps) == 3
    modes = [request.config.tool_config.function_calling_config.mode for request in gemini.requests]
    assert modes == ["AUTO", "AUTO", "NONE"]

    web = FakeTool("web_search")
    gemini = FakeGemini([("web_search", {"query": "x"})], "x [1].", [("web_search", {"query": "x"})], "", "z")
    agent = make_agent(tmp_path, gemini, web)
    first = agent.ask("what is x?")
    second = agent.ask("q2")
    assert web.queries == ["x", "x"]
    assert second.answer == "z"
    assert second.calls == 3
    saved = json.loads(first.trace_path.read_text())
    assert saved["question"] == "what is x?"
    assert saved["steps"][0]["sources"] == [1]
    assert saved["usage"]["calls"] == 2
    assert saved["usage"]["model_used"] == "main"


def test_retries_circuit_breaker_fallback_and_disclosure(tmp_path):
    web = FakeTool("web_search", fail_times=2)
    sleeps = []
    result = make_agent(tmp_path, FakeGemini([("web_search", {"query": "q"})]), web, sleeps=sleeps).ask("q")
    assert len(web.queries) == 3
    assert sleeps == [1.0, 2.0]
    assert result.steps[0]["attempts"] == 3

    web = FakeTool("web_search", fail_times=99)
    papers = FakeTool("search_papers")
    sleeps = []
    gemini = FakeGemini([("web_search", {"query": "a"})], [("web_search", {"query": "b"})], final="It is 4 [1].")
    result = make_agent(tmp_path, gemini, web, papers, sleeps=sleeps).ask("q")
    assert web.queries == ["a", "a", "a"]
    assert papers.queries == ["a", "b"]
    assert sleeps == [1.0, 2.0]
    assert [(step["tool"], step["status"], step["attempts"]) for step in result.steps] == [
        ("web_search", "error", 3), ("search_papers", "fallback", 1),
        ("web_search", "error", 0), ("search_papers", "fallback", 1)]
    assert result.steps[1]["note"] == NOTE
    assert "Note: web_search failed during this run" in result.answer

    gemini = FakeGemini([("web_search", {"query": "q"})], final="Web search was unavailable; papers say 4 [1].")
    agent = make_agent(tmp_path, gemini, FakeTool("web_search", fail_times=99), FakeTool("search_papers"))
    assert "Note:" not in agent.ask("q").answer


@pytest.mark.parametrize("papers,overrides,statuses,web_error,key,prefix", [
    ({}, {"fail_tools": ("web_search",)}, ["error", "fallback"], "injected failure", "result", f"NOTE: {NOTE}"),
    ({"empty": True}, {}, ["error", "empty"], "simulated outage", "error", f"NOTE: {NOTE}"),
    ({"fail_times": 99}, {}, ["error", "error"], "simulated outage", "error", "'web_search' and its fallback"),
])
def test_fallback_outcomes(tmp_path, papers, overrides, statuses, web_error, key, prefix):
    web = FakeTool("web_search", fail_times=99, retryable=False)
    gemini = FakeGemini([("web_search", {"query": "q"})])
    result = make_agent(tmp_path, gemini, web, FakeTool("search_papers", retryable=False, **papers),
                        **overrides).ask("q")
    assert [step["status"] for step in result.steps] == statuses
    assert result.steps[1]["note"] == NOTE
    assert web_error in result.steps[0]["output"]
    assert web.queries == ([] if overrides else ["q"])
    response = gemini.results(1)[0]
    assert key in response
    assert response[key].startswith(prefix)


def test_python_self_correction_and_invalid_call_rejection(tmp_path):
    gemini = FakeGemini([("run_python", {"code": "print(1/0)"})], [("run_python", {"code": "print(6 * 7)"})],
                        final="42")
    result = make_agent(tmp_path, gemini, run_python).ask("q")
    assert "ZeroDivisionError" in gemini.results(1)[0]["error"]
    assert result.answer == "42"

    web = FakeTool("web_search")
    gemini = FakeGemini([("calculator", {"x": "1"})], [("web_search", {"query": "Same  query"})],
                        [("web_search", {"query": "same query"})], [("web_search", {"q": "x"})],
                        [("web_search", {"query": "  "})])
    result = make_agent(tmp_path, gemini, web).ask("q")
    errors_sent = [gemini.results(n)[0].get("error", "") for n in range(1, 6)]
    assert "unknown tool" in errors_sent[0]
    assert errors_sent[1] == ""
    assert "already made" in errors_sent[2]
    assert "invalid arguments" in errors_sent[3]
    assert "invalid arguments" in errors_sent[4]
    assert web.queries == ["Same  query"]
    assert [step["status"] for step in result.steps].count("rejected") == 4


@pytest.mark.parametrize("failure", [busy(503), busy(429), httpx2.ConnectTimeout("slow")])
def test_gemini_model_fallback_and_errors(tmp_path, failure):
    gemini = FakeGemini(failure, failure, "a", "b")
    sleeps = []
    agent = make_agent(tmp_path, gemini, sleeps=sleeps)
    first = agent.ask("q1")
    second = agent.ask("q2")
    assert [request.model for request in gemini.requests] == ["main", "main", "backup", "backup"]
    assert first.answer == "a"
    assert second.answer == "b"
    assert first.model_used == "backup"
    assert sleeps == [2.0]


def test_gemini_retry_recovery_and_fatal_errors(tmp_path):
    gemini = FakeGemini(busy(500), "ok")
    sleeps = []
    assert make_agent(tmp_path, gemini, sleeps=sleeps).ask("q").model_used == "main"
    assert sleeps == [2.0]
    for failures in ([busy(400)], [busy(503)] * 4):
        gemini = FakeGemini(*failures)
        with pytest.raises(errors.APIError):
            make_agent(tmp_path, gemini).ask("q")
        assert len(gemini.requests) == len(failures)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        Agent(api_key="", tools={})
