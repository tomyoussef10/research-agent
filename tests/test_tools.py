import pytest
import requests

from agent import tools
from agent.tools import PaperIndex, ToolError, run_python, web_search


ROWS = [
    ("Attention Is All You Need", 3, "The encoder is composed of a stack of N = 6 identical layers."),
    ("Attention Is All You Need", 9, "Table 3: N dmodel dff h dk dv base 6 512 2048 8 64 64 big 6 1024 4096 16"),
    ("BERT: Pre-training of Deep Bidirectional Transformers", 4,
     "We report results on two model sizes: BERTBASE (L=12, H=768, A=12, Total Parameters=110M)."),
    ("Adam: A Method for Stochastic Optimization", 2, "Good default settings are α = 0.001, β1 = 0.9, β2 = 0.999."),
    *[("Filler Paper", n, f"Unrelated text about optimization and training number {n}.") for n in range(20)],
]


@pytest.fixture
def index(tmp_path):
    PaperIndex.build(tmp_path / "papers.sqlite", ROWS)
    return PaperIndex(tmp_path / "papers.sqlite")


@pytest.mark.parametrize("query,location,fact", [
    ("Transformer d_model base", "Attention Is All You Need, p. 9", "512"),
    ("BERT-base total parameters", "BERT: Pre-training of Deep Bidirectional Transformers, p. 4", "110M"),
    ("Adam default beta2", "Adam: A Method for Stochastic Optimization, p. 2", "0.999"),
    ("How many layers are in the Transformer encoder?", "Attention Is All You Need, p. 3", "N = 6"),
    ('"BERT-base" AND NOT (OR) total:parameters', "BERT: Pre-training of Deep Bidirectional Transformers, p. 4", "110M"),
])
def test_paper_search_finds_the_passage_and_cites_its_page(index, query, location, fact):
    top = index.search(query).passages[0]
    assert top.source.location == location and fact in top.text


@pytest.mark.parametrize("query", ["all-MiniLM-L6-v2 output embedding dimension", "xqzv plorbt", "the of and"])
def test_paper_search_is_empty_for_things_the_papers_never_mention(index, query):
    assert index.search(query).empty


def test_paper_index_rebuild_replaces_the_old_index(tmp_path):
    path = tmp_path / "papers.sqlite"
    PaperIndex.build(path, ROWS)
    assert PaperIndex.build(path, ROWS[:2]) == 2
    assert PaperIndex(path).search("BERT-base parameters").empty


def test_missing_paper_index_is_a_tool_error(tmp_path):
    with pytest.raises(ToolError, match="ingest_papers"):
        PaperIndex(tmp_path / "missing.sqlite").search("BERT")


def test_python_prints_result():
    assert run_python("print(175e9 / 340e6)").text.startswith("514.7")


def test_python_without_output_is_empty():
    assert run_python("x = 2 + 2").empty


def test_python_errors_are_reported():
    with pytest.raises(ToolError, match="SyntaxError"):
        run_python("print(")


def test_python_timeout():
    with pytest.raises(ToolError, match="longer than 1 s"):
        run_python("while True: pass", timeout=1)


def test_python_network_is_blocked():
    with pytest.raises(ToolError, match="network access is disabled"):
        run_python("import socket\nsocket.create_connection(('example.org', 80))")


def test_python_output_is_capped():
    assert len(run_python("print('x' * 10_000)").text) < 4100


class FakeResponse:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self.payload, self.text = status, payload, text

    def json(self):
        if self.payload is None:
            raise ValueError("not JSON")
        return self.payload


@pytest.fixture
def http(monkeypatch):
    sent = []

    def respond_with(response):
        def post(url, **kwargs):
            sent.append(kwargs)
            if isinstance(response, Exception):
                raise response
            return response
        monkeypatch.setattr(tools.requests, "post", post)
        return sent
    return respond_with


def test_web_search_returns_cited_results(http):
    sent = http(FakeResponse(payload={"results": [
        {"title": "MiniLM card", "url": "https://hf.co/minilm", "content": "384-dimensional dense vectors"},
        {"title": "no content", "url": "https://x"}]}))

    out = web_search("MiniLM dimension", api_key="k")

    assert [(p.source.title, p.source.location, p.text) for p in out.passages] == [
        ("MiniLM card", "https://hf.co/minilm", "384-dimensional dense vectors")]
    assert sent[0]["json"] == {"query": "MiniLM dimension", "max_results": 4}
    assert sent[0]["headers"]["Authorization"] == "Bearer k" and sent[0]["timeout"] == 15.0


@pytest.mark.parametrize("response,retryable", [
    (requests.Timeout("slow"), True),
    (requests.ConnectionError("down"), True),
    (FakeResponse(503), True),
    (FakeResponse(429), True),
    (FakeResponse(200, payload=None), True),
    (FakeResponse(200, payload=["not", "a", "dict"]), True),
    (FakeResponse(200, payload={"results": "not-a-list"}), True),
    (FakeResponse(401, text="bad key"), False),
])
def test_web_search_errors_say_whether_a_retry_can_help(http, response, retryable):
    http(response)
    with pytest.raises(ToolError) as err:
        web_search("q", api_key="k")
    assert err.value.retryable is retryable


def test_web_search_with_no_results_is_empty(http):
    http(FakeResponse(payload={"results": []}))
    assert web_search("q", api_key="k").empty


def test_web_search_without_key_fails_without_calling_out(http):
    sent = http(FakeResponse(payload={"results": []}))
    with pytest.raises(ToolError, match="TAVILY_API_KEY") as err:
        web_search("q", api_key="")
    assert not err.value.retryable and sent == []
