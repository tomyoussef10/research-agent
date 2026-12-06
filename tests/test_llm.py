from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors, types

from agent.llm import AnthropicLLM, GeminiLLM, make_llm
from agent.tools import ToolSpec

from .fakes import config

SPEC = ToolSpec("search_papers", "Search papers.", "query", "Keywords.", lambda q: None)
QUESTION = [{"role": "user", "content": "How big is BERT-base?"}]


def gemini_reply(*parts, prompt=10, output=5, thoughts=2):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, candidates_token_count=output, thoughts_token_count=thoughts))


def busy(code):
    error = errors.ClientError if code < 500 else errors.ServerError
    return error(code, {"error": {"code": code, "message": "busy"}})


class FakeGemini:
    def __init__(self, **script):
        self.script = script
        self.requests = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.requests.append(SimpleNamespace(model=model, contents=contents, config=config))
        outcome = self.script[model].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def gemini(client, models=("main", "backup"), sleeps=None):
    return GeminiLLM("", list(models), client=client, sleep=(sleeps.append if sleeps is not None else lambda s: None))


def test_gemini_receives_tools_as_json_schema_and_can_be_forced_to_answer():
    client = FakeGemini(main=[gemini_reply(types.Part(text="hi")), gemini_reply(types.Part(text="done"))])
    llm = gemini(client)

    llm.create("be brief", QUESTION, [SPEC.schema()])
    llm.create("be brief", QUESTION, [SPEC.schema()], force_answer=True)

    first, forced = client.requests
    declaration = first.config.tools[0].function_declarations[0]
    assert (declaration.name, declaration.parameters_json_schema) == ("search_papers", {
        "type": "object", "properties": {"query": {"type": "string", "description": "Keywords."}},
        "required": ["query"]})
    assert first.config.system_instruction == "be brief"
    assert first.config.tool_config.function_calling_config.mode == "AUTO"
    assert forced.config.tool_config.function_calling_config.mode == "NONE"


def test_gemini_parallel_calls_round_trip_with_their_results():
    calls = gemini_reply(
        types.Part(text="planning", thought=True),
        types.Part(function_call=types.FunctionCall(id="fc-1", name="search_papers", args={"query": "BERT"})),
        types.Part(function_call=types.FunctionCall(name="web_search", args={"query": "MiniLM"})))
    client = FakeGemini(main=[calls, gemini_reply(types.Part(text="BERT is 2x [1]."))])
    llm = gemini(client)

    reply = llm.create("s", QUESTION, [SPEC.schema()])
    assert [(c["name"], c["input"]) for c in reply.tool_calls] == [
        ("search_papers", {"query": "BERT"}), ("web_search", {"query": "MiniLM"})]
    assert reply.text == "" and (reply.usage.input_tokens, reply.usage.output_tokens) == (10, 7)

    paper_id, web_id = (c["id"] for c in reply.tool_calls)
    results = [{"type": "tool_result", "tool_use_id": paper_id, "content": "[1] BERT p. 4", "is_error": False},
               {"type": "tool_result", "tool_use_id": web_id, "content": "timed out", "is_error": True}]
    final = llm.create("s", [*QUESTION, {"role": "assistant", "content": reply.blocks},
                             {"role": "user", "content": results}], [SPEC.schema()])

    sent = client.requests[1].contents
    assert sent[1] is calls.candidates[0].content
    responses = [p.function_response for p in sent[2].parts]
    assert [(r.id, r.name, r.response) for r in responses] == [
        ("fc-1", "search_papers", {"result": "[1] BERT p. 4"}), (None, "web_search", {"error": "timed out"})]
    assert final.text == "BERT is 2x [1]."


@pytest.mark.parametrize("failure", [busy(503), busy(429), httpx.ConnectTimeout("slow")])
def test_gemini_moves_to_the_next_model_when_one_stays_busy(failure):
    sleeps = []
    client = FakeGemini(main=[failure, failure], backup=[gemini_reply(types.Part(text="a")),
                                                         gemini_reply(types.Part(text="b"))])
    llm = gemini(client, sleeps=sleeps)

    first = llm.create("s", QUESTION, [SPEC.schema()])
    second = llm.create("s", QUESTION, [SPEC.schema()])

    assert [r.model for r in client.requests] == ["main", "main", "backup", "backup"]
    assert (first.text, second.text) == ("a", "b") and first.usage.model_used == "backup"
    assert sleeps == [2.0] and first.usage.retry_wait_seconds == 2.0


def test_gemini_retry_recovers_on_the_same_model():
    client = FakeGemini(main=[busy(500), gemini_reply(types.Part(text="ok"))])
    assert gemini(client).create("s", QUESTION, [SPEC.schema()]).usage.model_used == "main"


def test_gemini_does_not_retry_a_bad_request():
    client = FakeGemini(main=[busy(400)])
    with pytest.raises(errors.ClientError):
        gemini(client).create("s", QUESTION, [SPEC.schema()])
    assert len(client.requests) == 1


def test_gemini_raises_when_every_model_is_down():
    client = FakeGemini(main=[busy(503)] * 2, backup=[busy(503)] * 2)
    with pytest.raises(errors.ServerError):
        gemini(client).create("s", QUESTION, [SPEC.schema()])
    assert len(client.requests) == 4


def test_anthropic_receives_tools_and_returns_blocks():
    sent = []
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Let me look."),
                 SimpleNamespace(type="tool_use", id="tu1", name="search_papers", input={"query": "BERT"})],
        usage=SimpleNamespace(input_tokens=30, output_tokens=8), stop_reason="tool_use")
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: sent.append(kw) or response))
    llm = AnthropicLLM("", "claude-sonnet-5-5", client=client)

    reply = llm.create("s", QUESTION, [SPEC.schema()], force_answer=True)

    assert sent[0]["tools"] == [SPEC.schema()] and sent[0]["tool_choice"] == {"type": "none"}
    assert reply.text == "Let me look." and reply.tool_calls[0]["input"] == {"query": "BERT"}
    assert (reply.usage.input_tokens, reply.usage.output_tokens, reply.usage.calls) == (30, 8, 1)


def test_make_llm_checks_provider_and_key(tmp_path):
    with pytest.raises(RuntimeError, match="Unknown LLM_PROVIDER"):
        make_llm(config(tmp_path, provider="other"))
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        make_llm(config(tmp_path, provider="gemini", gemini_api_key=""))
