import json
import threading

from agent import Agent
from agent.core import extract_cited_ids
from agent.tools import ToolSpec, run_python

from .fakes import FakeSearch, ScriptedLLM, config, toolset


def make_agent(tmp_path, llm, *tools, sleeps=None, **cfg):
    return Agent(config(tmp_path, **cfg), llm=llm, tools=toolset(*tools),
                 sleep=(sleeps.append if sleeps is not None else lambda s: None))


PYTHON = ToolSpec("run_python", "python", "code", "code", run_python)


def test_parallel_calls_run_concurrently_and_answer_in_one_pass(tmp_path):
    both_running = threading.Barrier(2, timeout=5)
    papers = FakeSearch("search_papers", before=both_running.wait)
    web = FakeSearch("web_search", before=both_running.wait)
    llm = ScriptedLLM([("search_papers", {"query": "BERT"}), ("web_search", {"query": "MiniLM"})],
                      final="BERT-base is 2x MiniLM [1, 2].")

    result = make_agent(tmp_path, llm, papers, web).ask("ratio?")

    assert papers.queries == ["BERT"] and web.queries == ["MiniLM"]
    assert len(llm.requests) == 2
    assert [r["content"].split("\n")[0] for r in llm.tool_results(1)] == [
        "[1] search_papers page - https://search_papers.example/BERT",
        "[2] web_search page - https://web_search.example/MiniLM"]
    assert result.answer.endswith("Sources:\n[1] search_papers page - https://search_papers.example/BERT\n"
                                  "[2] web_search page - https://web_search.example/MiniLM")


def test_citation_numbers_stay_the_same_across_tools_and_turns(tmp_path):
    papers = FakeSearch("search_papers", sources={"a": ["https://x/A", "https://x/B"],
                                                  "b": ["https://x/B", "https://x/C"]})
    llm = ScriptedLLM([("search_papers", {"query": "a"})], [("search_papers", {"query": "b"})],
                      final="C says so [3].")

    result = make_agent(tmp_path, llm, papers).ask("q")

    second = llm.tool_results(2)[0]["content"]
    assert second.startswith("[2] search_papers page - https://x/B")
    assert "[3] search_papers page - https://x/C" in second
    assert result.answer == "C says so [3].\n\nSources:\n[3] search_papers page - https://x/C"
    assert [s.sources for s in result.trace.steps] == [[1, 2], [2, 3]]


def test_grouped_and_ranged_citations_all_reach_the_source_list(tmp_path):
    urls = [f"https://x/{n}" for n in range(1, 6)]
    papers = FakeSearch("search_papers", sources={"q": urls})
    llm = ScriptedLLM([("search_papers", {"query": "q"})], final="One [1, 3], two [2-4], again [3]. Not a source [9].")

    answer = make_agent(tmp_path, llm, papers).ask("q").answer

    assert extract_cited_ids("x [1, 3] y [2-4] z [3] [5–6]") == [1, 3, 2, 4, 5, 6]
    listed = answer.split("Sources:\n")[1].splitlines()
    assert listed == [f"[{n}] search_papers page - https://x/{n}" for n in (1, 2, 3, 4)]


def test_step_limit_forces_a_final_answer_from_the_evidence(tmp_path):
    web = FakeSearch("web_search")
    llm = ScriptedLLM(*[[("web_search", {"query": f"q{i}"})] for i in range(10)], final="best effort [1].")

    result = make_agent(tmp_path, llm, web, max_tool_calls=3).ask("q")

    assert result.hit_step_limit and len(result.trace.steps) == 3
    assert [r["force_answer"] for r in llm.requests] == [False, False, False, True]
    assert result.answer.startswith("best effort [1].")


def test_extra_calls_past_the_limit_are_refused_not_run(tmp_path):
    web = FakeSearch("web_search")
    llm = ScriptedLLM([("web_search", {"query": f"q{i}"}) for i in range(4)])

    result = make_agent(tmp_path, llm, web, max_tool_calls=2).ask("q")

    assert web.queries == ["q0", "q1"] and result.hit_step_limit
    assert [r["is_error"] for r in llm.tool_results(1)] == [False, False, True, True]


def test_trace_is_saved_as_json(tmp_path):
    llm = ScriptedLLM([("web_search", {"query": "x"})], final="x is y [1].")

    result = make_agent(tmp_path, llm, FakeSearch("web_search")).ask("what is x?")

    saved = json.loads(result.trace_path.read_text())
    assert saved["question"] == "what is x?" and saved["answer"] == result.answer
    assert saved["steps"][0]["tool"] == "web_search" and saved["steps"][0]["sources"] == [1]
    assert saved["sources"] == [{"id": 1, "title": "web_search page", "location": "https://web_search.example/x"}]
    assert saved["usage"]["calls"] == 2


def test_one_agent_answers_several_questions_with_fresh_guards(tmp_path):
    web = FakeSearch("web_search")
    llm = ScriptedLLM([("web_search", {"query": "x"})], "first", [("web_search", {"query": "x"})], "second")
    agent = make_agent(tmp_path, llm, web)

    first, second = agent.ask("q1"), agent.ask("q2")

    assert web.queries == ["x", "x"]
    assert (first.answer, second.answer) == ("first", "second")
    assert [s.sources for s in second.trace.steps] == [[1]]


def test_retries_with_exponential_backoff(tmp_path):
    web, sleeps = FakeSearch("web_search", fail_times=2), []
    result = make_agent(tmp_path, ScriptedLLM([("web_search", {"query": "q"})]), web, sleeps=sleeps).ask("q")

    assert len(web.queries) == 3 and sleeps == [1.0, 2.0]
    assert result.trace.steps[0].status == "ok" and result.trace.steps[0].attempts == 3


def test_dead_tool_falls_back_and_the_answer_discloses_it(tmp_path):
    web = FakeSearch("web_search", fallback="search_papers", fail_times=99)
    papers = FakeSearch("search_papers", fallback="web_search")
    llm = ScriptedLLM([("web_search", {"query": "q"})], final="The answer is 4 [1].")

    result = make_agent(tmp_path, llm, web, papers).ask("q")

    assert [(s.tool, s.status) for s in result.trace.steps] == [("web_search", "error"), ("search_papers", "fallback")]
    assert result.trace.steps[1].note == "'web_search' was unavailable, so 'search_papers' was used instead."
    assert llm.tool_results(1)[0]["content"].startswith("NOTE: 'web_search' was unavailable")
    assert "Note: web_search failed during this run" in result.answer
    assert result.trace.tools_used() == ["search_papers"]


def test_no_extra_disclosure_when_the_answer_already_mentions_the_tool(tmp_path):
    web = FakeSearch("web_search", fallback="search_papers", fail_times=99)
    llm = ScriptedLLM([("web_search", {"query": "q"})], final="Web search was unavailable; papers say 4 [1].")

    answer = make_agent(tmp_path, llm, web, FakeSearch("search_papers")).ask("q").answer

    assert "Note:" not in answer


def test_a_dead_tool_is_not_retried_again_in_the_same_run(tmp_path):
    web, sleeps = FakeSearch("web_search", fallback="search_papers", fail_times=99), []
    papers = FakeSearch("search_papers")
    llm = ScriptedLLM([("web_search", {"query": "a"})], [("web_search", {"query": "b"})])

    result = make_agent(tmp_path, llm, web, papers, sleeps=sleeps).ask("q")

    assert web.queries == ["a", "a", "a"] and sleeps == [1.0, 2.0]
    assert papers.queries == ["a", "b"]
    assert [s.status for s in result.trace.steps] == ["error", "fallback", "error", "fallback"]
    assert result.trace.steps[2].attempts == 0


def test_empty_fallback_keeps_its_note(tmp_path):
    web = FakeSearch("web_search", fallback="search_papers", fail_times=99, retryable=False)
    papers = FakeSearch("search_papers", empty=True)
    llm = ScriptedLLM([("web_search", {"query": "q"})])

    result = make_agent(tmp_path, llm, web, papers).ask("q")

    step = result.trace.steps[1]
    assert (step.status, step.note) == ("empty", "'web_search' was unavailable, so 'search_papers' was used instead.")
    reply = llm.tool_results(1)[0]
    assert reply["is_error"] and reply["content"].startswith("NOTE: 'web_search' was unavailable")


def test_both_search_tools_down(tmp_path):
    web = FakeSearch("web_search", fallback="search_papers", fail_times=99, retryable=False)
    papers = FakeSearch("search_papers", fallback="web_search", fail_times=99, retryable=False)
    llm = ScriptedLLM([("web_search", {"query": "q"})], final="Both searches failed.")

    result = make_agent(tmp_path, llm, web, papers).ask("q")

    assert "both failed" in llm.tool_results(1)[0]["content"]
    assert result.trace.steps[1].note and result.trace.steps[1].status == "error"


def test_injected_failure_uses_the_fallback(tmp_path):
    llm = ScriptedLLM([("web_search", {"query": "q"})])
    result = make_agent(tmp_path, llm, FakeSearch("web_search", fallback="search_papers"),
                        FakeSearch("search_papers"), fail_tools=frozenset({"web_search"})).ask("q")

    assert [s.status for s in result.trace.steps] == ["error", "fallback"]
    assert "injected failure" in result.trace.steps[0].output


def test_python_errors_go_back_to_the_model_so_it_can_fix_its_code(tmp_path):
    llm = ScriptedLLM([("run_python", {"code": "print(1/0)"})], [("run_python", {"code": "print(6 * 7)"})],
                      final="42")

    result = make_agent(tmp_path, llm, PYTHON).ask("q")

    assert "ZeroDivisionError" in llm.tool_results(1)[0]["content"]
    assert [s.status for s in result.trace.steps] == ["error", "ok"] and result.trace.steps[1].output == "42"
    assert result.answer == "42"


def test_duplicate_call_is_blocked(tmp_path):
    web = FakeSearch("web_search")
    llm = ScriptedLLM([("web_search", {"query": "Same  query"})], [("web_search", {"query": "same query"})])

    result = make_agent(tmp_path, llm, web).ask("q")

    assert web.queries == ["Same  query"]
    assert "already made this exact call" in llm.tool_results(2)[0]["content"]
    assert result.trace.steps[1].status == "rejected"


def test_bad_arguments_are_rejected_then_the_tool_is_blocked(tmp_path):
    web = FakeSearch("web_search")
    llm = ScriptedLLM([("web_search", {"q": "x"})], [("web_search", {"query": "  "})],
                      [("web_search", {"query": "fine"})])

    result = make_agent(tmp_path, llm, web).ask("q")

    assert "invalid arguments" in llm.tool_results(1)[0]["content"]
    assert "too many times" in llm.tool_results(3)[0]["content"]
    assert web.queries == [] and {s.status for s in result.trace.steps} == {"rejected"}


def test_unknown_tool_is_rejected(tmp_path):
    llm = ScriptedLLM([("calculator", {"x": "1"})])
    make_agent(tmp_path, llm, FakeSearch("web_search")).ask("q")
    assert "unknown tool 'calculator'" in llm.tool_results(1)[0]["content"]


def test_huge_citation_range_does_not_overflow():
    from agent.core import extract_cited_ids
    assert extract_cited_ids("See [1-999999999999999999999999] and [2, 4-5].") == [
        1, 999999999999999999999999, 2, 4, 5]
