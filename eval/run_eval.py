"""Run the agent on the test set and score it against the M2 success criteria.

    python eval/run_eval.py                 # all 30 questions
    python eval/run_eval.py --limit 5       # quick check
    python eval/run_eval.py --failures      # failure-injection suite (10 runs)

Writes eval/results-<time>.csv and prints a summary. Answers with "expected": null
must be graded by hand: fill in the 'correct' column in the CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import Agent, AgentResult, Config, RunTrace  # noqa: E402
from agent.core import SOURCES_HEADING  # noqa: E402

TARGETS = {"correct": 0.75, "tool_choice": 0.85, "recovery": 0.80, "median_seconds": 20, "avg_cost": 0.05}

_NUM = re.compile(r"-?\d[\d,]*\.?\d*(?:e[+-]?\d+)?", re.I)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9, "trillion": 1e12, "t": 1e12}


def numbers_in(text: str) -> list[float]:
    text = text.split(SOURCES_HEADING)[0]
    out = []
    for m in _NUM.finditer(text):
        try:
            value = float(m.group().replace(",", ""))
        except ValueError:
            continue
        out.append(value)
        after = re.match(r"\s*(thousand|million|billion|trillion|[kmbt])\b", text[m.end():], re.I)
        if after:
            out.append(value * _SCALE[after.group(1).lower()])
    return out


def is_correct(answer: str, expected) -> bool | None:
    if expected is None:
        return None
    return any(abs(n - expected) <= max(abs(expected) * 0.02, 1e-9) for n in numbers_in(answer))


def run(items: list[dict], cfg: Config, label: str) -> list[dict]:
    agent = Agent(cfg)
    rows = []
    for i, item in enumerate(items, 1):
        print(f"[{label} {i}/{len(items)}] {item['id']}: {item['question'][:70]}")
        start = time.time()
        try:
            result, error = agent.ask(item["question"]), ""
        except Exception as e:
            result, error = None, str(e)
        rows.append(score(item, result, error, time.time() - start))
    return rows


def score(item: dict, result: AgentResult | None, error: str, seconds: float) -> dict:
    trace = result.trace if result else RunTrace()
    answer = result.answer if result else ""
    used = sorted(set(trace.tools_used()))
    return {
        "id": item["id"],
        "question": item["question"],
        "expected": item.get("expected"),
        "correct": is_correct(answer, item.get("expected")),
        "expected_tools": " ".join(sorted(item["tools"])),
        "tools_used": " ".join(used),
        "tool_choice_ok": set(used) == set(item["tools"]),
        "fallback_used": any(s.status == "fallback" for s in trace.steps),
        "recovered": bool(answer) and not error,
        "seconds": round(seconds, 1),
        "tool_seconds": round(trace.tool_seconds, 2),
        "llm_seconds": round(trace.usage.llm_seconds, 2),
        "llm_calls": trace.usage.calls,
        "input_tokens": trace.usage.input_tokens,
        "model": trace.usage.model_used,
        "cost_usd": round(result.cost_usd, 4) if result else 0,
        "trace": str(result.trace_path) if result else "",
        "error": error,
        "answer": answer.replace("\n", " ")[:600],
    }


def summarize(rows: list[dict], failures: bool) -> None:
    def pct(xs):
        return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "n/a"

    print("\n" + "=" * 60)
    if failures:
        rec = [r["recovered"] for r in rows]
        print(f"Recovered from injected failure: {pct(rec)} (target >= {TARGETS['recovery']:.0%})")
        print(f"Used a fallback tool:            {pct([r['fallback_used'] for r in rows])}")
    else:
        graded = [r["correct"] for r in rows if r["correct"] is not None]
        print(f"Correct (auto-graded {len(graded)}/{len(rows)}): {pct(graded)} (target >= {TARGETS['correct']:.0%})")
        print(f"Correct tool choice:             {pct([r['tool_choice_ok'] for r in rows])} "
              f"(target >= {TARGETS['tool_choice']:.0%})")
    secs = [r["seconds"] for r in rows]
    costs = [r["cost_usd"] for r in rows]
    print(f"Median time per question:        {statistics.median(secs):.1f} s (target <= {TARGETS['median_seconds']} s)")
    print(f"Average cost per question:       ${statistics.mean(costs):.4f} (target <= ${TARGETS['avg_cost']})")
    print("Median per question:             " + ", ".join(
        f"{statistics.median(r[key] for r in rows):g} {label}" for key, label in
        [("llm_calls", "LLM calls"), ("input_tokens", "input tokens"), ("tool_seconds", "s in tools"),
         ("llm_seconds", "s in the LLM")]))
    ungraded = [r["id"] for r in rows if r["correct"] is None and not failures]
    if ungraded:
        print(f"Grade by hand in the CSV: {', '.join(ungraded)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--failures", action="store_true", help="run the failure-injection suite")
    args = parser.parse_args()

    items = [json.loads(line) for line in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if line.strip()]
    if args.limit:
        items = items[: args.limit]

    eval_traces = ROOT / "traces" / "eval"
    if args.failures:
        web_qs = [q for q in items if "web_search" in q["tools"]][:5]
        paper_qs = [q for q in items if "search_papers" in q["tools"]][:5]
        rows = run(web_qs, Config(fail_tools=frozenset({"web_search"}), trace_dir=eval_traces), "web down")
        rows += run(paper_qs, Config(fail_tools=frozenset({"search_papers"}), trace_dir=eval_traces), "papers down")
    else:
        rows = run(items, Config(trace_dir=eval_traces), "eval")

    out = ROOT / "eval" / f"results-{'failures-' if args.failures else ''}{datetime.now():%Y%m%d-%H%M%S}.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, args.failures)
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
