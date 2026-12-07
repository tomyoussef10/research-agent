import argparse
import csv
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import ROOT, SOURCES_HEADING, Agent, RunResult

NUMBER = re.compile(r"(-?\d[\d,]*\.?\d*(?:e[+-]?\d+)?)(?:\s*(thousand|million|billion|trillion|[kmbt])\b)?", re.I)
SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9, "trillion": 1e12, "t": 1e12}


def numbers_in(text: str) -> list[float]:
    numbers = []
    for digits, scale in NUMBER.findall(text.split(SOURCES_HEADING)[0]):
        number = float(digits.replace(",", ""))
        numbers.append(number)
        if scale:
            numbers.append(number * SCALE[scale.lower()])
    return numbers


def percent(flags: list) -> str:
    return f"{100 * sum(flags) / len(flags):.0f}%" if flags else "n/a"


def run(items: list[dict], label: str, **settings) -> list[dict]:
    agent = Agent(trace_dir=ROOT / "traces" / "eval", **settings)
    rows = []
    for i, item in enumerate(items, 1):
        print(f"[{label} {i}/{len(items)}] {item['id']}: {item['question'][:70]}")
        start = time.perf_counter()
        try:
            result = agent.ask(item["question"])
            error = ""
        except Exception as e:
            result = RunResult(item["question"])
            error = str(e)
        expected = item.get("expected")
        used = sorted(set(result.tools_used()))
        correct = None
        if expected is not None:
            numbers = numbers_in(result.answer)
            correct = any(abs(number - expected) <= max(abs(expected) * 0.02, 1e-9) for number in numbers)
        rows.append({
            "id": item["id"],
            "question": item["question"],
            "expected": expected,
            "correct": correct,
            "expected_tools": " ".join(sorted(item["tools"])),
            "tools_used": " ".join(used),
            "tool_choice_ok": set(used) == set(item["tools"]),
            "fallback_used": any(step["status"] == "fallback" for step in result.steps),
            "recovered": bool(result.answer) and not error,
            "seconds": round(time.perf_counter() - start, 1),
            "tool_seconds": round(result.tool_seconds, 2),
            "llm_seconds": round(result.llm_seconds, 2),
            "llm_calls": result.calls,
            "input_tokens": result.input_tokens,
            "model": result.model_used,
            "trace": result.trace_path or "",
            "error": error,
            "answer": result.answer.replace("\n", " ")[:600],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the agent on eval/questions.jsonl.")
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N questions.")
    parser.add_argument("--failures", action="store_true", help="Run the 10 forced-failure cases.")
    args = parser.parse_args()
    lines = (ROOT / "eval" / "questions.jsonl").read_text().splitlines()
    items = [json.loads(line) for line in lines if line.strip()]
    items = items[:args.limit or None]
    if args.failures:
        web_items = [item for item in items if "web_search" in item["tools"]][:5]
        paper_items = [item for item in items if "search_papers" in item["tools"]][:5]
        rows = (run(web_items, "web down", fail_tools=("web_search",))
                + run(paper_items, "papers down", fail_tools=("search_papers",)))
    else:
        rows = run(items, "eval")
    out = ROOT / "eval" / f"results-{'failures-' if args.failures else ''}{datetime.now():%Y%m%d-%H%M%S}.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\n" + "=" * 60)
    if args.failures:
        print(f"Recovered from injected failure: {percent([row['recovered'] for row in rows])} (target >= 80%)")
        print(f"Used a fallback tool:            {percent([row['fallback_used'] for row in rows])}")
    else:
        graded = [row["correct"] for row in rows if row["correct"] is not None]
        print(f"Correct (auto-graded {len(graded)}/{len(rows)}): {percent(graded)} (target >= 75%)")
        print(f"Correct tool choice:             {percent([row['tool_choice_ok'] for row in rows])} (target >= 85%)")
        ungraded = [row["id"] for row in rows if row["correct"] is None]
        if ungraded:
            print(f"Grade by hand in the CSV: {', '.join(ungraded)}")
    median_seconds = statistics.median(row["seconds"] for row in rows)
    print(f"Median time per question:        {median_seconds:.1f} s (target <= 20 s)")
    medians = [("llm_calls", "LLM calls"), ("input_tokens", "input tokens"),
               ("tool_seconds", "s in tools"), ("llm_seconds", "s in the LLM")]
    print("Median per question:             " + ", ".join(
        f"{statistics.median(row[key] for row in rows):g} {label}" for key, label in medians))
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
