"""Score the agent on eval/questions.jsonl against M2 targets. Usage: python eval/run_eval.py [--limit N] [--failures]"""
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
from agent import ROOT, SOURCES_HEADING, Agent, RunResult  # noqa: E402

NUMBER = re.compile(r"(-?\d[\d,]*\.?\d*(?:e[+-]?\d+)?)(?:\s*(thousand|million|billion|trillion|[kmbt])\b)?", re.I)
SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9, "trillion": 1e12, "t": 1e12}


def numbers_in(text: str) -> list[float]:
    return [v for num, sc in NUMBER.findall(text.split(SOURCES_HEADING)[0])
            for base in [float(num.replace(",", ""))]
            for v in ([base, base * SCALE[sc.lower()]] if sc else [base])]


def run(items: list[dict], label: str, **settings) -> list[dict]:
    agent, rows = Agent(trace_dir=ROOT / "traces" / "eval", **settings), []
    for i, item in enumerate(items, 1):
        print(f"[{label} {i}/{len(items)}] {item['id']}: {item['question'][:70]}")
        start = time.perf_counter()
        try:
            r, err = agent.ask(item["question"]), ""
        except Exception as e:
            r, err = RunResult(item["question"]), str(e)
        exp, used = item.get("expected"), sorted(set(r.tools_used()))
        correct = None if exp is None else any(abs(n - exp) <= max(abs(exp) * 0.02, 1e-9) for n in numbers_in(r.answer))
        rows.append({
            "id": item["id"], "question": item["question"], "expected": exp, "correct": correct,
            "expected_tools": " ".join(sorted(item["tools"])), "tools_used": " ".join(used),
            "tool_choice_ok": set(used) == set(item["tools"]),
            "fallback_used": any(s["status"] == "fallback" for s in r.steps),
            "recovered": bool(r.answer) and not err, "seconds": round(time.perf_counter() - start, 1),
            "tool_seconds": round(r.tool_seconds, 2), "llm_seconds": round(r.llm_seconds, 2),
            "llm_calls": r.calls, "input_tokens": r.input_tokens, "model": r.model_used,
            "trace": r.trace_path or "", "error": err, "answer": r.answer.replace("\n", " ")[:600],
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--failures", action="store_true")
    args = ap.parse_args()
    items = [json.loads(l) for l in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if l.strip()]
    items = items[:args.limit or None]
    if args.failures:
        rows = (run([q for q in items if "web_search" in q["tools"]][:5], "web down", fail_tools=("web_search",))
                + run([q for q in items if "search_papers" in q["tools"]][:5], "papers down",
                      fail_tools=("search_papers",)))
    else:
        rows = run(items, "eval")
    out = ROOT / "eval" / f"results-{'failures-' if args.failures else ''}{datetime.now():%Y%m%d-%H%M%S}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pct = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%" if xs else "n/a"
    print("\n" + "=" * 60)
    if args.failures:
        print(f"Recovered from injected failure: {pct([r['recovered'] for r in rows])} (target >= 80%)")
        print(f"Used a fallback tool:            {pct([r['fallback_used'] for r in rows])}")
    else:
        graded = [r["correct"] for r in rows if r["correct"] is not None]
        print(f"Correct (auto-graded {len(graded)}/{len(rows)}): {pct(graded)} (target >= 75%)")
        print(f"Correct tool choice:             {pct([r['tool_choice_ok'] for r in rows])} (target >= 85%)")
        if hand := [r["id"] for r in rows if r["correct"] is None]:
            print(f"Grade by hand in the CSV: {', '.join(hand)}")
    print(f"Median time per question:        {statistics.median(r['seconds'] for r in rows):.1f} s (target <= 20 s)")
    print("Median per question:             " + ", ".join(
        f"{statistics.median(r[k] for r in rows):g} {lbl}" for k, lbl in [
            ("llm_calls", "LLM calls"), ("input_tokens", "input tokens"),
            ("tool_seconds", "s in tools"), ("llm_seconds", "s in the LLM")]))
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
