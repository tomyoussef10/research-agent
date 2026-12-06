"""Command-line interface.

    python main.py "How many times more parameters does GPT-3 have than BERT-large?"
    python main.py            # interactive mode
"""

from __future__ import annotations

import argparse
import sys

from agent import Agent, Step

ICONS = {"ok": "+", "fallback": "~", "empty": "o", "error": "x", "rejected": "!"}


def print_step(step: Step) -> None:
    args = ", ".join(f"{k}={v!r}"[:90] for k, v in step.args.items())
    retries = f" after {step.attempts} attempts" if step.attempts > 1 else ""
    print(f"  [{ICONS[step.status]}] step {step.n}: {step.tool}({args}) -> {step.status}{retries}"
          f" ({step.seconds:.2f} s)")
    if step.note:
        print(f"      note: {step.note}")
    if step.status in ("error", "rejected"):
        print(f"      {step.output.splitlines()[0][:150]}")


def answer(agent: Agent, question: str, quiet: bool) -> None:
    print(f"\nQ: {question}\n")
    result = agent.ask(question, on_step=None if quiet else print_step)
    trace, usage = result.trace, result.trace.usage
    print(f"\n{'=' * 70}\n{result.answer}\n{'=' * 70}")
    if result.hit_step_limit:
        print("(stopped at the tool-call limit)")
    print(f"tools: {trace.tool_seconds:.1f}s | llm: {usage.llm_seconds:.1f}s | total: {trace.seconds:.1f}s | "
          f"calls: {usage.calls} | tokens: {usage.input_tokens} in / {usage.output_tokens} out | "
          f"model: {usage.model_used} | est. cost ${result.cost_usd:.4f}")
    print(f"trace: {result.trace_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-tool research assistant agent")
    parser.add_argument("question", nargs="*", help="question to answer (omit for interactive mode)")
    parser.add_argument("-q", "--quiet", action="store_true", help="hide the step-by-step tool log")
    args = parser.parse_args()
    agent = Agent()

    if args.question:
        answer(agent, " ".join(args.question), args.quiet)
        return

    print("Research assistant. Type a question, or 'quit'.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"quit", "exit"}:
            break
        if question:
            try:
                answer(agent, question, args.quiet)
            except Exception as e:
                print(f"error: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
