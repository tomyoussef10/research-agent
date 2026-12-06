"""Usage: python main.py [-q] ["your question"]"""
import sys

from agent import Agent

ICONS = {"ok": "+", "fallback": "~", "empty": "o", "error": "x", "rejected": "!"}


def print_step(s: dict) -> None:
    args = ", ".join(f"{k}={v!r}"[:90] for k, v in s["args"].items())
    tries = f" after {s['attempts']} attempts" if s["attempts"] > 1 else ""
    print(f"  [{ICONS[s['status']]}] step {s['n']}: {s['tool']}({args}) -> {s['status']}{tries} ({s['seconds']:.2f} s)")
    if s["note"]:
        print(f"      note: {s['note']}")
    if s["status"] in ("error", "rejected"):
        print(f"      {s['output'].splitlines()[0][:150]}")


def run_one(agent: Agent, question: str, quiet: bool) -> None:
    print(f"\nQ: {question}\n")
    r = agent.ask(question, on_step=None if quiet else print_step)
    limit = "\n(stopped at the tool-call limit)" if r.hit_step_limit else ""
    print(f"\n{'=' * 70}\n{r.answer}\n{'=' * 70}{limit}")
    print(f"tools: {r.tool_seconds:.1f}s | llm: {r.llm_seconds:.1f}s | total: {r.seconds:.1f}s | calls: {r.calls} | "
          f"tokens: {r.input_tokens} in / {r.output_tokens} out | model: {r.model_used}\ntrace: {r.trace_path}")


def main() -> None:
    raw = sys.argv[1:]
    quiet = "-q" in raw or "--quiet" in raw
    question = " ".join(a for a in raw if a not in ("-q", "--quiet")).strip()
    agent = Agent()
    if question:
        return run_one(agent, question, quiet)
    print("Research assistant. Type a question, or 'quit'.")
    while (q := input("\n> ").strip()).lower() not in {"quit", "exit"}:
        if q:
            try:
                run_one(agent, q, quiet)
            except Exception as e:
                print(f"error: {e}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()
