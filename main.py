import argparse
import sys

from agent import Agent

ICONS = {"ok": "+", "fallback": "~", "empty": "o", "error": "x", "rejected": "!"}


def print_step(step: dict) -> None:
    args = ", ".join(f"{name}={value!r}"[:90] for name, value in step["args"].items())
    tries = f" after {step['attempts']} attempts" if step["attempts"] > 1 else ""
    status = step["status"]
    print(f"  [{ICONS[status]}] step {step['n']}: {step['tool']}({args}) -> {status}{tries} ({step['seconds']:.2f} s)")
    if step["note"]:
        print(f"      note: {step['note']}")
    if status in ("error", "rejected"):
        print(f"      {step['output'].splitlines()[0][:150]}")


def run_one(agent: Agent, question: str, quiet: bool) -> None:
    print(f"\nQ: {question}\n")
    result = agent.ask(question, on_step=None if quiet else print_step)
    limit = "\n(stopped at the tool-call limit)" if result.hit_step_limit else ""
    print(f"\n{'=' * 70}\n{result.answer}\n{'=' * 70}{limit}")
    print(f"tools: {result.tool_seconds:.1f}s | llm: {result.llm_seconds:.1f}s | total: {result.seconds:.1f}s | "
          f"calls: {result.calls} | tokens: {result.input_tokens} in / {result.output_tokens} out | "
          f"model: {result.model_used}\ntrace: {result.trace_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask grounded questions across local papers, the web, and Python.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Hide per-step tool progress.")
    parser.add_argument("question", nargs="*", help="Question to ask. Omit for interactive mode.")
    argv = sys.argv[1:]
    if "-h" in argv or "--help" in argv:
        parser.parse_args(["--help"])
    quiet = any(arg in ("-q", "--quiet") for arg in argv)
    question = " ".join(arg for arg in argv if arg not in ("-q", "--quiet")).strip()
    agent = Agent()
    if question:
        run_one(agent, question, quiet)
        return
    print("Research assistant. Type a question, or 'quit'.")
    while (question := input("\n> ").strip()).lower() not in {"quit", "exit"}:
        if question:
            try:
                run_one(agent, question, quiet)
            except Exception as e:
                print(f"error: {e}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()
