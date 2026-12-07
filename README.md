# Multi-tool research assistant agent

PRV 201 Frontiers of Technology, Track A (Build), M5 final build. [DESIGN.md](DESIGN.md) has the design
and the evaluation. Open [presentation/index.html](presentation/index.html) in a browser for the slides.

The agent answers multi-step technical questions with three tools:

| Tool | Used for | Built on |
| --- | --- | --- |
| `search_papers` | Facts and numbers from 10 local AI/ML papers | SQLite FTS5 index, 1,190 chunks, 2.8 MB |
| `web_search` | Facts that are not in the papers | Tavily Search API |
| `run_python` | Arithmetic and unit conversions | `python -I` subprocess, 10 s timeout, sockets disabled |

The runtime is two files with 527 lines. `agent.py` (471 lines) holds the tools, the loop, and the
trace writer. `main.py` (56 lines) is the CLI. Gemini 3.5 Flash-Lite picks the tool calls, and calls
from one turn run in parallel. Each new source gets one number, such as `[3]`, before the model sees
it. The agent appends a `Sources:` list of the cited sources and saves a JSON trace in `traces/`.

A failed `web_search` gets two retries, then `search_papers` runs the same query. A failed
`search_papers` falls back to `web_search`. A search tool that failed is skipped for the rest of the
run. When a tool failed, never succeeded in the run, and is not named in the answer, the agent adds a
note. When Gemini returns HTTP 429, 500, 502, 503, or 504, or the network fails, the agent retries
once after 2 s. It then moves to the next model in `AGENT_FALLBACK_MODELS`.

## Measured results

The numbers below come from 30 labeled questions in
[eval/results-20261206-172256.csv](eval/results-20261206-172256.csv) and 10 runs with one tool forced
down in [eval/results-failures-20261206-172348.csv](eval/results-failures-20261206-172348.csv).

| Metric | M2 target | Measured |
| --- | --- | --- |
| Correct answers | at least 75% | 30/30, with 28 auto-graded and `p6` and `m14` graded by hand |
| Median latency | at most 20 s | 4.8 s, with 0.02 s in tools and 4.39 s in the LLM |
| Recovery from a forced tool failure | at least 80% | 10/10, fallback tool used in 8 |
| Cost per question | at most $0.05 | $0 on the Gemini and Tavily free tiers |
| Exact tool set | at least 85% | 24/30 = 80%, or 25/30 = 83% with `m14` |

Tool choice misses its target. In 3 questions the model also searched the web for facts the papers
hold. With `web_search` down, 3 of 5 answers stated a fact from model memory next to the failure note.
[DESIGN.md](DESIGN.md) covers both limits. `run_python` is not a security boundary.

## Setup

Install Python 3.11 or newer and Poetry first.

```bash
poetry install                                       # installs the versions pinned in poetry.lock
cp .env.example .env                                 # add GEMINI_API_KEY and TAVILY_API_KEY
poetry run python scripts/ingest_papers.py           # downloads 10 arXiv PDFs, builds the index
```

Both keys are free. Get the Gemini key at aistudio.google.com/apikey and the Tavily key at
app.tavily.com. `python-dotenv` loads `.env` when the agent starts. The first ingest waits 3 s
between downloads, so it takes about a minute. Later runs rebuild `data/papers.sqlite` from the
saved PDFs in 0.66 s.

## Run it

```bash
poetry run python main.py "How many times more parameters does GPT-3 have than BERT-large?"
poetry run python main.py                                        # interactive mode
poetry run python main.py -q "..."                               # hide the per-step lines
AGENT_FAIL_TOOLS=web_search poetry run python main.py "..."      # force a tool failure
```

`poetry run python main.py --help` lists the flags. The CLI prints each turn's tool calls after the
batch finishes. This output is from
[traces/trace-20261206-171911-085756.json](traces/trace-20261206-171911-085756.json):

```
  [x] step 1: web_search(query='why LoRA reduces GPU memory during fine-tuning') -> error after 3 attempts (3.00 s)
      injected failure for testing (web_search)
  [~] step 2: search_papers(query='why LoRA reduces GPU memory during fine-tuning') -> fallback (0.01 s)
      note: 'web_search' was unavailable, so 'search_papers' was used instead.
```

Icons: `+` ok, `~` fallback, `o` empty, `x` error, `!` rejected. A summary line with time, LLM calls,
tokens, model, and trace path follows the answer.

## Test and evaluate

```bash
poetry run pytest -q -W error                       # 23 offline tests, no API keys
poetry run python eval/run_eval.py                  # 30 labeled questions
poetry run python eval/run_eval.py --failures       # 10 runs with one tool forced down
poetry run python eval/run_eval.py --limit 5        # only the first 5 questions
```

`run_eval.py` marks a numeric answer correct within 2%, compares the tools used with the labels in
`eval/questions.jsonl`, and writes a CSV with time, LLM calls, and input tokens per question. Grade
the rows with an empty `correct` column by hand.
