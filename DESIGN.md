# PRV 201 Track A (Build) | Team [Number] | Final design document

The eval numbers come from the CSVs and traces in this repo. The two benchmarks in section 3 ran from
scripts outside it. The slides are in [presentation/index.html](presentation/index.html).

| Item | Value |
| --- | --- |
| Runtime | 2 files, 527 lines, with `agent.py` (471) and `main.py` (56) |
| Model | `gemini-3.5-flash-lite`, then `gemini-3.1-flash-lite` and `gemini-3.5-flash` as fallbacks |
| Eval | `eval/results-20261206-172256.csv` (30 questions), `eval/results-failures-20261206-172348.csv` (10 runs) |

## 1. Problem, users, and redesign summary

A general LLM answers "How much less GPU memory does LoRA need than full fine-tuning for GPT-3 175B?"
from memory, does the percentage in its head, and gives no page or URL to check. Our agent finds 1.2 TB
and 350 GB on page 5 of the LoRA paper, finds web pages that explain the saving, and computes 70.83% in
Python. Each fact carries a citation number that matches a Sources line, and each run saves a trace.

**Users and scope.** Our users are students and ML engineers who need a sourced number for a report or
a GPU budget.
The agent covers the 10 papers in `scripts/papers.txt` (Transformer, BERT, GPT-3, ResNet, LoRA, Adam,
Chinchilla, ReAct, Toolformer, RAG), Tavily web search, and Python arithmetic. It does not fetch whole
web pages, sandbox untrusted code, or guarantee latency on the Gemini free tier.

**Redesign.** M3 needed a 6.3 GB virtualenv for its vector index and an extra synthesizer LLM call. Its
LoRA demo cited `[3, 5, 6]` but listed only `[1]`, so every web source disappeared. The first redesign
(`2f5bce0`) moved to SQLite FTS5, dropped the synthesizer, and numbered every source once. The final
build removed the unused second LLM provider and every one-caller wrapper class, which left two files.

| | M3 (`9a09706`) | First redesign (`2f5bce0`) | Final build |
| --- | --- | --- | --- |
| Runtime code | 13 files, 1,015 lines | 5 files, 865 lines | 2 files, 527 lines |
| All Python | 1,524 lines | 1,672 lines | 1,014 lines |
| Offline tests | 28 | 56 | 23 |
| Dependencies | 6 runtime plus `pytest` via pip, with `chromadb` and `sentence-transformers` | 3 runtime plus `pytest` via pip | 5 runtime plus `pytest` via Poetry, 310 MB venv |
| Paper index | ChromaDB with `all-MiniLM-L6-v2`, 16 MB | SQLite FTS5, 2.8 MB | SQLite FTS5, 2.8 MB |
| Final answer | separate synthesizer call | last reply of the loop | last reply of the loop |
| Tool that already failed | retried on every later call | skipped | skipped |

Against M3, the final build has 85% fewer runtime files, 48% fewer runtime lines, and 33% fewer
Python lines in all. Against `2f5bce0`, it has 39% fewer runtime lines and 39% fewer Python lines.

**Lead and sign-off.** [Member 1 Name]

## 2. Architecture, tool contracts, and failure handling

```mermaid
flowchart LR
	Q[Question] --> A[Agent.ask]
	A <--> G[_generate_nonempty, _generate<br/>Gemini, retry, model fallback]
	A -->|tool calls from one turn| X[_run_tools<br/>check, run in parallel, skip broken]
	X --> C[_call_with_fallback, _run_one_tool<br/>retry, then fallback tool]
	C --> P[search_papers<br/>SQLite FTS5]
	C --> W[web_search<br/>Tavily]
	C --> Y[run_python<br/>python -I]
	P <-.->|fallback| W
	X --> S[RunResult.record<br/>one number per source]
	S -->|numbered results| A
	A -->|text reply| F[RunResult.finish<br/>failure note, Sources, JSON trace]
```

**Data shapes.** Every function above is in `agent.py`. `search_papers` and `web_search` return a list of
`(title, location, text)` tuples, where the location is a page such as `LoRA: Low-Rank Adaptation of
Large Language Models, p. 5` or a URL. `run_python` returns a string. `RunResult.record` gives each new
location the next number and writes `[n]` in front of its text before the model sees it.
`RunResult.finish` appends one Sources line per cited number, including groups and ranges such as
`[1-3]`.

**Loop.** `Agent.ask` sends the question, the system prompt, and the three tool schemas to Gemini.
`Agent._run_tools` checks each tool call from one reply with `Agent._check`, runs the valid calls in
parallel through `Agent._call_with_fallback`, and returns the results in one message.
`Agent._run_one_tool` runs one tool with its retries.
The loop stops when the model replies with text only, or after 6 tool calls (`AGENT_MAX_TOOL_CALLS`).
At the limit, tool calling turns off and the model must answer. The system prompt asks for parallel
searches, `run_python` for all arithmetic, and "unverified" instead of facts from memory.

| Tool | Input | Output | Limits | Retries | Fallback |
| --- | --- | --- | --- | --- | --- |
| `search_papers` | `query` | Top 4 chunks with paper and page | Read-only SQLite connection | None | `web_search` |
| `web_search` | `query` | Top 4 results with URL and text | 15 s HTTP timeout | 2, after 1 s and 2 s | `search_papers` |
| `run_python` | `code` | Printed output, at most 4,000 characters | 10 s timeout, empty temp dir, no sockets | None | None |

`search_papers` ranks chunks by the share of rare query words they contain, then by BM25. It returns
nothing when 40% of the query's weight is on words no paper contains, such as `all-MiniLM-L6-v2`.

| Failure | What the agent does | Code |
| --- | --- | --- |
| `web_search` cannot connect, or gets HTTP 429, HTTP 5xx, or bad JSON | Retries twice, then runs `search_papers` with the same query | `Agent._run_one_tool`, `Agent._call_with_fallback` |
| A tool with a fallback failed earlier in the run | Skips it with no new retries | `broken` in `Agent._run_tools` |
| The model sends bad arguments, an unknown tool, or a repeated call | Rejects the call with a message that says how to fix it | `Agent._check` |
| A tool failed, never succeeded in the run, and the answer does not name it | Appends "Note: web_search failed during this run, so this answer may be incomplete." | `RunResult.finish` |
| Gemini returns HTTP 429, 500, 502, 503, or 504, or the network fails | Retries once after 2 s, then moves to the next model and stays there | `Agent._generate` |
| Gemini returns an empty reply | Asks once more | `Agent._generate_nonempty` |
| `AGENT_FAIL_TOOLS=web_search` or `fail_tools` is set | Replaces that tool with one that always fails, for the failure eval and demos 2 and 3 | `_injected_failure`, called in `Agent.__init__` |

**Lead and sign-off.** [Member 2 Name]

## 3. Evaluation

**Method.** `eval/questions.jsonl` has 30 labeled questions: 6 paper lookups (`p1` to `p6`), 2 web
lookups (`w1`, `w2`), 2 calculations (`c1`, `c2`), and 20 multi-step questions (`m1` to `m20`). Each
question lists the tools it needs. `eval/run_eval.py` marks the 28 numeric answers correct within 2%,
and we graded `p6` and `m14` by hand. Tool choice is correct when the tools that returned results
equal the labeled set. `--failures` runs `w1`, `w2`, `m12`, `m14`, and `m18` with `web_search` down and
`p1` to `p5` with `search_papers` down. A run recovers when it answers without an exception.

| Metric | M2 target | Measured | Status |
| --- | --- | --- | --- |
| Correct answers | at least 75% | 30/30, with 28/28 auto-graded and `p6` and `m14` correct by hand | Met |
| Median latency | at most 20 s | 4.8 s | Met |
| Failure recovery | at least 80% | 10/10 | Met |
| Cost per question | at most $0.05 | $0 on the free tier | Met |
| Exact tool set | at least 85% | 24/30 = 80%, or 25/30 = 83% with `m14` | Missed |
| Crashes | not set | 0 of 40 runs | |

**Latency.** Times ran from 1.3 s to 49.0 s (`m20`, with 6 s of retry waits), with a 7.3 s mean. The
median question spent 0.02 s in tools and 4.39 s in the LLM, with 3 LLM calls and 3,646 input tokens.
17 of 30 answers came from the fallback model `gemini-3.1-flash-lite`. The same eval on the first
redesign had a 2.3 s median with 2.27 s in the LLM. Tool time did not change, so we infer free-tier
load.

**Tool-choice misses.** In `m7`, `m13`, and `m17` the model also called `web_search` for facts the
papers hold. In `p6` it ran Python it did not need. In `m5` it read 64 from page 5 of the Transformer
paper and skipped `run_python`. In `m14` it skipped `web_search` because the ReAct PDF says ICLR 2023
on page 3. That answer is correct with one fewer tool.

**Failure injection.** All 10 runs answered, and 8 used the fallback tool. The median run took 5.2 s,
with 2.28 s in tools from retry backoff and 2.87 s in the LLM, 2.5 LLM calls, and 2,119 input
tokens. Recovery counts a run that answers, not a run that answers well. With `web_search` down,
`m18` said the HotpotQA size is unverified, and `m14` answered from the ReAct paper. `w1`, `w2`, and
`m12` stated a fact from model memory: 384, 1991, and 384. Each of those answers carried the failure
note, but the fact had no source. The prompt forbids this, so section 4 lists it as a limit.

| Curated demo | Trace | Result |
| --- | --- | --- |
| 1. LoRA question, 3 tools | `traces/trace-20261206-171905-528858.json` | 70.83%, cites `[2, 3, 4, 5]`, 3.8 s, 3 calls, 4,749 input tokens |
| 2. Same question, `web_search` down | `traces/trace-20261206-171911-085756.json` | Falls back to paper search, 70.83% with the note, 5.1 s, 3 calls, 6,727 input tokens |
| 3. MiniLM question, `web_search` down | `traces/trace-20261206-171918-088701.json` | BERT-base 768 `[2]`, MiniLM dimension unverified, 6.6 s, 6 calls, one useless `run_python` call |
| M3 LoRA demo, other model | `gemini-3.5-flash`, 2026-11-24 | 142.89 s, 6 calls, 17,666 input tokens, web URLs dropped. Context only |

**Controlled benchmark.** We ran M3 and the first redesign with `gemini-3.5-flash-lite` on `p1`, `w1`,
`m1`, `m19`, and the LoRA question. LLM calls fell from 24 to 14, input tokens from 52,264 to 26,397,
total time from 37.66 s to 27.22 s, and CLI cold start from 6.03 s to 2.69 s. Each question ran once,
and 3 of the 5 new runs switched models on HTTP 429, so the times mix model speed with the redesign.
The final build keeps the same loop, but we did not rerun this benchmark on it.

**Paper retrieval.** On the 25 paper questions, ChromaDB put an expected answer string in the top 4
chunks for 22 in 326.9 ms total, and a plain FTS5 `OR` query did it for 23 in 17.8 ms. Opening the
index and running one query now takes 2.0 ms (median of 3), against 3.19 to 5.47 s for M3.

**Lead and sign-off.** [Member 3 Name]

## 4. Iteration log, trade-offs, limits, and reproduction

| Milestone | What we did | What we learned |
| --- | --- | --- |
| M1 | Stated the problem, which is grounded answers to multi-step technical questions | [Team: one line of M1 feedback] |
| M2 | Set the five targets that `eval/run_eval.py` prints | [Team: one line of M2 feedback] |
| M3 | Built the prototype (`735e62c` to `9a09706`) with ChromaDB, a validator, and a synthesizer | `gemini-2.5-flash` was closed to new API users, so we moved to `gemini-3.5-flash` |
| M4 | Peer review and a read of our own traces | [Team: one line of M4 reviewer feedback]. The traces showed the lost web citations |
| M5 | Redesigned the runtime (`344cd5a` to `2f5bce0`), then cut it to 2 files and reran every eval on 2026-12-06 | Results in section 3 |

| Choice | Why | Cost |
| --- | --- | --- |
| SQLite FTS5 instead of a vector database | Ships with Python, scored 23/25 against 22/25, and needs no 6.3 GB install | It matches words, not meaning. The model must retry a missed query with the paper's terms |
| One loop instead of a separate synthesizer | The model that read the evidence writes the answer, one LLM call fewer | One prompt carries every rule, and 3 web-down runs still used model memory |
| Two flat files instead of a package | A reader follows one question through 471 lines | `agent.py` mixes tools, loop, and trace code |
| Subprocess instead of a Docker sandbox | `python -I`, an empty temp dir, a 10 s timeout, and no sockets | It is not a security boundary |
| Free-tier model with fallback | $0 per question | No latency guarantee. `m20` took 49.0 s |

**Known limits.**

- 3 of 5 web-down answers used model memory. A stricter check would drop numbers no tool returned.
- Tool choice is 80%, or 83% with `m14`, below the 85% target.
- The grader accepts any matching number, so a wrong answer that mentions the right one passes.
- Each question ran once, and free-tier load changes the timings between runs.

**Reproduction.** You need Poetry, a free `GEMINI_API_KEY`, and a free `TAVILY_API_KEY`. We tested
with Python 3.13 and Poetry 2.5.

```bash
poetry install
cp .env.example .env                                   # add GEMINI_API_KEY and TAVILY_API_KEY
poetry run python scripts/ingest_papers.py             # downloads 10 PDFs, builds data/papers.sqlite
poetry run pytest -q -W error                          # 23 passed, no API keys needed
poetry run python main.py "Find a public web source explaining why LoRA reduces GPU memory during fine-tuning. Then look up in our papers the VRAM used to train GPT-3 175B with full fine-tuning versus with LoRA, and calculate the percentage reduction in VRAM."
AGENT_FAIL_TOOLS=web_search poetry run python main.py "<the LoRA question above>"   # demo 2
AGENT_FAIL_TOOLS=web_search poetry run python main.py "How many times larger is BERT-base's hidden size than the embedding dimension of all-MiniLM-L6-v2?"
poetry run python eval/run_eval.py                     # writes eval/results-<timestamp>.csv
poetry run python eval/run_eval.py --failures          # writes eval/results-failures-<timestamp>.csv
wc -l agent.py main.py scripts/*.py eval/*.py tests/*.py   # 527 runtime lines, 1,014 in all
```

**Lead and sign-off.** [Member 4 Name]
