# PRV 201 Track A (Build) | Team [Number] | Final design document

This document describes the agent at commit `e5084d1`. Every number comes from a file in this repo or
from the benchmark in section 3. The slides are in [presentation/index.html](presentation/index.html).

| Item | Value |
| --- | --- |
| Runtime | 5 files, 863 lines: `agent/core.py`, `agent/tools.py`, `agent/llm.py`, `agent/__init__.py`, `main.py` |
| Default model | `gemini-3.5-flash-lite`, with `gemini-3.1-flash-lite` and `gemini-3.5-flash` as fallbacks |
| Paper index | `data/papers.sqlite`, SQLite FTS5, 1,190 chunks from 10 arXiv papers, 2.8 MB |
| Eval | 30 labeled questions plus 10 failure runs, in `eval/results-20261206-154022.csv` and `eval/results-failures-20261206-154115.csv` |

## 1. Problem, users, and redesign summary

### Problem

A general LLM answers a question such as "How much less GPU memory does LoRA need than full fine-tuning
for GPT-3 175B?" from memory. It can recall the wrong number. It does the percentage in its head. It
gives no page or URL that a reader could check.

Our agent answers the same question with tools. It finds 1.2 TB and 350 GB on page 5 of the LoRA paper,
finds a web page that explains why LoRA saves memory, and computes 70.83% in Python. Every fact in the
answer carries a citation number, and the agent appends the matching Sources list. Each run saves a JSON
trace of every tool call.

### Users

Students and ML engineers who need a sourced number before they put it in a report or a GPU budget.

### Scope

The agent answers questions about the 10 papers in `scripts/papers.txt`: Transformer, BERT, GPT-3,
ResNet, LoRA, Adam, Chinchilla, ReAct, Toolformer, and RAG. It searches the web through Tavily for other
facts, runs short Python programs for arithmetic, and says which fact is missing when no tool returns it.

The agent does not read papers outside that list or fetch whole web pages. It does not run untrusted
code safely, as section 4 explains. It runs on the Gemini free tier, so it does not guarantee latency.

### Redesign summary

The M3 prototype worked, but it had three costs. The paper index needed PyTorch and a 6.3 GB
virtualenv. Each answer took an extra LLM call to a separate synthesizer. In the M3 LoRA demo, the answer
cited `[3, 5, 6]` but the Sources list showed only `[1]`, so every web source disappeared. We rebuilt the
runtime around three choices: a stdlib full-text index, one loop that writes its own answer, and one
source registry that numbers every source once.

| | M3 (`9a09706`) | M5 (`e5084d1`) |
| --- | --- | --- |
| Runtime code | 13 files, 1,015 lines | 5 files, 863 lines |
| Paper index | ChromaDB with `all-MiniLM-L6-v2`, 16 MB | SQLite FTS5, 2.8 MB |
| Listed packages | 7, with `chromadb` and `sentence-transformers`, 6.3 GB virtualenv | 4: `google-genai`, `pymupdf`, `requests`, `pytest` |
| Index open and first query | 3.19 to 5.47 s | 0.70 ms |
| Final answer | separate synthesizer LLM call | the loop's last model reply |
| Tool that already failed | retried on every later call | skipped for the rest of the run |
| Offline tests | 28 | 56 |

**Lead and sign-off.** [Member 1 Name]

## 2. Architecture, tool contracts, and failure handling

```mermaid
flowchart LR
	Q[Question] --> A[Agent loop<br/>agent/core.py]
	A <--> L[GeminiLLM<br/>agent/llm.py]
	A -->|tool calls from one turn| R[ToolRunner<br/>parallel, retry, fallback, skip]
	R --> P[search_papers<br/>SQLite FTS5]
	R --> W[web_search<br/>Tavily]
	R --> Y[run_python<br/>python -I]
	P <-.->|fallback| W
	P --> S[SourceRegistry<br/>one ID per source]
	W --> S
	Y --> S
	S -->|numbered results| A
	A -->|final reply| F[format_final_answer<br/>failure note and Sources list]
	F --> T[Answer and JSON trace]
```

### Modules

| File | Contents |
| --- | --- |
| `agent/core.py` | `Config`, `SourceRegistry`, `Step`, `RunTrace`, `ToolRunner`, the system prompt, and `Agent.ask` |
| `agent/tools.py` | `Source`, `Passage`, `ToolOutput`, `ToolSpec`, `PaperIndex`, `web_search`, `run_python`, `build_tools` |
| `agent/llm.py` | `GeminiLLM` and `AnthropicLLM` wrappers, `Usage` counters, and model fallback |
| `main.py` | The command-line interface and its step printer |

### Data shapes

A tool returns a `ToolOutput`. It holds either plain `text`, as `run_python` returns, or a list of
`Passage` objects. Each `Passage` has a `Source` with a `title` and a `location`, which is a page such as
`LoRA: Low-Rank Adaptation of Large Language Models, p. 5` or a URL.

`SourceRegistry` gives each new location the next integer ID and writes `[n]` in front of its passage
before the model sees it. The model cites those IDs. `format_final_answer` appends a Sources line for
each cited ID, and it reads a group such as `[2, 4, 5]` or a range such as `[1-3]` as separate IDs.
`RunTrace` holds the `Step` records, the registry, and the `Usage` counters, and saves them as JSON.

### Agent loop

1. `Agent.ask` sends the question, the system prompt, and the three tool schemas to the model.
2. `ToolRunner.run` executes all tool calls in the reply in parallel and returns the results as one
   message. The loop repeats.
3. The loop stops when the model replies with text only, or when it reaches 6 tool calls
   (`AGENT_MAX_TOOL_CALLS`). At the limit, the model must answer with tool calling turned off.
4. `format_final_answer` appends the failure note and the Sources list. The trace is saved.

The system prompt tells the model to make independent searches in one turn, to use `run_python` for all
arithmetic, and to say what is missing instead of answering from memory.

### Tool contracts

| Tool | Input | Output | Limits | Retries | Fallback |
| --- | --- | --- | --- | --- | --- |
| `search_papers` | `query` text | Top 4 passages with paper and page | Read-only SQLite connection | None | `web_search` |
| `web_search` | `query` text | Top 4 results with URL and page text | 15 s HTTP timeout | 2, after 1 s and 2 s | `search_papers` |
| `run_python` | `code` text | Printed output | 10 s timeout, empty temp dir, `python -I`, sockets disabled | None | None |

`search_papers` ranks chunks first by how much of the query's weight they cover, with rare words weighted
higher, then by BM25. It returns nothing when 40% or more of the query's weight sits on words that no
paper contains (`AGENT_PAPER_MAX_UNKNOWN`). This rule sends a query about `all-MiniLM-L6-v2` to the web
instead of returning unrelated passages.

### Failure handling

| Failure | What the agent does | Where |
| --- | --- | --- |
| `web_search` fails to connect, or returns HTTP 429, HTTP 5xx, or malformed JSON | Retries twice with 1 s and 2 s backoff, then calls `search_papers` with the same query | `_attempt_call`, `_execute_call` |
| A tool with a fallback fails for good | Marks it broken and skips it for the rest of the run, with no new retries | `ToolRunner._broken` |
| The model sends bad arguments | Rejects the call with a fix-it message. After 2 bad calls, refuses that tool | `ToolRunner._check` |
| The model repeats an exact call | Rejects it and points to the earlier result | `ToolRunner._check` |
| A tool failed and the answer does not say so | Appends "Note: web_search failed during this run, so this answer may be incomplete." | `format_final_answer` |
| Gemini returns 429, 5xx, or a network error | Retries once after 2 s, then moves to the next model in `AGENT_FALLBACK_MODELS` and stays there | `GeminiLLM._generate` |
| The model returns an empty reply | Asks once more | `Agent._reply` |

`AGENT_FAIL_TOOLS=web_search` forces a tool to fail. The failure eval and demos 2 and 3 use it.

**Lead and sign-off.** [Member 2 Name]

## 3. Evaluation

### Method

`eval/questions.jsonl` holds 30 labeled questions: 6 paper lookups (`p1` to `p6`), 2 web lookups (`w1`,
`w2`), 2 calculations (`c1`, `c2`), and 20 multi-step questions (`m1` to `m20`). Each question lists the
tools it needs. 28 questions have a numeric expected answer.

`eval/run_eval.py` scores each run as follows:

- **Correct.** The answer contains a number within 2% of the expected value. We graded `p6` and `m14`,
  which have no single number, by hand.
- **Tool choice.** The set of tools that returned results equals the labeled set exactly.
- **Recovered.** A failure-suite run returned a non-empty answer without an exception.
- **Latency and cost.** Wall time per question, and token cost at the prices in `.env`.

`python eval/run_eval.py --failures` runs 10 questions with a tool forced down. The first 5 web
questions run with `web_search` down: `w1`, `w2`, `m12`, `m14`, and `m18`. The first 5 paper questions
run with `search_papers` down: `p1` to `p5`.

### Results against the M2 targets

| Metric | M2 target | Measured | Status |
| --- | --- | --- | --- |
| Correct answers | at least 75% | 30/30: 28/28 auto-graded, `p6` and `m14` correct by hand | Met |
| Median latency | at most 20 s | 2.3 s | Met |
| Failure recovery | at least 80% | 10/10 | Met |
| Average cost | at most $0.05 | $0.0000 on the free tier | Met |
| Exact tool set | at least 85% | 25/30 = 83% | Missed |
| Crashes | not set | 0 of 40 runs | |

Latency for the 30 questions has a minimum of 0.9 s, a median of 2.3 s, a mean of 4.1 s, a p90 of 8.1 s,
and a maximum of 26.6 s (`m17`). The median question spends 0.02 s in tools and 2.27 s in the LLM, so
model time sets the latency. The median question uses 3 LLM calls and about 4,500 input tokens.
17 of the 30 answers came from the fallback model `gemini-3.1-flash-lite` after free-tier errors.

The 5 tool-choice misses:

- In `m11`, `m13`, and `m17` the model also called `web_search` for facts the papers contain.
- In `m18` the model added a `run_python` call it did not need.
- In `m14` the model skipped `web_search` because the ReAct PDF already says "ICLR 2023" on page 3. The
  answer is correct with one fewer tool. Counting `m14` as correct gives 26/30 = 87%.

### Failure-injection results

All 10 runs returned an answer. 7 runs used the fallback tool. The median run took 4.8 s, with 3.0 s
in tools, mostly retry backoff, and 1.78 s in the LLM.

Recovery counts a run that answers, not a run that answers well. With `web_search` down, `w1` said the
MiniLM dimension "cannot be verified", which is the behavior we want. `m14` answered from the ReAct
paper alone. `w2`, `m12`, and `m18` stated a fact from model memory: 1991, 384, and 113,000. Each of
those answers carried the failure note, but the fact had no source. The prompt forbids this, so section
4 lists it as a known limit.

### Controlled before and after benchmark

To separate the redesign from the model change, we ran the M3 code at `9a09706` and the new code with
the same model, `gemini-3.5-flash-lite`, on the same 5 questions: `p1`, `w1`, `m1`, `m19`, and the LoRA
demo question. Each version also ran the LoRA question with `web_search` forced down.

| Measure | M3 | M5 | Change |
| --- | --- | --- | --- |
| CLI cold start, `p1` | 6.03 s | 2.69 s | 2.24x faster |
| LLM calls, 5 questions | 24 | 14 | 42% fewer |
| Input tokens, 5 questions | 52,264 | 26,397 | 49% fewer |
| Total time, 5 questions | 37.66 s | 27.22 s | 28% less |
| Failure run, LLM calls and input tokens | 6 calls, 14,404 tokens | 3 calls, 6,564 tokens | half the calls, 54% fewer tokens |

Each question ran once per version. The M3 cold start is one run. The M5 cold start is the median of 3
runs that ranged from 2.28 s to 4.31 s, so even the slowest beat M3. 3 of the 5 M5 runs switched to
`gemini-3.1-flash-lite` on HTTP 429, so total time mixes model speed with the redesign. Call and token
counts do not. The dropped synthesizer call accounts for 5 of the 10 saved calls, and `m1` alone fell
from 7 calls to 3. In the M3 failure run, the dead `web_search` was retried in full a second time.

The M3 demo trace from 2026-11-24 used `gemini-3.5-flash`. It took 142.89 s, 6 LLM calls, and 17,666
input tokens, and only 1.2 s of that was tool time. The M5 demo (`traces/trace-20261206-153113-915956.json`)
took 3.6 s, 4 calls, and 11,276 input tokens. The models differ, so we show this pair as context and
not as a controlled result.

### Paper retrieval benchmark

Before we replaced ChromaDB, we tested both indexes on the 25 questions that need `search_papers`. The
query was the whole question text. A hit means one expected answer string, such as `28.4` or `1.2TB`,
appears in the top 4 passages. ChromaDB scored 22/25 in 326.9 ms for all 25 queries. A plain FTS5
`OR` query scored 23/25 in 17.8 ms. A later check of the shipped ranking with short keyword queries,
like the ones the model writes, found every needed fact for 25/25 questions. That check ran from a
script outside the repo, so treat it as weaker evidence than the head-to-head result.

**Lead and sign-off.** [Member 3 Name]

## 4. Iteration log, trade-offs, limits, and reproduction

### Iteration log

| Milestone | What we did | What we learned |
| --- | --- | --- |
| M1 | Stated the problem: grounded answers to multi-step technical questions | [Team: one line of M1 feedback] |
| M2 | Set the five targets now in `TARGETS` in `eval/run_eval.py` | [Team: one line of M2 feedback] |
| M3 | Built the prototype (`735e62c` to `9a09706`, 2026-11-22) with ChromaDB, a validator, and a synthesizer | `gemini-2.5-flash` was not open to new API users, so we moved to `gemini-3.5-flash` |
| M4 | Peer review and a read of our own traces | [Team: one line of M4 reviewer feedback]. The M3 traces showed the lost web citations. A disk check showed the 6.3 GB virtualenv |
| M5 | Rebuilt the runtime (`344cd5a`) and ran the full eval and curated demos (`e5084d1`) on 2026-12-06 | Results in section 3 |

### Trade-offs

| Choice | Why we made it | What it costs |
| --- | --- | --- |
| SQLite FTS5 instead of a vector database | Ships with Python, opens in 0.70 ms, and scored 23/25 against 22/25 for ChromaDB | It matches words, not meaning. The model must retry a missed query with the paper's own terms |
| One loop instead of a separate synthesizer | The model that read the evidence writes the answer, which saves one LLM call per question | One prompt carries every rule. The memory answers in the failure suite show the risk |
| A soft subprocess instead of a Docker sandbox | `python -I` in an empty temp dir, a 10 s timeout, sockets disabled, and no Docker daemon | It is not a security boundary. A public deployment needs a container |
| A free-tier model with fallback instead of a paid SLA | $0 per question. On HTTP 429 or 503 the agent moves to the next model, which answered 17 of 30 eval questions | No latency guarantee. The slowest eval question took 26.6 s |

### Known limits

- With `web_search` down, the model stated a fact from memory in 3 of 5 runs. The appended note warns
  the reader, but the fact has no source. A stricter fix would drop any number in the answer that no
  tool output contains.
- Tool choice is 83%, below the 85% target.
- The paper index knows only the 10 papers in `scripts/papers.txt`.
- The auto-grader accepts any matching number in the answer, so a wrong answer that mentions the right
  number elsewhere would pass.
- Each eval question ran once. Free-tier rate limits make the exact timings vary between runs.

### Reproduction

You need a free `GEMINI_API_KEY` and a free `TAVILY_API_KEY`. We tested with Python 3.13.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # add GEMINI_API_KEY and TAVILY_API_KEY
python scripts/ingest_papers.py            # downloads 10 PDFs, builds data/papers.sqlite
pytest -q                                  # 56 passed, no API keys needed
python main.py "Find a public web source explaining why LoRA reduces GPU memory during fine-tuning. Then look up in our papers the VRAM used to train GPT-3 175B with full fine-tuning versus with LoRA, and calculate the percentage reduction in VRAM."
AGENT_FAIL_TOOLS=web_search python main.py "How many times larger is BERT-base's hidden size than the embedding dimension of all-MiniLM-L6-v2?"
python eval/run_eval.py                    # writes eval/results-<timestamp>.csv
python eval/run_eval.py --failures         # writes eval/results-failures-<timestamp>.csv
```

The two `main.py` commands recreate the curated demos. Their saved traces are in `traces/`: `153113` is
the happy path, `153120` has `web_search` down, and `153817` is the missing fact.

**Lead and sign-off.** [Member 4 Name]
