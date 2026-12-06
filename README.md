# Multi-tool research assistant agent

PRV201 Frontiers of Technology, Track A (Build), M5 final build. Read [DESIGN.md](DESIGN.md) for the
design and evaluation. Open [presentation/index.html](presentation/index.html) in a browser for the slides.

The agent answers multi-step technical questions with three tools:

| Tool | Used for | Built on |
| --- | --- | --- |
| `search_papers` | Facts and numbers from our 10 local AI/ML papers | SQLite FTS5 full-text index |
| `web_search` | Recent or external facts that are not in the papers | Tavily Search API |
| `run_python` | Arithmetic, ratios, and unit conversions | Python subprocess, 10 s timeout, sockets disabled |

Google Gemini 3.5 Flash-Lite drives the loop by default. Claude also works. In each turn the model
either calls tools or writes the answer. Independent searches run in parallel. Every source gets one
citation number, such as `[3]`, before the model sees it. The model cites those numbers, and the agent
appends a `Sources:` list with every cited source. Each run is saved as a JSON trace in `traces/`.

When a tool fails, the agent retries it with backoff and then falls back from web search to paper
search, or the other way around. A tool that fails for good is skipped for the rest of that run. If the
answer does not mention a failed tool, the agent adds a note that names it. When Gemini stays busy
(HTTP 503 or 429), the agent switches to the next model in `AGENT_FALLBACK_MODELS`.

## Measured results

These results come from 30 labeled questions in
[eval/results-20261206-154022.csv](eval/results-20261206-154022.csv) and 10 runs with a tool forced to
fail in [eval/results-failures-20261206-154115.csv](eval/results-failures-20261206-154115.csv).

| Metric | M2 target | Measured |
| --- | --- | --- |
| Correct answers | at least 75% | 30/30: 28 auto-graded, 2 graded by hand |
| Median latency | at most 20 s | 2.3 s |
| Recovery from a forced tool failure | at least 80% | 10/10 |
| Average cost | at most $0.05 | $0.0000 on the free tier |
| Exact tool set | at least 85% | 25/30 = 83% |

Tool choice misses its target. Three times the model also searched the web for facts that the papers
hold. With `web_search` down, 3 of 5 answers stated a fact from memory under the failure note.
[DESIGN.md](DESIGN.md) covers both limits and a controlled before and after benchmark.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then paste your two API keys (both free)
python scripts/ingest_papers.py                        # downloads 10 arXiv papers, builds the index
```

Get keys from aistudio.google.com/apikey (Gemini) and app.tavily.com (Tavily). Both free tiers are
enough. To use Claude, set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env` and run
`pip install anthropic`.

The ingest script waits 3 s between arXiv downloads, so the first run takes about a minute. After
that it rebuilds `data/papers.sqlite` from the PDFs in under a second.

## Run it

```bash
python main.py "How many times more parameters does GPT-3 have than BERT-large?"
python main.py          # interactive mode
```

You see each tool call as it finishes:

```
  [+] step 1: search_papers(query='GPT-3 175B parameters') -> ok (0.01 s)
  [+] step 2: search_papers(query='BERT-large parameters') -> ok (0.01 s)
  [x] step 3: web_search(query='GPT-3 release') -> error (0.00 s)
      TAVILY_API_KEY is not set
  [~] step 4: search_papers(query='GPT-3 release') -> fallback (0.00 s)
      note: 'web_search' was unavailable, so 'search_papers' was used instead.
```

Step icons: `+` ok, `~` fallback tool used, `o` empty result, `x` error, `!` call rejected.
After the answer, one line shows the seconds spent in tools and in the LLM, the total time, the
LLM calls, the tokens, the model, and the estimated cost. The last line gives the trace file.

## Test and evaluate

```bash
pytest                                   # 56 offline tests, no API keys needed
python eval/run_eval.py                  # 30-question test set against the M2 targets
python eval/run_eval.py --failures       # 10 runs with a tool forced to fail
AGENT_FAIL_TOOLS=web_search python main.py "..."   # try a failure by hand
```

`run_eval.py` auto-grades numeric answers within 2%, checks tool choice against the labels in
`eval/questions.jsonl`, and writes a CSV with time, LLM calls, and tokens per question. Grade the
questions with `"expected": null` by hand in that CSV.

## Layout

```
agent/
  core.py     settings, citation numbering, run trace, guarded tool runner, agent loop
  tools.py    search_papers, web_search, run_python, and the tool spec type
  llm.py      Gemini and Claude wrappers with token, timing, and model-fallback tracking
main.py       command-line interface
scripts/      ingest_papers.py, papers.txt (the paper list)
eval/         questions.jsonl (30 labeled questions), run_eval.py
tests/        offline tests with a scripted LLM and fake tools
traces/       one JSON file per run
```

## How paper search ranks passages

The index splits each PDF page into 1,000-character chunks. A query matches a chunk on any of its
words, after stemming and stopword removal. Chunks that contain more of the query's rare words rank
first, and BM25 orders the rest. Query words also match how PDFs spell them, so `d_model` finds
`dmodel`, `BERT-base` finds `BERTBASE`, and `beta2` finds `β2`. If 40% or more of the query's weight
is on words that appear nowhere in the papers, such as `all-MiniLM-L6-v2`, the search returns nothing
so the model turns to the web.

## Known limits

- `run_python` is a soft sandbox: a separate process, a timeout, and no sockets. It is fine for
  model-written math. It is not a security boundary, so use a container for untrusted users.
- The paper index only knows the papers in `scripts/papers.txt`.
- Gemini's free tier limits requests per minute. Busy or rate-limited models are retried, then
  replaced by the fallback models.
- Cost in traces is $0 on the free tier. For a paid model, set `PRICE_IN_PER_MTOK` and
  `PRICE_OUT_PER_MTOK` in `.env`.
