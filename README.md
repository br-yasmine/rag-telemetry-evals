# RAG Documentation Assistant

**Ask a question about pandas or scikit-learn and get an answer cited back to the exact documentation page, entirely on your own machine.**

A local retrieval-augmented question-answering system over the official pandas and scikit-learn docs. The goal isn't just that it works. It's built to be **measured, diagnosed and improved one change at a time**, with every number coming from a real, reproducible run.

> **Status: Week 3 of 6 in progress.** The baseline (Week 1), the evaluation tooling (Week 2) and all Week 3 experiments are built and tested. The hand-written question set is still to come, so there are **no quality metrics yet**. See the [roadmap](#roadmap).

---

## Example

```text
$ ragdocs ask "How do I read a CSV file with a semicolon separator?"

╭─ How do I read a CSV file with a semicolon separator? ─────────────────────────────╮
│  To read a CSV file with a semicolon separator, you can use the read_csv()         │
│  function with the sep parameter set to ';' [5]. …                                 │
╰────────────────────────────────────────────────────────────────────────────────────╯
  #  cited  score  source                                link
  1    ·    0.666  pandas 3.1 · IO tools (text, CSV, …)  …/3.1/user_guide/io.html
  2    ·    0.593  pandas 3.1 · pandas.errors.ParserWarning  …/api/pandas.errors.ParserWarning.html
  …
  5    ●    0.583  pandas 3.1 · pandas.read_csv          …/api/pandas.read_csv.html
retrieval 21 ms · generation 4.5 s · llama3.2 · experiment 'baseline'
```

`●` marks the sources the answer actually cited. When the docs don't cover a question, the assistant is instructed to refuse instead of guessing:

```text
$ ragdocs ask "How do I deploy a Django app to AWS?"
╭─ How do I deploy a Django app to AWS? ──╮
│  I could not find this in the           │
│  documentation.                         │
╰─────────────────────────────────────────╯
```

## Why this project

I look up the same things in the pandas and scikit-learn docs again and again, so I'm building an assistant that answers from them with citations. The real point is the engineering discipline around it:

- **A real evaluation, not a demo.** Recall@k, MRR and nDCG on a fixed, hand-written question set (from Week 2), with before-and-after numbers for every change.
- **A genuine retrieval problem.** The docs mix prose, code and exact identifiers like `fit_transform`, which pure semantic search handles poorly. That's why hybrid search is planned. It has to earn its place in the numbers.
- **Honest reporting.** Changes that don't help get reported too.
- **Fully local and free.** Ollama, ChromaDB and sentence-transformers on a MacBook (M3 Pro). No paid APIs, by design.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing["Indexing · runs once (ragdocs build)"]
        A[Docs HTML<br/>pandas 3.1 · sklearn 1.10] --> B[Parse<br/>full page text]
        B --> C[Chunk<br/>254 tokens, overlap 32]
        C --> D[Embed<br/>all-MiniLM-L6-v2]
        D --> E[(ChromaDB<br/>cosine)]
    end
    subgraph Querying["Querying · every question (ragdocs ask)"]
        Q[Question] --> R[Retrieve<br/>exact dense top-5]
        R --> G[Generate<br/>Llama 3.2 via Ollama]
        G --> O[Answer +<br/>numbered citations]
    end
    E -.-> R
```

Reranking (cross-encoder) and BM25 hybrid retrieval slot in between *Retrieve* and *Generate* in Week 4.

## Quick start

**Requirements:** Python ≥ 3.11, [Ollama](https://ollama.com), about 1.5 GB of disk space (docs, index and models).

```bash
git clone git@github.com:br-yasmine/rag-telemetry-evals.git && cd rag-telemetry-evals
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt && pip install -e .
ollama pull llama3.2
```

Then one command. The first run downloads the docs and builds the index (about 3 min on an M3 Pro):

```bash
ragdocs ask "How do I fill missing values in a DataFrame?"
```

| Command | What it does |
|---|---|
| `ragdocs build` | download the docs (if needed), then parse, chunk, embed and index |
| `ragdocs ask "…"` | answer one question with citations (`--show-context`, `--json`, `-k 10`) |
| `ragdocs chat` | interactive questions |
| `ragdocs search "…"` | retrieval only, no LLM, to inspect what the retriever finds |
| `ragdocs info` | what the current index contains and how it was built |
| `ragdocs eval` | Recall@k, MRR, nDCG at 5/10/20 on the evaluation set, logged to `results/` (`--answers`, `--check`) |
| `ragdocs errors` | evidence and a suggested cause for every retrieval failure (`--confirm` to judge them) |
| `ragdocs compare a b …` | compare logged experiments question by question (`--markdown` for a table) |
| `ragdocs label` | write and label evaluation questions interactively |
| `ragdocs pages "…"` | find a doc page's label by its title |
| `ragdocs download` | fetch the pinned HTML docs (same as `python scripts/download_docs.py`) |

Every command takes `-c configs/<experiment>.yaml`. `make help` lists the same commands as Make targets.

## Experiments are config files

Every setting lives in [`configs/baseline.yaml`](configs/baseline.yaml): corpus scope, parsing mode, chunk size, embedding model, `top_k` and the LLM. Each future experiment is a copy of that file with **one thing changed**. Each experiment gets its own index in `data/index/<experiment>/`, so the baseline is never overwritten.

The index records a fingerprint of the settings that shape it. If the config changes chunking, parsing, the corpus or the embedding model, `ragdocs info` reports the index as **stale** and `ask` rebuilds it, rather than mixing old vectors with new settings.

## The corpus

| | pandas | scikit-learn |
|---|---|---|
| Docs version (pinned) | 3.1 (3.1.2) | 1.10 (1.10.0) |
| Scope (v1) | user guide, API reference, getting started | user guide, API reference, datasets, key top-level pages |
| Pages indexed | 1,752 | 681 |
| Chunks | 23,149 | 15,098 |

The raw docs are **never committed**: `ragdocs download` fetches the official zipped HTML builds and records each archive's SHA-256 in `data/raw/<library>/MANIFEST.json`. In total, 3,276 pages were in scope; 843 Sphinx redirect stubs were skipped, leaving 2,433 pages (27.2M characters) and 38,247 chunks.

## Evaluation

Retrieval is scored on a fixed, hand-written set of questions (`data/eval_questions.json`), each labelled with the documentation **page(s)** that answer it. Labels are pages rather than chunk IDs, so they survive re-chunking. A few questions have no answer in the docs, to test refusal.

```bash
ragdocs eval --check                          # every label must resolve to a real page
ragdocs eval --note "what changed"            # Recall / MRR / nDCG at k = 5, 10, 20
ragdocs eval --answers                        # + refusal rate and citation rate (runs the LLM)
```

Each run appends one row to [`results/experiments.csv`](results/) (git commit, config fingerprint, SHA-256 of the question set) and saves per-question rankings to `results/runs/`. That's what makes the before-and-after table reproducible. How the set is written and scored is in [`docs/eval-guide.md`](docs/eval-guide.md).

## Results

**There are no metrics yet, deliberately.** Every number in this table must come from a real run on the fixed question set, which is still being written.

| Experiment | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Notes |
|---|---|---|---|---|---|
| baseline | — | — | — | — | pending the question set |
| clean_parsing | — | — | — | — | baseline + article text only |
| chunk_512 | — | — | — | — | clean_parsing + 512-token chunks |
| chunk_1024 | — | — | — | — | clean_parsing + 1024-token chunks |
| section_aware | — | — | — | — | clean_parsing + chunks that follow headings |

Measured so far (indexing, M3 Pro): parsing 30 s, chunking 10 s, embedding 97 s on MPS, storing 31 s, so **2.8 min** for the full build. Retrieval takes about 10 to 25 ms per question and generation about 1 to 9 s.

## Roadmap

Following the six-week plan; the weeks set the order, not fixed dates.

- [x] **Week 1 · Phase 0: scope and plain baseline.** Download script, config-driven pipeline, one-command cited answers. See [`docs/week-01.md`](docs/week-01.md).
- [ ] **Week 2 · Phase 1: evaluation set.** `evaluate.py` with Recall@k, MRR and nDCG at 5/10/20, one row per run in `results/experiments.csv` ✅; labelling and validation tools ✅; 40 to 60 hand-written questions and the first baseline numbers ⏳. See [`docs/week-02.md`](docs/week-02.md).
- [ ] **Week 3 · Phase 2 and start of Phase 3.** Error-analysis tool ✅; clean parsing, chunk-size and section-aware experiments built ✅; measured results and named failure causes ⏳ (need the question set). See [`docs/week-03.md`](docs/week-03.md).
- [ ] **Week 4 · Phase 3: BM25 hybrid** with reciprocal rank fusion, and a cross-encoder reranker.
- [ ] **Week 5 · Phase 4: automatic citation checking**, a measured refusal rate, latency.
- [ ] **Week 6 · Phase 5: interface**, a GIF, this README with real numbers.

## Repository layout

```
configs/                   one file per experiment: baseline, clean_parsing, chunk_512, chunk_1024, section_aware
scripts/download_docs.py   fetch the pinned HTML docs (raw docs are never committed)
src/ragdocs/
  config.py                typed, validated YAML config and the index fingerprint
  download.py              versioned download, SHA-256 manifest, zip-slip-safe extraction
  ingest.py                parse HTML and chunk into fixed token windows
  index.py                 embed and store in ChromaDB, write the build manifest
  retrieve.py              exact dense retrieval (BM25 and rerank come later)
  generate.py              prompt, Llama 3.2 via Ollama, citation parsing
  labels.py                evaluation set: page labels from URLs, validation against the corpus
  evaluate.py              Recall@k, MRR, nDCG, Precision; run logging
  errors.py                evidence and suggested cause for each failure
  compare.py               question-by-question comparison with a sign test
  cli.py, eval_cli.py      the `ragdocs` command
data/eval_questions.json   the hand-written evaluation set (example format: eval_questions.example.json)
results/experiments.csv    one row per evaluation run; per-question details in results/runs/
tests/                     85 tests: chunking, parsing, search, labels, errors, metrics, config, citations (no models needed)
docs/                      week-by-week logs and the evaluation guide
archive/pdf-prototype/     the earlier prototype over RAG-evaluation papers (superseded)
```

Run the tests with `make test` (or `pytest`). They need neither the docs nor Ollama.

## Limitations (current baseline)

These are known trade-offs, stated up front:

- **The baseline is deliberately plain.** Pages are indexed with their navigation sidebars and footers; on this corpus that's about 61 to 70% of the text (measured in Week 1). Cleaning it up is a Phase 3 experiment that needs a "before" number first.
- **Baseline citations are page-level.** Its chunks don't follow headings. The `section_aware` experiment links to the exact section.
- **Citations are parsed but not yet verified.** The answer's `[n]` markers are matched to sources, but checking that a source really supports the claim is Week 5. A small 3B model can still misstate details or make up example output.
- **The evaluation set is self-built and modest in size** (40 to 60 questions), so metrics are indicative, not definitive.
- **The corpus is small**: two libraries, the example gallery excluded. Results may not carry over to larger or messier doc sets.
- **No conversation memory**: each question is answered on its own.
