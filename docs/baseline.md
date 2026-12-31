# Scope and a plain baseline

**Goal (from the plan):** you can ask a question and get a cited answer, however rough.
**Status:** done. `ragdocs ask "…"` answers from the pandas and scikit-learn docs with numbered citations to versioned doc URLs, and builds everything it needs on first use.

## Checklist

| Plan item | Where |
|---|---|
| Scope v1 to pandas and scikit-learn docs | `configs/baseline.yaml` → `corpus.sources` |
| Download the HTML docs into a clean local folder; don't commit raw files | `scripts/download_docs.py`, `src/ragdocs/download.py`, `data/.gitignore` |
| Plain baseline: fixed-size chunks, MiniLM, ChromaDB, Llama 3.2 | `ingest.py`, `index.py`, `retrieve.py`, `generate.py` |
| Runnable with one command and a config file | `ragdocs ask "…" -c configs/baseline.yaml` |
| Fixed random seeds | `seed: 42` → Python, NumPy, torch and the Ollama sampling seed; temperature 0 |
| A few tests | `tests/`: 36 tests, no models needed |

## Decisions and why

1. **Official zipped HTML builds, pinned by version.** pandas and scikit-learn both publish their full HTML docs as one zip. Downloading `pandas-docs/version/3.1/pandas.zip` and `scikit-learn.org/1.10/_downloads/scikit-learn-docs.zip` rather than "stable" means a re-download next year gives the same corpus. Each archive's SHA-256 is recorded in `data/raw/<library>/MANIFEST.json`.
2. **Scope.** Kept: the user guides, the API references and getting-started pages. Left out: release notes, contributor docs and scikit-learn's example gallery (346 pages), to keep v1 small; the gallery is a candidate for a later experiment. Scope is a list of path globs in the config.
3. **Redirect stubs skipped.** Of 3,276 in-scope pages, 843 are Sphinx `<meta http-equiv="refresh">` stubs left where pages moved. Indexing them would add hundreds of near-empty, duplicate "page has moved" chunks.
4. **Parsing is deliberately naive (`full_page`).** All visible `<body>` text, sidebars and footers included. Measured on this corpus, **boilerplate is about 61% of scikit-learn's and 70% of pandas' page text** (body text compared with the `<article>` element). Stripping it is the later "cleaner parsing" experiment, which needs this baseline as its "before".
5. **Chunks are counted in the embedding model's own tokens.** That way "254 tokens" means exactly what MiniLM sees. MiniLM reads at most 256 tokens including `[CLS]` and `[SEP]`, so **254 is the largest chunk it embeds whole**. A first build with 256 silently cut the last 2 tokens off 94% of chunks, and the build manifest now counts truncated chunks. This matters for the chunk-size experiments: with MiniLM, 512- and 1024-token chunks would embed only their first 254 tokens.
6. **Chunk text is sliced from the original page** using the tokenizer's character offsets, not decoded from token ids, so code and punctuation are kept exactly.
7. **Citations point to versioned URLs**, e.g. `https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/io.html`, so a citation still matches the text that was indexed.
8. **One index per experiment, with a fingerprint.** `data/index/<experiment>/` holds the Chroma store, a `chunks.jsonl` dump for inspection and a `manifest.json` (settings, counts, timings, package versions, corpus SHA-256s). If the config or the pipeline version changes, the index is reported as stale instead of silently reused.

## Bugs found and fixed

- **Code was broken apart during text extraction.** Highlighted code wraps each token in a `<span>`. Joining text nodes with newlines turned `df.fillna(0)` into `df / . / fillna / ( / 0 / )` on separate lines, which destroys the exact identifiers this project is about. The fix keeps the page's own whitespace, and a regression test checks it. This is extraction *correctness*, not the later "cleaning" experiment.
- **Llama 3.2 didn't cite at all** with the first prompt (0 citations on the first test question). Moving the citation rule *after* the excerpts, with a one-line example in the system prompt, fixed it on all 5 answerable test questions.
- **Retrieval time included model start-up.** The first query reported about 7 s; the model and vector index are now warmed up before timing, giving about 20 to 70 ms.

## Build numbers (real run, M3 Pro, MPS)

| Stage | Time |
|---|---|
| Parse 2,433 pages (27.2M chars) | 30 s |
| Chunk into 38,247 chunks (mean 246.9 tokens) | 10 s |
| Embed (all-MiniLM-L6-v2, 384-d) | 97 s |
| Store in ChromaDB | 31 s |
| **Total, `ragdocs build`** | **2.8 min** |

*A note on timing on macOS:* the very first build took 19 minutes of wall-clock time but only about 3 minutes of compute, because the Mac went to sleep mid-run. Use `caffeinate -i ragdocs build` for long runs.

## First observations (anecdotal, not metrics)

> **Later correction:** these answers came from ChromaDB's approximate search, which was later found to miss most of the true best matches on this index (see [`experiments.md`](experiments.md)). The table is kept as a record of what was seen; retrieval problems in it may be the search bug rather than parsing or chunking.

Six questions were run by hand to check that the pipeline works end to end. **These aren't an evaluation.** The question set is too small and not fixed in advance, so no conclusion about quality should be drawn until the evaluation set exists. They're recorded as leads for the error analysis.

| Question | What happened |
|---|---|
| fill missing values in a DataFrame | Cited `DataFrame.fillna` and "10 minutes to pandas". Comparison pages (Stata, SPSS) and a scikit-learn page also took retrieval slots. |
| `fit_transform` vs `transform` | Cited the scikit-learn Glossary (good). Before the extraction fix, it retrieved a TargetEncoder-specific passage and gave a misleading answer. |
| group by a column and take the mean | Cited the groupby pages, but **made up its printed output** (it shows 1.33 where the correct mean is 1.67). This is a faithfulness problem for the later citation checks. |
| `StratifiedKFold` vs `KFold` | Correct and cited. |
| CSV with a `;` separator | Correct and cited; 4 of the 5 retrieved chunks came from the same page (`io.html`). |
| train a transformer with PyTorch Lightning (out of scope) | Correctly refused: "I could not find this in the documentation." |

Leads for the error analysis: navigation text competing with content, near-duplicate chunks from one page filling the top 5, and comparison pages (pandas vs SAS/Stata/R) matching generic how-to questions.

## Next: the evaluation set

Write 40 to 60 real questions (by hand, from things actually looked up), label each with the correct **page URL or heading**, add a few unanswerable ones, then implement `evaluate.py` (Recall@k, MRR, nDCG at 5/10/20), logging one row per run to `results/experiments.csv`. `ragdocs search --json` already returns ranked page URLs to score against.
