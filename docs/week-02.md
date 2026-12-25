# Week 2: Phase 1, a trustworthy evaluation set

**Goal (from the plan):** one command prints your baseline metrics.
**Status:** the evaluation tooling is done and tested. **What's left is the question set itself (40 to 60 questions), which you write by hand**, as the plan requires. Then `ragdocs eval` prints the baseline.

## Checklist

| Plan item | Status | Where |
|---|---|---|
| Write 40 to 60 real questions from your own study life | **yours** | `ragdocs label` → `data/eval_questions.json`, guide in [`eval-guide.md`](eval-guide.md) |
| Label the correct passage by page or heading, not chunk ID | done | `labels.py`: URLs from any docs version, `library`+`page`, or a doc_id; `#anchors` kept as headings |
| Include a few questions with no answer in the docs | supported | `"answerable": false`; `eval --answers` measures refusal |
| `evaluate.py` with Recall@k, MRR and nDCG at k = 5, 10, 20, written to a file | done | `src/ragdocs/evaluate.py` → `results/experiments.csv` + `results/runs/<run_id>.json` |

## What was built

- **`ragdocs eval`** retrieves the top 20 for every question and prints Recall, MRR, nDCG and Precision at 5/10/20, a breakdown by library and category, the questions with no relevant page in the top 5 (the input for Week 3's error analysis) and retrieval latency. Each run appends **one row** to `results/experiments.csv` with the git commit (and whether the working tree had uncommitted changes), the config fingerprint and the **SHA-256 of the question set**, so any edit to the set is visible in the history. Full per-question rankings go to `results/runs/`.
- **`ragdocs eval --answers`** also runs Llama 3.2 on every question: refusal rate on unanswerable questions, false-refusal rate on answerable ones, how often answers cite, how often they cite a labelled page, and generation time.
- **`ragdocs eval --check`** validates the set and reports **every** problem at once: unknown pages (with "did you mean" suggestions), duplicate ids or questions, answerable questions without a page, unanswerable ones with a page. Labels pointing to Sphinx redirect stubs are followed to the real page. A label that silently matched nothing would score as a miss forever, so this check matters.
- **`ragdocs label`** is an interactive writer: paste a URL or search titles, and each question is saved as soon as it's complete.
- **`ragdocs pages "words"`** looks up a page's label by title. It reads the raw HTML titles, **never the retriever**, so it can't bias labels towards pages the system already finds.

## Design decisions

1. **Page-level relevance.** Labels name pages, so they survive re-chunking (the plan's requirement). A retrieved chunk is relevant if its page is labelled.
2. **Duplicates count once.** If three chunks of the right page are retrieved, Recall and nDCG credit that page once, at its best rank. Otherwise near-duplicate chunks would inflate scores. Precision@k is chunk-level and is reported with its caveat (one relevant page caps it far below 1).
3. **Unanswerable questions are kept out of the retrieval averages.** They have no relevant page, so recall is undefined for them. They're scored by the refusal check instead.
4. **Numbers are printed to two decimals with their k**, as the plan asks, and stored to four in the CSV.

## Tests

29 new tests (65 in total): Recall, MRR, nDCG and Precision against hand-computed values, including repeated chunks of the same page; URL parsing for every docs-URL style; validation of a broken set reporting all six problem types at once; CSV logging; and a regression test for a labelling bug found while testing (questions weren't saved to a new file).

## A finding from the smoke test (not a metric)

> **Correction (Week 3):** the 58% duplicate share is right, but the conclusion below is not. The navigation chunks did not out-rank the right page: `DataFrame.dropna` scores 0.71 against their 0.50. ChromaDB's approximate search never reached it. Search is now exact; see [`week-03.md`](week-03.md).

The pipeline was smoke-tested on a 5-question **example** set (`data/eval_questions.example.json`, clearly marked, not logged). The numbers from 5 questions mean nothing, but checking *why* two of the three answerable questions found no relevant page in the top 20 showed something real:

- For "drop rows with missing values", the top 8 hits were 8 different pandas API pages with **identical scores** (0.5041). They're the same chunk: the navigation sidebar shared by every `DataFrame` page.
- Across the whole index, **58% of the 38,247 chunks are exact copies of a chunk on another page**; the page-header and navigation chunk alone appears 624 times.

So the full-page boilerplate measured in Week 1 doesn't just waste space: identical navigation chunks crowd real content out of the top k. This is a lead for Week 3's error analysis and the "cleaner parsing" experiment. It's deliberately **not** fixed yet: the baseline has to be measured on your real question set first.

## Next steps

1. Write the questions: `ragdocs label`. Aim for 40 to 60, about 5 unanswerable; see [`eval-guide.md`](eval-guide.md).
2. `ragdocs eval --check` until it's clean.
3. Commit the question set, then run the baseline: `ragdocs eval --answers --note "baseline"`.
4. Fill in the README results table from `results/experiments.csv`, and commit the results.
