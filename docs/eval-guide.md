# Writing the evaluation set

The evaluation set is the ruler for every later change. If the ruler is bad, every "improvement" is a guess. This page explains how to write it so the numbers mean something.

**Goal:** 40 to 60 questions in `data/eval_questions.json`, including about 5 that the docs can't answer, each answerable one labelled with the page(s) that answer it.

## The workflow

```bash
ragdocs label              # write questions one by one; each is saved immediately
ragdocs eval --check       # validate: every label must resolve to a page in the corpus
ragdocs eval --note "baseline, first real eval set"   # the baseline numbers, logged to results/
```

`ragdocs label` asks for the question, the library, whether the docs answer it, and the relevant page(s). For a page you can:

- **paste the URL** you'd send a friend, from any docs version: `https://pandas.pydata.org/docs/user_guide/reshaping.html#pivot-tables`. The `#anchor` is kept as a heading hint.
- **type words from the page title** (`pivot`, `confusion matrix`) and pick from the matches.

The title search reads page titles only, never what the assistant retrieves, so looking up a label can't nudge you towards pages the system already finds. `ragdocs pages "words"` runs the same lookup outside the labelling flow.

You can also edit `data/eval_questions.json` by hand. `data/eval_questions.example.json` shows every accepted format.

## Rules that keep the numbers honest

1. **Write real questions**: things you've actually looked up in coursework, projects or notebooks. Use your own wording, the way you'd type it at 11 pm. Don't copy page headings: that leaks the answer's vocabulary into the question and flatters retrieval.
2. **Label before you ask.** Decide which page answers the question *before* running `ragdocs ask` or `search` on it. Labelling after seeing the system's output bends labels towards what the system found.
3. **Label pages, generously but honestly.** List every page that fully answers the question, which is often both an API page (`DataFrame.pivot`) and a user-guide page (`Reshaping and pivot tables`). Don't list pages that only mention the topic in passing.
4. **Freeze the set.** Once you've run the baseline, don't edit questions or labels to make a later experiment look better. Every run records the set's SHA-256 (`eval_set_sha256` in `results/experiments.csv`), so any change to the file is visible. If a label turns out to be genuinely *wrong*, fix it, rerun the baseline, and record why in the question's `notes`.
5. **Don't tune against it by hand.** Configs are compared on this set; no wording is changed to suit a config.

## A good mix

There's no quota, but a varied set makes the error analysis in Week 3 much more useful:

| Mix | Suggestion |
|---|---|
| Library | roughly half pandas, half scikit-learn |
| Category | `how-to` ("how do I…"), `api` (a parameter or return value), `concept` ("when should I use…"), `troubleshooting` (a warning or error message you hit) |
| Identifiers | some questions that name an exact function (`fit_transform`, `pd.merge_asof`), some that describe it in plain words: this is exactly what hybrid search will be tested on |
| Unanswerable | about 5: plausible but outside these docs (another library, a feature pandas doesn't have, deployment questions). The assistant should refuse these. |

## The file format

```json
{
  "questions": [
    {
      "id": "q001",
      "question": "How do I turn a long table into a wide one?",
      "answerable": true,
      "library": "pandas",
      "category": "how-to",
      "relevant": [
        "https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pivot.html",
        {"library": "pandas", "page": "user_guide/reshaping.html", "heading": "Pivot tables"}
      ],
      "notes": "optional"
    },
    { "id": "q050", "question": "How do I deploy a model to AWS Lambda?", "answerable": false, "category": "unanswerable" }
  ]
}
```

`library` is `pandas`, `scikit-learn`, or omitted when a question spans both or neither. `category` is `how-to`, `api`, `concept`, `troubleshooting` or `unanswerable`.

## How it's scored

- Relevance is judged at **page** level: a retrieved chunk counts if it comes from a labelled page. Labels therefore survive any change to chunking.
- **Recall@k**: the share of a question's labelled pages that appear in the top k. **MRR@k**: 1 / rank of the first relevant chunk. **nDCG@k**: rewards relevant pages near the top. Each is reported at k = 5, 10 and 20, averaged over answerable questions.
- If several chunks of one labelled page are retrieved, Recall and nDCG count that page **once**, so duplicates can't inflate the score. Precision@k counts chunks, and with one relevant page it's capped well below 1.
- Unanswerable questions are excluded from the retrieval metrics. `ragdocs eval --answers` runs the LLM too and reports how often it refuses them (should be high) and how often it wrongly refuses answerable ones (should be low).
- Headings are recorded but not yet scored: chunks don't carry headings until section-aware chunking (Week 3).
