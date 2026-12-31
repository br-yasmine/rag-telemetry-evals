# Error analysis, parsing and chunking experiments

**Goal (from the plan):** name the top one or two causes of retrieval failure, and log the first improvements.
**Status:** all code and all five indexes are built and tested. **No results yet**: they need the hand-written question set. No number on this page is a quality metric.

## The bug that mattered most

The search was not returning the best matches, and had not been since the first version.

ChromaDB answers queries with an *approximate* index (HNSW). In the baseline, 58% of chunks are exact copies, mostly of the navigation menu. Such copies can fill each other's neighbour lists, leaving the search stuck among them. Compared with exact search on 7 questions, **it returned 8 of the 35 true top-5 chunks**. For "StandardScaler with_mean" it missed the `StandardScaler` page completely.

It surfaced because the error analysis searches 200 deep, and two questions that had "failed" suddenly passed. A deeper search should never change the top 5.

**Fix:** ChromaDB still stores the vectors, but the search compares the question with every one of them. It now returns 35 of 35, in about 10 to 25 ms per question.

**Why it could not wait:** clean parsing removes the duplicates. With the bug in place, that experiment would have been credited for repairing the index rather than for better text. No baseline had been logged, so no result had to be withdrawn. The [baseline](baseline.md) and [evaluation](evaluation.md) notes carry corrections.

## Experiments

Each one changes a single thing, and a test enforces it.

| Config | Compared with | What changes | Chunks | Repeated chunks |
|---|---|---|---|---|
| `baseline` | | | 38,247 | 58.5% |
| `clean_parsing` | `baseline` | only the `<article>` text, no `#` permalinks | 13,279 | 1.2% |
| `chunk_512` | `clean_parsing` | 512-token chunks | 6,826 | 0.5% |
| `chunk_1024` | `clean_parsing` | 1024-token chunks | 4,157 | 0.1% |
| `section_aware` | `clean_parsing` | chunks never cross a heading | 14,372 | 1.9% |

The last three assume clean parsing wins. If it does not, their configs must be changed to build on `baseline` before they are run.

Design choices:

- **Long chunks are embedded whole.** MiniLM reads 254 tokens at a time, so it would see only 56% of the text at 512 tokens and 35% at 1024. Longer chunks are embedded in 254-token windows and averaged. Averaging has its own cost, as it blurs several topics into one vector, so this tests chunk size *with this embedder*.
- **Bigger chunks put more text in the top 5**, which can lift page-level recall on its own. Each run therefore records `context_tokens@5`.
- **Overlap stays at 32 tokens** throughout.
- **Section-aware chunks** are cut at 254 tokens inside long sections. Their citations link to the exact heading.
- **The baseline is unchanged:** after the code changes its chunks were checked to be identical to the original ones.

## Error analysis: `ragdocs errors`

A failure is a question with no labelled page in the top 5. The suggested cause is the first rule that fits; the thresholds were set before any real question was scored.

| Cause | Rule |
|---|---|
| Messy parsing | at least 3 of the top 5 chunks are mostly text from outside the article |
| Vocabulary mismatch | the labelled page contains under half of the question's words |
| Answer split across chunks | its best chunk has under 60% of the words the page has |
| Wrong section retrieved | none of the above |

These rules count words and do not understand the text. `ragdocs errors --confirm` shows the evidence and asks for a human verdict, with no default answer.

## Comparing runs: `ragdocs compare`

Recall@5 decides and MRR@10 breaks ties, as fixed before any result. The command also counts questions won and lost and runs an exact sign test. Five wins and no losses is still inconclusive (p = 0.06); six and none is not (p = 0.03). Several experiments are tested, so a single p just under 0.05 is weak evidence.

## Next steps

1. Write the questions: `ragdocs label`, then `ragdocs eval --check`, and commit the set.
2. `ragdocs eval --note baseline`, then `ragdocs errors --confirm`. Write the paragraph naming the top one or two causes here.
3. `ragdocs eval -c configs/clean_parsing.yaml`, then the other three configs, with one commit per experiment.
4. `ragdocs compare baseline clean_parsing`, then `ragdocs compare clean_parsing chunk_512 chunk_1024 section_aware`.
5. Fill in the README table, including what did not help.
