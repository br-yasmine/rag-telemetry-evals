"""Measure retrieval quality on the hand-labelled evaluation set.

One command (``ragdocs eval``) retrieves the top 20 chunks for every answerable
question and reports, at k = 5, 10 and 20:

* **Recall@k**    share of a question's relevant pages found in the top k (main target)
* **MRR@k**       1 / rank of the first relevant chunk (0 if none in the top k)
* **nDCG@k**      rewards relevant pages ranked higher; useful with several relevant pages
* **Precision@k** share of the top-k chunks that come from a relevant page. With one
  relevant page per question, it is capped well below 1, so read it with care.

Relevance is judged at PAGE level, because labels name pages, not chunks. When
several chunks of one relevant page are retrieved, Recall and nDCG count that
page once, at its best rank, so near-duplicate chunks cannot inflate the score.

Unanswerable questions have no relevant page and are left out of the retrieval
metrics. ``--answers`` also runs the LLM on every question and reports whether it
refuses the unanswerable ones and cites on the answerable ones.

Each run appends one row to ``results/experiments.csv`` and saves per-question
detail to ``results/runs/<run_id>.json``.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import PROJECT_ROOT, Config
from .labels import EvalSet, Question

RESULTS_DIR = PROJECT_ROOT / "results"
EXPERIMENTS_CSV = RESULTS_DIR / "experiments.csv"
RUNS_DIR = RESULTS_DIR / "runs"
DEFAULT_KS = (5, 10, 20)


# ---------------------------------------------------------------------------
# Metrics (pure functions over a ranked list of page ids)
# ---------------------------------------------------------------------------

def first_relevant_rank(ranked: list[str], relevant: set[str]) -> int | None:
    """1-based rank of the first retrieved chunk whose page is relevant."""
    return next((rank for rank, doc in enumerate(ranked, start=1) if doc in relevant), None)


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("recall is undefined without relevant pages")
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    rank = first_relevant_rank(ranked[:k], relevant)
    return 1.0 / rank if rank else 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG; each relevant page earns gain only once, at its best rank."""
    if not relevant:
        raise ValueError("nDCG is undefined without relevant pages")
    seen: set[str] = set()
    dcg = 0.0
    for rank, doc in enumerate(ranked[:k], start=1):
        if doc in relevant and doc not in seen:
            seen.add(doc)
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(1 for doc in ranked[:k] if doc in relevant) / k


def question_metrics(ranked: list[str], relevant: set[str], ks=DEFAULT_KS) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
        metrics[f"mrr@{k}"] = mrr_at_k(ranked, relevant, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(ranked, relevant, k)
        metrics[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
    return metrics


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: statistics.fmean(row[key] for row in rows) for key in rows[0]}


# ---------------------------------------------------------------------------
# A run
# ---------------------------------------------------------------------------

@dataclass
class QuestionResult:
    id: str
    question: str
    answerable: bool
    library: str | None
    category: str | None
    relevant: list[str]
    retrieved: list[dict]                 # rank, doc_id, chunk_id, score
    first_relevant_rank: int | None
    metrics: dict[str, float]
    retrieval_ms: float
    answer: dict | None = None            # filled in with --answers


@dataclass
class RunResult:
    run_id: str
    timestamp: str
    experiment: str
    config_file: str
    config_fingerprint: str
    eval_set: str
    eval_set_sha256: str
    git_commit: str
    git_dirty: bool
    ks: list[int]
    retrieve_k: int
    n_questions: int
    n_answerable: int
    n_unanswerable: int
    overall: dict[str, float]
    by_library: dict[str, dict]
    by_category: dict[str, dict]
    latency_ms: dict[str, float]
    context_tokens_at_5: float            # mean text in the top 5; larger chunks see more text per hit
    answers: dict | None
    note: str
    questions: list[QuestionResult] = field(default_factory=list)


def _git_state() -> tuple[str, bool]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def _group(results: list[QuestionResult], key) -> dict[str, dict]:
    groups: dict[str, list[QuestionResult]] = {}
    for result in results:
        groups.setdefault(key(result) or "unspecified", []).append(result)
    return {
        name: {"n": len(items), **mean_metrics([r.metrics for r in items])}
        for name, items in sorted(groups.items())
    }


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[index]


def run_evaluation(
    config: Config,
    eval_set: EvalSet,
    retriever,
    ks=DEFAULT_KS,
    with_answers: bool = False,
    note: str = "",
    progress=None,
) -> RunResult:
    """Retrieve for every question and score it. ``progress`` is an optional callback(i, n)."""
    ks = sorted(set(ks))
    retrieve_k = max(ks)
    results: list[QuestionResult] = []
    answer_fn = None
    if with_answers:
        from .generate import answer as answer_fn  # imported lazily: only needed with --answers

    questions: list[Question] = eval_set.questions
    for i, question in enumerate(questions, start=1):
        hits, seconds = retriever.timed_search(question.question, k=retrieve_k)
        ranked = [hit.doc_id for hit in hits]
        relevant = question.relevant_ids
        metrics = question_metrics(ranked, relevant, ks) if question.answerable else {}
        result = QuestionResult(
            id=question.id,
            question=question.question,
            answerable=question.answerable,
            library=question.library,
            category=question.category,
            relevant=sorted(relevant),
            retrieved=[
                {"rank": h.rank, "doc_id": h.doc_id, "chunk_id": h.chunk_id, "score": round(h.score, 4),
                 "n_tokens": h.n_tokens}
                for h in hits
            ],
            first_relevant_rank=first_relevant_rank(ranked, relevant) if question.answerable else None,
            metrics=metrics,
            retrieval_ms=seconds * 1000,
        )
        if answer_fn is not None:
            reply = answer_fn(config, retriever, question.question)
            result.answer = {
                "text": reply.text,
                "refused": reply.refused,
                "cited": reply.cited,
                "invalid_citations": reply.invalid_citations,
                # Did the answer cite at least one chunk from a labelled page?
                "cited_relevant_page": any(reply.sources[n - 1].doc_id in relevant for n in reply.cited),
                "generation_s": round(reply.generation_s, 3),
            }
        results.append(result)
        if progress:
            progress(i, len(questions))

    answerable = [r for r in results if r.answerable]
    latencies = [r.retrieval_ms for r in results]
    commit, dirty = _git_state()
    now = datetime.now(timezone.utc)
    return RunResult(
        run_id=f"{now:%Y%m%d-%H%M%S}_{config.experiment}",
        timestamp=now.isoformat(timespec="seconds"),
        experiment=config.experiment,
        config_file=str(Path(config.path).relative_to(PROJECT_ROOT)) if config.path else "",
        config_fingerprint=config.index_fingerprint(),
        eval_set=_relative(eval_set.path),
        eval_set_sha256=eval_set.sha256[:12],
        git_commit=commit,
        git_dirty=dirty,
        ks=ks,
        retrieve_k=retrieve_k,
        n_questions=len(results),
        n_answerable=len(answerable),
        n_unanswerable=len(results) - len(answerable),
        overall=mean_metrics([r.metrics for r in answerable]),
        by_library=_group(answerable, lambda r: r.library),
        by_category=_group(answerable, lambda r: r.category),
        latency_ms={
            "mean": round(statistics.fmean(latencies), 1),
            "p95": round(_percentile(latencies, 95), 1),
        },
        context_tokens_at_5=round(
            statistics.fmean(sum(h["n_tokens"] for h in r.retrieved[:5]) for r in results), 1
        ),
        answers=_answer_summary(results) if with_answers else None,
        note=note,
        questions=results,
    )


def _answer_summary(results: list[QuestionResult]) -> dict:
    answerable = [r.answer for r in results if r.answerable]
    unanswerable = [r.answer for r in results if not r.answerable]

    def share(items, key):
        return round(sum(1 for a in items if a[key]) / len(items), 4) if items else None

    gen_times = [r.answer["generation_s"] for r in results]
    return {
        # On unanswerable questions, refusing is the right behaviour.
        "refusal_rate_unanswerable": share(unanswerable, "refused"),
        # On answerable ones, refusing is a false refusal.
        "false_refusal_rate": share(answerable, "refused"),
        "cited_rate_answerable": share([a for a in answerable if not a["refused"]], "cited"),
        "cited_relevant_page_rate": share([a for a in answerable if not a["refused"]], "cited_relevant_page"),
        "generation_s_mean": round(statistics.fmean(gen_times), 2),
        "generation_s_p95": round(_percentile(gen_times, 95), 2),
    }


def _relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "run_id", "timestamp", "experiment", "note", "git_commit", "git_dirty",
    "config_fingerprint", "eval_set", "eval_set_sha256", "n_answerable", "n_unanswerable",
    "recall@5", "recall@10", "recall@20",
    "mrr@5", "mrr@10", "mrr@20",
    "ndcg@5", "ndcg@10", "ndcg@20",
    "precision@5", "context_tokens@5",
    "retrieval_ms_mean", "retrieval_ms_p95",
    "refusal_rate_unanswerable", "false_refusal_rate", "cited_rate_answerable", "generation_s_mean",
]


def csv_row(run: RunResult) -> dict:
    row = {
        "run_id": run.run_id,
        "timestamp": run.timestamp,
        "experiment": run.experiment,
        "note": run.note,
        "git_commit": run.git_commit,
        "git_dirty": run.git_dirty,
        "config_fingerprint": run.config_fingerprint,
        "eval_set": run.eval_set,
        "eval_set_sha256": run.eval_set_sha256,
        "n_answerable": run.n_answerable,
        "n_unanswerable": run.n_unanswerable,
        "context_tokens@5": run.context_tokens_at_5,
        "retrieval_ms_mean": run.latency_ms["mean"],
        "retrieval_ms_p95": run.latency_ms["p95"],
    }
    for key in CSV_COLUMNS:
        if key in run.overall:
            row[key] = f"{run.overall[key]:.4f}"
    for key in ("refusal_rate_unanswerable", "false_refusal_rate", "cited_rate_answerable", "generation_s_mean"):
        value = (run.answers or {}).get(key)
        row[key] = "" if value is None else value
    return {key: row.get(key, "") for key in CSV_COLUMNS}


def save_run(run: RunResult, csv_path: Path = EXPERIMENTS_CSV, runs_dir: Path = RUNS_DIR) -> Path:
    """Append one row to the experiments CSV and write the full run as JSON."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_path = runs_dir / f"{run.run_id}.json"
    run_path.write_text(json.dumps(asdict(run), indent=2, ensure_ascii=False), encoding="utf-8")

    new_file = not csv_path.exists()
    if not new_file:
        with csv_path.open(encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle), [])
        if header != CSV_COLUMNS:
            raise RuntimeError(
                f"{csv_path} has different columns than this version of ragdocs writes. "
                "Rename it (to keep its history) and run again to start a new file."
            )
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(csv_row(run))
    return run_path
