import json
from collections import defaultdict
from pathlib import Path

from retrieve import retrieve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_SET_PATH = PROJECT_ROOT / "data" / "eval_set_v2.json"
RESULTS_PATH = PROJECT_ROOT / "results" / "retrieval_eval_k10_v2.json"
K = 10


def evaluate_question(example: dict[str, object]) -> dict[str, object]:
    expected_ids = example["relevant_chunk_ids"]
    if not expected_ids:
        raise ValueError(
            f"Evaluation entry {example.get('id', '<unknown>')!r} "
            "has no relevant chunk IDs"
        )

    hits = retrieve(str(example["question"]), k=K)
    retrieved_ids = [
        f"{hit['source']}::chunk-{int(hit['chunk_id']):04d}" for hit in hits
    ]

    expected_id_set = set(expected_ids)
    relevant_retrieved = expected_id_set.intersection(retrieved_ids)
    first_relevant_rank = next(
        (
            rank
            for rank, chunk_id in enumerate(retrieved_ids, start=1)
            if chunk_id in expected_id_set
        ),
        None,
    )

    return {
        "id": example["id"],
        "question": example["question"],
        "difficulty": example.get("difficulty", "unknown"),
        "expected_ids": expected_ids,
        "ranked_retrieved_ids": retrieved_ids,
        "metrics": {
            "precision_at_5": len(relevant_retrieved) / K,
            "recall_at_5": len(relevant_retrieved) / len(expected_id_set),
            "reciprocal_rank_at_5": (
                1 / first_relevant_rank if first_relevant_rank else 0.0
            ),
        },
    }


def average_metrics(results: list[dict[str, object]]) -> dict[str, float | int]:
    count = len(results)
    return {
        "question_count": count,
        "precision_at_5": sum(r["metrics"]["precision_at_5"] for r in results)
        / count,
        "recall_at_5": sum(r["metrics"]["recall_at_5"] for r in results)
        / count,
        "mrr_at_5": sum(
            r["metrics"]["reciprocal_rank_at_5"] for r in results
        )
        / count,
    }


def main() -> None:
    eval_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    if not eval_set:
        raise ValueError(f"Evaluation dataset is empty: {EVAL_SET_PATH}")

    for example in eval_set:
        if not example.get("relevant_chunk_ids"):
            raise ValueError(
                f"Evaluation entry {example.get('id', '<unknown>')!r} "
                "has no relevant chunk IDs"
            )

    results = [evaluate_question(example) for example in eval_set]
    grouped_results: dict[str, list[dict[str, object]]] = defaultdict(list)
    for result in results:
        grouped_results[str(result["difficulty"])].append(result)

    summaries = {
        "overall": average_metrics(results),
        "by_difficulty": {
            difficulty: average_metrics(group)
            for difficulty, group in sorted(grouped_results.items())
        },
    }

    print(
        f"{'ID':<12} {'Difficulty':<12} {'Precision@5':>12} "
        f"{'Recall@5':>10} {'Reciprocal rank@5':>18}"
    )
    for result in results:
        metrics = result["metrics"]
        print(
            f"{result['id']:<12} {result['difficulty']:<12} "
            f"{metrics['precision_at_5']:>12.4f} "
            f"{metrics['recall_at_5']:>10.4f} "
            f"{metrics['reciprocal_rank_at_5']:>18.4f}"
        )

    overall = summaries["overall"]
    print(
        f"Overall (n={overall['question_count']}): "
        f"Precision@5={overall['precision_at_5']:.4f}, "
        f"Recall@5={overall['recall_at_5']:.4f}, "
        f"MRR@5={overall['mrr_at_5']:.4f}"
    )
    print("By difficulty:")
    for difficulty, summary in summaries["by_difficulty"].items():
        print(
            f"  {difficulty} (n={summary['question_count']}): "
            f"Precision@5={summary['precision_at_5']:.4f}, "
            f"Recall@5={summary['recall_at_5']:.4f}, "
            f"MRR@5={summary['mrr_at_5']:.4f}"
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"results": results, "summaries": summaries}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved results: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
