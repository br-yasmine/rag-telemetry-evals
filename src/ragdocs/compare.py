"""Compare logged runs question by question, on the same evaluation set.

The decision rule was fixed before any result existed: the higher Recall@5 wins
and MRR@10 breaks ties. With 40-60 questions a small gap can be luck, so each
comparison also reports how many questions got better or worse and an exact sign
test on them. Above p = 0.05 the difference is called inconclusive.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .evaluate import RUNS_DIR

ALPHA = 0.05


class CompareError(RuntimeError):
    """The requested runs do not exist or cannot be compared fairly."""


def latest_run(experiment: str, runs_dir: Path = RUNS_DIR) -> dict:
    # Run ids start with a UTC timestamp, so the last name is the newest run.
    for path in sorted(runs_dir.glob(f"*_{experiment}.json"), reverse=True):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["experiment"] == experiment:
            return run
    raise CompareError(f"No logged run for '{experiment}'. Run `ragdocs eval -c configs/{experiment}.yaml` first.")


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact p-value that wins and losses are equally likely."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare_pair(reference: dict, run: dict, metric: str = "recall@5") -> dict:
    if reference["eval_set_sha256"] != run["eval_set_sha256"]:
        raise CompareError(
            f"'{reference['experiment']}' and '{run['experiment']}' were scored on different versions of the "
            "question set. Run `ragdocs eval` again for both."
        )
    before = {q["id"]: q["metrics"][metric] for q in reference["questions"] if q["answerable"]}
    after = {q["id"]: q["metrics"][metric] for q in run["questions"] if q["answerable"]}
    won = sorted(i for i in before if after[i] > before[i])
    lost = sorted(i for i in before if after[i] < before[i])
    p = sign_test(len(won), len(lost))
    verdict = "inconclusive" if p >= ALPHA else ("better" if len(won) > len(lost) else "worse")
    return {
        "delta": run["overall"][metric] - reference["overall"][metric],
        "won": won, "lost": lost, "p_value": p, "verdict": verdict,
    }


def pick_best(runs: list[dict]) -> dict:
    """Highest Recall@5, then MRR@10; an exact tie keeps the earlier (simpler) one."""
    return max(runs, key=lambda r: (round(r["overall"]["recall@5"], 9), round(r["overall"]["mrr@10"], 9)))


def markdown_table(runs: list[dict], pairs: list[dict | None]) -> str:
    lines = [
        "| Experiment | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Won / lost | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for run, pair in zip(runs, pairs):
        numbers = " | ".join(f"{run['overall'][m]:.2f}" for m in ("recall@5", "recall@10", "mrr@10", "ndcg@10"))
        change = f"{len(pair['won'])} / {len(pair['lost'])} | {pair['verdict']}" if pair else "— | reference"
        lines.append(f"| {run['experiment']} | {numbers} | {change} |")
    return "\n".join(lines)
