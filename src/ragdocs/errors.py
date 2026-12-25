"""Error analysis: why did retrieval miss a question?

A question is a **failure** when no labelled page appears in the top 5. For each
failure this module gathers evidence and suggests one of the plan's four causes:

* ``messy_parsing``        navigation or footer text took most of the top 5
* ``vocabulary_mismatch``  the labelled pages hardly use the question's words
* ``answer_split``         the page has the words, but no single chunk has most of them
* ``wrong_section``        none of the above: related content from elsewhere ranked higher

The suggestion is a fixed rule applied to simple counts. It is a starting point,
not a verdict: a person reads the evidence and records the confirmed cause.
The thresholds were set before any real question had been evaluated.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .config import Config
from .download import source_dir
from .evaluate import RESULTS_DIR, first_relevant_rank
from .index import CHUNKS_NAME
from .ingest import parse_page
from .labels import EvalSet, page_index

ERRORS_DIR = RESULTS_DIR / "errors"
CAUSES = {
    "messy_parsing": "messy parsing",
    "vocabulary_mismatch": "vocabulary mismatch",
    "answer_split": "answer split across chunks",
    "wrong_section": "wrong section retrieved",
}
FAIL_K = 5
DEEP_K = 200

BOILERPLATE_CHUNK = 0.5      # a chunk is boilerplate if over half its text is outside <article>
MESSY_MIN_HITS = 3           # ...and parsing is blamed if at least 3 of the top 5 are
LOW_PAGE_COVERAGE = 0.5      # labelled pages contain under half of the question's words
SPLIT_RATIO = 0.6            # best chunk holds under 60% of the words its page holds

_WORD_RE = re.compile(r"[a-z_][a-z0-9_]*")
_STOPWORDS = frozenset(
    """a about after all am an and any are as at be been before being between both but by can cannot could did do does
    doing don each every for from get give gives had has have how i if in into is it its just like make me mean my need
    no not of off on one only or other our out over same should so some such t than that the their them then there these
    they this those to too up use used using very want was way we were what when where which while who why will with
    without work works would you your pandas sklearn scikit learn python""".split()
)


def content_words(question: str) -> list[str]:
    """The question's distinct meaningful words, identifiers included."""
    words = _WORD_RE.findall(question.lower())
    return list(dict.fromkeys(w for w in words if w not in _STOPWORDS and len(w) > 1))


def _stem(word: str) -> str:
    """Very light stemming, so 'rows' matches 'row' and 'scaling' matches 'scale'."""
    if "_" in word:
        return word                      # never alter identifiers
    for suffix in ("ing", "ed", "es", "s", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def words_found(words: list[str], text: str) -> set[str]:
    """Which words start some word (or identifier part) of ``text``."""
    text = text.lower()
    return {w for w in words if re.search(rf"(?<![a-z0-9]){re.escape(_stem(w))}", text)}


def boilerplate_share(chunk_text: str, article_lines: set[str]) -> float:
    """Share of a chunk's characters on lines that are not in the page's article."""
    lines = [line.strip() for line in chunk_text.splitlines() if line.strip()]
    # The first and last lines may be cut mid-way by the token window, so accept
    # a partial match for them.
    total = outside = 0
    for position, line in enumerate(lines):
        total += len(line)
        inside = line in article_lines
        if not inside and position in (0, len(lines) - 1):
            inside = len(line) > 3 and any(line in full for full in article_lines)
        outside += 0 if inside else len(line)
    return outside / total if total else 0.0


def suggest_cause(boilerplate_hits: int, page_coverage: float, best_chunk_coverage: float) -> str:
    if boilerplate_hits >= MESSY_MIN_HITS:
        return "messy_parsing"
    if page_coverage < LOW_PAGE_COVERAGE:
        return "vocabulary_mismatch"
    if best_chunk_coverage < SPLIT_RATIO * page_coverage:
        return "answer_split"
    return "wrong_section"


def errors_path(config: Config) -> Path:
    return ERRORS_DIR / f"{config.experiment}.json"


def _load_chunks(config: Config, doc_ids: set[str]) -> dict[str, list[dict]]:
    chunks = defaultdict(list)
    with (config.index_dir / CHUNKS_NAME).open(encoding="utf-8") as handle:
        for line in handle:
            chunk = json.loads(line)
            if chunk["doc_id"] in doc_ids:
                chunks[chunk["doc_id"]].append(chunk)
    return chunks


def analyse(config: Config, eval_set: EvalSet, retriever) -> dict:
    """Evidence and a suggested cause for every failed question."""
    index = page_index(config)
    roots = {source.name: source_dir(config, source) for source in config.corpus.sources}

    @lru_cache(maxsize=None)
    def article(doc_id: str) -> str:
        page = index.pages[doc_id]
        raw = (roots[page.library] / page.path).read_text(encoding="utf-8", errors="replace")
        return parse_page(raw, mode="main_content")[1]

    failed = []
    for question in eval_set.answerable:
        hits = retriever.search(question.question, k=DEEP_K)
        rank = first_relevant_rank([h.doc_id for h in hits], question.relevant_ids)
        if rank is None or rank > FAIL_K:
            failed.append((question, hits, rank))

    chunks = _load_chunks(config, {doc for q, _, _ in failed for doc in q.relevant_ids})
    failures = []
    for question, hits, rank in failed:
        words = content_words(question.question)
        n = max(1, len(words))
        # Judge each labelled page on its own and keep the most favourable one:
        # any one labelled page would have been a success.
        best_page, page_cov, chunk_cov, chunk_id = "", -1.0, 0.0, None
        for doc_id in sorted(question.relevant_ids):
            on_page = words_found(words, article(doc_id))
            coverage = len(on_page) / n
            # Only words the article has count: baseline chunks also hold navigation text.
            scored = [(len(words_found(words, c["text"]) & on_page) / n, c["chunk_id"]) for c in chunks.get(doc_id, [])]
            top = max(scored, default=(0.0, None), key=lambda item: item[0])
            if (coverage, top[0]) > (page_cov, chunk_cov):
                best_page, page_cov, (chunk_cov, chunk_id) = doc_id, coverage, top
        top_hits = [
            {
                "rank": h.rank,
                "doc_id": h.doc_id,
                "score": round(h.score, 4),
                "boilerplate": round(boilerplate_share(h.text, set(article(h.doc_id).splitlines())), 2),
                "snippet": " ".join(h.text.split())[:160],
            }
            for h in hits[:FAIL_K]
        ]
        messy = sum(1 for h in top_hits if h["boilerplate"] > BOILERPLATE_CHUNK)
        found = words_found(words, article(best_page))
        failures.append(
            {
                "id": question.id,
                "question": question.question,
                "relevant": sorted(question.relevant_ids),
                "first_relevant_rank": rank,
                "evidence": {
                    "boilerplate_hits_in_top_5": messy,
                    "question_words": words,
                    "words_missing_from_page": [w for w in words if w not in found],
                    "best_page": best_page,
                    "page_word_coverage": round(page_cov, 2),
                    "best_chunk_word_coverage": round(chunk_cov, 2),
                    "best_chunk": chunk_id,
                },
                "top_hits": top_hits,
                "suggested_cause": suggest_cause(messy, page_cov, chunk_cov),
                "confirmed_cause": None,
                "comment": "",
            }
        )
    return {
        "experiment": config.experiment,
        "config_fingerprint": config.index_fingerprint(),
        "eval_set_sha256": eval_set.sha256[:12],
        "n_answerable": len(eval_set.answerable),
        "fail_k": FAIL_K,
        "searched_depth": DEEP_K,
        "failures": failures,
    }


def keep_confirmations(report: dict, previous: dict | None) -> dict:
    """Carry confirmed causes over a rerun, only if nothing they rest on changed."""
    if previous and all(previous.get(k) == report[k] for k in ("config_fingerprint", "eval_set_sha256")):
        old = {f["id"]: f for f in previous["failures"]}
        for failure in report["failures"]:
            if failure["id"] in old:
                failure["confirmed_cause"] = old[failure["id"]]["confirmed_cause"]
                failure["comment"] = old[failure["id"]]["comment"]
    return report


def cause_counts(report: dict, key: str) -> Counter:
    return Counter(f[key] for f in report["failures"] if f[key])


def save_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
