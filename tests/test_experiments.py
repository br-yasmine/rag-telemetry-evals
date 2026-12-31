"""Experiments: clean parsing, section-aware chunks, long-text windows, error causes, comparisons."""

import re

import pytest

from ragdocs.compare import CompareError, compare_pair, latest_run, pick_best, sign_test
from ragdocs.config import CHUNKING_STRATEGIES, PROJECT_ROOT, ConfigError, load_config
from ragdocs.errors import (
    boilerplate_share, content_words, keep_confirmations, suggest_cause, words_found,
)
from ragdocs.index import window_text
from ragdocs.ingest import Document, chunk_documents, parse_document, split_by_sections

PAGE = """<html><head><title>Missing data — pandas 3.1.2 documentation</title></head><body>
<nav>Skip to main content</nav>
<article class="bd-article"><section id="missing"><h1>Missing data<a class="headerlink" href="#missing">#</a></h1>
<p>Intro text.</p>
<section id="filling"><h2>Filling<a class="headerlink" href="#filling">#</a></h2>
<p>Use <code>df.fillna(0)</code> here.</p></section>
<section id="dropping"><h2>Dropping</h2>
<p>Use dropna.</p></section>
<p>Closing words.</p></section></article>
<footer>Copyright</footer></body></html>"""


class WordTokenizer:
    """One token per whitespace-separated word, with the interface the code needs."""

    def __call__(self, texts, **_):
        single = isinstance(texts, str)
        offsets = [[m.span() for m in re.finditer(r"\S+", t)] for t in ([texts] if single else texts)]
        return {"offset_mapping": offsets[0] if single else offsets}


def test_main_content_drops_navigation_footer_and_permalinks():
    title, text, _ = parse_document(PAGE, mode="main_content")
    assert title == "Missing data"
    assert text == ("Missing data\nIntro text.\nFilling\nUse df.fillna(0) here.\nDropping\nUse dropna.\nClosing words.")


def test_sections_are_exact_slices_and_text_after_a_subsection_returns_to_the_parent():
    _, text, sections = parse_document(PAGE, mode="main_content")
    assert "".join(text[s.start:s.end] for s in sections) == text
    assert [(s.anchor, text[s.start:s.end].strip()) for s in sections] == [
        ("missing", "Missing data\nIntro text."),
        ("filling", "Filling\nUse df.fillna(0) here."),
        ("dropping", "Dropping\nUse dropna."),
        ("missing", "Closing words."),
    ]


def test_page_without_article_is_an_error_not_silent_boilerplate():
    with pytest.raises(ValueError, match="article"):
        parse_document("<html><body><p>x</p></body></html>", mode="main_content")


def test_section_chunks_never_cross_headings_and_long_sections_are_split():
    _, text, sections = parse_document(PAGE, mode="main_content")
    offsets = WordTokenizer()(text)["offset_mapping"]
    pieces = split_by_sections(text, offsets, sections, size=3, overlap=1)
    assert all(n <= 3 for _, n, _, _ in pieces)
    assert not any("Filling" in piece and "Intro" in piece for piece, *_ in pieces)
    assert [p[0] for p in pieces if p[3] == "filling"] == ["Filling\nUse df.fillna(0)", "df.fillna(0) here."]
    assert {w for p in pieces for w in p[0].split()} == set(text.split())


def test_section_chunks_link_to_their_heading():
    _, text, sections = parse_document(PAGE, mode="main_content")
    doc = Document("pandas/m.html", "pandas", "3.1", "m.html", "Missing data", "https://x/m.html", text, sections)
    chunks = chunk_documents([doc], WordTokenizer(), 100, 10, strategy="section_aware")
    assert [c.url for c in chunks][:2] == ["https://x/m.html#missing", "https://x/m.html#filling"]
    plain = chunk_documents([doc], WordTokenizer(), 100, 10)
    assert [(c.url, c.heading) for c in plain] == [("https://x/m.html", "")]


def test_long_text_windows_cover_everything_once():
    text = " ".join(f"w{i}" for i in range(10))
    pieces = window_text(WordTokenizer(), text, 4)
    assert [n for _, n in pieces] == [4, 4, 2]
    assert " ".join(p for p, _ in pieces) == text
    assert window_text(WordTokenizer(), "short text", 4) == [("short text", 2)]


def _settings(name):
    c = load_config(PROJECT_ROOT / "configs" / f"{name}.yaml")
    return {
        "corpus": c.corpus, "parsing": c.parsing.mode, "strategy": c.chunking.strategy,
        "size": c.chunking.chunk_size, "overlap": c.chunking.chunk_overlap,
        "model": c.embedding.model, "top_k": c.retrieval.top_k, "seed": c.seed,
    }


@pytest.mark.parametrize("name, reference, changed", [
    ("clean_parsing", "baseline", {"parsing"}),
    ("chunk_512", "clean_parsing", {"size"}),
    ("chunk_1024", "clean_parsing", {"size"}),
    ("section_aware", "clean_parsing", {"strategy"}),
])
def test_each_experiment_changes_exactly_one_thing(name, reference, changed):
    a, b = _settings(reference), _settings(name)
    assert {k for k in a if a[k] != b[k]} == changed


def test_section_aware_requires_clean_parsing(tmp_path):
    assert "section_aware" in CHUNKING_STRATEGIES
    text = (PROJECT_ROOT / "configs" / "section_aware.yaml").read_text().replace("mode: main_content", "mode: full_page")
    (tmp_path / "bad.yaml").write_text(text)
    with pytest.raises(ConfigError, match="main_content"):
        load_config(tmp_path / "bad.yaml")


def test_question_words_keep_identifiers_and_match_simple_variants():
    assert content_words("How do I use fit_transform when scaling rows?") == ["fit_transform", "scaling", "rows"]
    assert words_found(["scaling", "rows", "fit_transform"], "Scale each row. Call X.fit_transform(y)") == {
        "scaling", "rows", "fit_transform"}
    assert words_found(["row"], "arrow") == set()


def test_boilerplate_share_tolerates_lines_cut_by_the_window():
    article = {"Fill missing values with fillna.", "Second line."}
    assert boilerplate_share("values with fillna.\nSecond line.", article) == 0.0
    assert boilerplate_share("Skip to main content\nBack to top", article) == 1.0


def test_cause_rules():
    assert suggest_cause(3, 1.0, 1.0) == "messy_parsing"
    assert suggest_cause(2, 0.4, 0.4) == "vocabulary_mismatch"
    assert suggest_cause(0, 1.0, 0.5) == "answer_split"
    assert suggest_cause(0, 1.0, 0.8) == "wrong_section"


def test_confirmed_causes_survive_a_rerun_only_if_nothing_changed():
    def report(sha, cause):
        return {"config_fingerprint": "c", "eval_set_sha256": sha,
                "failures": [{"id": "q1", "confirmed_cause": cause, "comment": "why" if cause else ""}]}
    kept = keep_confirmations(report("a", None), report("a", "messy_parsing"))
    assert kept["failures"][0]["confirmed_cause"] == "messy_parsing"
    dropped = keep_confirmations(report("b", None), report("a", "messy_parsing"))
    assert dropped["failures"][0]["confirmed_cause"] is None


def _run(name, scores, sha="s", mrr=0.5):
    return {"experiment": name, "eval_set_sha256": sha,
            "overall": {"recall@5": sum(scores) / len(scores), "mrr@10": mrr},
            "questions": [{"id": f"q{i}", "answerable": True, "metrics": {"recall@5": s}} for i, s in enumerate(scores)]}


def test_sign_test_against_hand_computed_values():
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 0) == pytest.approx(2 / 32)      # five straight wins are still not enough
    assert sign_test(6, 0) == pytest.approx(2 / 64)
    assert sign_test(3, 3) == 1.0


def test_compare_counts_changed_questions_and_names_small_gaps_inconclusive():
    small = compare_pair(_run("a", [0, 0, 1, 1]), _run("b", [1, 0, 1, 1]))
    assert (small["won"], small["lost"], small["verdict"]) == (["q0"], [], "inconclusive")
    assert small["delta"] == pytest.approx(0.25)
    assert compare_pair(_run("a", [0] * 8), _run("b", [1] * 8))["verdict"] == "better"
    assert compare_pair(_run("a", [1] * 8), _run("b", [0] * 8))["verdict"] == "worse"


def test_compare_refuses_different_question_sets_and_missing_runs(tmp_path):
    with pytest.raises(CompareError, match="different versions"):
        compare_pair(_run("a", [1]), _run("b", [1], sha="other"))
    with pytest.raises(CompareError, match="No logged run"):
        latest_run("nope", tmp_path)


def test_best_run_uses_recall_then_mrr_then_the_simpler_one():
    a, b, c = _run("a", [1, 0], mrr=0.4), _run("b", [0, 1], mrr=0.6), _run("c", [0, 1], mrr=0.6)
    assert pick_best([a, b, c])["experiment"] == "b"
