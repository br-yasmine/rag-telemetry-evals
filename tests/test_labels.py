"""Label parsing and evaluation-set validation, on a tiny fake corpus."""

import json
from dataclasses import replace

import pytest

from ragdocs.config import DEFAULT_CONFIG, load_config
from ragdocs.evaluate import CSV_COLUMNS, RunResult, save_run
from ragdocs.labels import LabelError, load_eval_set, parse_reference

LIBS = ("pandas", "scikit-learn")


@pytest.mark.parametrize(
    "ref, expected",
    [
        ("https://pandas.pydata.org/docs/user_guide/missing_data.html#filling-missing-data",
         ("pandas/user_guide/missing_data.html", "filling-missing-data")),
        ("https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.fillna.html",
         ("pandas/reference/api/pandas.DataFrame.fillna.html", None)),
        ("https://pandas.pydata.org/pandas-docs/version/2.2/user_guide/groupby.html",
         ("pandas/user_guide/groupby.html", None)),
        ("https://pandas.pydata.org/docs/dev/user_guide/io.html", ("pandas/user_guide/io.html", None)),
        ("https://scikit-learn.org/stable/modules/cross_validation.html#stratified-k-fold",
         ("scikit-learn/modules/cross_validation.html", "stratified-k-fold")),
        ("https://scikit-learn.org/1.4/modules/generated/sklearn.svm.SVC.html",
         ("scikit-learn/modules/generated/sklearn.svm.SVC.html", None)),
        ("https://www.scikit-learn.org/dev/glossary.html", ("scikit-learn/glossary.html", None)),
        ("pandas/user_guide/io.html#csv-text-files", ("pandas/user_guide/io.html", "csv-text-files")),
        ({"library": "pandas", "page": "user_guide/io.html", "heading": "CSV"}, ("pandas/user_guide/io.html", "CSV")),
    ],
)
def test_parse_reference(ref, expected):
    assert parse_reference(ref, LIBS) == expected


@pytest.mark.parametrize("ref", ["https://numpy.org/doc/stable/index.html", "user_guide/io.html", "", 42, {"page": "x"}])
def test_bad_references_are_rejected(ref):
    with pytest.raises(LabelError):
        parse_reference(ref, LIBS)


@pytest.fixture
def config(tmp_path):
    """A config whose corpus is three tiny pages written to tmp_path."""
    base = load_config(DEFAULT_CONFIG)
    raw = tmp_path / "raw"
    pandas_dir = raw / "pandas" / "user_guide"
    pandas_dir.mkdir(parents=True)
    (pandas_dir / "missing_data.html").write_text("<title>Working with missing data &#8212; pandas</title>")
    (pandas_dir / "old.html").write_text(
        '<html><head><meta http-equiv="refresh" content="0;URL=missing_data.html"/></head></html>'
    )
    sk_dir = raw / "scikit-learn" / "modules"
    sk_dir.mkdir(parents=True)
    (sk_dir / "impute.html").write_text("<title>8.4. Imputation of missing values — scikit-learn</title>")
    return replace(base, corpus=replace(base.corpus, raw_dir=raw))


def _write(tmp_path, questions):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"questions": questions}))
    return path


def test_valid_set_resolves_urls_and_redirects(tmp_path, config):
    path = _write(tmp_path, [
        {"id": "q001", "question": "Fill NaN?", "library": "pandas",
         "relevant": ["https://pandas.pydata.org/docs/user_guide/old.html"]},       # redirect stub
        {"id": "q002", "question": "Impute?", "relevant": [{"library": "scikit-learn", "page": "modules/impute.html"}]},
        {"id": "q003", "question": "Deploy Django?", "answerable": False, "category": "unanswerable"},
    ])
    eval_set = load_eval_set(path, config)
    assert [q.relevant_ids for q in eval_set.answerable] == [
        {"pandas/user_guide/missing_data.html"}, {"scikit-learn/modules/impute.html"}
    ]
    assert len(eval_set.unanswerable) == 1
    assert len(eval_set.sha256) == 64


def test_every_problem_is_reported_at_once(tmp_path, config):
    path = _write(tmp_path, [
        {"id": "q001", "question": "A?", "relevant": ["pandas/user_guide/nope.html"]},   # not in corpus
        {"id": "q001", "question": "B?", "relevant": ["pandas/user_guide/missing_data.html"]},  # duplicate id
        {"id": "q003", "question": "a?", "relevant": ["pandas/user_guide/missing_data.html"]},  # duplicate text
        {"id": "q004", "question": "C?"},                                                # answerable, no page
        {"id": "q005", "question": "D?", "answerable": False,
         "relevant": ["pandas/user_guide/missing_data.html"]},                           # unanswerable with page
        {"id": "q006", "question": "E?", "category": "vibes", "relevant": ["scikit-learn/modules/impute.html"]},
    ])
    with pytest.raises(LabelError) as error:
        load_eval_set(path, config)
    message = str(error.value)
    assert message.startswith("6 problem(s)")
    for fragment in ("not a page in the corpus", "duplicate id", "same question text",
                     "need at least one relevant page", "must not list relevant pages", "category must be"):
        assert fragment in message


def test_missing_file_explains_what_to_do(tmp_path, config):
    with pytest.raises(LabelError, match="ragdocs label"):
        load_eval_set(tmp_path / "missing.json", config)


def _run(**overrides) -> RunResult:
    values = dict(
        run_id="20261223-120000_baseline", timestamp="2026-12-23T12:00:00+00:00", experiment="baseline",
        config_file="configs/baseline.yaml", config_fingerprint="abc", eval_set="data/eval_questions.json",
        eval_set_sha256="def", git_commit="1234567", git_dirty=False, ks=[5, 10, 20], retrieve_k=20,
        n_questions=2, n_answerable=1, n_unanswerable=1,
        overall={f"{m}@{k}": 0.5 for m in ("recall", "mrr", "ndcg", "precision") for k in (5, 10, 20)},
        by_library={}, by_category={}, latency_ms={"mean": 30.0, "p95": 40.0}, context_tokens_at_5=1270.0, answers=None, note="test",
    )
    values.update(overrides)
    return RunResult(**values)


def test_save_run_appends_one_csv_row_per_run(tmp_path):
    csv_path, runs = tmp_path / "experiments.csv", tmp_path / "runs"
    save_run(_run(), csv_path, runs)
    save_run(_run(run_id="20261223-120100_baseline"), csv_path, runs)
    lines = csv_path.read_text().splitlines()
    assert lines[0].split(",") == CSV_COLUMNS
    assert len(lines) == 3
    assert "0.5000" in lines[1]
    assert len(list(runs.glob("*.json"))) == 2


def test_save_run_refuses_a_csv_with_other_columns(tmp_path):
    csv_path = tmp_path / "experiments.csv"
    csv_path.write_text("run_id,old_metric\n")
    with pytest.raises(RuntimeError, match="different columns"):
        save_run(_run(), csv_path, tmp_path / "runs")


def test_label_tool_appends_to_the_list_inside_the_document(tmp_path):
    # Regression: for a new file the tool once appended to a detached list and saved nothing.
    from ragdocs.eval_cli import _next_id, _read_items

    document, items = _read_items(tmp_path / "new.json")
    items.append({"id": "q001"})
    assert document["questions"] is items and document["questions"] == [{"id": "q001"}]
    assert _next_id(items) == "q002"
    assert _next_id([{"id": "q009"}, {"id": "ex01"}, {"id": "q010"}]) == "q011"
    assert _next_id([]) == "q001"
