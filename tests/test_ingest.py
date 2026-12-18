"""HTML parsing, scope filtering and archive safety."""

from pathlib import Path

import pytest

from ragdocs.config import SourceConfig
from ragdocs.download import _safe_member_path, in_scope, matches_any
from ragdocs.ingest import clean_title, is_redirect_stub, page_url, parse_page

PAGE = """<!DOCTYPE html>
<html><head>
  <title>Working with missing data &#8212; pandas 3.1.2 documentation</title>
  <script>var x = "should never be indexed";</script>
  <style>.bd-sidebar { color: red }</style>
</head>
<body>
  <nav>Skip to main content</nav>
  <article>
    <h1>Working with missing data</h1>
    <p>Use <code>DataFrame.fillna()</code> to replace NA values.</p>
  </article>
  <script>console.log("tracking")</script>
  <footer>© Copyright 2008-2026</footer>
</body></html>"""

REDIRECT = """<html><head><meta http-equiv="refresh" content="0;URL=user_guide/missing_data.html"/>
</head><body><p>The page has been moved</p></body><html>"""

SKLEARN = SourceConfig(
    name="scikit-learn",
    version="1.10",
    archive_url="https://example.org/docs.zip",
    base_url="https://scikit-learn.org/1.10/",
    include=["modules/**/*.html", "getting_started.html"],
    exclude=["modules/generated/*.examples.html"],
)


def test_full_page_text_keeps_visible_text_and_drops_scripts():
    title, text = parse_page(PAGE, mode="full_page")
    assert title == "Working with missing data"
    assert "DataFrame.fillna()" in text
    # full_page is the plain baseline: navigation and footer are kept on purpose.
    assert "Skip to main content" in text and "Copyright" in text
    assert "should never be indexed" not in text and "tracking" not in text
    assert "color: red" not in text


def test_highlighted_code_keeps_exact_identifiers():
    # Sphinx/pygments wraps every code token in its own <span>.
    html = (
        "<html><body><p>Fill them:</p><div class='highlight'><pre>"
        "<span class='n'>df</span><span class='o'>.</span><span class='n'>fillna</span>"
        "<span class='p'>(</span><span class='mi'>0</span><span class='p'>)</span>\n"
        "<span class='n'>scaler</span> <span class='o'>=</span> <span class='n'>StandardScaler</span>"
        "<span class='p'>().</span><span class='n'>fit_transform</span><span class='p'>(</span>"
        "<span class='n'>X</span><span class='p'>)</span></pre></div></body></html>"
    )
    _, text = parse_page(html, mode="full_page")
    assert "df.fillna(0)" in text
    assert "scaler = StandardScaler().fit_transform(X)" in text


def test_unknown_parsing_mode_is_rejected():
    with pytest.raises(ValueError):
        parse_page(PAGE, mode="does_not_exist")


def test_redirect_stubs_are_detected():
    assert is_redirect_stub(REDIRECT)
    assert not is_redirect_stub(PAGE)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Working with missing data &#8212; pandas 3.1.2 documentation", "Working with missing data"),
        ("8.4. Imputation of missing values — scikit-learn 1.10.0 documentation", "8.4. Imputation of missing values"),
        ("SimpleImputer — scikit-learn 1.10.0 documentation", "SimpleImputer"),
        ("A title without suffix", "A title without suffix"),
    ],
)
def test_clean_title(raw, expected):
    assert clean_title(raw) == expected


def test_page_url_is_versioned():
    assert page_url(SKLEARN, "modules/impute.html") == "https://scikit-learn.org/1.10/modules/impute.html"


def test_scope_globs():
    assert in_scope("modules/impute.html", SKLEARN)
    assert in_scope("modules/generated/sklearn.impute.SimpleImputer.html", SKLEARN)
    assert in_scope("getting_started.html", SKLEARN)
    assert not in_scope("auto_examples/plot_x.html", SKLEARN)
    assert not in_scope("modules/impute.txt", SKLEARN)
    assert not in_scope("modules/generated/sklearn.impute.SimpleImputer.examples.html", SKLEARN)
    # A single "*" never crosses a folder boundary.
    assert not matches_any("user_guide/sub/page.html", ["user_guide/*.html"])
    assert matches_any("reference/api/pandas.DataFrame.html", ["reference/**/*.html"])
    assert matches_any("reference/index.html", ["reference/**/*.html"])


@pytest.mark.parametrize("member", ["../evil.html", "/etc/passwd", "a/../../evil.html"])
def test_zip_slip_is_refused(tmp_path: Path, member):
    with pytest.raises(ValueError):
        _safe_member_path(tmp_path, member)


def test_safe_member_path_accepts_normal_paths(tmp_path: Path):
    assert _safe_member_path(tmp_path, "modules/impute.html") == (tmp_path / "modules/impute.html").resolve()
