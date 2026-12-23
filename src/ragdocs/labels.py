"""The evaluation set: questions labelled with the documentation PAGE that answers them.

Labels name a page (and optionally a heading), never a chunk ID, so they stay
valid when chunking changes. A label can be written three ways:

* a URL pasted from the browser, any docs version:
  ``https://pandas.pydata.org/docs/user_guide/missing_data.html#filling-missing-data``
  (the ``#anchor`` is kept as a heading hint)
* ``{"library": "pandas", "page": "user_guide/missing_data.html"}``
* ``"pandas/user_guide/missing_data.html"`` (the corpus doc_id)

Every label is checked against the downloaded corpus: a page that does not
exist, or is outside the configured scope, is an error, because it would
silently score as a miss forever. Labels that point to a Sphinx redirect stub
are followed to the page the stub redirects to.

The page index used here reads the raw HTML directly; it never uses the
retriever, so looking up a label cannot be biased by what the system finds.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

from .config import PROJECT_ROOT, Config
from .download import in_scope, source_dir
from .ingest import clean_title

DEFAULT_EVAL_SET = PROJECT_ROOT / "data" / "eval_questions.json"
CATEGORIES = ("how-to", "api", "concept", "troubleshooting", "unanswerable")

_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_REFRESH_RE = re.compile(
    r'<meta[^>]+http-equiv=["\']refresh["\'][^>]*content=["\'][^"\']*url=([^"\'>]+)', re.IGNORECASE
)

# Host -> library, and the version prefixes each site puts in front of a page path.
_HOSTS = {"pandas.pydata.org": "pandas", "scikit-learn.org": "scikit-learn"}
_VERSION_PREFIXES = {
    "pandas": re.compile(r"^/(?:docs/(?:dev/|version/[^/]+/)?|pandas-docs/(?:stable|dev|version/[^/]+)/)"),
    "scikit-learn": re.compile(r"^/(?:stable|dev|\d+\.\d+(?:\.\d+)?)/"),
}


class LabelError(ValueError):
    """The evaluation set is malformed or a label does not resolve to a corpus page."""


# ---------------------------------------------------------------------------
# Corpus page index
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Page:
    doc_id: str
    library: str
    path: str
    title: str


@dataclass
class PageIndex:
    """Every in-scope page of the corpus, plus where each redirect stub points."""

    pages: dict[str, Page]                 # doc_id -> page
    redirects: dict[str, str]              # stub doc_id -> target doc_id
    libraries: tuple[str, ...]

    def resolve(self, doc_id: str) -> str | None:
        """Follow redirect stubs (at most a few hops) to a real page."""
        seen = set()
        while doc_id in self.redirects and doc_id not in seen:
            seen.add(doc_id)
            doc_id = self.redirects[doc_id]
        return doc_id if doc_id in self.pages else None

    def search(self, query: str, limit: int = 10, library: str | None = None) -> list[Page]:
        """Rank pages by how many query words appear in their title or path.

        A plain word-overlap lookup over titles, independent of the retriever.
        """
        words = [w for w in re.split(r"[^a-z0-9_]+", query.lower()) if w]
        if not words:
            return []
        scored = []
        for page in self.pages.values():
            if library and page.library != library:
                continue
            title, path = page.title.lower(), page.path.lower()
            hits = sum(1 for w in words if w in title or w in path)
            if not hits:
                continue
            exact = 2 if query.lower().strip() in (title, path) else 0
            in_title = sum(1 for w in words if w in title)
            scored.append((hits + exact, in_title, -len(page.path), page))
        scored.sort(key=lambda item: item[:3], reverse=True)
        return [item[3] for item in scored[:limit]]


_PAGE_INDEX_CACHE: dict[tuple, PageIndex] = {}


def _build_page_index(raw_dir: str, sources: tuple) -> PageIndex:
    pages: dict[str, Page] = {}
    redirects: dict[str, str] = {}
    for source in sources:
        root = Path(raw_dir) / source.name
        if not root.exists():
            continue
        for file in root.rglob("*.html"):
            rel = file.relative_to(root).as_posix()
            if not in_scope(rel, source):
                continue
            head = file.read_text(encoding="utf-8", errors="replace")[:4000]
            doc_id = f"{source.name}/{rel}"
            refresh = _REFRESH_RE.search(head)
            if refresh:
                target = refresh.group(1).strip().split("#")[0]
                target_rel = posixpath.normpath(posixpath.join(posixpath.dirname(rel), target))
                redirects[doc_id] = f"{source.name}/{target_rel}"
                continue
            match = _TITLE_RE.search(head)
            title = clean_title(match.group(1)) if match else Path(rel).stem
            pages[doc_id] = Page(doc_id=doc_id, library=source.name, path=rel, title=title)
    return PageIndex(pages=pages, redirects=redirects, libraries=tuple(s.name for s in sources))


def page_index(config: Config) -> PageIndex:
    key = (str(config.corpus.raw_dir), json.dumps([asdict(s) for s in config.corpus.sources], sort_keys=True))
    if key not in _PAGE_INDEX_CACHE:
        _PAGE_INDEX_CACHE[key] = _build_page_index(*key[:1], tuple(config.corpus.sources))
    index = _PAGE_INDEX_CACHE[key]
    if not index.pages:
        raise LabelError(f"No documentation pages found in {config.corpus.raw_dir}. Run `ragdocs download` first.")
    return index


# ---------------------------------------------------------------------------
# Label parsing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RelevantPage:
    doc_id: str
    heading: str | None = None


def parse_reference(ref, libraries: tuple[str, ...]) -> tuple[str, str | None]:
    """Turn one label (URL, doc_id string or mapping) into ``(doc_id, heading)``.

    The doc_id is not checked against the corpus here; see ``resolve_label``.
    """
    heading = None
    if isinstance(ref, dict):
        heading = ref.get("heading")
        if "url" in ref:
            doc_id, anchor = _from_url(ref["url"])
            return doc_id, heading or anchor
        if "library" in ref and "page" in ref:
            return f"{ref['library']}/{str(ref['page']).lstrip('/')}", heading
        raise LabelError(f"A relevant page needs `url`, or `library` + `page`; got {ref!r}")
    if not isinstance(ref, str) or not ref.strip():
        raise LabelError(f"A relevant page must be a URL, a doc_id or a mapping; got {ref!r}")
    ref = ref.strip()
    if ref.startswith(("http://", "https://")):
        return _from_url(ref)
    library = ref.split("/", 1)[0]
    if library not in libraries:
        raise LabelError(
            f"{ref!r}: start with a library name ({', '.join(libraries)}), e.g. "
            f"'pandas/user_guide/missing_data.html', or paste the full URL"
        )
    path, _, anchor = ref.partition("#")
    return path, anchor or None


def _from_url(url: str) -> tuple[str, str | None]:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower().removeprefix("www.")
    library = _HOSTS.get(host)
    if library is None:
        raise LabelError(f"{url!r} is not a pandas or scikit-learn documentation URL")
    path = unquote(parsed.path)
    path = _VERSION_PREFIXES[library].sub("", path, count=1).lstrip("/")
    if not path or path.endswith("/"):
        path += "index.html"
    return f"{library}/{path}", (parsed.fragment or None)


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

@dataclass
class Question:
    id: str
    question: str
    answerable: bool
    relevant: list[RelevantPage] = field(default_factory=list)
    library: str | None = None        # pandas, scikit-learn, or None for both/neither
    category: str | None = None
    notes: str = ""

    @property
    def relevant_ids(self) -> set[str]:
        return {r.doc_id for r in self.relevant}


@dataclass
class EvalSet:
    path: Path
    sha256: str
    questions: list[Question]

    @property
    def answerable(self) -> list[Question]:
        return [q for q in self.questions if q.answerable]

    @property
    def unanswerable(self) -> list[Question]:
        return [q for q in self.questions if not q.answerable]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_eval_set(path: Path, config: Config) -> EvalSet:
    """Read and fully validate an evaluation set; report every problem at once."""
    if not path.exists():
        raise LabelError(
            f"No evaluation set at {path}. Write your questions with `ragdocs label` "
            "(see docs/eval-guide.md)."
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise LabelError(f"{path} is not valid JSON: {error}") from error
    items = raw.get("questions") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise LabelError(f"{path} must contain a non-empty list of questions")

    index = page_index(config)
    errors: list[str] = []
    questions: list[Question] = []
    seen_ids: set[str] = set()
    seen_text: dict[str, str] = {}
    for position, item in enumerate(items, start=1):
        where = f"#{position}"
        if not isinstance(item, dict):
            errors.append(f"{where}: each question must be an object")
            continue
        qid = str(item.get("id") or "").strip()
        where = qid or where
        text = str(item.get("question") or "").strip()
        if not qid:
            errors.append(f"{where}: missing `id`")
        elif qid in seen_ids:
            errors.append(f"{where}: duplicate id")
        seen_ids.add(qid)
        if not text:
            errors.append(f"{where}: missing `question`")
        normalized = " ".join(text.lower().split())
        if normalized and normalized in seen_text:
            errors.append(f"{where}: same question text as {seen_text[normalized]}")
        seen_text[normalized] = where

        answerable = item.get("answerable", True)
        if not isinstance(answerable, bool):
            errors.append(f"{where}: `answerable` must be true or false")
            answerable = True
        category = item.get("category")
        if category is not None and category not in CATEGORIES:
            errors.append(f"{where}: category must be one of {', '.join(CATEGORIES)}")
        library = item.get("library")
        if library is not None and library not in index.libraries:
            errors.append(f"{where}: library must be one of {', '.join(index.libraries)} (or omitted)")

        relevant: list[RelevantPage] = []
        refs = item.get("relevant") or []
        if not isinstance(refs, list):
            errors.append(f"{where}: `relevant` must be a list")
            refs = []
        for ref in refs:
            try:
                doc_id, heading = parse_reference(ref, index.libraries)
            except LabelError as error:
                errors.append(f"{where}: {error}")
                continue
            resolved = index.resolve(doc_id)
            if resolved is None:
                hint = index.search(posixpath.basename(doc_id).replace(".html", ""), limit=3)
                suggestion = f" Did you mean: {', '.join(p.doc_id for p in hint)}?" if hint else ""
                errors.append(f"{where}: {doc_id!r} is not a page in the corpus scope.{suggestion}")
                continue
            if resolved not in {r.doc_id for r in relevant}:
                relevant.append(RelevantPage(doc_id=resolved, heading=heading))

        if answerable and not refs:  # (a ref that failed to resolve was reported above)
            errors.append(f"{where}: answerable questions need at least one relevant page")
        if not answerable and relevant:
            errors.append(f"{where}: unanswerable questions must not list relevant pages")

        questions.append(
            Question(
                id=qid,
                question=text,
                answerable=answerable,
                relevant=relevant,
                library=library,
                category=category,
                notes=str(item.get("notes") or ""),
            )
        )

    if errors:
        raise LabelError(
            f"{len(errors)} problem(s) in {path}:\n" + "\n".join(f"  • {e}" for e in errors)
        )
    return EvalSet(path=path, sha256=file_sha256(path), questions=questions)


def question_to_json(question: Question) -> dict:
    data = {
        "id": question.id,
        "question": question.question,
        "answerable": question.answerable,
        "library": question.library,
        "category": question.category,
        "relevant": [
            {k: v for k, v in asdict(r).items() if v is not None} for r in question.relevant
        ],
        "notes": question.notes,
    }
    return {k: v for k, v in data.items() if v not in (None, "")}
