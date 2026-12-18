"""Parse HTML documentation pages and split them into fixed-size token chunks.

The baseline is deliberately plain:

* **Parsing** (``full_page``) keeps all visible text in ``<body>``, including the
  sidebars, the navigation and the footer. Stripping that boilerplate is a
  Phase 3 experiment, so we need an honest "before" number first.
* **Chunking** (``fixed_tokens``) cuts each page into windows of ``chunk_size``
  tokens with ``chunk_overlap`` tokens of overlap, ignoring headings and
  sentence boundaries. Tokens are counted with the embedding model's own
  tokenizer, so "256 tokens" means exactly what the embedder sees.

Each chunk keeps its page title and its versioned online URL, so an answer can
cite the documentation page it came from.
"""

from __future__ import annotations

import html as html_lib
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from bs4 import BeautifulSoup

from .config import Config, SourceConfig
from .download import source_dir

# Tags whose text is never shown to a reader.
INVISIBLE_TAGS = ("script", "style", "noscript", "template", "svg", "head")
_REDIRECT_RE = re.compile(r'<meta[^>]+http-equiv=["\']refresh["\']', re.IGNORECASE)
_TITLE_SUFFIX_RE = re.compile(r"\s+[—–-]\s+(pandas|scikit-learn)\b.*documentation\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Document:
    doc_id: str          # "<library>/<relative path>", unique across the corpus
    library: str
    version: str
    path: str            # path inside the documentation, e.g. "user_guide/missing_data.html"
    title: str
    url: str             # versioned online URL, used for citations
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str        # "<doc_id>#<chunk index>"; stable for a given config
    doc_id: str
    library: str
    version: str
    path: str
    title: str
    url: str
    chunk_index: int
    n_tokens: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class IngestStats:
    pages_seen: int = 0
    redirects_skipped: int = 0
    empty_skipped: int = 0
    documents: int = 0
    characters: int = 0


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def is_redirect_stub(raw_html: str) -> bool:
    """Sphinx leaves tiny ``<meta http-equiv="refresh">`` pages where pages moved."""
    return bool(_REDIRECT_RE.search(raw_html[:2000]))


def clean_title(raw_title: str) -> str:
    """'Working with missing data — pandas 3.1.2 documentation' -> 'Working with missing data'."""
    title = " ".join(html_lib.unescape(raw_title).split())
    return _TITLE_SUFFIX_RE.sub("", title).strip()


def extract_full_page_text(soup: BeautifulSoup) -> str:
    """All visible text in the page body, one line per text block."""
    body = soup.body or soup
    for tag in body.find_all(INVISIBLE_TAGS):
        tag.decompose()
    # No separator: keep the page's own whitespace. Highlighted code wraps every
    # token in a <span>; joining text nodes with "\n" would turn `df.fillna(0)`
    # into "df\n.\nfillna\n(\n0\n)" and break the exact identifiers we search for.
    lines = (line.strip() for line in body.get_text().splitlines())
    return "\n".join(line for line in lines if line)


def parse_page(raw_html: str, *, mode: str) -> tuple[str, str]:
    """Return ``(title, text)`` for one HTML page."""
    soup = BeautifulSoup(raw_html, "lxml")
    title_tag = soup.find("title")
    title = clean_title(title_tag.get_text()) if title_tag else ""
    if mode == "full_page":
        text = extract_full_page_text(soup)
    else:  # guarded by config validation; kept explicit for readability
        raise ValueError(f"Unknown parsing mode: {mode!r}")
    return title, text


def page_url(source: SourceConfig, relative_path: str) -> str:
    return source.base_url.rstrip("/") + "/" + relative_path


def iter_documents(config: Config, stats: IngestStats | None = None) -> Iterator[Document]:
    """Yield every in-scope, non-redirect page of every configured source."""
    stats = stats if stats is not None else IngestStats()
    for source in config.corpus.sources:
        root = source_dir(config, source)
        if not root.exists():
            raise FileNotFoundError(
                f"No documentation found for {source.name} in {root}. "
                "Run `ragdocs download` first."
            )
        for page in sorted(root.rglob("*.html")):
            stats.pages_seen += 1
            raw = page.read_text(encoding="utf-8", errors="replace")
            if is_redirect_stub(raw):
                stats.redirects_skipped += 1
                continue
            title, text = parse_page(raw, mode=config.parsing.mode)
            if not text:
                stats.empty_skipped += 1
                continue
            relative = page.relative_to(root).as_posix()
            stats.documents += 1
            stats.characters += len(text)
            yield Document(
                doc_id=f"{source.name}/{relative}",
                library=source.name,
                version=source.version,
                path=relative,
                title=title or Path(relative).stem,
                url=page_url(source, relative),
                text=text,
            )


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def token_windows(n_tokens: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Half-open ``[start, end)`` token windows covering ``n_tokens`` tokens.

    Consecutive windows share ``overlap`` tokens; the last window is shorter
    when the text does not divide evenly. No window is ever empty.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and < size")
    windows: list[tuple[int, int]] = []
    start, step = 0, size - overlap
    while start < n_tokens:
        end = min(start + size, n_tokens)
        windows.append((start, end))
        if end == n_tokens:
            break
        start += step
    return windows


def split_by_offsets(
    text: str,
    offsets: list[tuple[int, int]],
    size: int,
    overlap: int,
) -> list[tuple[str, int]]:
    """Cut ``text`` into token windows using the tokenizer's character offsets.

    Slicing the original string (rather than decoding token ids) keeps the
    exact characters, code and punctuation of the documentation.
    Returns ``(chunk_text, n_tokens)`` pairs.
    """
    pieces = []
    for start, end in token_windows(len(offsets), size, overlap):
        char_start, char_end = offsets[start][0], offsets[end - 1][1]
        piece = text[char_start:char_end].strip()
        if piece:
            pieces.append((piece, end - start))
    return pieces


def load_tokenizer(config: Config):
    """The embedding model's fast tokenizer (offsets need a *fast* tokenizer)."""
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging

    # We tokenize whole pages on purpose, then cut them into windows, so the
    # "sequence longer than the model maximum" warning does not apply here.
    hf_logging.set_verbosity_error()
    cache = str(config.embedding.cache_dir) if config.embedding.cache_dir else None
    try:
        return AutoTokenizer.from_pretrained(
            config.embedding.model, cache_dir=cache, use_fast=True, local_files_only=True
        )
    except Exception:
        return AutoTokenizer.from_pretrained(config.embedding.model, cache_dir=cache, use_fast=True)


def chunk_documents(
    documents: list[Document],
    tokenizer,
    size: int,
    overlap: int,
    batch_size: int = 64,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for batch_start in range(0, len(documents), batch_size):
        batch = documents[batch_start : batch_start + batch_size]
        encoded = tokenizer(
            [doc.text for doc in batch],
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        for doc, offsets in zip(batch, encoded["offset_mapping"]):
            for index, (text, n_tokens) in enumerate(split_by_offsets(doc.text, offsets, size, overlap)):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#{index:04d}",
                        doc_id=doc.doc_id,
                        library=doc.library,
                        version=doc.version,
                        path=doc.path,
                        title=doc.title,
                        url=doc.url,
                        chunk_index=index,
                        n_tokens=n_tokens,
                        text=text,
                    )
                )
    return chunks
