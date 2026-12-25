"""Embed chunks and store them in a persistent ChromaDB collection.

Each experiment gets its own folder, ``data/index/<experiment>/``, containing:

* ``chroma/``         the vector store
* ``chunks.jsonl``    every chunk with its metadata, one per line, for inspection
* ``manifest.json``   what was built, from which config and corpus, and how long it took

The manifest holds a fingerprint of the index-relevant settings. If the config
changes chunking, parsing, the corpus or the embedding model, the index is
reported as stale instead of silently mixing old and new settings.
"""

from __future__ import annotations

import json
import os
import platform
import random
import time
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import version as pkg_version
from pathlib import Path

import numpy as np
from rich.console import Console

from .config import Config
from .download import read_manifest
from .ingest import IngestStats, chunk_documents, iter_documents, load_tokenizer, split_by_offsets

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

MANIFEST_NAME = "manifest.json"
CHUNKS_NAME = "chunks.jsonl"
CHROMA_DIRNAME = "chroma"

console = Console()


class IndexNotFoundError(RuntimeError):
    """No index has been built for this experiment yet."""


class StaleIndexError(RuntimeError):
    """The index on disk was built from different settings than the config."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def set_seeds(seed: int) -> None:
    """Fix every random seed we touch, so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def quiet_hf() -> None:
    """Silence Hugging Face progress bars and info logs (keeps CLI output readable)."""
    from huggingface_hub.utils import disable_progress_bars
    from transformers.utils import logging as hf_logging

    disable_progress_bars()
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()


@lru_cache(maxsize=4)
def _load_embedder(model: str, device: str, cache_dir: str | None):
    from sentence_transformers import SentenceTransformer

    quiet_hf()
    # Try the local cache first: once the model is downloaded, loading needs no
    # network round-trips (saves ~8 s per command). Fall back to downloading.
    try:
        return SentenceTransformer(model, device=device, cache_folder=cache_dir, local_files_only=True)
    except Exception:
        return SentenceTransformer(model, device=device, cache_folder=cache_dir)


def load_embedder(config: Config):
    cache = str(config.embedding.cache_dir) if config.embedding.cache_dir else None
    return _load_embedder(config.embedding.model, resolve_device(config.embedding.device), cache)


def window_text(tokenizer, text: str, size: int) -> list[tuple[str, int]]:
    """Consecutive, non-overlapping pieces of ``text`` of at most ``size`` tokens."""
    offsets = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False
    )["offset_mapping"]
    if len(offsets) <= size:
        return [(text, max(1, len(offsets)))]
    return split_by_offsets(text, offsets, size, 0)


def embed(config: Config, texts: list[str], show_progress: bool = False) -> np.ndarray:
    """L2-normalised embeddings, so cosine similarity is a plain dot product."""
    model = load_embedder(config)

    def encode(part: list[str]) -> np.ndarray:
        if config.embedding.long_text == "mean_windows":
            return encode_mean_windows(part)
        return encode_once(part)

    def encode_mean_windows(part: list[str]) -> np.ndarray:
        # Cut long texts into pieces the model can read whole, embed each piece,
        # and average them weighted by length. A short text is a single piece, so
        # it gets the same vector as without this option.
        pieces, owners, weights = [], [], []
        for owner, text in enumerate(part):
            for piece, n_tokens in window_text(model.tokenizer, text, int(model.max_seq_length) - 2):
                pieces.append(piece)
                owners.append(owner)
                weights.append(n_tokens)
        vectors = encode_once(pieces)
        pooled = np.zeros((len(part), vectors.shape[1]), dtype=np.float32)
        np.add.at(pooled, owners, vectors * np.array(weights, dtype=np.float32)[:, None])
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)

    def encode_once(part: list[str]) -> np.ndarray:
        return model.encode(
            part,
            batch_size=config.embedding.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    if not show_progress:
        return encode(texts).astype(np.float32)

    from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeRemainingColumn

    block = config.embedding.batch_size * 16
    parts = []
    with Progress(
        "  [bold]embedding",
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("embed", total=len(texts))
        for start in range(0, len(texts), block):
            parts.append(encode(texts[start : start + block]))
            progress.advance(task, len(parts[-1]))
    return np.concatenate(parts).astype(np.float32)


def chroma_client(config: Config):
    import chromadb
    from chromadb.config import Settings

    path = config.index_dir / CHROMA_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def manifest_path(config: Config) -> Path:
    return config.index_dir / MANIFEST_NAME


def read_index_manifest(config: Config) -> dict | None:
    path = manifest_path(config)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def index_status(config: Config) -> str:
    """One of ``missing``, ``stale`` or ``ready``."""
    manifest = read_index_manifest(config)
    if manifest is None:
        return "missing"
    if manifest.get("fingerprint") != config.index_fingerprint():
        return "stale"
    return "ready"


def open_collection(config: Config):
    status = index_status(config)
    if status == "missing":
        raise IndexNotFoundError(
            f"No index for experiment '{config.experiment}'. Run `ragdocs build` first."
        )
    if status == "stale":
        raise StaleIndexError(
            f"The index for '{config.experiment}' was built with different settings "
            f"than {config.path}. Run `ragdocs build --force` to rebuild it."
        )
    return chroma_client(config).get_collection(config.experiment)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def _package_versions() -> dict[str, str]:
    names = ["chromadb", "sentence-transformers", "transformers", "torch", "beautifulsoup4", "lxml"]
    versions = {}
    for name in names:
        try:
            versions[name] = pkg_version(name)
        except Exception:  # pragma: no cover - informative only
            versions[name] = "unknown"
    return versions


def build_index(config: Config, force: bool = False) -> dict:
    """Parse, chunk, embed and store the corpus. Returns the index manifest."""
    if not force and index_status(config) == "ready":
        manifest = read_index_manifest(config)
        console.print(
            f"  [green]✓[/] index '{config.experiment}' is up to date "
            f"({manifest['counts']['chunks']:,} chunks)"
        )
        return manifest

    set_seeds(config.seed)
    timings: dict[str, float] = {}
    index_dir = config.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parse --------------------------------------------------------------
    t0 = time.perf_counter()
    stats = IngestStats()
    with console.status("[bold]Parsing HTML pages…") as status:
        documents = []
        for doc in iter_documents(config, stats):
            documents.append(doc)
            if len(documents) % 250 == 0:
                status.update(f"[bold]Parsing HTML pages…[/] {len(documents):,}")
    timings["parse_s"] = time.perf_counter() - t0
    console.print(
        f"  [green]✓[/] parsed {stats.documents:,} pages "
        f"({stats.redirects_skipped:,} redirect stubs and {stats.empty_skipped} empty pages skipped, "
        f"{stats.characters / 1e6:.1f}M characters)"
    )

    # 2. Chunk --------------------------------------------------------------
    t0 = time.perf_counter()
    with console.status(f"[bold]Chunking ({config.chunking.strategy})…"):
        tokenizer = load_tokenizer(config)
        chunks = chunk_documents(
            documents,
            tokenizer,
            size=config.chunking.chunk_size,
            overlap=config.chunking.chunk_overlap,
            strategy=config.chunking.strategy,
        )
    timings["chunk_s"] = time.perf_counter() - t0
    chunks_path = index_dir / CHUNKS_NAME
    with chunks_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    console.print(
        f"  [green]✓[/] {len(chunks):,} chunks of ≤{config.chunking.chunk_size} tokens "
        f"(overlap {config.chunking.chunk_overlap}) → {chunks_path.relative_to(config.index.dir.parent.parent)}"
    )

    # 3. Embed --------------------------------------------------------------
    t0 = time.perf_counter()
    device = resolve_device(config.embedding.device)
    console.print(f"  • embedding with {config.embedding.model} on {device}")
    model = load_embedder(config)
    max_seq = int(model.max_seq_length)
    # The embedder adds 2 special tokens ([CLS], [SEP]); anything beyond
    # max_seq_length is silently cut off, so we record how often that happens.
    longer = sum(1 for c in chunks if c.n_tokens + 2 > max_seq)
    truncated = longer if config.embedding.long_text == "truncate" else 0
    if truncated:
        console.print(
            f"  [yellow]![/] {config.embedding.model} reads at most {max_seq} tokens (incl. 2 special); "
            f"{truncated:,} of {len(chunks):,} chunks are longer, so their ends are not embedded"
        )
    elif longer:
        console.print(f"  • {longer:,} chunks exceed {max_seq} tokens: embedded in windows, then averaged")
    vectors = embed(config, [c.text for c in chunks], show_progress=True)
    timings["embed_s"] = time.perf_counter() - t0
    console.print(f"  [green]✓[/] {len(chunks):,} embeddings ({vectors.shape[1]}-d) in {timings['embed_s']:.0f}s")

    # 4. Store --------------------------------------------------------------
    t0 = time.perf_counter()
    client = chroma_client(config)
    try:
        client.delete_collection(config.experiment)
    except Exception:  # collection did not exist yet
        pass
    collection = client.create_collection(
        name=config.experiment,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    batch = min(4000, client.get_max_batch_size())
    with console.status("[bold]Writing vectors to ChromaDB…"):
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            collection.add(
                ids=[c.chunk_id for c in part],
                embeddings=vectors[start : start + batch],
                documents=[c.text for c in part],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "library": c.library,
                        "version": c.version,
                        "path": c.path,
                        "title": c.title,
                        "url": c.url,
                        "chunk_index": c.chunk_index,
                        "n_tokens": c.n_tokens,
                        "heading": c.heading,
                        "anchor": c.anchor,
                    }
                    for c in part
                ],
            )
    timings["store_s"] = time.perf_counter() - t0
    console.print(f"  [green]✓[/] stored {collection.count():,} vectors in collection '{config.experiment}'")

    # 5. Manifest -----------------------------------------------------------
    per_library = {}
    for source in config.corpus.sources:
        lib_chunks = [c for c in chunks if c.library == source.name]
        per_library[source.name] = {
            "version": source.version,
            "pages": len({c.doc_id for c in lib_chunks}),
            "chunks": len(lib_chunks),
            "archive_sha256": (read_manifest(config, source) or {}).get("archive_sha256"),
        }
    text_counts = Counter(c.text for c in chunks)
    token_counts = np.array([c.n_tokens for c in chunks])
    manifest = {
        "experiment": config.experiment,
        "fingerprint": config.index_fingerprint(),
        "config_file": str(config.path),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "parsing_mode": config.parsing.mode,
            "chunking": {
                "strategy": config.chunking.strategy,
                "chunk_size": config.chunking.chunk_size,
                "chunk_overlap": config.chunking.chunk_overlap,
            },
            "embedding_model": config.embedding.model,
            "embedding_long_text": config.embedding.long_text,
            "embedding_dim": int(vectors.shape[1]),
            "embedding_max_seq_length": max_seq,
            "device": device,
            "seed": config.seed,
        },
        "counts": {
            "pages_seen": stats.pages_seen,
            "redirects_skipped": stats.redirects_skipped,
            "empty_skipped": stats.empty_skipped,
            "documents": stats.documents,
            "characters": stats.characters,
            "chunks": len(chunks),
            "chunks_truncated_by_embedder": truncated,
            "chunks_duplicated_text": len(chunks) - sum(1 for n in text_counts.values() if n == 1),
            "tokens_per_chunk_mean": round(float(token_counts.mean()), 1),
            "tokens_per_chunk_median": float(np.median(token_counts)),
        },
        "libraries": per_library,
        "timings_s": {k: round(v, 1) for k, v in timings.items()},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": _package_versions(),
        },
    }
    manifest_path(config).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total = sum(timings.values())
    console.print(f"  [green]✓[/] index built in {total / 60:.1f} min → {manifest_path(config)}")
    return manifest
