"""Download the official zipped HTML documentation and extract the in-scope pages.

The raw docs are never committed: this module (via ``scripts/download_docs.py``
or ``ragdocs download``) recreates them exactly. Each source is pinned to a
documentation version in the config, and the SHA-256 of the downloaded archive
is written to a manifest so a run can be traced back to the bytes it used.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path, PurePosixPath

import requests
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from .config import Config, SourceConfig

MANIFEST_NAME = "MANIFEST.json"
USER_AGENT = "ragdocs-downloader/0.1 (local documentation QA project)"

console = Console()


@lru_cache(maxsize=256)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate a path glob to a regex: ``*`` stays inside one folder, ``**/`` spans folders."""
    parts: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(parts) + r"\Z")


def matches_any(path: str, patterns: list[str]) -> bool:
    return any(_glob_regex(p).match(path) for p in patterns)


def in_scope(path: str, source: SourceConfig) -> bool:
    """True if an archive member is an HTML page the config asks for."""
    return (
        path.endswith(".html")
        and matches_any(path, source.include)
        and not matches_any(path, source.exclude)
    )


def source_dir(config: Config, source: SourceConfig) -> Path:
    return config.corpus.raw_dir / source.name


def read_manifest(config: Config, source: SourceConfig) -> dict | None:
    path = source_dir(config, source) / MANIFEST_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def is_current(config: Config, source: SourceConfig) -> bool:
    """True if the extracted pages match the source's URL and scope in the config."""
    manifest = read_manifest(config, source)
    return bool(
        manifest
        and manifest.get("archive_url") == source.archive_url
        and manifest.get("include") == source.include
        and manifest.get("exclude") == source.exclude
    )


def _fetch(url: str, destination: Path) -> str:
    """Stream ``url`` to ``destination`` and return the file's SHA-256."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=60, headers={"User-Agent": USER_AGENT}) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0)) or None
        with Progress(
            TextColumn("  [bold]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task(destination.name, total=total)
            with partial.open("wb") as handle:
                for block in response.iter_content(chunk_size=1 << 20):
                    handle.write(block)
                    digest.update(block)
                    progress.advance(task, len(block))
    partial.replace(destination)
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_member_path(root: Path, member: str) -> Path:
    """Refuse archive members that would escape ``root`` (zip-slip)."""
    pure = PurePosixPath(member)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Unsafe path in archive: {member!r}")
    target = (root / pure).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe path in archive: {member!r}")
    return target


def download_source(config: Config, source: SourceConfig, force: bool = False) -> dict:
    """Make sure the in-scope pages of ``source`` are on disk; return its manifest."""
    target_dir = source_dir(config, source)
    if not force and is_current(config, source):
        manifest = read_manifest(config, source)
        console.print(
            f"  [green]✓[/] {source.name} {source.version}: already present "
            f"({manifest['pages_extracted']} pages)"
        )
        return manifest

    archive = config.corpus.raw_dir / "_archives" / f"{source.name}-{source.version}.zip"
    if force or not archive.exists():
        console.print(f"  ↓ {source.name} {source.version}: {source.archive_url}")
        sha256 = _fetch(source.archive_url, archive)
    else:
        console.print(f"  ↺ {source.name} {source.version}: re-extracting cached archive")
        sha256 = _sha256(archive)

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True)

    extracted = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir() or not in_scope(info.filename, source):
                continue
            destination = _safe_member_path(target_dir, info.filename)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, destination.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1

    if extracted == 0:
        raise RuntimeError(
            f"No pages from {source.archive_url} matched the include patterns "
            f"{source.include}. Check the config."
        )

    manifest = {
        "name": source.name,
        "version": source.version,
        "archive_url": source.archive_url,
        "archive_sha256": sha256,
        "archive_bytes": archive.stat().st_size,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "include": source.include,
        "exclude": source.exclude,
        "pages_extracted": extracted,
    }
    (target_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    console.print(f"  [green]✓[/] {source.name} {source.version}: {extracted} pages extracted")
    return manifest


def download_all(config: Config, force: bool = False) -> list[dict]:
    console.print(f"[bold]Documentation sources[/] → {config.corpus.raw_dir}")
    return [download_source(config, source, force=force) for source in config.corpus.sources]


def corpus_is_ready(config: Config) -> bool:
    return all(is_current(config, source) for source in config.corpus.sources)
