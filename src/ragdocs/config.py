"""Load a YAML experiment config into typed, validated settings.

Every experiment in this project is a config file, not a code edit. Relative
paths in a config are resolved against the project root, so commands behave the
same whichever directory they are run from.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline.yaml"

# Bump when parsing/chunking *code* changes in a way that changes the index, so
# existing indexes are reported as stale even though the config is unchanged.
# 2: keep the page's own whitespace when extracting text (code stays intact).
PIPELINE_VERSION = 2

PARSING_MODES = {"full_page", "main_content"}
CHUNKING_STRATEGIES = {"fixed_tokens", "section_aware"}
LONG_TEXT_MODES = {"truncate", "mean_windows"}
_EXPERIMENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,62}[A-Za-z0-9]")


class ConfigError(ValueError):
    """Raised when a config file is missing a field or has an invalid value."""


@dataclass(frozen=True)
class SourceConfig:
    name: str
    version: str
    archive_url: str
    base_url: str
    include: list[str]
    exclude: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CorpusConfig:
    raw_dir: Path
    sources: list[SourceConfig]


@dataclass(frozen=True)
class ParsingConfig:
    mode: str = "full_page"


@dataclass(frozen=True)
class ChunkingConfig:
    strategy: str = "fixed_tokens"
    chunk_size: int = 256
    chunk_overlap: int = 32


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 128
    device: str = "auto"
    cache_dir: Path | None = None
    # What to do with chunks longer than the model can read in one pass:
    # "truncate" embeds only the beginning (the library default); "mean_windows"
    # embeds every part and averages, so the whole chunk is represented.
    long_text: str = "truncate"


@dataclass(frozen=True)
class IndexConfig:
    dir: Path


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 5


@dataclass(frozen=True)
class GenerationConfig:
    model: str = "llama3.2"
    ollama_url: str = "http://localhost:11434"
    temperature: float = 0.0
    num_ctx: int = 4096
    timeout_s: int = 180


@dataclass(frozen=True)
class Config:
    experiment: str
    description: str
    seed: int
    corpus: CorpusConfig
    parsing: ParsingConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    index: IndexConfig
    retrieval: RetrievalConfig
    generation: GenerationConfig
    path: Path | None = None

    @property
    def index_dir(self) -> Path:
        """Folder that holds this experiment's vector store and chunk dump."""
        return self.index.dir / self.experiment

    def index_fingerprint(self) -> str:
        """Hash of every setting that changes the index contents.

        Retrieval and generation settings are left out on purpose: changing
        top_k or the LLM must not force a rebuild of the index.
        """
        relevant = {
            "pipeline_version": PIPELINE_VERSION,
            "corpus": [asdict(s) for s in self.corpus.sources],
            "parsing": asdict(self.parsing),
            "chunking": asdict(self.chunking),
            "embedding_model": self.embedding.model,
        }
        # Added only when set, so indexes built before this option stay valid.
        if self.embedding.long_text != "truncate":
            relevant["embedding_long_text"] = self.embedding.long_text
        blob = json.dumps(relevant, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _resolve(path_value: str | None) -> Path | None:
    if path_value is None:
        return None
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key) or {}
    if not isinstance(value, dict):
        raise ConfigError(f"`{key}` must be a mapping, got {type(value).__name__}")
    return value


def _build(cls, values: dict[str, Any], section: str):
    allowed = set(cls.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ConfigError(
            f"Unknown key(s) in `{section}`: {', '.join(sorted(unknown))}. "
            f"Allowed: {', '.join(sorted(allowed))}"
        )
    return cls(**values)


def load_config(path: str | Path | None = None) -> Config:
    """Read, validate and return the experiment config at ``path``."""
    config_path = Path(path) if path else DEFAULT_CONFIG
    if not config_path.is_absolute() and not config_path.exists():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path} must contain a YAML mapping")

    for required in ("experiment", "corpus"):
        if required not in raw:
            raise ConfigError(f"{config_path} is missing the `{required}` field")

    corpus_raw = _section(raw, "corpus")
    sources = [
        _build(SourceConfig, dict(s), "corpus.sources[]")
        for s in corpus_raw.get("sources", [])
    ]
    if not sources:
        raise ConfigError("`corpus.sources` must list at least one documentation source")
    names = [s.name for s in sources]
    if len(names) != len(set(names)):
        raise ConfigError(f"Source names must be unique, got {names}")

    embedding_raw = _section(raw, "embedding")
    if "cache_dir" in embedding_raw:
        embedding_raw["cache_dir"] = _resolve(embedding_raw["cache_dir"])

    config = Config(
        experiment=str(raw["experiment"]),
        description=str(raw.get("description", "")).strip(),
        seed=int(raw.get("seed", 42)),
        corpus=CorpusConfig(
            raw_dir=_resolve(corpus_raw.get("raw_dir", "data/raw")),
            sources=sources,
        ),
        parsing=_build(ParsingConfig, _section(raw, "parsing"), "parsing"),
        chunking=_build(ChunkingConfig, _section(raw, "chunking"), "chunking"),
        embedding=_build(EmbeddingConfig, embedding_raw, "embedding"),
        index=IndexConfig(dir=_resolve(_section(raw, "index").get("dir", "data/index"))),
        retrieval=_build(RetrievalConfig, _section(raw, "retrieval"), "retrieval"),
        generation=_build(GenerationConfig, _section(raw, "generation"), "generation"),
        path=config_path.resolve(),
    )
    _validate(config)
    return config


def _validate(config: Config) -> None:
    # The experiment name becomes a folder and a Chroma collection name, which
    # must be 3-512 characters of [a-zA-Z0-9._-] starting and ending alphanumeric.
    if not _EXPERIMENT_RE.fullmatch(config.experiment):
        raise ConfigError(
            "`experiment` must be 3+ characters of letters, digits, '-' or '_', "
            f"starting and ending with a letter or digit; got {config.experiment!r}"
        )
    if config.parsing.mode not in PARSING_MODES:
        raise ConfigError(
            f"parsing.mode {config.parsing.mode!r} is not implemented; "
            f"choose one of {sorted(PARSING_MODES)}"
        )
    chunking = config.chunking
    if chunking.strategy not in CHUNKING_STRATEGIES:
        raise ConfigError(
            f"chunking.strategy {chunking.strategy!r} is not implemented; "
            f"choose one of {sorted(CHUNKING_STRATEGIES)}"
        )
    if chunking.strategy == "section_aware" and config.parsing.mode != "main_content":
        raise ConfigError("chunking.strategy 'section_aware' needs parsing.mode 'main_content'")
    if config.embedding.long_text not in LONG_TEXT_MODES:
        raise ConfigError(f"embedding.long_text must be one of {sorted(LONG_TEXT_MODES)}")
    if chunking.chunk_size <= 0:
        raise ConfigError("chunking.chunk_size must be positive")
    if not 0 <= chunking.chunk_overlap < chunking.chunk_size:
        raise ConfigError("chunking.chunk_overlap must be >= 0 and < chunk_size")
    if config.retrieval.top_k <= 0:
        raise ConfigError("retrieval.top_k must be positive")
