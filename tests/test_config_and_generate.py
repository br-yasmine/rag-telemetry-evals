"""Config loading/validation and citation handling (no Ollama needed)."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from ragdocs.config import DEFAULT_CONFIG, ConfigError, load_config
from ragdocs.generate import NOT_FOUND_MESSAGE, Answer, build_user_prompt, parse_citations
from ragdocs.retrieve import Hit


def test_baseline_config_loads_with_absolute_paths():
    config = load_config(DEFAULT_CONFIG)
    assert config.experiment == "baseline"
    assert [s.name for s in config.corpus.sources] == ["pandas", "scikit-learn"]
    assert config.corpus.raw_dir.is_absolute()
    assert config.index_dir.name == "baseline"
    assert config.chunking.chunk_size == 254


def test_fingerprint_ignores_retrieval_and_generation_but_not_chunking():
    config = load_config(DEFAULT_CONFIG)
    same = replace(config, retrieval=replace(config.retrieval, top_k=20),
                   generation=replace(config.generation, model="other"))
    different = replace(config, chunking=replace(config.chunking, chunk_size=512))
    assert config.index_fingerprint() == same.index_fingerprint()
    assert config.index_fingerprint() != different.index_fingerprint()


def _write(tmp_path: Path, mutate) -> Path:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    mutate(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["chunking"].update(chunk_overlap=256),
        lambda c: c["chunking"].update(strategy="semantic_magic"),
        lambda c: c["parsing"].update(mode="nope"),
        lambda c: c["retrieval"].update(top_k=0),
        lambda c: c["retrieval"].update(top_kk=5),          # typo in a key
        lambda c: c.update(experiment="has spaces"),
        lambda c: c.update(experiment="ab"),               # Chroma needs 3+ chars
        lambda c: c["corpus"].update(sources=[]),
    ],
)
def test_invalid_configs_fail_loudly(tmp_path, mutate):
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, mutate))


def _hit(rank: int) -> Hit:
    return Hit(rank=rank, score=0.5, chunk_id=f"pandas/x.html#{rank:04d}", doc_id="pandas/x.html",
               library="pandas", version="3.1", title=f"Page {rank}",
               url=f"https://example.org/{rank}", path="x.html", chunk_index=rank, text=f"text {rank}")


def test_parse_citations_handles_both_styles_and_flags_out_of_range():
    valid, invalid = parse_citations("Use fillna [1][3]. Also see [2, 3] and [9].", n_sources=5)
    assert valid == [1, 2, 3]
    assert invalid == [9]
    assert parse_citations("No citations here.", 5) == ([], [])


def test_prompt_numbers_every_source_with_its_title_and_url():
    prompt = build_user_prompt("How?", [_hit(1), _hit(2)])
    assert "[1] pandas 3.1 · Page 1" in prompt and "https://example.org/2" in prompt
    # The citation instruction comes last, right after the question.
    assert prompt.index("Question: How?") < prompt.index("square brackets")
    assert NOT_FOUND_MESSAGE in prompt


def test_refusal_detection():
    hits = [_hit(1)]
    assert Answer("q", NOT_FOUND_MESSAGE, hits).refused
    assert not Answer("q", "Use df.fillna(0) [1].", hits).refused
