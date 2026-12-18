"""Turn retrieved chunks into a cited answer with Llama 3.2 running in Ollama.

Every source passed to the model is numbered ``[1]..[k]``; the model is asked to
cite those numbers. Here we only *parse* which numbers it cited, to show them
next to the answer. Checking automatically that a citation really supports the
claim is a Phase 4 feature.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import requests

from .config import Config
from .retrieve import Hit, Retriever

NOT_FOUND_MESSAGE = "I could not find this in the documentation."

SYSTEM_PROMPT = f"""You are a documentation assistant for the Python libraries pandas and scikit-learn.
You answer ONLY from the numbered documentation excerpts the user gives you, and you always cite them.

How to cite: end every sentence that states a fact with the number of the excerpt it comes from, in square brackets.
Example: "DataFrame.fillna() replaces missing values with a value you choose [2]. Use dropna() to remove them instead [4]."

Rules:
1. Every factual sentence ends with at least one citation such as [1] or [2][3].
2. Only cite excerpt numbers that exist. Never invent functions, parameters, outputs or behaviour.
3. If the excerpts do not contain the answer, reply with exactly this sentence and nothing else: "{NOT_FOUND_MESSAGE}"
4. Be concise: a short explanation, then a minimal code example only if an excerpt shows one."""

CITATION_REMINDER = (
    "Answer using only the excerpts above. End each factual sentence with its excerpt "
    "number in square brackets, e.g. [1]. If the excerpts do not answer the question, reply exactly: "
    f'"{NOT_FOUND_MESSAGE}"'
)

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class OllamaError(RuntimeError):
    """Ollama is not reachable, or the model is not pulled."""


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Hit]
    cited: list[int] = field(default_factory=list)          # 1-based source numbers the model cited
    invalid_citations: list[int] = field(default_factory=list)  # numbers outside 1..k
    retrieval_s: float = 0.0
    generation_s: float = 0.0
    model: str = ""

    @property
    def refused(self) -> bool:
        return NOT_FOUND_MESSAGE.lower().rstrip(".") in self.text.lower()

    @property
    def cited_sources(self) -> list[Hit]:
        return [self.sources[n - 1] for n in self.cited]


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        blocks.append(f"[{number}] {hit.citation}\nURL: {hit.url}\n---\n{hit.text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    # The question and the citation rule come *after* the excerpts: small models
    # follow the most recent instruction far more reliably than one buried above
    # ~1,300 tokens of context.
    return (
        f"Documentation excerpts:\n\n{format_context(hits)}\n\n"
        f"Question: {question}\n\n"
        f"{CITATION_REMINDER}"
    )


def parse_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    """Return ``(valid, invalid)`` cited numbers, each sorted and de-duplicated.

    Accepts both ``[1][3]`` and ``[1, 3]`` styles.
    """
    numbers: set[int] = set()
    for group in _CITATION_RE.findall(text):
        numbers.update(int(n) for n in group.split(","))
    valid = sorted(n for n in numbers if 1 <= n <= n_sources)
    invalid = sorted(n for n in numbers if not 1 <= n <= n_sources)
    return valid, invalid


def call_ollama(config: Config, system: str, prompt: str) -> str:
    gen = config.generation
    try:
        response = requests.post(
            f"{gen.ollama_url.rstrip('/')}/api/chat",
            json={
                "model": gen.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": gen.temperature,
                    "seed": config.seed,
                    "num_ctx": gen.num_ctx,
                },
            },
            timeout=gen.timeout_s,
        )
    except requests.exceptions.ConnectionError as error:
        raise OllamaError(
            f"Could not reach Ollama at {gen.ollama_url}. Start it with `ollama serve` "
            "(or open the Ollama app) and try again."
        ) from error
    if response.status_code == 404:
        raise OllamaError(f"Model '{gen.model}' is not available. Run `ollama pull {gen.model}`.")
    response.raise_for_status()
    return str(response.json()["message"]["content"]).strip()


def ollama_available(config: Config) -> tuple[bool, str]:
    """Quick health check used by the CLI before a long run."""
    gen = config.generation
    try:
        tags = requests.get(f"{gen.ollama_url.rstrip('/')}/api/tags", timeout=5).json()
    except requests.exceptions.RequestException:
        return False, f"Ollama is not running at {gen.ollama_url} (start it with `ollama serve`)."
    names = {m.get("name", "") for m in tags.get("models", [])}
    if gen.model not in names and f"{gen.model}:latest" not in names:
        return False, f"Model '{gen.model}' is not pulled (run `ollama pull {gen.model}`)."
    return True, "ok"


def answer(config: Config, retriever: Retriever, question: str, k: int | None = None) -> Answer:
    hits, retrieval_s = retriever.timed_search(question, k)
    start = time.perf_counter()
    text = call_ollama(config, SYSTEM_PROMPT, build_user_prompt(question, hits))
    generation_s = time.perf_counter() - start
    cited, invalid = parse_citations(text, len(hits))
    return Answer(
        question=question,
        text=text,
        sources=hits,
        cited=cited,
        invalid_citations=invalid,
        retrieval_s=retrieval_s,
        generation_s=generation_s,
        model=config.generation.model,
    )
