"""Retrieve the chunks most similar to a question.

Phase 0 uses dense retrieval only: embed the question with the same model as
the chunks and take the ``top_k`` nearest neighbours by cosine similarity.
BM25, hybrid fusion and reranking are Phase 3 additions that will slot in here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .config import Config
from .index import embed, open_collection


@dataclass(frozen=True)
class Hit:
    rank: int            # 1 = most similar
    score: float         # cosine similarity in [-1, 1]; higher is closer
    chunk_id: str
    doc_id: str
    library: str
    version: str
    title: str
    url: str
    path: str
    chunk_index: int
    text: str

    @property
    def citation(self) -> str:
        """Short human-readable label, e.g. 'pandas 3.1 · Working with missing data'."""
        return f"{self.library} {self.version} · {self.title}"


class Retriever:
    """Holds the embedding model and the Chroma collection open between questions."""

    def __init__(self, config: Config):
        self.config = config
        self.collection = open_collection(config)
        # Load the model and the vector index now with one throwaway query, so the
        # first real question's retrieval time measures search, not start-up.
        self.collection.query(query_embeddings=embed(config, ["warm-up query"]), n_results=1)

    def search(self, question: str, k: int | None = None) -> list[Hit]:
        k = k or self.config.retrieval.top_k
        query_vector = embed(self.config, [question])
        result = self.collection.query(
            query_embeddings=query_vector,
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for rank, (chunk_id, text, meta, distance) in enumerate(
            zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]),
            start=1,
        ):
            hits.append(
                Hit(
                    rank=rank,
                    # Chroma's cosine "distance" is 1 - cosine similarity.
                    score=1.0 - float(distance),
                    chunk_id=chunk_id,
                    doc_id=str(meta["doc_id"]),
                    library=str(meta["library"]),
                    version=str(meta["version"]),
                    title=str(meta["title"]),
                    url=str(meta["url"]),
                    path=str(meta["path"]),
                    chunk_index=int(meta["chunk_index"]),
                    text=text,
                )
            )
        return hits

    def timed_search(self, question: str, k: int | None = None) -> tuple[list[Hit], float]:
        start = time.perf_counter()
        hits = self.search(question, k)
        return hits, time.perf_counter() - start
