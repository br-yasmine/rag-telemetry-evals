"""Retrieve the chunks most similar to a question.

Phase 0 uses dense retrieval only: embed the question with the same model as
the chunks and take the ``top_k`` nearest neighbours by exact cosine similarity.
BM25, hybrid fusion and reranking are Phase 3 additions that will slot in here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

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
    n_tokens: int = 0
    heading: str = ""    # only with section-aware chunks

    @property
    def citation(self) -> str:
        """Short human-readable label, e.g. 'pandas 3.1 · Working with missing data'."""
        label = f"{self.library} {self.version} · {self.title}"
        return f"{label} › {self.heading}" if self.heading and self.heading != self.title else label


def top_k_exact(vectors: np.ndarray, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions and cosine similarities of the ``k`` best rows, best first.

    All vectors are L2-normalised, so the dot product is the cosine similarity.
    Equal scores keep their stored order, so results are repeatable.
    """
    scores = vectors @ query
    order = np.argsort(-scores, kind="stable")[:k]
    return order, scores[order]


class Retriever:
    """Holds the embedding model and all chunk vectors open between questions.

    ChromaDB stores the vectors, but the search itself is exact, not Chroma's
    approximate HNSW query. Thousands of baseline chunks are identical copies of
    the navigation menu; they fill each other's neighbour lists, and the
    approximate search got stuck among them and missed far better matches. With
    tens of thousands of chunks, comparing against every vector takes milliseconds.
    """

    PAGE = 5000

    def __init__(self, config: Config):
        self.config = config
        self.collection = open_collection(config)
        ids, metadatas, vectors = [], [], []
        for offset in range(0, self.collection.count(), self.PAGE):
            part = self.collection.get(limit=self.PAGE, offset=offset, include=["embeddings", "metadatas"])
            ids += part["ids"]
            metadatas += part["metadatas"]
            vectors.append(np.asarray(part["embeddings"], dtype=np.float32))
        self.ids, self.metadatas, self.vectors = ids, metadatas, np.concatenate(vectors)
        # Load the model now with one throwaway search, so the first real
        # question's retrieval time measures search, not start-up.
        self.search("warm-up query", k=1)

    def search(self, question: str, k: int | None = None) -> list[Hit]:
        k = k or self.config.retrieval.top_k
        positions, scores = top_k_exact(self.vectors, embed(self.config, [question])[0], k)
        wanted = [self.ids[p] for p in positions]
        found = self.collection.get(ids=wanted, include=["documents"])
        texts = dict(zip(found["ids"], found["documents"]))
        hits = []
        for rank, (position, score) in enumerate(zip(positions, scores), start=1):
            meta, chunk_id = self.metadatas[position], self.ids[position]
            hits.append(
                Hit(
                    rank=rank,
                    score=float(score),
                    chunk_id=chunk_id,
                    doc_id=str(meta["doc_id"]),
                    library=str(meta["library"]),
                    version=str(meta["version"]),
                    title=str(meta["title"]),
                    url=str(meta["url"]),
                    path=str(meta["path"]),
                    chunk_index=int(meta["chunk_index"]),
                    text=texts[chunk_id],
                    n_tokens=int(meta.get("n_tokens", 0)),
                    heading=str(meta.get("heading", "")),
                )
            )
        return hits

    def timed_search(self, question: str, k: int | None = None) -> tuple[list[Hit], float]:
        start = time.perf_counter()
        hits = self.search(question, k)
        return hits, time.perf_counter() - start
