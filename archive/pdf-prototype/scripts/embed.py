import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from ingest import build_chunk_records


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "embeddings"
MODEL_CACHE_DIR = PROJECT_ROOT / "data" / "model_cache"
EMBEDDINGS_PATH = OUTPUT_DIR / "chunk_embeddings.npy"
CHUNKS_PATH = OUTPUT_DIR / "chunks.json"
_EMBEDDING_MODEL: SentenceTransformer | None = None


def get_embedding_model(local_files_only: bool = True) -> SentenceTransformer:
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is not None:
        return _EMBEDDING_MODEL

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _EMBEDDING_MODEL = SentenceTransformer(
        MODEL_NAME,
        cache_folder=str(MODEL_CACHE_DIR),
        local_files_only=local_files_only,
    )
    return _EMBEDDING_MODEL


def load_embedding_artifacts() -> tuple[np.ndarray, dict[str, object]]:
    if not EMBEDDINGS_PATH.exists() or not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            "Missing embedding artifacts. Run `venv/bin/python scripts/embed.py` first."
        )

    embeddings = np.load(EMBEDDINGS_PATH)
    metadata = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    return embeddings, metadata


def embed_texts(
    texts: list[str],
    show_progress_bar: bool = True,
    local_files_only: bool = True,
) -> np.ndarray:
    model = get_embedding_model(local_files_only=local_files_only)

    # An embedding represents a chunk's meaning as a point in vector space. Chunks
    # with similar meaning should land near each other, which is what Day 5 vector
    # search will use to retrieve likely-relevant context for a question.
    return model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
    )


def main() -> None:
    chunk_records = build_chunk_records()
    chunk_texts = [str(record["text"]) for record in chunk_records]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = embed_texts(chunk_texts, local_files_only=False)
    np.save(EMBEDDINGS_PATH, embeddings)

    metadata = {
        "model": MODEL_NAME,
        "embedding_file": EMBEDDINGS_PATH.name,
        "embedding_count": int(embeddings.shape[0]),
        "embedding_dimension": int(embeddings.shape[1]),
        "chunks": chunk_records,
    }

    # This JSON + NumPy pair is a temporary local storage format: it is easy to
    # inspect and reload while learning, but it does not provide indexed nearest
    # neighbor search. Day 5 can replace this with a real vector database/index.
    CHUNKS_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Model: {MODEL_NAME}")
    print(f"Chunks loaded: {len(chunk_records)}")
    print(f"Embeddings generated: {embeddings.shape[0]}")
    print(f"Single embedding dimensionality: {embeddings.shape[1]}")
    print(f"Stored embeddings array shape: {embeddings.shape}")
    print(f"Embeddings file: {EMBEDDINGS_PATH}")
    print(f"Chunk metadata file: {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
