from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings

from embed import CHUNKS_PATH, EMBEDDINGS_PATH, load_embedding_artifacts


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DB_DIR = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "rag_chunks"


def get_chroma_client() -> chromadb.ClientAPI:
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(CHROMA_DB_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection():
    client = get_chroma_client()
    # Chroma is the first real vector database in this project: it persists
    # vectors locally and can search by distance, instead of just saving arrays.
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )


def chunk_id(chunk_record: dict[str, object]) -> str:
    return f"{chunk_record['document']}::chunk-{int(chunk_record['chunk_index']):04d}"


def load_stored_embeddings() -> tuple[np.ndarray, list[dict[str, object]]]:
    embeddings, metadata = load_embedding_artifacts()
    chunks = metadata["chunks"]
    if not isinstance(chunks, list):
        raise TypeError(f"Expected chunk list in {CHUNKS_PATH}")

    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            f"{EMBEDDINGS_PATH} has {embeddings.shape[0]} vectors, "
            f"but {CHUNKS_PATH} has {len(chunks)} chunks."
        )

    return embeddings, chunks


def store_embeddings() -> int:
    embeddings, chunks = load_stored_embeddings()
    collection = get_collection()

    ids = [chunk_id(chunk) for chunk in chunks]
    documents = [str(chunk["text"]) for chunk in chunks]
    metadatas = [
        {
            "source_document": str(chunk["document"]),
            "chunk_id": int(chunk["chunk_index"]),
            "chunk_position": index,
            "chunk_text": str(chunk["text"]),
        }
        for index, chunk in enumerate(chunks)
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings.astype("float32").tolist(),
        documents=documents,
        metadatas=metadatas,
    )
    return collection.count()


def ensure_collection_populated():
    collection = get_collection()
    if collection.count() == 0:
        store_embeddings()
        collection = get_collection()
    return collection


def main() -> None:
    stored_count = store_embeddings()
    print(f"Loaded embeddings from: {EMBEDDINGS_PATH}")
    print(f"Loaded chunk metadata from: {CHUNKS_PATH}")
    print(f"Chroma collection: {COLLECTION_NAME}")
    print(f"Chroma path: {CHROMA_DB_DIR}")
    print(f"Stored vectors: {stored_count}")


if __name__ == "__main__":
    main()
