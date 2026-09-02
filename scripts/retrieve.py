import argparse

from embed import MODEL_NAME, embed_texts
from store import ensure_collection_populated


def embed_query(text: str) -> list[float]:
    embedding = embed_texts([text], show_progress_bar=False)[0]
    return embedding.astype("float32").tolist()


def retrieve(query: str, k: int = 5) -> list[dict[str, object]]:
    collection = ensure_collection_populated()
    result = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    hits = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        # With cosine distance, smaller is closer. Converting to similarity makes
        # inspection easier: higher scores mean the question and chunk are nearer
        # in embedding space.
        similarity = 1.0 - float(distance)
        hits.append(
            {
                "text": document,
                "source": metadata["source_document"],
                "chunk_id": metadata["chunk_id"],
                "chunk_position": metadata["chunk_position"],
                "similarity_score": similarity,
                "distance": float(distance),
            }
        )

    return hits


def print_results(query: str, results: list[dict[str, object]]) -> None:
    print(f"\nQuestion: {query}")
    for rank, result in enumerate(results, start=1):
        snippet = " ".join(str(result["text"]).split())[:500]
        print(
            f"\n{rank}. {result['source']} chunk {result['chunk_id']} "
            f"(score={result['similarity_score']:.4f})"
        )
        print(snippet)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve relevant RAG chunks.")
    parser.add_argument("query", nargs="?", help="Question to search for.")
    parser.add_argument("-k", type=int, default=5, help="Number of chunks to return.")
    args = parser.parse_args()

    questions = [args.query] if args.query else [
        "How does ARES evaluate retrieval augmented generation systems?",
        "What are common metrics for measuring RAG retrieval quality?",
        "How are hallucinations or faithfulness handled in RAG evaluation?",
    ]

    print(f"Embedding model: {MODEL_NAME}")
    for question in questions:
        print_results(question, retrieve(question, k=args.k))


if __name__ == "__main__":
    main()
