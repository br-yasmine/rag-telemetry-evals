import argparse

import requests

from generate import DEFAULT_MODEL, answer_question


def print_answer(question: str, k: int, model: str) -> None:
    result = answer_question(question, k=k, model=model)
    print(f"\nQuestion: {question}\n")
    print(result["answer"])
    print("\nBacked by:")
    for source in result["sources"]:
        print(
            f"- {source['source']} chunk {source['chunk_id']} "
            f"(score={source['similarity_score']:.4f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local RAG assistant.")
    parser.add_argument("-k", type=int, default=5, help="Number of chunks to retrieve.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name.")
    args = parser.parse_args()

    print("Local RAG assistant. Type `quit` to exit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue

        try:
            print_answer(question, k=args.k, model=args.model)
        except requests.exceptions.RequestException as error:
            raise SystemExit(
                "Could not reach local Ollama. Install Ollama, run "
                "`ollama pull llama3.2`, and make sure it is serving at "
                "http://localhost:11434."
            ) from error


if __name__ == "__main__":
    main()
