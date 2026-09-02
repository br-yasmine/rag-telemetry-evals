import argparse

import requests

from retrieve import retrieve


OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2"


def build_prompt(question: str, retrieved_chunks: list[dict[str, object]]) -> str:
    context_blocks = []
    for index, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[{index}] Source: {chunk['source']} | chunk {chunk['chunk_id']}\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(context_blocks)
    return f"""You are a RAG study assistant. Answer the question using only the context below.
If the answer is not supported by the context, say that the provided context does not contain enough information.
Cite the source chunk numbers you used in brackets, like [1] or [2].

Context:
{context}

Question: {question}

Answer:"""


def call_ollama(prompt: str, model: str = DEFAULT_MODEL) -> str:
    # This stays zero-cost because Ollama runs the model locally on this machine;
    # the HTTP request goes to localhost, not a paid hosted inference API.
    response = requests.post(
        OLLAMA_URL,
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=180,
    )
    response.raise_for_status()
    return str(response.json()["response"]).strip()


def answer_question(
    question: str,
    k: int = 5,
    model: str = DEFAULT_MODEL,
) -> dict[str, object]:
    retrieved_chunks = retrieve(question, k=k)
    prompt = build_prompt(question, retrieved_chunks)

    # The defining idea of RAG is grounding generation in retrieved evidence:
    # the LLM should synthesize from the selected chunks instead of answering
    # freely from whatever it memorized during training.
    answer = call_ollama(prompt, model=model)
    return {"answer": answer, "sources": retrieved_chunks}


def generate(question: str, k: int = 5, model: str = DEFAULT_MODEL) -> str:
    return str(answer_question(question, k=k, model=model)["answer"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a question with local RAG.")
    parser.add_argument("question", help="Question to answer.")
    parser.add_argument("-k", type=int, default=5, help="Number of chunks to retrieve.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name.")
    args = parser.parse_args()

    try:
        result = answer_question(args.question, k=args.k, model=args.model)
    except requests.exceptions.RequestException as error:
        raise SystemExit(
            "Could not reach local Ollama. Install Ollama, run "
            "`ollama pull llama3.2`, and make sure it is serving at "
            "http://localhost:11434."
        ) from error

    print(result["answer"])
    print("\nSources:")
    for source in result["sources"]:
        print(
            f"- {source['source']} chunk {source['chunk_id']} "
            f"(score={source['similarity_score']:.4f})"
        )


if __name__ == "__main__":
    main()
