# rag-telemetry-evals

## Local LLM Setup

This project keeps the RAG pipeline zero-cost by using local embeddings and a
local LLM instead of paid API calls.

For answer generation, install Ollama and pull the small local model:

```sh
ollama pull llama3.2
```

Then keep Ollama running on its default local server at
`http://localhost:11434` before using `scripts/generate.py` or `scripts/rag.py`.
