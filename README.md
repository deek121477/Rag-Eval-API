# RAG API with Evaluation

A question-answering API over company documents (a fictional beverage company's
refund policy, FAQs and company profile). It retrieves relevant chunks, answers
with Claude using only the retrieved context, returns sources, and is evaluated
with RAGAS.

## Architecture

```
Ingestion:  PDFs → load (page metadata) → chunk → embed → FAISS index (saved to disk)
Query:      question → embed → top-k search → grounded prompt → Claude → answer + sources
Evaluation: test set → RAG answers + retrieved chunks → RAGAS (LLM-as-judge) → scores
```

## Tech stack

- **API:** FastAPI, Pydantic (request validation)
- **Retrieval:** LangChain, FAISS, sentence-transformers (`all-MiniLM-L6-v2`, runs locally)
- **Generation:** Claude (Anthropic API)
- **Evaluation:** RAGAS
- **Packaging:** Docker (CPU-only PyTorch)

## Design choices

- **Local embedding model** keeps embedding cost at zero; Claude is used only for generation.
- **Grounded prompt:** the model answers only from retrieved context and says
  "I don't know" otherwise. Out-of-scope questions (e.g. "Who is the CEO?") return "I don't know".
- **Sources** (file + page) are returned with every answer.
- **Models and index load once** at server start, not per request.
- **Sync endpoint
