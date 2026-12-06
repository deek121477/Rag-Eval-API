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
- **Sync endpoint (`def`)** because the LLM call is blocking; FastAPI runs it in a
  thread pool so it doesn't block the event loop.

## Evaluation

Baseline (chunk size 1000, overlap 200, k=4, 5 test questions):

| Context precision | Context recall | Faithfulness | Answer relevancy |
|---|---|---|---|
| 0.60 | 0.60 | 0.90 | 0.59 |

**What I found when reading per-question results:**
- **Cover pages** were retrieved as noise, lowering context precision.
- Every page repeats the same **boilerplate line**, which adds noise to retrieval.
- Part of the recall/relevancy drop came from the **test set itself**: one wrong
  reference answer, and "I don't know" questions that these metrics don't score fairly.

Next: fix the test set, remove cover pages and boilerplate during ingestion, and
compare chunk sizes and k values.

## Engineering notes

- RAGAS's judge calls failed with Claude at first (`temperature` not supported,
  generations marked as unfinished). I fixed this by disabling the temperature
  parameter and, after reading the library source, supplying a custom finish check.
- The first Docker build pulled several GB of CUDA libraries. Since the embedding
  model runs on CPU, I switched to CPU-only PyTorch. Image size: __ GB.
- `langchain-community` and parts of RAGAS are being deprecated, so versions are
  pinned in `requirements.txt`.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# add ANTHROPIC_API_KEY to .env
python ingest.py              # build the FAISS index from data/
uvicorn main:app --reload     # open http://127.0.0.1:8000/docs
python eval.py                # run RAGAS evaluation
```

## Run with Docker

```bash
docker build -t rag-eval-api .
docker run --env-file .env -p 8000:8000 rag-eval-api
```

## API

`POST /ask`
```json
{ "question": "How long do refunds take?", "k": 4 }
```
Returns `answer`, `sources` (file + page) and the retrieved `contexts`.
