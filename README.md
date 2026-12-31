# RAG Observatory

Production-inspired Retrieval Augmented Generation (RAG) system built to explore document ingestion, semantic retrieval, grounded answer generation, and AI engineering workflows.

The platform processes uploaded documents, retrieves relevant context using embeddings and hybrid retrieval strategies, and generates grounded responses using local LLM inference.

## Results

Measured on 40 questions about six public technical documents. Recall@3 is the
average share of a question's needed passages found in the top three chunks. A
chunk counts if it holds at least 50% (or, more strictly, 90%) of the passage.

| Retrieval method | recall@3 (50%) | recall@3 (90%) |
| --- | --- | --- |
| Semantic only | 0.567 | 0.450 |
| 80/20 hybrid (previous default) | 0.567 | 0.450 |
| BM25 only | 0.767 | 0.650 |
| **Semantic + BM25, rank fusion (default)** | **0.867** | **0.750** |

Answers from `llama3.2` (3B) with the default settings, one per question, with
scores checked by hand:

| 30 answerable questions | Count |
| --- | --- |
| Correct | 19 |
| Partly correct | 4 |
| Wrong | 4 |
| Wrongly refused | 3 |

Of the 10 questions the documents can't answer, 7 were refused.

**Limits:** this is a small set of 30 answerable questions, written with the documents in view, so results on other documents may differ.

See [`eval/README.md`](eval/README.md) for the method, latency and full results.

---

## Project Structure

- `backend/`
  - `app/` - Python FastAPI backend package
  - `api/` - HTTP endpoints for health, uploads, and question answering
  - `services/` - document processing, retrieval, embeddings, generation, and citations
  - `models/` - request and response schemas
  - `config/` - application configuration
- `frontend/` - placeholder for future React UI
- `docs/` - architecture and design notes
- `tests/` - automated tests and validation

---

## Features

- PDF document ingestion and preprocessing
- Semantic retrieval using sentence-transformers embeddings
- Hybrid retrieval (semantic + BM25, combined with reciprocal rank fusion)
- Grounded answer generation using Ollama
- Optional relevance grading, with "I don't know" when no retrieved passage helps (off by default)
- Embedding similarity of the top-ranked passage in every answer
- Citations naming the document, PDF page and chunk of each passage given to the model
- Query log and `/metrics` endpoint
- Modular service-oriented architecture
- FastAPI APIs with Swagger documentation

---

## Architecture

```mermaid
flowchart TD
    pdf[PDF upload] --> extract[Extract text and mark pages]
    extract --> chunks[Split into chunks]
    question[Question] --> semantic
    question --> bm25
    chunks --> semantic[Semantic ranking<br/>all-MiniLM-L6-v2]
    chunks --> bm25[BM25 ranking]
    semantic --> fusion[Reciprocal rank fusion<br/>top 3 chunks]
    bm25 --> fusion
    fusion --> grading{Relevance grading<br/>optional, off by default}
    grading -->|relevant, or grading off| llm[Local LLM<br/>Ollama, llama3.2]
    grading -->|nothing relevant| refuse[I don't know]
    llm --> answer[Answer, similarity and<br/>citations with PDF pages]
    answer --> log[(Query log)]
    refuse --> log
    log --> metrics[GET /metrics]
```

---

## Demo

### Grounded Answer with Citations

A question asked through Swagger, answered by a local model, with the passages it
was given listed as citations:

![POST /ask returning an answer, its similarity and three citations](docs/images/semantic-response.png)

---

## Retrieval Pipeline

```text
PDF Upload
↓
Extract Text
↓
Process Document
↓
Chunk Content
↓
Generate Embeddings
↓
Semantic + BM25 Retrieval
↓
Rank Fusion
↓
Relevance Grading, optional (or "I don't know")
↓
Context Assembly
↓
LLM Generation
↓
Grounded Answer
```

## Tech Stack

- Python
- FastAPI
- PyPDF
- sentence-transformers
- scikit-learn
- Ollama
- Swagger/OpenAPI

---

## Getting Started

### 1. Create and activate virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r backend/requirements.txt
```

### 3. Run backend

```bash
uvicorn app.main:app --app-dir backend --reload --host 0.0.0.0 --port 8000
```

Relevance grading is off by default because it did not clearly help when
[measured](eval/README.md#refusals). To turn it on, set `GRADING_ENABLED=true`:

```bash
GRADING_ENABLED=true uvicorn app.main:app --app-dir backend --reload --host 0.0.0.0 --port 8000
```

### 4. Open Swagger

```text
http://127.0.0.1:8000/docs
```

### 5. Verify health endpoint

```bash
curl http://127.0.0.1:8000/health
```

Expected:

```json
{
  "status": "healthy",
  "service": "RAG Observatory"
}
```

---

## API Endpoints

### Health

```http
GET /health
```

Service readiness check.

### Upload

```http
POST /upload
```

Upload PDF documents.

### Ask

```http
POST /ask
```

Ask questions and receive grounded answers.

Example:

```json
{
  "question": "How does Java manage memory?"
}
```

Response:

```json
{
  "answer": "Java manages memory using automatic memory management through garbage collection, which is performed by the Java Virtual Machine (JVM). The JVM divides the heap memory into different generations to optimize garbage collection performance.",
  "sources": [
    "java_memory.txt"
  ],
  "retrieval": "semantic+llm",
  "similarity": 0.795,
  "citations": [
    {
      "document": "java_memory.txt",
      "page": null,
      "chunk_id": "chunk_0",
      "score": 0.795
    },
    {
      "document": "java_memory.txt",
      "page": null,
      "chunk_id": "chunk_4",
      "score": 0.492
    },
    {
      "document": "java_memory.txt",
      "page": null,
      "chunk_id": "chunk_5",
      "score": 0.475
    }
  ]
}
```

- `similarity` is how close the top-ranked passage's embedding is to the
  question's, from 0 to 1. It is not the probability that the answer is correct.
- `citations` lists the passages the model was given, not proof that it used each
  one. `score` is that passage's own similarity. It can be higher than
  `similarity`, because ranking also uses keywords.
- `page` is the page of the uploaded PDF, counting from 1, which can differ from the
  number printed on it. A passage that crosses pages gets the page holding most of
  it. It is null for plain text files, like the one in this example, and for PDFs
  uploaded before page tracking was added. Upload those again to get page numbers.

### Metrics

```http
GET /metrics
```

Totals and averages over every question asked: latency, similarity, citations,
and how many were answered, refused ("I don't know") or failed. If Ollama is
unavailable and `/ask` returns the best passage instead, that counts as answered.

Each question is logged in full to `backend/logs/retrieval_logs.json`. The file
stays on your machine and is ignored by git. Delete it to reset the metrics.

---

## Running Tests

```bash
python -m pytest tests -v
```

The suite covers embedding-cache correctness, upload safety (path traversal and
PDF validation), chunking, hybrid retrieval ranking, and Ollama availability
checks, relevance grading, and the evaluation metrics. It uses a deterministic
fake embedding model, so no model download or Ollama is needed. See
[`tests/README.md`](tests/README.md).

---

## Notes

- Built with FastAPI and modular service architecture.
- Retrieval combines embeddings and BM25. See [`eval/README.md`](eval/README.md) for measured results.
- Local LLM generation uses Ollama for grounded responses.
- Designed for future extensions including deployment.

---

## Current Status

Completed:

- ✅ PDF ingestion
- ✅ Semantic retrieval
- ✅ Hybrid scoring
- ✅ Grounded LLM generation
- ✅ Automated tests and CI
- ✅ Citations
- ⬜ Citation enforcement
- ✅ Retrieval evaluation
- ✅ Query log and metrics
- ⬜ Deployment
