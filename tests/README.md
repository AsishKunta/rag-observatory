# Tests

Unit and regression tests for the RAG Observatory backend services.

Run from the repository root:

```bash
python -m pytest tests -v
```

The tests replace the sentence-transformers model with a small deterministic
fake (`tests/helpers.py`), so they run in milliseconds, need no model download,
and do not require Ollama.

| File | Covers |
| --- | --- |
| `test_embedding_service.py` | Cache correctness: input order, mixed cached/new batches, no re-encoding, de-duplication |
| `test_document_service.py` | Upload safety: path-traversal filenames, non-PDF names and content, files staying inside the upload directory; page markers in extracted text |
| `test_retrieval_service.py` | Chunking bounds and coverage; PDF page of each chunk; hybrid ranking; regression for semantic search after a new document upload |
| `test_llm_service.py` | Ollama availability is re-checked on every request, so starting or stopping it needs no backend restart |
| `test_bm25.py` | BM25 scoring against a hand calculation; reciprocal rank fusion |
| `test_evaluation.py` | Evaluation metrics; the 40-question set stays valid; each ranking method; fallback when embeddings fail |
| `test_grading.py` | Relevance grading, "I don't know" answers, and answering ungraded when Ollama can't grade |
| `test_citation_service.py` | Building, sorting and de-duplicating citations |
| `test_ask_response.py` | The `/ask` response schema |
| `test_observability.py` | Query logging, metrics totals, and the `/metrics` endpoint |
