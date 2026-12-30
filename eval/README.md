# Retrieval evaluation

Measures how well retrieval finds the right passages, and how long it takes.

```bash
python eval/evaluate.py --check                               # validate the questions, no model needed
python eval/evaluate.py --output eval/results/baselines.json  # measure
```

The metric definitions are in the docstring of [`evaluate.py`](evaluate.py).

## Results

Measured 2026-12-30 on an Apple silicon Mac with 1254 chunks. Quality covers
the 30 answerable questions; latency covers all 40, 3 runs each. Full results are in
[`results/baselines.json`](results/baselines.json).

| Method | recall@3 | MRR@10 | Median latency | p95 latency |
| --- | --- | --- | --- | --- |
| Semantic only | 0.567 | 0.535 | 142 ms | 148 ms |
| 80/20 hybrid | 0.567 | 0.536 | 177 ms | 191 ms |

The hybrid returns the same top 3 as semantic search on 37 of 40 questions. Its
keyword score is capped at a level that, averaged over the questions, 65% of
chunks reach, so it often adds the same amount to competing chunks.

With 30 questions, one question moves recall@3 by up to 0.033, so treat small
differences as noise.

## Questions

[`questions.json`](questions.json) has 40 questions: 30 the documents can answer
and 10 they cannot. Each answerable question lists `evidence`. Every item in
that list is needed for a full answer, and the passages inside one item are
interchangeable. The unanswerable questions are close to the documents' topics,
so they test refusals rather than obvious mismatches.

## Documents

All six are in the public domain. The text in `corpus/` was extracted by
[`build_corpus.py`](build_corpus.py), which pins each source by SHA-256.

| File | Source | Status |
| --- | --- | --- |
| `pep-0684.txt` | [PEP 684: A Per-Interpreter GIL](https://peps.python.org/pep-0684/) | Public domain or CC0-1.0 |
| `pep-0703.txt` | [PEP 703: Making the GIL Optional](https://peps.python.org/pep-0703/) | Public domain or CC0-1.0 |
| `sqlite-wal.txt` | [SQLite: Write-Ahead Logging](https://www.sqlite.org/wal.html) | [Public domain](https://www.sqlite.org/copyright.html) |
| `sqlite-locking.txt` | [SQLite: File Locking And Concurrency](https://www.sqlite.org/lockingv3.html) | [Public domain](https://www.sqlite.org/copyright.html) |
| `nist-sp800-145.txt` | [NIST SP 800-145: Definition of Cloud Computing](https://doi.org/10.6028/NIST.SP.800-145) | US government work |
| `nist-sp800-207.txt` | [NIST SP 800-207: Zero Trust Architecture](https://doi.org/10.6028/NIST.SP.800-207) | US government work |
