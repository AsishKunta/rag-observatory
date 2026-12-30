# Retrieval evaluation

Measures how well retrieval finds the right passages, and how long it takes.

```bash
python eval/evaluate.py --check                               # validate the questions, no model needed
python eval/evaluate.py --output eval/results/latest.json     # measure
```

The metric definitions are in the docstring of [`evaluate.py`](evaluate.py).

## Results

Measured 2026-12-30 on an Apple silicon Mac with 1254 chunks, all methods in the
same run. Quality covers the 30 answerable questions; latency covers retrieval
for all 40, 3 runs each. Full results: [`results/phase3.json`](results/phase3.json).
The earlier baseline-only run is in [`results/baselines.json`](results/baselines.json).

| Method | recall@3 | MRR@10 | Median latency | p95 latency |
| --- | --- | --- | --- | --- |
| Semantic only | 0.567 | 0.535 | 140 ms | 144 ms |
| 80/20 hybrid (previous default) | 0.567 | 0.536 | 176 ms | 187 ms |
| BM25 only | 0.767 | 0.682 | 28 ms | 29 ms |
| Semantic + BM25, rank fusion (default) | 0.867 | 0.632 | 155 ms | 161 ms |

- **Rank fusion against the 80/20 hybrid:** recall@3 improved on 10 questions and
  got worse on 1 (two-sided sign test, p = 0.012).
- **Rank fusion against BM25 alone:** better on 4 and worse on 1, which is too few
  to be conclusive (p = 0.375). BM25 alone has the higher MRR and is much faster.
- **Why the 80/20 hybrid adds little:** its keyword score is capped at a level that,
  averaged over the questions, 65% of chunks reach.

BM25 (`k1=1.5`, `b=0.75`) and rank fusion (`k=60`) use standard defaults and were
not tuned on these questions. With 30 questions, one question moves recall@3 by up
to 0.033. The questions were written with the documents in view, so shared wording
may favour BM25.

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
