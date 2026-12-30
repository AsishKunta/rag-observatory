# Retrieval evaluation

Measures how well retrieval finds the right passages, and how long it takes.

```bash
python eval/evaluate.py --check                               # validate the questions, no model needed
python eval/evaluate.py --output eval/results/baselines.json  # measure
```

The metric definitions are in the docstring of [`evaluate.py`](evaluate.py).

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
