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

### How strict is "relevant"?

The table above counts a chunk as relevant if it holds at least 50% of a source
passage. This rerun scores the same rankings at 90% as well. Full results:
[`results/coverage.json`](results/coverage.json).

| Method | recall@3 (50%) | MRR@10 (50%) | recall@3 (90%) | MRR@10 (90%) |
| --- | --- | --- | --- | --- |
| Semantic only | 0.567 | 0.535 | 0.450 | 0.431 |
| 80/20 hybrid | 0.567 | 0.536 | 0.450 | 0.433 |
| BM25 only | 0.767 | 0.682 | 0.650 | 0.582 |
| Rank fusion (default) | 0.867 | 0.632 | 0.750 | 0.549 |

- **Rank fusion still leads the 80/20 hybrid at 90%:** better on 10 questions and
  worse on 1 (p = 0.012). Its lead over BM25 alone is still not conclusive (4 and 1).
- **Part of the drop comes from chunking, not ranking.** For q06, q21 and q26, no
  single chunk holds 90% of a passage, so no method can get full marks on them.
- This rerun was on battery in Low Power Mode and every method was about twice as
  slow. Use the latency in the first table, not the one in `coverage.json`.

### Refusals

Measured 2026-12-30 with `llama3.2` (3B) in one run over the 40 questions. The
grading prompt and cutoff were chosen on the 24 separate questions in
[`tuning_questions.json`](tuning_questions.json) and committed before this run.
Full results, including every answer: [`results/phase4.json`](results/phase4.json).

| Approach | Correct refusals | Incorrect refusals | ...with the passage retrieved |
| --- | --- | --- | --- |
| No grading; the model may decline by itself (default) | 7/10 | 3/30 | 1 |
| Similarity score cutoff | 8/10 | 7/30 | 6 |
| Grading step alone | 5/10 | 1/30 | 0 |
| Grading, then the model sees relevant chunks only (`GRADING_ENABLED=true`) | 8/10 | 6/30 | 3 |
| Grading, then the model sees all three chunks | 8/10 | 4/30 | 1 |

| Latency | Median | p95 |
| --- | --- | --- |
| Grading three chunks | 823 ms | 913 ms |
| Whole answer, no grading (default) | 1419 ms | 2322 ms |
| Whole answer, with grading | 1770 ms | 2571 ms |

- **Grading did not clearly help.** It added one correct refusal and three incorrect
  ones, which is too few either way to separate from chance. It is off by default.
- **Tuning looked better than testing.** The grading step alone refused 12 of 12
  unanswerable tuning questions but only 5 of 10 here.
- Passing all three chunks looks better on these questions but not on the tuning
  questions (4/12 incorrect refusals against 3/12), so it was not adopted.
- Answers use a temperature of 0.3 and were generated once, so counts can shift
  slightly between runs.

### Answer correctness: draft, needs my review

Draft scores for the answers given without grading (the default), one answer per
question. Each score is listed next to its answer in
[`results/phase4-correctness.json`](results/phase4-correctness.json).

| Answerable questions | Count | Questions |
| --- | --- | --- |
| Correct | 19/30 | the rest |
| Partly correct | 4/30 | q03, q06, q07, q30 |
| Wrong | 4/30 | q11, q12, q19, q28 |
| Wrongly refused | 3/30 | q09, q18, q25 |

Of the 10 unanswerable questions, 7 were refused. The other three (q35, q39 and
q40) were answered when they should have been refused.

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
