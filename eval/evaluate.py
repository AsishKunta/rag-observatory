"""Measure retrieval quality and latency on the evaluation questions.

    python eval/evaluate.py --check          # validate the question set only
    python eval/evaluate.py --output FILE    # measure and save the results

Definitions
- A chunk is relevant if it contains enough of an evidence passage's characters.
  Results are reported for at least 50% and at least 90%. The lower bar allows for
  passages that straddle two chunks; the higher one asks for nearly all the text.
  Where no single chunk reaches the bar, the item counts as not found.
- recall@3: share of a question's evidence items found in the top 3 chunks.
  Most questions have one item; listed alternatives for an item count equally.
- MRR@10: 1 / rank of the first relevant chunk, or 0 if none is in the top 10.
- Both are averaged over answerable questions only. Unanswerable questions
  have no correct passage; they are used for latency here and refusals later.
- Latency: one retrieval call, including embedding the question, with chunk
  embeddings already cached and the model warmed up. It excludes answer generation.
"""

import argparse
import json
import math
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "backend"))

from app.config.settings import settings  # noqa: E402
from app.services.retrieval_service import RetrievalService, clean_text  # noqa: E402

METHODS = ["semantic", "hybrid", "bm25", "rrf"]
RECALL_K = 3
MRR_K = 10
MIN_COVERAGE = 0.5
COVERAGES = [MIN_COVERAGE, 0.9]


def squash(text: str) -> str:
    return " ".join(text.split())


def load_questions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def locate_chunks(chunks: list[dict], corpus: dict[str, str]) -> list[tuple[str, int, int]]:
    """Return (source, start, end) of each chunk within its squashed document."""
    spans, position, source = [], 0, None
    for chunk in chunks:
        if chunk["source"] != source:
            source, position = chunk["source"], 0
        text = squash(chunk["content"])
        start = corpus[source].index(text, position)
        spans.append((source, start, start + len(text)))
        position = start + 1  # chunks overlap, but always start later than the last
    return spans


def relevant_chunks(item: list[dict], spans: list[tuple[str, int, int]], corpus: dict[str, str],
                    coverage: float = MIN_COVERAGE) -> set[int]:
    """Return indexes of chunks covering enough of any alternative passage."""
    relevant = set()
    for evidence in item:
        passage = squash(evidence["passage"])
        text = corpus.get(evidence["source"], "")
        if text.count(passage) != 1:
            raise ValueError(f"passage found {text.count(passage)} times in {evidence['source']}: {passage[:80]!r}")
        start = text.index(passage)
        for index, (source, chunk_start, chunk_end) in enumerate(spans):
            overlap = min(start + len(passage), chunk_end) - max(start, chunk_start)
            if source == evidence["source"] and overlap >= coverage * len(passage):
                relevant.add(index)
    return relevant


def recall_at_k(ranking: list[int], items: list[set[int]], k: int = RECALL_K) -> float:
    top = set(ranking[:k])
    return sum(bool(top & item) for item in items) / len(items)


def reciprocal_rank(ranking: list[int], items: list[set[int]], k: int = MRR_K) -> float:
    relevant = set().union(*items)
    return next((1 / rank for rank, index in enumerate(ranking[:k], start=1) if index in relevant), 0.0)


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def build_gold(questions: list[dict], chunks: list[dict], corpus: dict[str, str],
               coverage: float = MIN_COVERAGE) -> dict[str, list[set[int]]]:
    """Map each question to its relevant chunks, validating the set on the way.

    Every evidence item must be covered at the standard bar. Above it, an item
    may have no chunk at all if chunking split its passage.
    """
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("question ids must be unique")
    spans = locate_chunks(chunks, corpus)
    gold = {}
    for question in questions:
        if question["answerable"] != bool(question["evidence"]):
            raise ValueError(f"{question['id']}: only answerable questions must have evidence")
        gold[question["id"]] = [relevant_chunks(item, spans, corpus, coverage) for item in question["evidence"]]
        if coverage <= MIN_COVERAGE and not all(gold[question["id"]]):
            raise ValueError(f"{question['id']}: no chunk covers one of its passages")
    return gold


def evaluate(service: RetrievalService, questions: list[dict], golds: dict[float, dict], chunks: list[dict],
             methods: list[str], repeats: int) -> dict:
    """Run every method on every question and return summaries and per-question rows.

    ``golds`` maps each coverage bar to its relevant chunks. One ranking is
    scored at every bar, so differences come only from the bar.
    """
    # A chunk's text can repeat across documents, so key on both.
    index_of = {(c["source"], c["content"]): i for i, c in enumerate(chunks)}
    cache = service.embedding_service._cache
    rows = {method: [] for method in methods}
    latencies = {method: [] for method in methods}

    for method in methods:  # warm up model and imports; not measured
        service.rank_chunks("warm-up question", method=method)

    for question in questions:
        # The first encoding of a new input length can be slower on a GPU. Do it
        # once untimed, or whichever method runs first would be charged for it.
        cache.pop(question["question"], None)
        service.embedding_service.embed([question["question"]])
        for repeat in range(repeats):
            # Alternate the order so neither method always runs first.
            for method in methods if repeat % 2 == 0 else reversed(methods):
                cache.pop(question["question"], None)  # a real question is not cached
                started = time.perf_counter()
                ranked = service.rank_chunks(question["question"], method=method)
                latencies[method].append((time.perf_counter() - started) * 1000)
                if repeat:
                    continue
                ranking = [index_of[(c["source"], c["content"])] for c in ranked[:MRR_K]]
                row = {"id": question["id"], "top_score": round(ranked[0]["score"], 4)}
                if question["answerable"]:
                    row["scores"] = {
                        str(coverage): {
                            "recall_at_3": recall_at_k(ranking, gold[question["id"]]),
                            "reciprocal_rank": reciprocal_rank(ranking, gold[question["id"]]),
                        }
                        for coverage, gold in golds.items()
                    }
                rows[method].append(row)

    results = {}
    for method in methods:
        scored = [row["scores"] for row in rows[method] if "scores" in row]
        results[method] = {
            "by_coverage": {
                str(coverage): {
                    "recall_at_3": statistics.mean(scores[str(coverage)]["recall_at_3"] for scores in scored),
                    "mrr_at_10": statistics.mean(scores[str(coverage)]["reciprocal_rank"] for scores in scored),
                }
                for coverage in golds
            },
            "latency_ms_median": statistics.median(latencies[method]),
            "latency_ms_p95": percentile(latencies[method], 0.95),
            "latency_samples": len(latencies[method]),
            "questions": rows[method],
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.json")
    parser.add_argument("--corpus", type=Path, default=EVAL_DIR / "corpus")
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true", help="validate the questions without measuring")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    with tempfile.TemporaryDirectory() as tmp:
        # Use the app's own loading and chunking, pointed at the corpus.
        settings.upload_dir = Path(tmp)
        (Path(tmp) / "processed").symlink_to(args.corpus.resolve(), target_is_directory=True)

        if args.check:
            service = RetrievalService.__new__(RetrievalService)  # no model needed
        else:
            service = RetrievalService()
        chunks = service._load_chunks()
        corpus = {p.name: squash(clean_text(p.read_text(encoding="utf-8"))) for p in args.corpus.glob("*.txt")}
        golds = {coverage: build_gold(questions, chunks, corpus, coverage) for coverage in COVERAGES}
        split = {str(c): [i for i, items in gold.items() if not all(items)] for c, gold in golds.items()}
        answerable = sum(q["answerable"] for q in questions)
        print(f"{len(questions)} questions ({answerable} answerable, {len(questions) - answerable} not), "
              f"{len(corpus)} documents, {len(chunks)} chunks")
        if args.check:
            print("All passages were found and are covered by at least one chunk.")
            print(f"Questions with a passage that no single chunk holds, by coverage: {split}")
            return

        started = time.perf_counter()
        service.embedding_service.embed([chunk["content"] for chunk in chunks])
        index_seconds = time.perf_counter() - started
        results = evaluate(service, questions, golds, chunks, args.methods, args.repeats)

    print(f"Embedding all chunks took {index_seconds:.1f} s (not included in latency)\n")
    print(f"{'method':<12}{'coverage':>10}{'recall@3':>10}{'MRR@10':>10}{'median ms':>12}{'p95 ms':>10}")
    for method, r in results.items():
        for coverage, quality in r["by_coverage"].items():
            print(f"{method:<12}{coverage:>10}{quality['recall_at_3']:>10.3f}{quality['mrr_at_10']:>10.3f}"
                  f"{r['latency_ms_median']:>12.1f}{r['latency_ms_p95']:>10.1f}")
    print(f"\nQuestions with a passage that no single chunk holds, by coverage: {split}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "platform": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
            "chunks": len(chunks),
            "repeats": args.repeats,
            "index_seconds": round(index_seconds, 2),
            "questions_with_split_passages": split,
            "results": results,
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
