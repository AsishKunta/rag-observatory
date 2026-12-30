"""Measure refusals and the latency that grading adds. Needs Ollama running.

    python eval/evaluate_refusals.py --output FILE
    python eval/evaluate_refusals.py --questions eval/tuning_questions.json --grades-only

Compares ways of deciding when to say "I don't know":
- no grading: the answering model gets all top 3 chunks and may decline by itself
- grading, filtered: refuse if no chunk is relevant, else answer from the relevant ones
- grading, all chunks: refuse if no chunk is relevant, else answer from all three
- score cutoff: refuse if the best embedding similarity is low; a cheap reference

A correct refusal is an unanswerable question that was refused. An incorrect
refusal is an answerable question that was refused; it is counted separately
when the right passage was not retrieved, because refusing is then reasonable.
Whether given answers are correct is not measured.

Ollama reuses prompts it has already seen, which makes repeat runs look several
times faster. Only trust latency from the first run after Ollama loads the model.
"""

import argparse
import json
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import evaluate as ev

from app.config.settings import settings
from app.services.grading_service import RELEVANCE_CUTOFF, GradingService
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService

# The best similarity cutoff on tuning_questions.json.
SIMILARITY_CUTOFF = 0.64
# The sentence the answering prompt tells the model to use, in part.
DECLINE_PHRASES = ("don't have enough information", "do not have enough information", "i don't know")


def declined(answer: str) -> bool:
    return any(phrase in answer.lower().replace("\u2019", "'") for phrase in DECLINE_PHRASES)


def summarize(rows: list[dict], key: str) -> dict:
    """Count refusals for one approach. ``key`` names a boolean field in rows."""
    unanswerable = [row for row in rows if not row["answerable"]]
    answerable = [row for row in rows if row["answerable"]]
    refused = [row for row in answerable if row[key]]
    return {
        "correct_refusals": sum(row[key] for row in unanswerable),
        "unanswerable": len(unanswerable),
        "incorrect_refusals": len(refused),
        "answerable": len(answerable),
        "incorrect_refusals_with_passage_retrieved": sum(row["passage_retrieved"] for row in refused),
    }


def timed(function, *args):
    started = time.perf_counter()
    result = function(*args)
    return result, (time.perf_counter() - started) * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=ev.EVAL_DIR / "questions.json")
    parser.add_argument("--corpus", type=Path, default=ev.EVAL_DIR / "corpus")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--grades-only", action="store_true", help="skip answer generation, for tuning")
    args = parser.parse_args()

    questions = ev.load_questions(args.questions)
    llm = LLMService()
    grader = GradingService(llm)
    if not llm.is_available():
        raise SystemExit("Ollama is not running.")

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        settings.upload_dir = Path(tmp)
        (Path(tmp) / "processed").symlink_to(args.corpus.resolve(), target_is_directory=True)
        service = RetrievalService()
        chunks = service._load_chunks()
        corpus = {p.name: ev.squash(ev.clean_text(p.read_text(encoding="utf-8"))) for p in args.corpus.glob("*.txt")}
        gold = ev.build_gold(questions, chunks, corpus)
        index_of = {(c["source"], ev.squash(c["content"])): i for i, c in enumerate(chunks)}

        # Warm up both models; not measured.
        service.search_semantic("warm-up question")
        grader.grade("warm-up question", [{"content": "warm-up passage"}])

        for question in questions:
            text = question["question"]
            found, search_ms = timed(service.search_semantic, text)
            matches = found["matches"]
            grades, grading_ms = timed(grader.grade, text, matches)
            if grades is None:
                raise SystemExit(f"{question['id']}: grading failed, so results would be misleading.")
            ranking = [index_of[(m["source"], ev.squash(m["content"]))] for m in matches]
            row = {
                "id": question["id"],
                "answerable": question["answerable"],
                "passage_retrieved": question["answerable"] and ev.recall_at_k(ranking, gold[question["id"]]) == 1,
                "grades": [round(grade, 4) for grade in grades],
                "search_ms": search_ms,
                "grading_ms": grading_ms,
                "grading_refused": max(grades) < RELEVANCE_CUTOFF,
                "score_cutoff_refused": max(service._semantic_scores(text, [chunks[i] for i in ranking])) < SIMILARITY_CUTOFF,
            }
            if not args.grades_only:
                everything = "\n\n".join(m["content"] for m in matches)
                kept = "\n\n".join(m["content"] for m, g in zip(matches, grades) if g >= RELEVANCE_CUTOFF)
                answer, row["ungraded_generation_ms"] = timed(llm.generate_answer, text, everything)
                graded_answer, row["graded_generation_ms"] = None, 0.0
                if kept == everything:
                    graded_answer, row["graded_generation_ms"] = answer, row["ungraded_generation_ms"]
                elif kept:
                    graded_answer, row["graded_generation_ms"] = timed(llm.generate_answer, text, kept)
                if answer is None or (kept and graded_answer is None):
                    raise SystemExit(f"{question['id']}: answer generation failed, so results would be misleading.")
                row["ungraded_answer"], row["graded_answer"] = answer, graded_answer
                row["model_declined"] = declined(answer)
                row["filtered_refused"] = row["grading_refused"] or declined(graded_answer)
                row["gated_refused"] = row["grading_refused"] or row["model_declined"]
            rows.append(row)

    approaches = {"score cutoff": "score_cutoff_refused", "grading step alone": "grading_refused"}
    if not args.grades_only:
        approaches = {"no grading (before)": "model_declined", **approaches,
                      "grading, filtered": "filtered_refused", "grading, all chunks": "gated_refused"}
    summary = {name: summarize(rows, key) for name, key in approaches.items()}
    grading = [row["grading_ms"] for row in rows]
    latency = {"grading_ms_median": statistics.median(grading), "grading_ms_p95": ev.percentile(grading, 0.95)}
    if not args.grades_only:
        totals = {
            "no_grading": [row["search_ms"] + row["ungraded_generation_ms"] for row in rows],
            "filtered": [row["search_ms"] + row["grading_ms"] + row["graded_generation_ms"] for row in rows],
            "all_chunks": [
                row["search_ms"] + row["grading_ms"] + (0 if row["grading_refused"] else row["ungraded_generation_ms"])
                for row in rows
            ],
        }
        for name, values in totals.items():
            latency[f"total_{name}_ms_median"] = statistics.median(values)
            latency[f"total_{name}_ms_p95"] = ev.percentile(values, 0.95)

    print(f"{'approach':<26}{'correct refusals':>18}{'incorrect refusals':>20}{'(passage was found)':>21}")
    for name, s in summary.items():
        correct = f"{s['correct_refusals']}/{s['unanswerable']}"
        incorrect = f"{s['incorrect_refusals']}/{s['answerable']}"
        print(f"{name:<26}{correct:>18}{incorrect:>20}{s['incorrect_refusals_with_passage_retrieved']:>21}")
    print()
    for name, value in latency.items():
        print(f"{name:<26}{value:>8.0f}")

    if args.grades_only:
        print()
        for row in rows:
            kind = "answerable" if row["answerable"] else "unanswerable"
            print(row["id"], kind, "passage retrieved" if row["passage_retrieved"] else "", row["grades"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": llm.model,
            "relevance_cutoff": RELEVANCE_CUTOFF,
            "similarity_cutoff": SIMILARITY_CUTOFF,
            "summary": summary,
            "latency": latency,
            "questions": rows,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
