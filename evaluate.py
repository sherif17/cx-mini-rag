"""Evaluate the pipeline on docs/questions.csv.

python evaluate.py                    full pipeline (needs Ollama)
python evaluate.py --retrieval-only   retrieval metrics only
"""
import argparse
import csv
import re
import time
from statistics import mean

from rag import REFUSAL, GenerationError, RAGPipeline
from rag.pipeline import DOCS_DIR

# Not covered by the docs: the only correct response is the refusal.
OUT_OF_SCOPE = [
    "What is the CEO's email address?",
    "Do you offer a student discount?",
    "How much does express delivery cost?",
    "Can I pay for my order in instalments?",
]


def load_questions(path=DOCS_DIR / "questions.csv") -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        # The brief names this column gold_doc; the supplied file uses answer_doc.
        row["gold"] = row.get("gold_doc") or row["answer_doc"]
        row["keywords"] = [k.strip() for k in (row.get("keywords") or "").split(",") if k.strip()]
    return rows


def keyword_recall(answer: str, keywords: list[str]) -> float:
    """Share of keywords in the answer, matched from a word start ("cancel" ~ "cancellation")."""
    found = [re.search(rf"(?<!\w){re.escape(k)}", answer, re.IGNORECASE) for k in keywords]
    return sum(map(bool, found)) / len(keywords)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    pipeline = RAGPipeline()
    questions = load_questions()

    print("RETRIEVAL")
    ranks = []
    for q in questions:
        hits = pipeline.retrieve(q["question"])
        docs = [h.chunk.doc for h in hits]
        ranks.append(docs.index(q["gold"]) + 1 if q["gold"] in docs else None)
        print(f"\nQ{q['qid']}: {q['question']}\n  gold: {q['gold']}  rank: {ranks[-1]}")
        for h in hits:
            print(f"  {h.score:.3f}  {h.chunk.doc}  {h.chunk.section}")
    print(f"\nHit@1: {mean(r == 1 for r in ranks):.0%}")
    print(f"Hit@{pipeline.k}: {mean(r is not None for r in ranks):.0%}")
    print(f"MRR:   {mean(1 / r if r else 0 for r in ranks):.2f}")
    if args.retrieval_only:
        return

    print("\nGENERATION")
    valid, cited, recalls, latencies = [], [], [], []
    for q in questions:
        start = time.perf_counter()
        try:
            result = pipeline.ask(q["question"])
        except GenerationError as exc:
            print(f"\nQ{q['qid']}: FAILED: {exc}")
            valid.append(False)
            cited.append(False)
            if q["keywords"]:
                recalls.append(0.0)
            continue
        latencies.append(time.perf_counter() - start)
        valid.append(True)
        cited.append(q["gold"] in result.citations)
        print(f"\nQ{q['qid']}: {result.answer}\n  citations: {result.citations}")
        if q["keywords"]:
            recalls.append(keyword_recall(result.answer, q["keywords"]))
            print(f"  keyword recall: {recalls[-1]:.0%}")

    refused = []
    for question in OUT_OF_SCOPE:
        try:
            reply = pipeline.ask(question).answer
        except GenerationError as exc:
            reply = f"FAILED: {exc}"
        refused.append(reply == REFUSAL)
        print(f"\nOut of scope: {question}\n  {reply}")

    print(f"\nValid JSON output:    {mean(valid):.0%}")
    print(f"Gold doc cited:       {mean(cited):.0%}")
    if recalls:
        print(f"Keyword recall:       {mean(recalls):.0%}")
    print(f"Out-of-scope refused: {mean(refused):.0%}")
    if latencies:
        print(f"Mean latency:         {mean(latencies):.1f}s")


if __name__ == "__main__":
    main()
