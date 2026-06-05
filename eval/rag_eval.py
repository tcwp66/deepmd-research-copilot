from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rag_service import flatten_sources, retrieve


def load_questions(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def lexical_rerank(question: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    query_terms = {term.lower() for term in question.replace("/", " ").replace("-", " ").split() if len(term) > 2}

    def score(source: dict[str, Any]) -> tuple[int, float]:
        text = (source.get("text") or "").lower()
        overlap = sum(1 for term in query_terms if term in text)
        distance = source.get("distance")
        return overlap, -(distance if isinstance(distance, float) else 999.0)

    return sorted(sources, key=score, reverse=True)


def hit_at_k(sources: list[dict[str, Any]], expected_terms: list[str], k: int) -> bool:
    text = "\n".join(source.get("text") or "" for source in sources[:k]).lower()
    return any(term.lower() in text for term in expected_terms)


def evaluate(questions: list[dict[str, Any]], top_k: int, mode: str) -> list[dict[str, Any]]:
    rows = []
    for item in questions:
        category = item.get("category") if mode == "category" else None
        results = retrieve(item["question"], top_k=top_k, category=category)
        sources = flatten_sources(results)
        if mode == "rerank":
            sources = lexical_rerank(item["question"], sources)

        expected_terms = item.get("expected_terms", [])
        rows.append(
            {
                "id": item["id"],
                "category": item.get("category", ""),
                "mode": mode,
                "question": item["question"],
                "hit_at_1": hit_at_k(sources, expected_terms, 1),
                "hit_at_3": hit_at_k(sources, expected_terms, 3),
                "hit_at_5": hit_at_k(sources, expected_terms, min(5, top_k)),
                "top_source": sources[0].get("source_path", "") if sources else "",
                "top_topic": sources[0].get("topic", "") if sources else "",
                "top_distance": sources[0].get("distance", "") if sources else "",
            }
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    total = max(len(rows), 1)
    return {
        "hit_at_1": sum(bool(row["hit_at_1"]) for row in rows) / total,
        "hit_at_3": sum(bool(row["hit_at_3"]) for row in rows) / total,
        "hit_at_5": sum(bool(row["hit_at_5"]) for row in rows) / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality for DeepMD Research Copilot.")
    parser.add_argument("--questions", default="eval/rag_questions.jsonl")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--mode", choices=["naive", "category", "rerank"], default="naive")
    parser.add_argument("--out", default="eval/rag_eval_results.csv")
    args = parser.parse_args()

    questions = load_questions(Path(args.questions))
    rows = evaluate(questions, top_k=args.top_k, mode=args.mode)
    summary = summarize(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({"mode": args.mode, "questions": len(rows), **summary}, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
