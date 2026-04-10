#!/usr/bin/env python3

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Build unlabeled OE analysis artifacts from generation and eval outputs.")
    parser.add_argument("--name", required=True, help="Analysis name.")
    parser.add_argument("--description", required=True, help="Analysis description.")
    parser.add_argument("--generation-file", required=True, help="Path to OE_generation.json.")
    parser.add_argument("--evaluation-file", required=True, help="Path to results_progress/*_OE.json.")
    parser.add_argument("--output-dir", required=True, help="Directory for generated analysis files.")
    parser.add_argument(
        "--top-k-evidence",
        type=int,
        default=3,
        help="Number of retrieved chunks to keep per item in the slim output.",
    )
    return parser.parse_args()


def load_json(path_value):
    path = Path(path_value)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def official_ar_score(answer_score, rationale_score):
    if answer_score == 1 and rationale_score == 1:
        return 1.0
    if answer_score == 1 and rationale_score == 0.5:
        return 0.5
    if answer_score == 1 and rationale_score == 0:
        return 0.0
    if answer_score == 0 and rationale_score == 1:
        return 0.5
    if answer_score == 0 and rationale_score == 0.5:
        return 0.25
    return 0.0


def mean(values):
    return sum(values) / len(values) if values else 0.0


def score_distribution(values):
    counts = Counter(values)
    return [
        {"score": score, "count": counts[score]}
        for score in sorted(counts)
    ]


def slim_chunk(rank, chunk):
    metadata = chunk.get("metadata", {})
    return {
        "rank": rank,
        "score": chunk.get("score"),
        "chunk_id": metadata.get("chunk_id") or chunk.get("hash_id"),
        "textbook": metadata.get("textbook"),
        "chapter": metadata.get("chapter"),
        "section": metadata.get("section"),
        "content": chunk.get("content"),
    }


def build_global_summary(items):
    topic_counts = Counter(item["topic"] or "Unknown" for item in items)
    intent_counts = Counter(item["intent_bucket"] or "Unknown" for item in items)

    answer_scores = [item["evaluation"]["answer_score"] for item in items]
    rationale_scores = [item["evaluation"]["rationale_score"] for item in items]
    ar_scores = [item["evaluation"]["official_ar_score"] for item in items]

    return {
        "item_count": len(items),
        "score_means": {
            "answer_score": mean(answer_scores),
            "rationale_score": mean(rationale_scores),
            "official_ar_score": mean(ar_scores),
        },
        "score_distribution": {
            "answer_score": score_distribution(answer_scores),
            "rationale_score": score_distribution(rationale_scores),
            "official_ar_score": score_distribution(ar_scores),
        },
        "topic_distribution": [
            {"topic": topic, "count": count}
            for topic, count in sorted(topic_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
        "intent_distribution": [
            {"intent_bucket": intent, "count": count}
            for intent, count in sorted(intent_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
    }


def main():
    args = parse_args()
    generation_items = load_json(args.generation_file)
    evaluation_items = load_json(args.evaluation_file)

    generation_by_idx = {item["reference_index"]: item for item in generation_items}
    evaluation_by_idx = {item["idx"]: item for item in evaluation_items}

    merged_items = []
    for idx in sorted(evaluation_by_idx):
        eval_item = evaluation_by_idx[idx]
        generation_item = generation_by_idx.get(idx)
        if generation_item is None:
            continue

        retrieved_chunks = generation_item.get("retrieved_chunks", [])
        answer_score = eval_item.get("answer_score", 0.0)
        rationale_score = eval_item.get("rationale_score", 0.0)

        merged_items.append(
            {
                "idx": idx,
                "id": generation_item.get("id"),
                "question": generation_item.get("question"),
                "topic": generation_item.get("topic"),
                "intent_bucket": generation_item.get("intent_bucket"),
                "recommended_retrieval_mode": generation_item.get("recommended_retrieval_mode"),
                "evidence": {
                    "top_k_count": len(retrieved_chunks),
                    "chunks": [
                        slim_chunk(rank, chunk)
                        for rank, chunk in enumerate(retrieved_chunks[: args.top_k_evidence], start=1)
                    ],
                },
                "generation": {
                    "pred_rationale": generation_item.get("pred_rationale"),
                    "pred_answer": generation_item.get("pred_answer"),
                    "raw_response": generation_item.get("raw_response"),
                },
                "ground_truth": {
                    "gold_rationale": generation_item.get("gold_rationale"),
                    "gold_answer": generation_item.get("gold_answer"),
                },
                "evaluation": {
                    "rationale_score": rationale_score,
                    "answer_score": answer_score,
                    "official_ar_score": official_ar_score(answer_score, rationale_score),
                },
            }
        )

    payload = {
        "name": args.name,
        "description": args.description,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sources": {
            "generation_file": args.generation_file,
            "evaluation_file": args.evaluation_file,
        },
        "global_summary": build_global_summary(merged_items),
        "items": merged_items,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    full_output = output_dir / "oe_unlabeled_analysis.json"
    summary_output = output_dir / "oe_unlabeled_global_summary.json"

    with full_output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with summary_output.open("w", encoding="utf-8") as f:
        json.dump(payload["global_summary"], f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
