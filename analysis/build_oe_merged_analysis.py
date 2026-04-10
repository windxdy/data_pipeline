#!/usr/bin/env python3

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Build a slim merged OE per-question analysis JSON.")
    parser.add_argument("--name", required=True, help="Top-level analysis name.")
    parser.add_argument("--description", required=True, help="Top-level analysis description.")
    parser.add_argument("--question-file", required=True, help="Path to OE.intent_dev.jsonl.")
    parser.add_argument("--generation-file", required=True, help="Path to OE_generation.json.")
    parser.add_argument("--evaluation-file", required=True, help="Path to results_progress/*_OE.json.")
    parser.add_argument("--output-file", required=True, help="Path to merged output JSON.")
    parser.add_argument(
        "--intent-overrides-csv",
        default="",
        help="Optional CSV with idx,id,old_intent_bucket,new_intent_bucket,note.",
    )
    return parser.parse_args()


def load_json(path_value):
    path = Path(path_value)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path_value):
    path = Path(path_value)
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_intent_overrides(path_value):
    if not path_value:
        return {}
    path = Path(path_value)
    overrides = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx_text = (row.get("idx") or "").strip()
            if idx_text:
                overrides[int(idx_text)] = row
    return overrides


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


def slim_chunk(rank, chunk):
    metadata = chunk.get("metadata", {})
    path_value = chunk.get("path")
    if not path_value:
        path_value = [part for part in [metadata.get("chapter"), metadata.get("section"), metadata.get("subsection")] if part]
    return {
        "rank": rank,
        "score": chunk.get("score"),
        "textbook": metadata.get("textbook"),
        "chapter": metadata.get("chapter"),
        "section": metadata.get("section"),
        "subsection": metadata.get("subsection"),
        "path": path_value,
        "content": chunk.get("content"),
    }


def main():
    args = parse_args()
    question_items = load_jsonl(args.question_file)
    generation_items = load_json(args.generation_file)
    evaluation_items = load_json(args.evaluation_file)
    intent_overrides = load_intent_overrides(args.intent_overrides_csv)

    question_by_id = {item["id"]: item for item in question_items}
    generation_by_idx = {item["reference_index"]: item for item in generation_items}
    eval_by_idx = {item["idx"]: item for item in evaluation_items}

    merged_items = []
    for idx in sorted(generation_by_idx):
        generation_item = generation_by_idx[idx]
        eval_item = eval_by_idx[idx]
        question_item = question_by_id[generation_item["id"]]
        override = intent_overrides.get(idx, {})
        intent_bucket = (override.get("new_intent_bucket") or generation_item.get("intent_bucket") or question_item.get("intent_bucket") or "").strip()
        retrieved_chunks = generation_item.get("retrieved_chunks", [])
        top1 = retrieved_chunks[0] if retrieved_chunks else {}
        top1_meta = top1.get("metadata", {})

        merged_items.append(
            {
                "idx": idx,
                "id": generation_item.get("id"),
                "question": generation_item.get("question") or question_item.get("Question") or question_item.get("question"),
                "topic": generation_item.get("topic"),
                "intent_bucket": intent_bucket,
                "recommended_retrieval_mode": generation_item.get("recommended_retrieval_mode") or question_item.get("recommended_retrieval_mode"),
                "retrieval": {
                    "top_k_count": len(retrieved_chunks),
                    "top1_summary": {
                        "score": top1.get("score"),
                        "textbook": top1_meta.get("textbook"),
                        "chapter": top1_meta.get("chapter"),
                        "section": top1_meta.get("section"),
                    },
                    "retrieved_chunks": [slim_chunk(rank, chunk) for rank, chunk in enumerate(retrieved_chunks, start=1)],
                },
                "generation": {
                    "raw_response": generation_item.get("raw_response"),
                },
                "ground_truth": {
                    "gold_rationale": eval_item.get("rationale") or generation_item.get("gold_rationale"),
                    "gold_answer": eval_item.get("answer") or generation_item.get("gold_answer"),
                },
                "evaluation": {
                    "rationale_score": eval_item.get("rationale_score"),
                    "answer_score": eval_item.get("answer_score"),
                    "official_ar_score": official_ar_score(eval_item.get("answer_score"), eval_item.get("rationale_score")),
                },
            }
        )

    payload = {
        "name": args.name,
        "description": args.description,
        "sources": {
            "question_file": args.question_file,
            "generation_file": args.generation_file,
            "evaluation_file": args.evaluation_file,
        },
        "item_count": len(merged_items),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "items": merged_items,
    }

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
