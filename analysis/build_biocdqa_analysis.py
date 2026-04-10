#!/usr/bin/env python3

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Build BioCDQA analysis artifacts for one baseline.")
    parser.add_argument("--name", required=True, help="Analysis name.")
    parser.add_argument("--description", required=True, help="Analysis description.")
    parser.add_argument("--model-name", required=True, help="Model/baseline name inside the eval JSON.")
    parser.add_argument("--benchmark-file", required=True, help="Path to BioCDQA_122QA.json.")
    parser.add_argument("--retrieval-file", required=True, help="Path to BioCDQA_retrieval.json.")
    parser.add_argument("--generation-file", required=True, help="Path to BioCDQA_generation.json.")
    parser.add_argument("--evaluation-file", required=True, help="Path to biocdqa_eval_full_*.json.")
    parser.add_argument("--output-dir", required=True, help="Directory for generated analysis files.")
    parser.add_argument("--top-k-evidence", type=int, default=3, help="Number of retrieved chunks to keep per item.")
    return parser.parse_args()


def load_json(path_value):
    path = Path(path_value)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def mean(values):
    return sum(values) / len(values) if values else 0.0


def score_distribution(values):
    counts = Counter(values)
    return [{"score": score, "count": counts[score]} for score in sorted(counts)]


def slim_chunk(rank, chunk):
    metadata = chunk.get("metadata", {})
    return {
        "rank": rank,
        "score": chunk.get("score"),
        "pmid": metadata.get("pmid") or metadata.get("doc_id"),
        "doc_name": metadata.get("name"),
        "section_path": metadata.get("section_path"),
        "chunk_id": metadata.get("chunk_id") or chunk.get("hash_id"),
        "content": chunk.get("content"),
    }


def build_global_summary(model_eval):
    retrieval_items = model_eval["retrieval"]["items"]
    generation_items = model_eval["generation"]["items"]

    inference_counts = Counter(item.get("inference_type") or "Unknown" for item in generation_items)
    question_type_counts = Counter(item.get("question_type") or "Unknown" for item in generation_items)
    gold_doc_counts = Counter(item.get("gold_doc_count", 0) for item in retrieval_items)
    predicted_doc_counts = Counter(item.get("predicted_doc_count", 0) for item in retrieval_items)

    retrieval_precision = [item["precision"] for item in retrieval_items]
    retrieval_recall = [item["recall"] for item in retrieval_items]
    answer_scores = [item["answer_score"] for item in generation_items]

    return {
        "item_count": len(generation_items),
        "score_means": {
            "retrieval_precision": mean(retrieval_precision),
            "retrieval_recall": mean(retrieval_recall),
            "generation_answer_score": mean(answer_scores),
        },
        "score_distribution": {
            "retrieval_precision": score_distribution(retrieval_precision),
            "retrieval_recall": score_distribution(retrieval_recall),
            "generation_answer_score": score_distribution(answer_scores),
        },
        "inference_type_distribution": [
            {"inference_type": key, "count": value}
            for key, value in sorted(inference_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
        "question_type_distribution": [
            {"question_type": key, "count": value}
            for key, value in sorted(question_type_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
        "gold_doc_count_distribution": [
            {"gold_doc_count": key, "count": value}
            for key, value in sorted(gold_doc_counts.items())
        ],
        "predicted_doc_count_distribution": [
            {"predicted_doc_count": key, "count": value}
            for key, value in sorted(predicted_doc_counts.items())
        ],
    }


def main():
    args = parse_args()
    benchmark_items = load_json(args.benchmark_file)
    retrieval_items = load_json(args.retrieval_file)
    generation_items = load_json(args.generation_file)
    eval_payload = load_json(args.evaluation_file)

    model_eval = eval_payload[args.model_name]
    retrieval_eval_by_idx = {item["idx"]: item for item in model_eval["retrieval"]["items"]}
    generation_eval_by_idx = {item["idx"]: item for item in model_eval["generation"]["items"]}

    benchmark_by_id = {str(item["id"]): item for item in benchmark_items}
    retrieval_by_idx = {item["reference_index"]: item for item in retrieval_items}
    generation_by_idx = {item["reference_index"]: item for item in generation_items}

    merged_items = []
    for idx in sorted(generation_eval_by_idx):
        generation_eval = generation_eval_by_idx[idx]
        retrieval_eval = retrieval_eval_by_idx.get(idx)
        retrieval_item = retrieval_by_idx.get(idx)
        generation_item = generation_by_idx.get(idx)
        if retrieval_item is None or generation_item is None:
            continue

        benchmark_item = benchmark_by_id.get(str(generation_item.get("id")), {})
        retrieved_chunks = generation_item.get("retrieved_chunks", [])

        merged_items.append(
            {
                "idx": idx,
                "id": generation_item.get("id"),
                "question": generation_item.get("question"),
                "benchmark": {
                    "ideal_answer": benchmark_item.get("ideal_answer"),
                    "documents_pmid": benchmark_item.get("documents_pmid", []),
                    "documents_name": benchmark_item.get("documents_name", []),
                    "question_type": benchmark_item.get("question_type"),
                    "inference_type": benchmark_item.get("inference_type"),
                    "document_scope": benchmark_item.get("document_scope"),
                },
                "evidence": {
                    "top_k_count": len(retrieved_chunks),
                    "chunks": [
                        slim_chunk(rank, chunk)
                        for rank, chunk in enumerate(retrieved_chunks[: args.top_k_evidence], start=1)
                    ],
                },
                "generation": {
                    "pred_answer": generation_item.get("pred_answer"),
                    "raw_response": generation_item.get("raw_response"),
                },
                "evaluation": {
                    "retrieval_precision": retrieval_eval.get("precision") if retrieval_eval else None,
                    "retrieval_recall": retrieval_eval.get("recall") if retrieval_eval else None,
                    "gold_doc_count": retrieval_eval.get("gold_doc_count") if retrieval_eval else None,
                    "predicted_doc_count": retrieval_eval.get("predicted_doc_count") if retrieval_eval else None,
                    "hit_doc_count": retrieval_eval.get("hit_doc_count") if retrieval_eval else None,
                    "gold_pmids": retrieval_eval.get("gold_pmids") if retrieval_eval else [],
                    "predicted_pmids": retrieval_eval.get("predicted_pmids") if retrieval_eval else [],
                    "hit_pmids": retrieval_eval.get("hit_pmids") if retrieval_eval else [],
                    "answer_score": generation_eval.get("answer_score"),
                },
            }
        )

    payload = {
        "name": args.name,
        "description": args.description,
        "model_name": args.model_name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sources": {
            "benchmark_file": args.benchmark_file,
            "retrieval_file": args.retrieval_file,
            "generation_file": args.generation_file,
            "evaluation_file": args.evaluation_file,
        },
        "global_summary": build_global_summary(model_eval),
        "items": merged_items,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "biocdqa_global_summary.json").open("w", encoding="utf-8") as f:
        json.dump(payload["global_summary"], f, ensure_ascii=False, indent=2)

    with (output_dir / "biocdqa_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
