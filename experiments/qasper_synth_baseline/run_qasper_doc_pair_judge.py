#!/usr/bin/env python3
import argparse
from dataclasses import asdict
from pathlib import Path

import context_builder as qasper_context_builder
import doc_pair_judge as qasper_doc_pair_judge
import run_qasper_paragraph_synth as runner
from deepeval.models import OpenAIEmbeddingModel


SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose which QASPER document pairs are worth bridging before paragraph-level cross-doc candidate construction."
    )
    parser.add_argument(
        "--nested-jsonl",
        type=Path,
        default=runner.REPO_ROOT / "qasper" / "qasper_all.nested.jsonl",
    )
    parser.add_argument("--split", default="dev")
    parser.add_argument("--max-docs", type=int, default=3)
    parser.add_argument("--doc-id", action="append", default=None)
    parser.add_argument("--min-paragraph-chars", type=int, default=120)
    parser.add_argument("--top-k-related-docs", type=int, default=4)
    parser.add_argument("--doc-pair-judge-threshold", type=float, default=0.68)
    parser.add_argument("--max-kept-related-docs", type=int, default=2)
    parser.add_argument(
        "--judge-model",
        default=None,
        help="LLM used for doc-pair judging. Defaults to OPENAI_EVAL_MODEL.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="OpenAI-compatible API key override.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL override.",
    )
    parser.add_argument(
        "--embedding-model",
        default="text-embedding-3-small",
    )
    parser.add_argument(
        "--local-embedding-model-path",
        type=Path,
        default=None,
    )
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> int:
    runner.load_env()
    args = parse_args()

    judge_model_name = args.judge_model or runner.os.getenv("OPENAI_EVAL_MODEL")
    api_key = args.api_key or runner.os.getenv("OPENAI_API_KEY")
    base_url = runner.normalize_base_url(
        args.base_url or runner.os.getenv("OPENAI_BASE_URL")
    )
    if not judge_model_name:
        raise SystemExit("No judge model found.")
    if not api_key:
        raise SystemExit("No API key found.")

    run_dir = runner.build_run_dir(SCRIPT_DIR, args.run_name)

    if args.local_embedding_model_path is not None:
        embedding_model = runner.LocalSentenceTransformerEmbeddingModel(
            args.local_embedding_model_path
        )
    else:
        embedding_model = OpenAIEmbeddingModel(
            model=args.embedding_model,
            api_key=api_key,
            base_url=base_url,
            max_retries=0,
            http_client=runner.create_sync_http_client(),
        )

    critic_model = runner.OpenAICompatibleJudge(
        model=judge_model_name,
        api_key=api_key,
        base_url=base_url,
    )
    pair_judge = qasper_doc_pair_judge.DocPairJudge(
        critic_model=critic_model,
        keep_threshold=args.doc_pair_judge_threshold,
    )

    paragraphs, chunks_by_doc = qasper_context_builder.load_qasper_paragraphs(
        nested_jsonl_path=args.nested_jsonl,
        split=args.split,
        min_paragraph_chars=args.min_paragraph_chars,
        max_docs=args.max_docs,
        doc_ids=set(args.doc_id) if args.doc_id else None,
    )
    if not paragraphs:
        raise SystemExit("No eligible paragraphs found for the selected split.")

    filtered_chunks_by_doc = {
        doc_id: qasper_context_builder.coarse_filter_paragraphs(chunks)
        for doc_id, chunks in chunks_by_doc.items()
    }
    doc_profiles = qasper_context_builder.build_doc_profiles(filtered_chunks_by_doc)
    similar_doc_groups = qasper_context_builder.group_similar_docs(
        profiles=doc_profiles,
        embedder=embedding_model,
        top_k_related_docs=args.top_k_related_docs,
    )

    judged_doc_pairs = []
    kept_related_docs = {}
    for doc_id in sorted(filtered_chunks_by_doc):
        anchor_profile = doc_profiles[doc_id]
        kept_pairs = []
        for candidate_doc_id in similar_doc_groups.get(doc_id, []):
            judged = pair_judge.judge_pair(
                anchor_profile,
                doc_profiles[candidate_doc_id],
            )
            judged_doc_pairs.append(judged)
            if judged.should_keep:
                kept_pairs.append(judged)
        kept_pairs.sort(key=lambda pair: pair.overall_score, reverse=True)
        kept_related_docs[doc_id] = [
            pair.candidate_doc_id
            for pair in kept_pairs[: max(0, args.max_kept_related_docs)]
        ]

    runner.write_jsonl(
        run_dir / "doc_profiles.jsonl",
        (asdict(profile) for profile in doc_profiles.values()),
    )
    runner.write_jsonl(
        run_dir / "judged_doc_pairs.jsonl",
        (asdict(pair) for pair in judged_doc_pairs),
    )
    runner.write_json(
        run_dir / "filtered_related_docs.json",
        kept_related_docs,
    )
    runner.write_json(
        run_dir / "summary.json",
        {
            "split": args.split,
            "max_docs": args.max_docs,
            "doc_ids": args.doc_id,
            "processed_docs": len(chunks_by_doc),
            "paragraph_count": len(paragraphs),
            "doc_profile_count": len(doc_profiles),
            "judged_doc_pair_count": len(judged_doc_pairs),
            "kept_doc_pair_count": sum(
                1 for pair in judged_doc_pairs if pair.should_keep
            ),
            "top_k_related_docs": args.top_k_related_docs,
            "max_kept_related_docs": args.max_kept_related_docs,
            "doc_pair_judge_threshold": args.doc_pair_judge_threshold,
            "judge_model": judge_model_name,
            "embedding_model": (
                str(args.local_embedding_model_path)
                if args.local_embedding_model_path is not None
                else args.embedding_model
            ),
            "base_url": base_url,
        },
    )
    print(f"Saved doc pair diagnostics to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
