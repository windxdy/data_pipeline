import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build sufficient-context inputs from an analysis JSON file with "
            "items[*].retrieval.evidence_text_by_id and optionally run the evaluator."
        )
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to an analysis JSON file such as *_merged_analysis.json.",
    )
    parser.add_argument(
        "--prepared-output",
        default="",
        help="Where to write the converted sufficient-context input JSONL.",
    )
    parser.add_argument(
        "--eval-output",
        default="",
        help="Where to write the sufficient-context evaluator output JSONL.",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=0,
        help="Only process the first N eligible rows. 0 means all eligible rows.",
    )
    parser.add_argument(
        "--default-timestamp",
        default="unknown",
        help="Timestamp injected into the sufficient-context prompt.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("SUFFICIENT_CONTEXT_MODEL", os.environ.get("OPENAI_EVAL_MODEL", "gpt-4o-mini")),
        help="Model name forwarded to sufficient_context/evaluator.py.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", ""),
        help="OpenAI-compatible API key.",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", ""),
        help="OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing evaluator output file.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only generate the prepared JSONL and skip evaluation.",
    )
    parser.add_argument("--retries", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--connect-timeout", type=float, default=None)
    parser.add_argument("--retry-base-delay", type=float, default=None)
    parser.add_argument("--retry-max-delay", type=float, default=None)
    parser.add_argument("--retry-jitter", type=float, default=None)
    parser.add_argument("--min-request-interval", type=float, default=None)
    return parser.parse_args()


def default_output_paths(source_path: Path) -> tuple[Path, Path]:
    base_name = source_path.stem
    parent = source_path.parent
    prepared = parent / f"{base_name}.sufficient_context_evidence_all.jsonl"
    evaluated = parent / f"{base_name}.sufficient_context_evidence_all.eval.jsonl"
    return prepared, evaluated


def load_source_items(source_path: Path) -> list[dict]:
    with source_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError(f"Expected a JSON object with an 'items' list in {source_path}")
    return data["items"]


def build_context(evidence_text_by_id: dict[str, str]) -> str:
    pieces = []
    for idx, (evidence_id, text) in enumerate(evidence_text_by_id.items(), start=1):
        content = (text or "").strip()
        if not content:
            continue
        pieces.append(f"[Evidence {idx}: {evidence_id}]\n{content}")
    return "\n\n".join(pieces)


def convert_items(items: list[dict], source_path: Path, default_timestamp: str, max_items: int) -> tuple[list[dict], int]:
    converted = []
    skipped_empty = 0

    for idx, item in enumerate(items):
        question = (item.get("question") or "").strip()
        retrieval = item.get("retrieval") or {}
        evidence_text_by_id = retrieval.get("evidence_text_by_id") or {}

        if not question:
            continue
        if not isinstance(evidence_text_by_id, dict) or len(evidence_text_by_id) == 0:
            skipped_empty += 1
            continue

        context = build_context(evidence_text_by_id)
        if not context:
            skipped_empty += 1
            continue

        converted.append(
            {
                "source_path": str(source_path),
                "source_row_index": idx,
                "idx": item.get("idx"),
                "id": item.get("id"),
                "question": question,
                "topic": item.get("topic"),
                "intent_bucket": item.get("intent_bucket"),
                "context": context,
                "timestamp": default_timestamp,
                "evidence_count": len(evidence_text_by_id),
                "evidence_ids": list(evidence_text_by_id.keys()),
            }
        )

        if max_items > 0 and len(converted) >= max_items:
            break

    return converted, skipped_empty


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_evaluator(
    prepared_output: Path,
    eval_output: Path,
    args: argparse.Namespace,
    repo_root: Path,
) -> int:
    evaluator_path = repo_root / "sufficient_context" / "evaluator.py"
    python_path = repo_root / ".venv" / "bin" / "python"
    cmd = [
        str(python_path),
        str(evaluator_path),
        "--input",
        str(prepared_output),
        "--output",
        str(eval_output),
        "--model",
        args.model,
    ]

    if args.api_key:
        cmd.extend(["--api-key", args.api_key])
    if args.base_url:
        cmd.extend(["--base-url", args.base_url])
    if args.resume:
        cmd.append("--resume")

    optional_args = {
        "--max-items": args.max_items if args.max_items > 0 else None,
        "--retries": args.retries,
        "--timeout": args.timeout,
        "--connect-timeout": args.connect_timeout,
        "--retry-base-delay": args.retry_base_delay,
        "--retry-max-delay": args.retry_max_delay,
        "--retry-jitter": args.retry_jitter,
        "--min-request-interval": args.min_request_interval,
    }
    for flag, value in optional_args.items():
        if value is not None:
            cmd.extend([flag, str(value)])

    print("Running evaluator command:")
    print(" ".join(json.dumps(part) for part in cmd))
    completed = subprocess.run(cmd, cwd=repo_root)
    return completed.returncode


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    source_path = Path(args.source).resolve()

    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    default_prepared_output, default_eval_output = default_output_paths(source_path)
    prepared_output = Path(args.prepared_output).resolve() if args.prepared_output else default_prepared_output
    eval_output = Path(args.eval_output).resolve() if args.eval_output else default_eval_output

    items = load_source_items(source_path)
    converted, skipped_empty = convert_items(
        items=items,
        source_path=source_path,
        default_timestamp=args.default_timestamp,
        max_items=args.max_items,
    )
    write_jsonl(prepared_output, converted)

    print(f"Prepared {len(converted)} eligible rows -> {prepared_output}")
    print(f"Skipped {skipped_empty} rows with empty evidence_text_by_id")
    if converted:
        print("First prepared row preview:")
        print(json.dumps(converted[0], ensure_ascii=False)[:1500])

    if args.prepare_only:
        return 0

    if not args.api_key:
        raise ValueError("Missing API key. Set OPENAI_API_KEY or pass --api-key.")

    return run_evaluator(prepared_output, eval_output, args, repo_root)


if __name__ == "__main__":
    sys.exit(main())
