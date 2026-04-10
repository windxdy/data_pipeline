import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build sufficient-context inputs from an analysis JSON list where "
            "question is the query and generated_evidence is the full context."
        )
    )
    parser.add_argument("--source", required=True, help="Path to the analysis.json file.")
    parser.add_argument("--prepared-output", default="", help="Prepared JSONL output path.")
    parser.add_argument("--eval-output", default="", help="Evaluator JSONL output path.")
    parser.add_argument("--max-items", type=int, default=0, help="Only process the first N rows. 0 means all.")
    parser.add_argument("--default-timestamp", default="unknown")
    parser.add_argument(
        "--model",
        default=os.environ.get("SUFFICIENT_CONTEXT_MODEL", os.environ.get("OPENAI_EVAL_MODEL", "gpt-4o-mini")),
    )
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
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
    prepared = parent / f"{base_name}.sufficient_context_generated_evidence.jsonl"
    evaluated = parent / f"{base_name}.sufficient_context_generated_evidence.eval.jsonl"
    return prepared, evaluated


def load_rows(source_path: Path) -> list[dict]:
    with source_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {source_path}")
    return data


def build_context(generated_evidence: list[str]) -> str:
    pieces = []
    for idx, item in enumerate(generated_evidence, start=1):
        text = (item or "").strip()
        if not text:
            continue
        pieces.append(f"[Evidence {idx}]\n{text}")
    return "\n\n".join(pieces)


def convert_rows(rows: list[dict], source_path: Path, default_timestamp: str) -> tuple[list[dict], int]:
    converted = []
    skipped_empty = 0
    for idx, row in enumerate(rows):
        question = (row.get("question") or "").strip()
        generated_evidence = row.get("generated_evidence") or []
        if not question:
            continue
        if not isinstance(generated_evidence, list) or len(generated_evidence) == 0:
            skipped_empty += 1
            continue
        context = build_context(generated_evidence)
        if not context:
            skipped_empty += 1
            continue
        converted.append(
            {
                "source_path": str(source_path),
                "source_row_index": idx,
                "id": row.get("id"),
                "question": question,
                "question_type": row.get("question_type"),
                "topic": row.get("question_type"),
                "inference_type": row.get("inference_type"),
                "context": context,
                "timestamp": default_timestamp,
                "generated_evidence_count": len(generated_evidence),
            }
        )
    return converted, skipped_empty


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_evaluator(prepared_output: Path, eval_output: Path, args: argparse.Namespace, repo_root: Path) -> int:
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

    rows = load_rows(source_path)
    if args.max_items > 0:
        rows = rows[: args.max_items]
    converted, skipped_empty = convert_rows(rows, source_path, args.default_timestamp)
    write_jsonl(prepared_output, converted)

    print(f"Prepared {len(converted)} rows -> {prepared_output}")
    print(f"Skipped {skipped_empty} rows with empty generated_evidence")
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
