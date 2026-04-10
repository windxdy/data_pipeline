#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

RUN_NAME=""
LIMIT=0
SEED=42
SAVE_EVERY=1
PYTHON_BIN="${PYTHON_BIN:-python3}"
JUDGE_MODEL="${OPENAI_EVAL_MODEL:-claude-haiku-4-5}"
BASE_URL="${OPENAI_BASE_URL:-}"
API_KEY="${OPENAI_API_KEY:-}"

usage() {
  echo "Usage: $0 [--run-name NAME] [--limit N] [--seed N] [--save-every N] [--python PATH] [--judge-model MODEL] [--base-url URL] [--api-key KEY]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-name)
      RUN_NAME="$2"
      shift 2
      ;;
    --limit)
      LIMIT="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --save-every)
      SAVE_EVERY="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --judge-model)
      JUDGE_MODEL="$2"
      shift 2
      ;;
    --base-url)
      BASE_URL="$2"
      shift 2
      ;;
    --api-key)
      API_KEY="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$RUN_NAME" ]]; then
  RUN_NAME="biocdqa_pair_$(date +%Y%m%d_%H%M%S)"
fi

if [[ -z "$API_KEY" ]]; then
  echo "Missing OPENAI_API_KEY or --api-key." >&2
  exit 1
fi

if [[ -z "$BASE_URL" ]]; then
  echo "Missing OPENAI_BASE_URL or --base-url." >&2
  exit 1
fi

export OPENAI_API_KEY="$API_KEY"
export OPENAI_BASE_URL="$BASE_URL"
export OPENAI_EVAL_MODEL="$JUDGE_MODEL"

RUN_DIR="$REPO_ROOT/experiments/deepeval_oe_test/runs/$RUN_NAME"
STATUS_FILE="$RUN_DIR/job_status.txt"
RESUME_HINT_FILE="$RUN_DIR/resume_command.sh"
mkdir -p "$RUN_DIR"

write_status() {
  local state="$1"
  local step="$2"
  {
    printf 'state=%s\n' "$state"
    printf 'run_name=%s\n' "$RUN_NAME"
    printf 'updated_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'step=%s\n' "$step"
  } > "$STATUS_FILE"
}

CURRENT_STEP="initializing"
FINAL_STATE="running"
write_status "running" "$CURRENT_STEP"

{
  printf '#!/usr/bin/env bash\n'
  printf 'cd %q\n' "$REPO_ROOT"
  printf 'OPENAI_API_KEY=${OPENAI_API_KEY:?missing} OPENAI_BASE_URL=%q OPENAI_EVAL_MODEL=%q bash %q --run-name %q --limit %q --seed %q --save-every %q\n' \
    "$BASE_URL" \
    "$JUDGE_MODEL" \
    "$SCRIPT_DIR/run_biocdqa_pair.sh" \
    "$RUN_NAME" \
    "$LIMIT" \
    "$SEED" \
    "$SAVE_EVERY"
} > "$RESUME_HINT_FILE"
chmod +x "$RESUME_HINT_FILE"

finish() {
  local exit_code=$?
  if [[ "$FINAL_STATE" == "interrupted" ]]; then
    write_status "interrupted" "$CURRENT_STEP"
  elif [[ $exit_code -eq 0 && "$FINAL_STATE" == "completed" ]]; then
    write_status "completed" "$CURRENT_STEP"
  else
    write_status "failed" "$CURRENT_STEP"
  fi
}
trap finish EXIT

interrupt() {
  FINAL_STATE="interrupted"
  exit 130
}
trap interrupt INT TERM HUP

run_eval() {
  local source="$1"
  shift

  CURRENT_STEP="evaluating_${source}"
  write_status "running" "$CURRENT_STEP"
  printf '[%s] Starting %s\n' "$(date --iso-8601=seconds)" "$source"

  (
    cd "$REPO_ROOT"
    PYTHONPATH="$SCRIPT_DIR/vendor${PYTHONPATH:+:$PYTHONPATH}" \
      "$PYTHON_BIN" "$SCRIPT_DIR/run_deepeval_oe.py" \
      --sources "$source" \
      --limit "$LIMIT" \
      --seed "$SEED" \
      --judge-model "$JUDGE_MODEL" \
      --base-url "$BASE_URL" \
      --run-name "$RUN_NAME" \
      --resume \
      --save-every "$SAVE_EVERY" \
      "$@"
  )

  printf '[%s] Finished %s\n' "$(date --iso-8601=seconds)" "$source"
}

run_eval \
  linearrag \
  --linearrag-single-json \
  baseline/LinearRAG/results/0405_gpt4o/biocdqa/linearrag/latest/BioCDQA_generation.json

run_eval \
  analysis \
  --analysis-single-json \
  analysis_outputs/biocdqa/agentic/analysis.json

CURRENT_STEP="done"
FINAL_STATE="completed"
write_status "completed" "$CURRENT_STEP"
printf '[%s] All evaluations completed for run %s\n' "$(date --iso-8601=seconds)" "$RUN_NAME"
