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

RUN_DIR="$REPO_ROOT/experiments/deepeval_oe_test/runs/$RUN_NAME"
LOG_FILE="$RUN_DIR/batch_runner.log"
PID_FILE="$RUN_DIR/job.pid"
LAUNCH_INFO_FILE="$RUN_DIR/launch_info.txt"
mkdir -p "$RUN_DIR"

if [[ -f "$PID_FILE" ]]; then
  existing_pid=$(cat "$PID_FILE" || true)
  if [[ -n "${existing_pid:-}" ]] && kill -0 "$existing_pid" 2>/dev/null; then
    echo "Run $RUN_NAME is already active with PID $existing_pid" >&2
    echo "Log: $LOG_FILE" >&2
    exit 1
  fi
fi

launcher_cmd=(
  bash
  "$SCRIPT_DIR/run_biocdqa_pair.sh"
  --run-name "$RUN_NAME"
  --limit "$LIMIT"
  --seed "$SEED"
  --save-every "$SAVE_EVERY"
  --python "$PYTHON_BIN"
  --judge-model "$JUDGE_MODEL"
  --base-url "$BASE_URL"
)

if command -v setsid >/dev/null 2>&1; then
  OPENAI_API_KEY="$API_KEY" \
  OPENAI_BASE_URL="$BASE_URL" \
  OPENAI_EVAL_MODEL="$JUDGE_MODEL" \
  nohup setsid "${launcher_cmd[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
  DETACH_MODE="nohup+setsid"
else
  OPENAI_API_KEY="$API_KEY" \
  OPENAI_BASE_URL="$BASE_URL" \
  OPENAI_EVAL_MODEL="$JUDGE_MODEL" \
  nohup "${launcher_cmd[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
  DETACH_MODE="nohup"
fi

PID=$!
printf '%s\n' "$PID" > "$PID_FILE"

{
  printf 'run_name=%s\n' "$RUN_NAME"
  printf 'pid=%s\n' "$PID"
  printf 'log_file=%s\n' "$LOG_FILE"
  printf 'started_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'judge_model=%s\n' "$JUDGE_MODEL"
  printf 'base_url=%s\n' "$BASE_URL"
  printf 'limit=%s\n' "$LIMIT"
  printf 'save_every=%s\n' "$SAVE_EVERY"
  printf 'detach_mode=%s\n' "$DETACH_MODE"
} > "$LAUNCH_INFO_FILE"

echo "Launched run: $RUN_NAME"
echo "PID: $PID"
echo "Log: $LOG_FILE"
echo "Status: $RUN_DIR/job_status.txt"
