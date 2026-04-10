import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()


DEFAULT_PROMPT_TEMPLATE = """You are an expert LLM evaluator that excels at evaluating a QUESTION and REFERENCES.
Consider the following criteria:
Sufficient Context: 1 IF the CONTEXT is sufficient to infer the answer to the question and 0
IF the CONTEXT cannot be used to infer the answer to the question
Assume the queries have timestamp {timestamp}.
First, output a list of step-by-step questions that would be used to arrive at a label for the
criteria. Make sure to include questions about assumptions implicit in the QUESTION.
Include questions about any mathematical calculations or arithmetic that would be required.
Next, answer each of the questions. Make sure to work step by step through any required
mathematical calculations or arithmetic. Finally, use these answers to evaluate the criteria.
Output the ### EXPLANATION (Text). Then, use the EXPLANATION to output the ###
EVALUATION (JSON)
EXAMPLE:
### QUESTION
In which year did the publisher of Roald Dahl's Guide to Railway Safety cease to exist?
### REFERENCES
Roald Dahl's Guide to Railway Safety was published in 1991 by the British Railways Board.
The British Railways Board had asked Roald Dahl to write the text of the booklet, and
Quentin Blake to illustrate it, to help young people enjoy using the railways safely. The
British Railways Board (BRB) was a nationalised industry in the United Kingdom that
operated from 1963 to 2001. Until 1997 it was responsible for most railway services in Great
Britain, trading under the brand name British Railways and, from 1965, British Rail. It
did not operate railways in Northern Ireland, where railways were the responsibility of the
Government of Northern Ireland.
### EXPLANATION
The context mentions that Roald Dahl's Guide to Railway Safety was published by the
British Railways Board. It also states that the British Railways Board operated from 1963 to
2001, meaning the year it ceased to exist was 2001. Therefore, the context does provide a
precise answer to the question.
### JSON
{{"Sufficient Context": 1}}
Remember the instructions: You are an expert LLM evaluator that excels at evaluating a
QUESTION and REFERENCES. Consider the following criteria:
Sufficient Context: 1 IF the CONTEXT is sufficient to infer the answer to the question and 0
IF the CONTEXT cannot be used to infer the answer to the question
Assume the queries have timestamp {timestamp}.
First, output a list of step-by-step questions that would be used to arrive at a label for the
criteria. Make sure to include questions about assumptions implicit in the QUESTION
Include questions about any mathematical calculations or arithmetic that would be required.
Next, answer each of the questions. Make sure to work step by step through any required
mathematical calculations or arithmetic. Finally, use these answers to evaluate the criteria.
Output the ### EXPLANATION (Text). Then, use the EXPLANATION to output the ###
EVALUATION (JSON)
### QUESTION
{question}
### REFERENCES
{context}
"""


def get_env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def get_env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


DEFAULT_MODEL = os.environ.get(
    "SUFFICIENT_CONTEXT_MODEL",
    os.environ.get("OPENAI_EVAL_MODEL", "gpt-4o-mini"),
)
DEFAULT_RETRIES = max(1, get_env_int("SUFFICIENT_CONTEXT_RETRIES", 6))
DEFAULT_TIMEOUT = max(5.0, get_env_float("SUFFICIENT_CONTEXT_TIMEOUT_SECONDS", 120.0))
DEFAULT_CONNECT_TIMEOUT = max(
    1.0, get_env_float("SUFFICIENT_CONTEXT_CONNECT_TIMEOUT_SECONDS", 20.0)
)
DEFAULT_RETRY_BASE = max(0.0, get_env_float("SUFFICIENT_CONTEXT_RETRY_BASE_SECONDS", 3.0))
DEFAULT_RETRY_MAX = max(
    DEFAULT_RETRY_BASE,
    get_env_float("SUFFICIENT_CONTEXT_RETRY_MAX_SECONDS", 30.0),
)
DEFAULT_RETRY_JITTER = max(
    0.0, get_env_float("SUFFICIENT_CONTEXT_RETRY_JITTER_SECONDS", 1.0)
)
DEFAULT_MIN_REQUEST_INTERVAL = max(
    0.0, get_env_float("SUFFICIENT_CONTEXT_MIN_REQUEST_INTERVAL_SECONDS", 0.0)
)


def normalize_base_url(base_url: str) -> str:
    if not base_url:
        return ""
    parsed = urlparse(base_url)
    path = parsed.path.rstrip("/")
    if not path:
        return base_url.rstrip("/") + "/v1"
    return base_url


def load_rows(input_path: Path) -> list[dict[str, Any]]:
    if input_path.suffix.lower() == ".jsonl":
        rows = []
        with input_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Failed to parse JSONL at line {line_no} in {input_path}"
                    ) from exc
        return rows

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
        return data["data"]
    raise ValueError(f"Unsupported input format: {input_path}")


def save_rows(output_path: Path, rows: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".jsonl":
        with output_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def build_context(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = []
        for idx, item in enumerate(value, start=1):
            if isinstance(item, str):
                text = item.strip()
            else:
                text = json.dumps(item, ensure_ascii=False)
            if text:
                parts.append(f"[{idx}] {text}")
        return "\n\n".join(parts)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value)


def first_present(row: dict[str, Any], candidates: list[str]) -> Any:
    for key in candidates:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def extract_label(text: str) -> int | None:
    json_match = re.search(r"\{[\s\S]*?\}", text)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            for key in ("Sufficient Context", "sufficient_context", "label"):
                if key in data:
                    value = data[key]
                    if str(value).strip() in {"0", "1"}:
                        return int(value)
        except json.JSONDecodeError:
            pass

    matches = re.findall(r"\b([01])\b", text)
    if matches:
        return int(matches[-1])
    return None


def extract_explanation(text: str) -> str:
    for marker in ("### EXPLANATION", "Explanation:"):
        if marker in text:
            explanation = text.split(marker, 1)[1]
            for next_marker in ("### EVALUATION", "### JSON", "Decision:"):
                if next_marker in explanation:
                    explanation = explanation.split(next_marker, 1)[0]
            return explanation.strip()
    return text.strip()


def call_with_retries(
    client: OpenAI,
    model: str,
    prompt: str,
    retries: int,
    min_request_interval: float,
    retry_base: float,
    retry_max: float,
    retry_jitter: float,
    last_request_at: list[float],
) -> str:
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            if min_request_interval > 0:
                now = time.monotonic()
                elapsed = now - last_request_at[0]
                if elapsed < min_request_interval:
                    time.sleep(min_request_interval - elapsed)

            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            last_request_at[0] = time.monotonic()
            if not response.choices:
                raise ValueError("Model returned no choices")
            content = response.choices[0].message.content
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Model returned empty content")
            return content.strip()
        except Exception as exc:
            last_error = exc
            last_request_at[0] = time.monotonic()
            if attempt == retries:
                break
            sleep_seconds = min(retry_base * (2 ** (attempt - 1)), retry_max)
            if retry_jitter > 0:
                sleep_seconds += random.uniform(0, retry_jitter)
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
    raise RuntimeError(f"Sufficient-context request failed after {retries} attempts: {last_error}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Sufficient Context evaluator prompt on question-context pairs."
    )
    parser.add_argument("--input", required=True, help="Input .json or .jsonl file.")
    parser.add_argument("--output", required=True, help="Output .json or .jsonl file.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Judge model name.")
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
        "--question-field",
        default="question",
        help="Preferred field name for the question text.",
    )
    parser.add_argument(
        "--context-field",
        default="context",
        help="Preferred field name for the retrieved context.",
    )
    parser.add_argument(
        "--timestamp-field",
        default="timestamp",
        help="Preferred field name for the query timestamp.",
    )
    parser.add_argument(
        "--default-timestamp",
        default="unknown",
        help="Used when the input row has no timestamp field.",
    )
    parser.add_argument("--max-items", type=int, default=0, help="Limit number of rows. 0 means all.")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing output file.")
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--connect-timeout", type=float, default=DEFAULT_CONNECT_TIMEOUT)
    parser.add_argument("--retry-base-delay", type=float, default=DEFAULT_RETRY_BASE)
    parser.add_argument("--retry-max-delay", type=float, default=DEFAULT_RETRY_MAX)
    parser.add_argument("--retry-jitter", type=float, default=DEFAULT_RETRY_JITTER)
    parser.add_argument("--min-request-interval", type=float, default=DEFAULT_MIN_REQUEST_INTERVAL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not args.api_key:
        raise ValueError("Missing API key. Set OPENAI_API_KEY or pass --api-key.")

    client_kwargs = {"api_key": args.api_key, "max_retries": 0}
    if args.base_url:
        client_kwargs["base_url"] = normalize_base_url(args.base_url)
    client_kwargs["http_client"] = httpx.Client(
        timeout=httpx.Timeout(args.timeout, connect=args.connect_timeout),
        trust_env=False,
    )
    client = OpenAI(**client_kwargs)

    rows = load_rows(input_path)
    if args.max_items > 0:
        rows = rows[: args.max_items]

    existing_rows: list[dict[str, Any]] = []
    completed = 0
    if args.resume and output_path.exists():
        existing_rows = load_rows(output_path)
        completed = len(existing_rows)

    results = list(existing_rows)
    last_request_at = [0.0]
    question_candidates = [args.question_field, "question", "Question", "query"]
    context_candidates = [
        args.context_field,
        "context",
        "contexts",
        "reference",
        "references",
        "Reference",
        "References",
        "retrieved_context",
        "docs",
    ]
    timestamp_candidates = [args.timestamp_field, "timestamp", "date", "query_time"]

    for idx, row in enumerate(tqdm(rows[completed:], initial=completed, total=len(rows), desc="Evaluating")):
        item_index = completed + idx
        question = first_present(row, question_candidates)
        context_value = first_present(row, context_candidates)
        timestamp = first_present(row, timestamp_candidates) or args.default_timestamp

        if not question:
            raise ValueError(f"Row {item_index} is missing a question field: {question_candidates}")
        context = build_context(context_value)
        prompt = DEFAULT_PROMPT_TEMPLATE.format(
            question=str(question).strip(),
            context=context,
            timestamp=str(timestamp).strip(),
        )
        raw_response = call_with_retries(
            client=client,
            model=args.model,
            prompt=prompt,
            retries=max(1, args.retries),
            min_request_interval=max(0.0, args.min_request_interval),
            retry_base=max(0.0, args.retry_base_delay),
            retry_max=max(max(0.0, args.retry_base_delay), args.retry_max_delay),
            retry_jitter=max(0.0, args.retry_jitter),
            last_request_at=last_request_at,
        )
        label = extract_label(raw_response)

        enriched = dict(row)
        enriched["sufficient_context"] = label
        enriched["sufficient_context_explanation"] = extract_explanation(raw_response)
        enriched["sufficient_context_model"] = args.model
        enriched["sufficient_context_raw_response"] = raw_response
        results.append(enriched)
        save_rows(output_path, results)


if __name__ == "__main__":
    main()
