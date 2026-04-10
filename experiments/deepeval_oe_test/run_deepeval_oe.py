#!/usr/bin/env python3
import argparse
import asyncio
import json
import os
import random
import re
import time
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
VENDOR_DIR = SCRIPT_DIR / "vendor"
if VENDOR_DIR.exists():
    sys.path.insert(0, str(VENDOR_DIR))

from dotenv import load_dotenv

from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from openai import AsyncOpenAI, OpenAI


ANSWER_SPLIT_RE = re.compile(r"ANSWER\s*:\s*", re.IGNORECASE)
JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", re.DOTALL)


@dataclass
class EvalRecord:
    case_id: str
    question: str
    actual_output: str
    expected_output: str
    retrieval_context: List[str]
    metadata: Dict


def normalize_base_url(base_url: Optional[str]) -> Optional[str]:
    if not base_url:
        return None
    base_url = base_url.strip().rstrip("/")
    if not base_url:
        return None
    if base_url.endswith("/v1"):
        return base_url
    if "/" not in base_url.replace("https://", "").replace("http://", "", 1):
        return base_url + "/v1"
    return base_url


def load_env() -> None:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(SCRIPT_DIR / ".env", override=True)


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def extract_answer(text: Optional[str]) -> str:
    if not text:
        return ""
    parts = ANSWER_SPLIT_RE.split(text)
    if len(parts) > 1:
        return parts[-1].strip()
    return text.strip()


def normalize_text_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [normalize_text_value(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def _extract_json_candidate(text: str) -> str:
    stripped = text.strip()
    match = JSON_BLOCK_RE.search(stripped)
    if match:
        return match.group(1).strip()

    first_obj = stripped.find("{")
    last_obj = stripped.rfind("}")
    if first_obj != -1 and last_obj != -1 and last_obj > first_obj:
        return stripped[first_obj : last_obj + 1]

    first_arr = stripped.find("[")
    last_arr = stripped.rfind("]")
    if first_arr != -1 and last_arr != -1 and last_arr > first_arr:
        return stripped[first_arr : last_arr + 1]

    return stripped


def _repair_json_string(text: str) -> str:
    # Escape stray backslashes that are not part of legal JSON escapes.
    return re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", text)


def robust_json_loads(text: str):
    candidate = _extract_json_candidate(text)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        repaired = _repair_json_string(candidate)
        return json.loads(repaired)


def build_benchmark_rows(benchmark_path: Path) -> List[Dict[str, str]]:
    return list(read_jsonl(benchmark_path))


def build_benchmark_map(benchmark_rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    benchmark = {}
    for row in benchmark_rows:
        benchmark[row["Question"]] = {
            "gold_answer": row.get("Answer", "").strip(),
            "gold_rationale": row.get("Rationale", "").strip(),
            "topic_l1": row.get("Level-1 Topic"),
            "topic_l2": row.get("Level-2 Topic"),
        }
    return benchmark


def benchmark_row_by_index(
    benchmark_rows: List[Dict[str, str]],
    index: Optional[int],
) -> Dict[str, str]:
    if index is None:
        return {}
    if 0 <= index < len(benchmark_rows):
        row = benchmark_rows[index]
        return {
            "question": row["Question"],
            "gold_answer": row.get("Answer", "").strip(),
            "gold_rationale": row.get("Rationale", "").strip(),
            "topic_l1": row.get("Level-1 Topic"),
            "topic_l2": row.get("Level-2 Topic"),
        }
    return {}


def build_linearrag_records(
    retrieval_path: Path,
    generation_path: Path,
    benchmark_map: Dict[str, Dict[str, str]],
    benchmark_rows: List[Dict[str, str]],
) -> List[EvalRecord]:
    retrieval_rows = read_json(retrieval_path)
    generation_rows = read_json(generation_path)
    generation_by_id = {row["id"]: row for row in generation_rows}
    records: List[EvalRecord] = []
    for row in retrieval_rows:
        benchmark_row = benchmark_row_by_index(
            benchmark_rows, row.get("reference_index")
        ) or benchmark_map.get(row["question"], {})
        generation_row = generation_by_id.get(row["id"], {})
        pred_answer = (
            generation_row.get("pred_answer")
            or extract_answer(generation_row.get("prediction"))
            or extract_answer(generation_row.get("raw_response"))
        )
        gold_answer = normalize_text_value(
            row.get("gold_answer")
            or benchmark_row.get("gold_answer")
            or ""
        )
        retrieval_context = [
            normalize_text_value(chunk.get("content"))
            for chunk in row.get("retrieved_chunks", [])
            if chunk.get("content")
        ]
        records.append(
            EvalRecord(
                case_id=row.get("id") or f"linearrag-{len(records)}",
                question=normalize_text_value(
                    benchmark_row.get("question") or row["question"]
                ),
                actual_output=normalize_text_value(pred_answer),
                expected_output=gold_answer,
                retrieval_context=retrieval_context,
                metadata={
                    "source_type": "linearrag_generation",
                    "prediction": generation_row.get("prediction"),
                    "raw_response": generation_row.get("raw_response"),
                    "reference_index": row.get("reference_index"),
                    "topic": row.get("topic"),
                    "question_type": row.get("question_type"),
                    "evidence_ids": [
                        chunk.get("hash_id")
                        for chunk in row.get("retrieved_chunks", [])
                        if chunk.get("hash_id")
                    ],
                },
            )
        )
    return records


def build_linearrag_records_from_single_json(
    generation_path: Path,
    benchmark_map: Optional[Dict[str, Dict[str, str]]] = None,
    benchmark_rows: Optional[List[Dict[str, str]]] = None,
) -> List[EvalRecord]:
    generation_rows = read_json(generation_path)
    benchmark_map = benchmark_map or {}
    benchmark_rows = benchmark_rows or []
    records: List[EvalRecord] = []
    for row in generation_rows:
        benchmark_row = benchmark_row_by_index(
            benchmark_rows, row.get("reference_index")
        ) or benchmark_map.get(row.get("question", ""), {})
        pred_answer = (
            row.get("pred_answer")
            or extract_answer(row.get("prediction"))
            or extract_answer(row.get("raw_response"))
        )
        gold_answer = normalize_text_value(
            row.get("gold_answer")
            or benchmark_row.get("gold_answer")
            or ""
        )
        retrieval_context = [
            normalize_text_value(chunk.get("content"))
            for chunk in row.get("retrieved_chunks", [])
            if chunk.get("content")
        ]
        records.append(
            EvalRecord(
                case_id=row.get("id") or f"linearrag-{len(records)}",
                question=normalize_text_value(
                    row.get("question") or benchmark_row.get("question") or ""
                ),
                actual_output=normalize_text_value(pred_answer),
                expected_output=gold_answer,
                retrieval_context=retrieval_context,
                metadata={
                    "source_type": "linearrag_generation_single_json",
                    "prediction": row.get("prediction"),
                    "raw_response": row.get("raw_response"),
                    "reference_index": row.get("reference_index"),
                    "source_index": row.get("source_index"),
                    "topic": row.get("topic"),
                    "question_type": row.get("question_type"),
                    "intent_bucket": row.get("intent_bucket"),
                    "recommended_retrieval_mode": row.get(
                        "recommended_retrieval_mode"
                    ),
                    "evidence_ids": [
                        chunk.get("hash_id")
                        for chunk in row.get("retrieved_chunks", [])
                        if chunk.get("hash_id")
                    ],
                },
            )
        )
    return records


def build_analysis_records(
    analysis_path: Path,
    benchmark_map: Dict[str, Dict[str, str]],
) -> List[EvalRecord]:
    payload = read_json(analysis_path)
    records: List[EvalRecord] = []
    for item in payload["items"]:
        benchmark_row = benchmark_map.get(item["question"], {})
        ground_truth = item.get("ground_truth", {})
        retrieval = item.get("retrieval", {})
        evidence_by_id = retrieval.get("evidence_text_by_id", {})
        evidence_ids = retrieval.get("evidence_ids", [])
        retrieval_context = []
        for evidence_id in evidence_ids:
            text = evidence_by_id.get(evidence_id, "").strip()
            if text:
                retrieval_context.append(text)

        raw_response = item.get("generation", {}).get("raw_response", "")
        records.append(
            EvalRecord(
                case_id=item.get("id") or f"analysis-{len(records)}",
                question=normalize_text_value(item["question"]),
                actual_output=extract_answer(raw_response),
                expected_output=normalize_text_value(
                    ground_truth.get("gold_answer")
                    or benchmark_row.get("gold_answer")
                    or ""
                ),
                retrieval_context=retrieval_context,
                metadata={
                    "source_type": "agentic_analysis",
                    "idx": item.get("idx"),
                    "topic": item.get("topic"),
                    "intent_bucket": item.get("intent_bucket"),
                    "recommended_retrieval_mode": item.get(
                        "recommended_retrieval_mode"
                    ),
                    "raw_response": raw_response,
                    "official_scores": item.get("evaluation", {}),
                    "evidence_ids": evidence_ids,
                },
            )
        )
    return records


def build_analysis_records_from_single_json(
    analysis_path: Path,
    benchmark_map: Optional[Dict[str, Dict[str, str]]] = None,
) -> List[EvalRecord]:
    payload = read_json(analysis_path)
    rows = payload.get("items", []) if isinstance(payload, dict) else payload
    benchmark_map = benchmark_map or {}
    records: List[EvalRecord] = []
    for item in rows:
        benchmark_row = benchmark_map.get(item.get("question", ""), {})
        retrieval_context = [
            normalize_text_value(text)
            for text in item.get("generated_evidence", [])
            if normalize_text_value(text)
        ]
        if not retrieval_context:
            retrieval_context = [
                normalize_text_value(evidence.get("merged_text") or evidence.get("raw_text"))
                for evidence in item.get("generated_evidence_items", [])
                if normalize_text_value(
                    evidence.get("merged_text") or evidence.get("raw_text")
                )
            ]

        records.append(
            EvalRecord(
                case_id=item.get("id") or f"analysis-{len(records)}",
                question=normalize_text_value(item.get("question", "")),
                actual_output=normalize_text_value(item.get("generated_answer")),
                expected_output=normalize_text_value(
                    item.get("ideal_answer")
                    or item.get("gold_answer")
                    or item.get("expected_output")
                    or benchmark_row.get("gold_answer")
                    or ""
                ),
                retrieval_context=retrieval_context,
                metadata={
                    "source_type": "agentic_analysis_single_json",
                    "question_type": item.get("question_type"),
                    "inference_type": item.get("inference_type"),
                    "question_source_type": item.get("question_source_type"),
                    "answer_type": item.get("answer_type"),
                    "document_scope": item.get("document_scope"),
                    "documents_pmid": item.get("documents_pmid", []),
                    "documents_name": item.get("documents_name", []),
                    "generated_full_md_path": item.get("generated_full_md_path"),
                    "generated_answer_extraction_mode": item.get(
                        "generated_answer_extraction_mode"
                    ),
                    "generated_returncode": item.get("generated_returncode"),
                    "evidence_ids": [
                        hash_id
                        for evidence in item.get("generated_evidence_items", [])
                        for hash_id in evidence.get("hash_ids", [])
                        if hash_id
                    ],
                },
            )
        )
    return records


def maybe_limit_records(
    records: List[EvalRecord],
    limit: Optional[int],
    seed: int,
) -> List[EvalRecord]:
    if limit is None or limit <= 0 or limit >= len(records):
        return records
    rng = random.Random(seed)
    picked = records[:]
    rng.shuffle(picked)
    picked = picked[:limit]
    picked.sort(key=lambda record: record.case_id)
    return picked


def load_case_ids(case_ids_file: Optional[str]) -> Optional[set]:
    if not case_ids_file:
        return None
    path = REPO_ROOT / case_ids_file
    case_ids = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            case_ids.add(line)
    return case_ids


def filter_records_by_ids(
    records: List[EvalRecord], case_ids: Optional[set]
) -> List[EvalRecord]:
    if not case_ids:
        return records
    return [record for record in records if record.case_id in case_ids]


class OpenAICompatibleJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        max_retries: int = 4,
        retry_sleep_seconds: float = 3.0,
    ):
        self._model_name = model
        self._api_key = api_key
        self._base_url = normalize_base_url(base_url)
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._retry_sleep_seconds = retry_sleep_seconds
        self._sync_client = None
        self._async_client = None
        super().__init__(model=model)

    def load_model(self):
        return self

    def get_model_name(self):
        return self._model_name

    def supports_structured_outputs(self):
        return False

    def supports_json_mode(self):
        return False

    def _get_sync_client(self) -> OpenAI:
        if self._sync_client is None:
            self._sync_client = OpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
            )
        return self._sync_client

    def _get_async_client(self) -> AsyncOpenAI:
        if self._async_client is None:
            self._async_client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
            )
        return self._async_client

    @staticmethod
    def _schema_instruction(schema) -> str:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        return (
            "Return only valid JSON that matches this schema exactly.\n"
            f"{schema_json}"
        )

    def generate(self, prompt: str, schema=None):
        messages = [{"role": "user", "content": prompt}]
        if schema is not None:
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": self._schema_instruction(schema),
                },
            )
        last_error = None
        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._get_sync_client().chat.completions.create(
                    model=self._model_name,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                )
                content = response.choices[0].message.content or ""
                if schema is not None:
                    try:
                        return schema.model_validate(robust_json_loads(content))
                    except Exception as exc:
                        last_error = exc
                        if attempt == self._max_retries:
                            raise
                        continue
                return content
            except Exception as exc:
                last_error = exc
                if attempt == self._max_retries:
                    raise
                time.sleep(self._retry_sleep_seconds * attempt)
        else:
            raise last_error

    async def a_generate(self, prompt: str, schema=None):
        messages = [{"role": "user", "content": prompt}]
        if schema is not None:
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": self._schema_instruction(schema),
                },
            )
        last_error = None
        for attempt in range(1, self._max_retries + 1):
            try:
                response = await self._get_async_client().chat.completions.create(
                    model=self._model_name,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                )
                content = response.choices[0].message.content or ""
                if schema is not None:
                    try:
                        return schema.model_validate(robust_json_loads(content))
                    except Exception as exc:
                        last_error = exc
                        if attempt == self._max_retries:
                            raise
                        continue
                return content
            except Exception as exc:
                last_error = exc
                if attempt == self._max_retries:
                    raise
                await asyncio.sleep(self._retry_sleep_seconds * attempt)
        else:
            raise last_error


def build_metrics(judge_model: OpenAICompatibleJudge):
    correctness = GEval(
        name="Correctness",
        model=judge_model,
        threshold=0.5,
        async_mode=False,
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        criteria=(
            "Judge whether the actual output correctly and sufficiently "
            "answers the user question, using the expected output as a "
            "reference rather than a strict template. Accept semantically "
            "equivalent wording. Do not penalize an answer for being more "
            "detailed than the expected output if the additional detail is "
            "correct, relevant, and non-contradictory. Do not penalize an "
            "answer for being briefer than the expected output if it already "
            "contains the essential correct answer. Penalize missing key "
            "facts, incorrect claims, contradictory details, irrelevant "
            "additions that obscure the answer, or answers that only "
            "partially solve the question."
        ),
    )
    return [correctness]


def load_existing_cases(cases_path: Path) -> Dict[str, Dict]:
    if not cases_path.exists():
        return {}
    with cases_path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    return {row["case_id"]: row for row in rows}


def build_summary(per_case: List[Dict], metric_error_counts: Dict[str, int]) -> Dict:
    summary = {
        "count": len(per_case),
        "metrics": {},
        "metric_error_counts": metric_error_counts.copy(),
    }
    for metric_name in per_case[0]["metrics"].keys() if per_case else []:
        valid_rows = [
            row for row in per_case if row["metrics"][metric_name]["score"] is not None
        ]
        scores = [row["metrics"][metric_name]["score"] for row in valid_rows]
        successes = [row["metrics"][metric_name]["success"] for row in valid_rows]
        summary["metrics"][metric_name] = {
            "evaluated_count": len(valid_rows),
            "mean_score": mean(scores) if scores else None,
            "pass_rate": (sum(1 for ok in successes if ok) / len(successes))
            if successes
            else None,
        }
    return summary


def write_json_atomic(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(content)
    tmp_path.replace(path)


def evaluate_records(
    records: List[EvalRecord],
    judge_model: OpenAICompatibleJudge,
    existing_cases: Optional[Dict[str, Dict]] = None,
    checkpoint_callback=None,
    save_every: int = 1,
) -> Dict:
    metrics = build_metrics(judge_model)
    existing_cases = existing_cases or {}
    per_case = []
    metric_error_counts = {}
    for index, record in enumerate(records, start=1):
        print(
            f"[{index}/{len(records)}] evaluating {record.case_id}",
            flush=True,
        )
        test_case = LLMTestCase(
            name=record.case_id,
            input=record.question,
            actual_output=record.actual_output,
            expected_output=record.expected_output,
            retrieval_context=record.retrieval_context,
            additional_metadata=record.metadata,
        )
        previous_case = existing_cases.get(record.case_id, {})
        previous_metrics = previous_case.get("metrics", {})
        metric_results = {}
        for metric in metrics:
            previous_metric = previous_metrics.get(metric.__name__)
            if previous_metric and previous_metric.get("score") is not None:
                metric_results[metric.__name__] = previous_metric
                continue
            try:
                score = metric.measure(test_case)
                metric_results[metric.__name__] = {
                    "score": score,
                    "success": metric.is_successful(),
                    "reason": metric.reason,
                    "threshold": metric.threshold,
                    "error": None,
                }
            except Exception as exc:
                metric_error_counts[metric.__name__] = (
                    metric_error_counts.get(metric.__name__, 0) + 1
                )
                metric_results[metric.__name__] = {
                    "score": None,
                    "success": False,
                    "reason": None,
                    "threshold": metric.threshold,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        per_case.append(
            {
                "case_id": record.case_id,
                "question": record.question,
                "actual_output": record.actual_output,
                "expected_output": record.expected_output,
                "retrieval_context_count": len(record.retrieval_context),
                "retrieval_context": record.retrieval_context,
                "metadata": record.metadata,
                "metrics": metric_results,
            }
        )
        should_checkpoint = (
            checkpoint_callback is not None
            and save_every > 0
            and (index % save_every == 0 or index == len(records))
        )
        if should_checkpoint:
            checkpoint_callback(
                {
                    "summary": build_summary(per_case, metric_error_counts),
                    "cases": per_case,
                }
            )

    summary = build_summary(per_case, metric_error_counts)
    return {"summary": summary, "cases": per_case}


def write_outputs(
    output_dir: Path,
    run_name: str,
    source_label: str,
    result: Dict,
    args_dict: Dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": run_name,
        "source_label": source_label,
        "generated_at": datetime.now().isoformat(),
        "args": args_dict,
        **result,
    }
    summary_path = output_dir / f"{source_label}_summary.json"
    cases_path = output_dir / f"{source_label}_cases.json"
    merged_path = output_dir / f"{source_label}_cases_with_evidence.json"
    report_path = output_dir / f"{source_label}_report.md"

    write_json_atomic(
        summary_path,
        {
            "run_name": payload["run_name"],
            "source_label": payload["source_label"],
            "generated_at": payload["generated_at"],
            "args": payload["args"],
            "summary": payload["summary"],
        },
    )

    write_json_atomic(cases_path, payload["cases"])

    merged_rows = []
    for row in payload["cases"]:
        merged_rows.append(
            {
                "case_id": row["case_id"],
                "question": row["question"],
                "actual_output": row["actual_output"],
                "expected_output": row["expected_output"],
                "retrieval_context_count": row["retrieval_context_count"],
                "retrieval_context": row.get("retrieval_context", []),
                "evidence_ids": row.get("metadata", {}).get("evidence_ids", []),
                "metrics": row["metrics"],
                "metadata": row["metadata"],
            }
        )
    write_json_atomic(merged_path, merged_rows)

    lines = [
        f"# {source_label} DeepEval Report",
        "",
        f"- Cases: {payload['summary']['count']}",
    ]
    for metric_name, metric_summary in payload["summary"]["metrics"].items():
        if metric_summary["mean_score"] is None:
            lines.append(
                f"- {metric_name}: evaluated=0, mean=n/a, pass_rate=n/a"
            )
            continue
        lines.append(
            f"- {metric_name}: evaluated={metric_summary['evaluated_count']}, "
            f"mean={metric_summary['mean_score']:.4f}, "
            f"pass_rate={metric_summary['pass_rate']:.2%}"
        )
    if payload["summary"].get("metric_error_counts"):
        for metric_name, error_count in payload["summary"]["metric_error_counts"].items():
            lines.append(f"- {metric_name} errors: {error_count}")
    write_text_atomic(report_path, "\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DeepEval on OE generation outputs."
    )
    parser.add_argument(
        "--benchmark",
        default="data/GraphRAG-Bench/questions/OE.jsonl",
        help="Path to benchmark OE.jsonl.",
    )
    parser.add_argument(
        "--linearrag-retrieval",
        default=(
            "baseline/LinearRAG/results/0405_gpt4o/OE/linearrag/latest/"
            "OE_retrieval.json"
        ),
        help="Path to LinearRAG retrieval JSON.",
    )
    parser.add_argument(
        "--linearrag-generation",
        default=(
            "baseline/LinearRAG/results/0405_gpt4o/OE/linearrag/latest/"
            "OE_generation.json"
        ),
        help="Path to LinearRAG generation JSON.",
    )
    parser.add_argument(
        "--linearrag-single-json",
        default=None,
        help=(
            "Optional path to a single LinearRAG JSON file that already "
            "contains question, retrieved_chunks, gold_answer, and pred_answer."
        ),
    )
    parser.add_argument(
        "--analysis-json",
        default=(
            "analysis_outputs/agentic_oe_qwen35plus_relabel_v1/"
            "agentic_oe_qwen35plus_oe_merged_analysis.json"
        ),
        help="Path to analysis JSON.",
    )
    parser.add_argument(
        "--analysis-single-json",
        default=None,
        help=(
            "Optional path to a single agentic analysis JSON file that already "
            "contains question, generated_answer, generated_evidence, and ideal_answer."
        ),
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["linearrag", "analysis"],
        default=["linearrag", "analysis"],
        help="Which source datasets to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Randomly sample up to N cases per source. Use 0 for all cases.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed when --limit is active.",
    )
    parser.add_argument(
        "--judge-model",
        default=os.environ.get("OPENAI_EVAL_MODEL", "gpt-4o-mini"),
        help="Judge model name for DeepEval.",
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
        "--output-dir",
        default="experiments/deepeval_oe_test/runs",
        help="Directory for outputs.",
    )
    parser.add_argument(
        "--run-name",
        default=datetime.now().strftime("%Y%m%d_%H%M%S"),
        help="Run name subdirectory.",
    )
    parser.add_argument(
        "--case-ids-file",
        default=None,
        help="Optional newline-delimited case id file used to filter records.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing *_cases.json in the target run directory.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=1,
        help=(
            "Write checkpoint outputs every N cases. "
            "Use 0 to only write once at the end."
        ),
    )
    return parser.parse_args()


def main() -> int:
    load_env()
    args = parse_args()

    if not args.api_key:
        raise ValueError("Missing API key. Set OPENAI_API_KEY or pass --api-key.")

    benchmark_rows: List[Dict[str, str]] = []
    benchmark_map: Dict[str, Dict[str, str]] = {}
    benchmark_needed = (
        ("linearrag" in args.sources and not args.linearrag_single_json)
        or ("analysis" in args.sources and not args.analysis_single_json)
    )
    if benchmark_needed:
        benchmark_rows = build_benchmark_rows(REPO_ROOT / args.benchmark)
        benchmark_map = build_benchmark_map(benchmark_rows)
    case_ids = load_case_ids(args.case_ids_file)
    judge_model = OpenAICompatibleJudge(
        model=args.judge_model,
        api_key=args.api_key,
        base_url=args.base_url,
    )

    run_dir = REPO_ROOT / args.output_dir / args.run_name
    for source in args.sources:
        cases_path = run_dir / f"{source}_cases.json"
        existing_cases = load_existing_cases(cases_path) if args.resume else {}
        if existing_cases:
            print(
                f"Loaded {len(existing_cases)} existing {source} cases from checkpoint.",
                flush=True,
            )
        if source == "linearrag":
            if args.linearrag_single_json:
                records = build_linearrag_records_from_single_json(
                    REPO_ROOT / args.linearrag_single_json,
                    benchmark_map,
                    benchmark_rows,
                )
            else:
                records = build_linearrag_records(
                    REPO_ROOT / args.linearrag_retrieval,
                    REPO_ROOT / args.linearrag_generation,
                    benchmark_map,
                    benchmark_rows,
                )
        else:
            if args.analysis_single_json:
                records = build_analysis_records_from_single_json(
                    REPO_ROOT / args.analysis_single_json,
                    benchmark_map,
                )
            else:
                records = build_analysis_records(
                    REPO_ROOT / args.analysis_json,
                    benchmark_map,
                )
        records = filter_records_by_ids(records, case_ids)
        selected = maybe_limit_records(records, args.limit, args.seed)
        args_dict = {
            "benchmark": args.benchmark,
            "linearrag_retrieval": args.linearrag_retrieval,
            "linearrag_generation": args.linearrag_generation,
            "linearrag_single_json": args.linearrag_single_json,
            "analysis_json": args.analysis_json,
            "analysis_single_json": args.analysis_single_json,
            "sources": args.sources,
            "limit": args.limit,
            "seed": args.seed,
            "judge_model": args.judge_model,
            "base_url": bool(args.base_url),
            "case_ids_file": args.case_ids_file,
            "resume": args.resume,
            "save_every": args.save_every,
        }
        result = evaluate_records(
            selected,
            judge_model,
            existing_cases=existing_cases,
            checkpoint_callback=lambda partial_result, source_label=source: write_outputs(
                output_dir=run_dir,
                run_name=args.run_name,
                source_label=source_label,
                result=partial_result,
                args_dict=args_dict,
            ),
            save_every=args.save_every,
        )
        write_outputs(
            output_dir=run_dir,
            run_name=args.run_name,
            source_label=source,
            result=result,
            args_dict=args_dict,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
