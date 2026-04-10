import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()


def get_env_int(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def get_env_float(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


DEFAULT_JUDGE_RETRIES = max(1, get_env_int("OPENAI_EVAL_RETRIES", 6))
DEFAULT_JUDGE_TIMEOUT_SECONDS = max(5.0, get_env_float("OPENAI_EVAL_TIMEOUT_SECONDS", 120.0))
DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS = max(
    1.0, get_env_float("OPENAI_EVAL_CONNECT_TIMEOUT_SECONDS", 20.0)
)
DEFAULT_JUDGE_RETRY_BASE_SECONDS = max(
    0.0, get_env_float("OPENAI_EVAL_RETRY_BASE_SECONDS", 3.0)
)
DEFAULT_JUDGE_RETRY_MAX_SECONDS = max(
    DEFAULT_JUDGE_RETRY_BASE_SECONDS,
    get_env_float("OPENAI_EVAL_RETRY_MAX_SECONDS", 30.0),
)
DEFAULT_JUDGE_RETRY_JITTER_SECONDS = max(
    0.0, get_env_float("OPENAI_EVAL_RETRY_JITTER_SECONDS", 1.0)
)
DEFAULT_JUDGE_MIN_REQUEST_INTERVAL_SECONDS = max(
    0.0, get_env_float("OPENAI_EVAL_MIN_REQUEST_INTERVAL_SECONDS", 0.0)
)

JUDGE_RETRIES = DEFAULT_JUDGE_RETRIES
JUDGE_TIMEOUT_SECONDS = DEFAULT_JUDGE_TIMEOUT_SECONDS
JUDGE_CONNECT_TIMEOUT_SECONDS = DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS
JUDGE_RETRY_BASE_SECONDS = DEFAULT_JUDGE_RETRY_BASE_SECONDS
JUDGE_RETRY_MAX_SECONDS = DEFAULT_JUDGE_RETRY_MAX_SECONDS
JUDGE_RETRY_JITTER_SECONDS = DEFAULT_JUDGE_RETRY_JITTER_SECONDS
JUDGE_MIN_REQUEST_INTERVAL_SECONDS = DEFAULT_JUDGE_MIN_REQUEST_INTERVAL_SECONDS
LAST_JUDGE_REQUEST_AT = 0.0
SKIP_LLM_JUDGE = False


def format_judge_context(context):
    if not context:
        return ""

    context_parts = []
    for key in ["model_name", "type", "idx", "field"]:
        value = context.get(key)
        if value is not None and value != "":
            context_parts.append(f"{key}={value}")

    if not context_parts:
        return ""

    return f" ({', '.join(context_parts)})"


def judge_with_retries(prompt, retries=None, context=None):
    global LAST_JUDGE_REQUEST_AT

    messages = [{"role": "user", "content": prompt}]
    last_error = None
    context_suffix = format_judge_context(context)
    effective_retries = retries if retries is not None else JUDGE_RETRIES

    for attempt in range(1, effective_retries + 1):
        try:
            if JUDGE_MIN_REQUEST_INTERVAL_SECONDS > 0:
                now = time.monotonic()
                elapsed = now - LAST_JUDGE_REQUEST_AT
                if elapsed < JUDGE_MIN_REQUEST_INTERVAL_SECONDS:
                    time.sleep(JUDGE_MIN_REQUEST_INTERVAL_SECONDS - elapsed)

            response = client.chat.completions.create(
                model=EVAL_MODEL,
                messages=messages,
                max_tokens=5,
                temperature=0
            )
            LAST_JUDGE_REQUEST_AT = time.monotonic()
            if not response.choices:
                raise ValueError("Judge returned no choices.")

            message_content = response.choices[0].message.content
            if not isinstance(message_content, str) or not message_content.strip():
                raise ValueError("Judge returned empty message content.")

            return {
                "score_text": message_content.strip(),
                "attempts": attempt,
                "fallback_to_zero": False,
                "last_error": None,
                "parse_error": None,
            }
        except Exception as exc:
            LAST_JUDGE_REQUEST_AT = time.monotonic()
            last_error = str(exc)
            print(
                f"Judge request failed{context_suffix} "
                f"on attempt {attempt}/{effective_retries}: {exc}"
            )
            if attempt < effective_retries:
                sleep_seconds = min(
                    JUDGE_RETRY_BASE_SECONDS * (2 ** (attempt - 1)),
                    JUDGE_RETRY_MAX_SECONDS,
                )
                if JUDGE_RETRY_JITTER_SECONDS > 0:
                    sleep_seconds += random.uniform(0, JUDGE_RETRY_JITTER_SECONDS)
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

    print(
        f"Judge request failed{context_suffix} after {effective_retries} attempts. "
        f"Falling back to 0. Last error: {last_error}"
    )
    return {
        "score_text": "0",
        "attempts": effective_retries,
        "fallback_to_zero": True,
        "last_error": last_error,
        "parse_error": None,
    }


def parse_judge_score(outcome):
    parsed_outcome = dict(outcome)

    try:
        return float(parsed_outcome["score_text"]), parsed_outcome
    except ValueError:
        parsed_outcome["parse_error"] = (
            f"Failed to parse judge score: {parsed_outcome['score_text']!r}"
        )
        return 0.0, parsed_outcome

def load_model_outputs(base_path):
    model_predictions = {}
    prediction_file_names = [
        "GraphRAG-Bench_FB",
        "GraphRAG-Bench_MC",
        "GraphRAG-Bench_MS",
        "GraphRAG-Bench_OE",
        "GraphRAG-Bench_TF",
    ]

    def load_prediction_folder(folder_path):
        predictions = {}
        for file_name in prediction_file_names:
            file_path = os.path.join(folder_path, file_name + ".json")
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding="utf-8", errors="ignore") as f:
                    try:
                        data = json.load(f)
                    except json.JSONDecodeError as e:
                        raise ValueError(
                            f"Failed to parse {file_path}: line {e.lineno}, column {e.colno}"
                        ) from e
                    prediction_list = []
                    for key, value in data.items():
                        prediction_list.append({
                            "prediction": value["prediction"],
                            "idx": int(key)
                        })
                    predictions[file_name.split('_')[-1]] = prediction_list
        return predictions

    direct_predictions = load_prediction_folder(base_path)
    if direct_predictions:
        model_predictions[os.path.basename(os.path.abspath(base_path))] = direct_predictions
        return model_predictions

    # Support nested experiment layouts such as:
    # results/<run>/<question_type>/<model_name>/latest/GraphRAG-Bench_<TYPE>.json
    nested_prediction_files = []
    for root, _, files in os.walk(base_path):
        for file_name in files:
            if file_name in {name + ".json" for name in prediction_file_names}:
                nested_prediction_files.append(os.path.join(root, file_name))

    if nested_prediction_files:
        for file_path in sorted(nested_prediction_files):
            path_parts = Path(file_path).parts
            model_name = None
            if len(path_parts) >= 3 and path_parts[-2] == "latest":
                model_name = path_parts[-3]
            elif len(path_parts) >= 2:
                model_name = path_parts[-2]
            if not model_name:
                continue
            if model_name.startswith("_"):
                continue

            with open(file_path, 'r', encoding="utf-8", errors="ignore") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError as e:
                    raise ValueError(
                        f"Failed to parse {file_path}: line {e.lineno}, column {e.colno}"
                    ) from e

            question_type = Path(file_path).stem.split("_")[-1]
            prediction_list = []
            for key, value in data.items():
                prediction_list.append(
                    {
                        "prediction": value["prediction"],
                        "idx": int(key),
                    }
                )
            model_predictions.setdefault(model_name, {})[question_type] = prediction_list

        if model_predictions:
            return model_predictions

    for model_folder in sorted(os.listdir(base_path)):
        model_folder_path = os.path.join(base_path, model_folder)
        if os.path.isdir(model_folder_path):
            if model_folder.startswith("_"):
                continue
            predictions = load_prediction_folder(model_folder_path)
            if predictions:
                model_predictions[model_folder] = predictions

    return model_predictions

def load_original_data(original_path):
    original_data = {}

    for file_name in ["FB", "MC", "MS", "OE", "TF"]:
        file_path = os.path.join(original_path, file_name + ".jsonl")

        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                original_data[file_name] = [json.loads(line.strip()) for line in f]

    return original_data


def sanitize_model_name(model_name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)


def normalize_base_url(base_url):
    if not base_url:
        return ""

    parsed = urlparse(base_url)
    path = parsed.path.rstrip("/")
    if not path:
        return base_url.rstrip("/") + "/v1"
    return base_url


def load_checkpoint(checkpoint_path):
    if not checkpoint_path or not checkpoint_path.exists():
        return {}
    with checkpoint_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {item["idx"]: item for item in data}


def save_checkpoint(checkpoint_path, items_by_idx):
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_items = [items_by_idx[idx] for idx in sorted(items_by_idx)]
    with checkpoint_path.open("w", encoding="utf-8") as f:
        json.dump(ordered_items, f, ensure_ascii=False, indent=2)

def extract_feature(text):
    if "Please answer the following" in text:
        text = text.split("Please answer the following")[0].strip()

    parts = text.split("ANSWER:")
    if len(parts) < 2:
        return "", ""

    answer = parts[1].strip().split('\n')[0]

    rationale_text = parts[0].strip()
    if 'RATIONALE:' in rationale_text:
        rationale = rationale_text.split('RATIONALE:')[1].strip()
    else:
        rationale = rationale_text.strip()

    return [rationale, answer]

def post_processor(original_data, prediction, question_type):
    merged_data = {type_: [] for type_ in question_type}

    for type_ in question_type:
            merged_rows = []
            type_predictions = sorted(prediction.get(type_, []), key=lambda item: item["idx"])
            type_originals = original_data.get(type_, [])
            for pred in type_predictions:
                pred_idx = pred["idx"]
                if pred_idx < 0 or pred_idx >= len(type_originals):
                    continue
                orig = type_originals[pred_idx]
                pred_rationale, pred_answer = extract_feature(pred["prediction"])
                merged_rows.append(
                    {
                        "idx": pred_idx,
                        "predict_rationale": pred_rationale,
                        "predict_answer": pred_answer,
                        "rationale": orig["Rationale"],
                        "answer": orig["Answer"],
                        "topic": orig["Level-1 Topic"]
                    }
                )
            merged_data[type_] = merged_rows

    return merged_data

def rationale_calculator_with_meta(pred_rationale, gold_rationale, judge_context=None):
    prompt = f"""
        You are a strict evaluator. Compare the following two rationales for correctness and completeness:

        Predicted Rationale: {pred_rationale}

        Gold Rationale: {gold_rationale}

        Please evaluate the predicted rationale in comparison to the gold rationale. Respond with a score between 0 and 1:
        - 1: The predicted rationale fully aligns with the gold rationale.
        - 0.5: The predicted rationale is partially correct but lacks completeness or includes incorrect information.
        - 0: The predicted rationale is incorrect or completely misaligned with the gold rationale.

        only provide the score without any explanation.
        """

    outcome = judge_with_retries(prompt, context=judge_context)
    return parse_judge_score(outcome)

def rationale_calculator(pred_rationale, gold_rationale):
    return rationale_calculator_with_meta(pred_rationale, gold_rationale)[0]

def open_ended_calculator_with_meta(pred_answer, gold_answer, judge_context=None):
    prompt = f"""
            You are a strict evaluator. Compare the following two answers for correctness and completeness:

            Predicted Answer: {pred_answer}

            Gold Answer: {gold_answer}

            Please evaluate the predicted answer in comparison to the gold answer. Respond with a score between 0 and 1:
            - 1: The predicted answer fully aligns with the gold answer.
            - 0.5: The predicted answer is partially correct but lacks completeness or includes incorrect information.
            - 0: The predicted answer is incorrect or completely misaligned with the gold answer.

            only provide the score without any explanation.
            """

    outcome = judge_with_retries(prompt, context=judge_context)
    return parse_judge_score(outcome)

def open_ended_calculator(pred_answer, gold_answer):
    return open_ended_calculator_with_meta(pred_answer, gold_answer)[0]


def em_calculator(data):
    eval_data = []

    for item in data:
        rationale_score = rationale_calculator(pred_rationale=item["predict_rationale"],
                                               gold_rationale=item["rationale"])
        if item["predict_answer"] == item["answer"]:
            answer_score = 1.0
        else:
            answer_score = 0.0

        item["rationale_score"] = rationale_score
        item["answer_score"] = answer_score

        eval_data.append(item)

    return eval_data


def ms_calculator(data):
    eval_data = []

    for item in data:
        rationale_score = rationale_calculator(pred_rationale=item["predict_rationale"],
                                               gold_rationale=item["rationale"])

        correct_answers = set(item["answer"])
        predicted_answers = set(item["predict_answer"])

        if predicted_answers == correct_answers:
            answer_score = 1.0
        elif predicted_answers.issubset(correct_answers):
            answer_score = 0.5
        else:
            answer_score = 0.0

        item["rationale_score"] = rationale_score
        item["answer_score"] = answer_score

        eval_data.append(item)

    return eval_data

def oe_calculator(data):
    eval_data = []

    for item in data:
        rationale_score = rationale_calculator(pred_rationale=item["predict_rationale"],
                                               gold_rationale=item["rationale"])
        answer_score = open_ended_calculator(pred_answer=item["predict_answer"],
                                             gold_answer=item["answer"])

        item["rationale_score"] = rationale_score
        item["answer_score"] = answer_score

        eval_data.append(item)

    return eval_data


def record_judge_issue(item, field_name, outcome):
    if outcome.get("fallback_to_zero"):
        item["judge_failures"].append(
            {
                "field": field_name,
                "reason": "judge_request_failed",
                "attempts": outcome.get("attempts"),
                "last_error": outcome.get("last_error"),
            }
        )
        item[f"{field_name}_judge_fallback"] = True

    if outcome.get("parse_error"):
        item["judge_failures"].append(
            {
                "field": field_name,
                "reason": "judge_response_parse_failed",
                "attempts": outcome.get("attempts"),
                "score_text": outcome.get("score_text"),
                "last_error": outcome.get("parse_error"),
            }
        )

    item["judge_failure_count"] = len(item["judge_failures"])


def score_single_item(type_, item, model_name=None):
    item["judge_failures"] = []
    item["judge_failure_count"] = 0
    item["rationale_judge_fallback"] = False
    item["answer_judge_fallback"] = False

    if SKIP_LLM_JUDGE:
        item["rationale_score"] = 0.0
        if type_ == "MC" or type_ == "TF":
            item["answer_score"] = 1.0 if item["predict_answer"] == item["answer"] else 0.0
        elif type_ == "MS":
            correct_answers = set(item["answer"])
            predicted_answers = set(item["predict_answer"])
            if predicted_answers == correct_answers:
                item["answer_score"] = 1.0
            elif predicted_answers.issubset(correct_answers):
                item["answer_score"] = 0.5
            else:
                item["answer_score"] = 0.0
        else:
            item["answer_score"] = 0.0
        return item

    if type_ == "MC" or type_ == "TF":
        rationale_score, rationale_outcome = rationale_calculator_with_meta(
            pred_rationale=item["predict_rationale"],
            gold_rationale=item["rationale"],
            judge_context={
                "model_name": model_name,
                "type": type_,
                "idx": item["idx"],
                "field": "rationale",
            },
        )
        answer_score = 1.0 if item["predict_answer"] == item["answer"] else 0.0
    elif type_ == "MS":
        rationale_score, rationale_outcome = rationale_calculator_with_meta(
            pred_rationale=item["predict_rationale"],
            gold_rationale=item["rationale"],
            judge_context={
                "model_name": model_name,
                "type": type_,
                "idx": item["idx"],
                "field": "rationale",
            },
        )
        correct_answers = set(item["answer"])
        predicted_answers = set(item["predict_answer"])
        if predicted_answers == correct_answers:
            answer_score = 1.0
        elif predicted_answers.issubset(correct_answers):
            answer_score = 0.5
        else:
            answer_score = 0.0
    elif type_ == "OE" or type_ == "FB":
        rationale_score, rationale_outcome = rationale_calculator_with_meta(
            pred_rationale=item["predict_rationale"],
            gold_rationale=item["rationale"],
            judge_context={
                "model_name": model_name,
                "type": type_,
                "idx": item["idx"],
                "field": "rationale",
            },
        )
        answer_score, answer_outcome = open_ended_calculator_with_meta(
            pred_answer=item["predict_answer"],
            gold_answer=item["answer"],
            judge_context={
                "model_name": model_name,
                "type": type_,
                "idx": item["idx"],
                "field": "answer",
            },
        )
    else:
        raise ValueError(f"Unsupported question type: {type_}")

    record_judge_issue(item, "rationale", rationale_outcome)
    if type_ == "OE" or type_ == "FB":
        record_judge_issue(item, "answer", answer_outcome)

    item["rationale_score"] = rationale_score
    item["answer_score"] = answer_score
    return item


def evaluator_with_checkpoint(type_, data, checkpoint_path=None, model_name=None):
    saved_items = load_checkpoint(checkpoint_path)
    eval_data = []

    for item in data:
        idx = item["idx"]
        if idx in saved_items:
            eval_data.append(saved_items[idx])
            continue

        scored_item = score_single_item(type_, dict(item), model_name=model_name)
        saved_items[idx] = scored_item
        if checkpoint_path:
            save_checkpoint(checkpoint_path, saved_items)
        eval_data.append(scored_item)

    return eval_data

def evaluator(type_, data):

    if type_ == "MC" or type_ == "TF":
        eval_data = em_calculator(data)
    elif type_ == "MS":
        eval_data = ms_calculator(data)
    elif type_ == "OE" or type_ == "FB":
        eval_data = oe_calculator(data)
    else:
        print("Type Error")
        eval_data = []

    return eval_data

def calculate_ar_score(answer_score, rationale_score):
    if answer_score == 1 and rationale_score == 1:
        return 1.0
    elif answer_score == 1 and rationale_score == 0.5:
        return 0.5
    elif answer_score == 1 and rationale_score == 0:
        return 0.0
    elif answer_score == 0 and rationale_score == 1:
        return 0.5
    elif answer_score == 0 and rationale_score == 0.5:
        return 0.25
    else:
        return 0.0

def run_eval(origin_data, prediction, question_type, model_name=None, checkpoint_root=None):
    effective_question_type = [
        type_ for type_ in question_type
        if type_ in origin_data and prediction.get(type_)
    ]
    merged_data = post_processor(origin_data, prediction, effective_question_type)

    results = {
        "total": {"rationale_score": 0.0, "answer_score": 0.0, "ar_score": 0.0, "count": 0},
        "by_type": {
            type_: {"rationale_score": 0.0, "answer_score": 0.0, "ar_score": 0.0, "count": 0}
            for type_ in effective_question_type
        },
        "by_topic": {},
        "judge_failures": {
            "count": 0,
            "by_field": {},
            "by_reason": {},
            "items": [],
        },
    }

    for type_ in tqdm(effective_question_type, desc="Evaluating different question types"):
        checkpoint_path = None
        if checkpoint_root and model_name:
            checkpoint_path = checkpoint_root / f"{sanitize_model_name(model_name)}_{type_}.json"
        eval_data = evaluator_with_checkpoint(
            type_,
            merged_data[type_],
            checkpoint_path,
            model_name=model_name,
        )

        for item in eval_data:
            rationale_score = item["rationale_score"]
            answer_score = item["answer_score"]

            results["total"]["rationale_score"] += rationale_score
            results["total"]["answer_score"] += answer_score
            ar_score = calculate_ar_score(answer_score, rationale_score)
            results["total"]["ar_score"] += ar_score
            results["total"]["count"] += 1

            results["by_type"][type_]["rationale_score"] += rationale_score
            results["by_type"][type_]["answer_score"] += answer_score
            results["by_type"][type_]["ar_score"] += ar_score
            results["by_type"][type_]["count"] += 1

            topic = item["topic"]
            if topic not in results["by_topic"]:
                results["by_topic"][topic] = {"rationale_score": 0.0, "answer_score": 0.0, "ar_score": 0.0, "count": 0}
            results["by_topic"][topic]["rationale_score"] += rationale_score
            results["by_topic"][topic]["answer_score"] += answer_score
            results["by_topic"][topic]["ar_score"] += ar_score
            results["by_topic"][topic]["count"] += 1

            for failure in item.get("judge_failures", []):
                field_name = failure["field"]
                reason = failure["reason"]

                results["judge_failures"]["count"] += 1
                results["judge_failures"]["by_field"][field_name] = (
                    results["judge_failures"]["by_field"].get(field_name, 0) + 1
                )
                results["judge_failures"]["by_reason"][reason] = (
                    results["judge_failures"]["by_reason"].get(reason, 0) + 1
                )
                results["judge_failures"]["items"].append(
                    {
                        "idx": item["idx"],
                        "type": type_,
                        "topic": item["topic"],
                        **failure,
                    }
                )

    if results["total"]["count"] > 0:
        results["total"]["rationale_score"] /= results["total"]["count"]
        results["total"]["answer_score"] /= results["total"]["count"]
        results["total"]["ar_score"] /= results["total"]["count"]

    for type_ in results["by_type"]:
        if results["by_type"][type_]["count"] > 0:
            results["by_type"][type_]["rationale_score"] /= results["by_type"][type_]["count"]
            results["by_type"][type_]["answer_score"] /= results["by_type"][type_]["count"]
            results["by_type"][type_]["ar_score"] /= results["by_type"][type_]["count"]

    for topic in results["by_topic"]:
        if results["by_topic"][topic]["count"] > 0:
            results["by_topic"][topic]["rationale_score"] /= results["by_topic"][topic]["count"]
            results["by_topic"][topic]["answer_score"] /= results["by_topic"][topic]["count"]
            results["by_topic"][topic]["ar_score"] /= results["by_topic"][topic]["count"]

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate GraphRAG-Bench model outputs.")
    parser.add_argument(
        "--questions",
        required=True,
        help="Directory containing FB.jsonl/MC.jsonl/MS.jsonl/OE.jsonl/TF.jsonl",
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Directory containing one subdirectory per model output",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to the aggregated evaluation results JSON file",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_EVAL_MODEL", "gpt-4o-mini"),
        help="OpenAI model used to score rationales and open-ended answers",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", ""),
        help="OpenAI API key. Defaults to OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", ""),
        help="OpenAI-compatible API base URL. Defaults to OPENAI_BASE_URL.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_JUDGE_RETRIES,
        help="Judge retries per request. Defaults to OPENAI_EVAL_RETRIES or 6.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_JUDGE_TIMEOUT_SECONDS,
        help="HTTP request timeout in seconds. Defaults to OPENAI_EVAL_TIMEOUT_SECONDS or 120.",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS,
        help="HTTP connect timeout in seconds. Defaults to OPENAI_EVAL_CONNECT_TIMEOUT_SECONDS or 20.",
    )
    parser.add_argument(
        "--retry-base-delay",
        type=float,
        default=DEFAULT_JUDGE_RETRY_BASE_SECONDS,
        help="Initial retry backoff in seconds. Defaults to OPENAI_EVAL_RETRY_BASE_SECONDS or 3.",
    )
    parser.add_argument(
        "--retry-max-delay",
        type=float,
        default=DEFAULT_JUDGE_RETRY_MAX_SECONDS,
        help="Max retry backoff in seconds. Defaults to OPENAI_EVAL_RETRY_MAX_SECONDS or 30.",
    )
    parser.add_argument(
        "--retry-jitter",
        type=float,
        default=DEFAULT_JUDGE_RETRY_JITTER_SECONDS,
        help="Additional random jitter in seconds. Defaults to OPENAI_EVAL_RETRY_JITTER_SECONDS or 1.",
    )
    parser.add_argument(
        "--min-request-interval",
        type=float,
        default=DEFAULT_JUDGE_MIN_REQUEST_INTERVAL_SECONDS,
        help=(
            "Minimum interval between judge requests in seconds. "
            "Defaults to OPENAI_EVAL_MIN_REQUEST_INTERVAL_SECONDS or 0."
        ),
    )
    parser.add_argument(
        "--skip-llm-judge",
        action="store_true",
        help=(
            "Offline mode for environment validation. Skip all LLM judge calls. "
            "MC/TF/MS answer scores are still computed locally, while rationale and OE/FB answer "
            "scores are set to 0."
        ),
    )
    parser.add_argument(
        "--question-types",
        default="FB,MC,MS,OE,TF",
        help=(
            "Comma-separated subset of question types to evaluate, e.g. TF,MC,MS. "
            "Defaults to FB,MC,MS,OE,TF."
        ),
    )
    return parser.parse_args()


def validate_inputs(args):
    question_path = Path(args.questions)
    predictions_path = Path(args.predictions)
    output_path = Path(args.output)

    if not question_path.is_dir():
        raise FileNotFoundError(f"Questions directory not found: {question_path}")
    if not predictions_path.is_dir():
        raise FileNotFoundError(f"Predictions directory not found: {predictions_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not output_path.exists():
        output_path.write_text("{}", encoding="utf-8")

    return question_path, predictions_path, output_path

if __name__ == "__main__":
    args = parse_args()
    original_path, base_path, output_file_path = validate_inputs(args)
    SKIP_LLM_JUDGE = args.skip_llm_judge
    JUDGE_RETRIES = max(1, args.retries)
    JUDGE_TIMEOUT_SECONDS = max(5.0, args.timeout)
    JUDGE_CONNECT_TIMEOUT_SECONDS = max(1.0, args.connect_timeout)
    JUDGE_RETRY_BASE_SECONDS = max(0.0, args.retry_base_delay)
    JUDGE_RETRY_MAX_SECONDS = max(JUDGE_RETRY_BASE_SECONDS, args.retry_max_delay)
    JUDGE_RETRY_JITTER_SECONDS = max(0.0, args.retry_jitter)
    JUDGE_MIN_REQUEST_INTERVAL_SECONDS = max(0.0, args.min_request_interval)

    allowed_question_types = {"FB", "MC", "MS", "OE", "TF"}
    question_type = [
        item.strip().upper()
        for item in args.question_types.split(",")
        if item.strip()
    ]
    if not question_type:
        raise ValueError("No question types selected. Use --question-types, e.g. TF,MC,MS")
    invalid_question_types = [item for item in question_type if item not in allowed_question_types]
    if invalid_question_types:
        raise ValueError(
            "Unsupported question types: "
            + ", ".join(invalid_question_types)
            + ". Allowed values are FB, MC, MS, OE, TF."
        )
    checkpoint_root = output_file_path.parent / f"{output_file_path.stem}_progress"
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    original_data = load_original_data(str(original_path))

    predictions = load_model_outputs(str(base_path))

    with open(output_file_path, 'r', encoding='utf-8', errors="ignore") as outfile:
        data = json.load(outfile)

    pending_models = [model_name for model_name in predictions if model_name not in data]

    if pending_models and not SKIP_LLM_JUDGE:
        if not args.api_key:
            pending_preview = ", ".join(pending_models[:3])
            if len(pending_models) > 3:
                pending_preview += ", ..."
            raise ValueError(
                "Missing OpenAI API key. Set OPENAI_API_KEY or pass --api-key "
                f"to evaluate pending models: {pending_preview}"
            )

        EVAL_MODEL = args.model
        client_kwargs = {"api_key": args.api_key}
        if args.base_url:
            client_kwargs["base_url"] = normalize_base_url(args.base_url)
        client_kwargs["max_retries"] = 0
        client_kwargs["http_client"] = httpx.Client(
            timeout=httpx.Timeout(
                JUDGE_TIMEOUT_SECONDS,
                connect=JUDGE_CONNECT_TIMEOUT_SECONDS,
            ),
            trust_env=False,
        )
        client = OpenAI(**client_kwargs)

    for model_name, prediction in tqdm(predictions.items(), desc="Evaluating Models", unit="model"):

        if model_name in data:
            print(f"Skipping {model_name}, already evaluated.")
            continue

        results = run_eval(
            original_data,
            prediction,
            question_type,
            model_name=model_name,
            checkpoint_root=checkpoint_root,
        )

        data[model_name] = results

        with open(output_file_path, 'w', encoding="utf-8") as outfile:
            json.dump(data, outfile, ensure_ascii=False, indent=2)
