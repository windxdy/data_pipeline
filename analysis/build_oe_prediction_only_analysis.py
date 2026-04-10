#!/usr/bin/env python3

import argparse
import csv
import html
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


TOPIC_ALIASES = {
    "computer architecture": "Computer Architecture",
    "computer networks": "Computer Networks",
    "computer vision": "Computer Vision",
    "cybersecurity": "Cybersecurity",
    "data science": "Data Science",
    "data science and big data": "Data Science and Big Data",
    "data structures and algorithms": "Data Structures and Algorithms",
    "database": "Database",
    "human-computer interaction": "Human-Computer Interaction",
    "information retrieval": "Information Retrieval",
    "machine learning": "Machine Learning",
    "mathematics": "Mathematics",
    "nlp": "NLP",
    "programming languages and compilers": "Programming Languages and Compilers",
}

SCORE_COLORS = {
    "answer_score": "#2b6cb0",
    "rationale_score": "#2f855a",
    "official_ar_score": "#c05621",
    "balanced_score": "#6b46c1",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze OE predictions when retrieval traces are unavailable.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--prediction-file", required=True)
    parser.add_argument("--eval-progress", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--merged-output", required=True)
    parser.add_argument("--description", required=True)
    parser.add_argument("--intent-overrides-csv", default="")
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


def canonical_topic(topic):
    cleaned = (topic or "").strip()
    return TOPIC_ALIASES.get(cleaned.lower(), cleaned or "Unknown")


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


def mean(values):
    return sum(values) / len(values) if values else 0.0


def render_markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ").strip() for cell in row) + " |")
    return "\n".join(lines)


def svg_text(x, y, text, font_size=12, anchor="start", weight="normal", fill="#1a202c"):
    return (
        f'<text x="{x}" y="{y}" font-size="{font_size}" text-anchor="{anchor}" '
        f'font-family="Verdana, Arial, sans-serif" font-weight="{weight}" fill="{fill}">'
        f"{html.escape(str(text))}</text>"
    )


def write_grouped_horizontal_bar_chart(path, title, records, series, x_max, subtitle="", count_label=True):
    label_width = 260
    plot_width = 430
    count_width = 60
    top_margin = 70
    left_margin = 24
    right_margin = 24
    bar_height = 16
    bar_gap = 4
    group_gap = 20
    legend_gap = 130
    group_height = len(series) * bar_height + (len(series) - 1) * bar_gap
    chart_height = top_margin + len(records) * (group_height + group_gap) + 40
    chart_width = left_margin + label_width + plot_width + count_width + right_margin

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{chart_width}" height="{chart_height}" viewBox="0 0 {chart_width} {chart_height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(left_margin, 28, title, font_size=20, weight="bold"),
    ]
    if subtitle:
        parts.append(svg_text(left_margin, 48, subtitle, font_size=11, fill="#4a5568"))

    legend_x = left_margin
    legend_y = 64
    for idx, (series_key, series_label) in enumerate(series):
        x = legend_x + idx * legend_gap
        parts.append(f'<rect x="{x}" y="{legend_y}" width="14" height="14" fill="{SCORE_COLORS[series_key]}"/>')
        parts.append(svg_text(x + 20, legend_y + 12, series_label, font_size=11))

    axis_x = left_margin + label_width
    axis_y0 = top_margin
    axis_y1 = chart_height - 28
    tick_values = [0, 0.25, 0.5, 0.75, 1.0] if x_max == 1.0 else [0, x_max * 0.25, x_max * 0.5, x_max * 0.75, x_max]
    for tick in tick_values:
        tick_x = axis_x + (tick / x_max) * plot_width if x_max else axis_x
        parts.append(f'<line x1="{tick_x}" y1="{axis_y0}" x2="{tick_x}" y2="{axis_y1}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(svg_text(tick_x, axis_y1 + 18, format_score_label(tick), font_size=10, anchor="middle", fill="#718096"))

    for record_index, record in enumerate(records):
        group_y = top_margin + record_index * (group_height + group_gap)
        label_y = group_y + group_height / 2 + 4
        parts.append(svg_text(left_margin, label_y, record["group"], font_size=12))
        if count_label:
            parts.append(svg_text(axis_x + plot_width + 12, label_y, f"n={record['count']}", font_size=11, fill="#4a5568"))

        for series_index, (series_key, _) in enumerate(series):
            y = group_y + series_index * (bar_height + bar_gap)
            value = record[series_key]
            width = 0 if x_max == 0 else (value / x_max) * plot_width
            parts.append(
                f'<rect x="{axis_x}" y="{y}" width="{width}" height="{bar_height}" '
                f'rx="3" ry="3" fill="{SCORE_COLORS[series_key]}"/>'
            )
            parts.append(svg_text(axis_x + width + 6, y + 12, f"{value:.3f}", font_size=10, fill="#2d3748"))

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_score_distribution_chart(path, answer_dist, rationale_dist):
    distribution_map = {}
    for record in answer_dist:
        label = format_score_label(record["score"])
        distribution_map.setdefault(label, {"group": label, "count": 0, "answer_score": 0, "rationale_score": 0})
        distribution_map[label]["answer_score"] = record["count"]
        distribution_map[label]["count"] = max(distribution_map[label]["count"], record["count"])
    for record in rationale_dist:
        label = format_score_label(record["score"])
        distribution_map.setdefault(label, {"group": label, "count": 0, "answer_score": 0, "rationale_score": 0})
        distribution_map[label]["rationale_score"] = record["count"]
        distribution_map[label]["count"] = max(distribution_map[label]["count"], record["count"])

    ordered_labels = sorted(distribution_map, key=lambda item: float(item))
    records = [distribution_map[label] for label in ordered_labels]
    x_max = max([record["answer_score"] for record in records] + [record["rationale_score"] for record in records] + [1])
    write_grouped_horizontal_bar_chart(
        path=path,
        title="Score Distribution",
        records=records,
        series=[("answer_score", "Answer score count"), ("rationale_score", "Rationale score count")],
        x_max=float(x_max),
        subtitle="Counts of per-question judge scores. Non-canonical values remain visible here.",
        count_label=False,
    )


def sort_group_records(records):
    return sorted(records, key=lambda item: (item["official_ar_score"], item["answer_score"], -item["count"], item["group"]))


def score_distribution(rows, field_name):
    counts = Counter(row[field_name] for row in rows)
    return [{"score": score, "count": counts[score]} for score in sorted(counts)]


def format_score_label(score):
    if isinstance(score, int):
        return str(score)
    if abs(score - round(score)) < 1e-9:
        return str(int(round(score)))
    return f"{score:.3f}".rstrip("0").rstrip(".")


def aggregate_groups(rows, key_name):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key_name]].append(row)
    records = []
    for group_name, items in grouped.items():
        records.append(
            {
                "group": group_name,
                "count": len(items),
                "answer_score": mean([item["answer_score"] for item in items]),
                "rationale_score": mean([item["rationale_score"] for item in items]),
                "official_ar_score": mean([item["official_ar_score"] for item in items]),
                "balanced_score": mean([item["balanced_score"] for item in items]),
            }
        )
    return records


def cross_tab_by_group_and_score(rows, group_field, score_field):
    scores = sorted({row[score_field] for row in rows})
    grouped = defaultdict(Counter)
    for row in rows:
        grouped[row[group_field]][row[score_field]] += 1
    table_rows = []
    for group_name, counts in sorted(grouped.items(), key=lambda item: item[0]):
        total = sum(counts.values())
        table_rows.append(
            {
                "group": group_name,
                "total": total,
                "counts": {format_score_label(score): counts.get(score, 0) for score in scores},
            }
        )
    return {"scores": [format_score_label(score) for score in scores], "rows": table_rows}


def overall_summary(rows):
    noncanonical_answer = [row for row in rows if row["answer_score"] not in {0, 0.5, 1}]
    noncanonical_rationale = [row for row in rows if row["rationale_score"] not in {0, 0.5, 1}]
    return {
        "count": len(rows),
        "answer_score": mean([row["answer_score"] for row in rows]),
        "rationale_score": mean([row["rationale_score"] for row in rows]),
        "official_ar_score": mean([row["official_ar_score"] for row in rows]),
        "balanced_score": mean([row["balanced_score"] for row in rows]),
        "judge_failure_count": sum(row["judge_failure_count"] for row in rows),
        "noncanonical_answer_count": len(noncanonical_answer),
        "noncanonical_rationale_count": len(noncanonical_rationale),
        "noncanonical_items": sorted({row["idx"] for row in noncanonical_answer + noncanonical_rationale}),
    }


def summarize_group_rows(records):
    return [
        [
            record["group"],
            record["count"],
            f"{record['answer_score']:.3f}",
            f"{record['rationale_score']:.3f}",
            f"{record['official_ar_score']:.3f}",
        ]
        for record in records
    ]


def top_cases(rows, condition, limit=8):
    filtered = [row for row in rows if condition(row)]
    filtered.sort(
        key=lambda row: (
            row["official_ar_score"],
            row["answer_score"],
            row["rationale_score"],
            row["idx"],
        )
    )
    return filtered[:limit]


def row_case_table(rows):
    return [
        [
            row["idx"],
            row["topic"],
            row["intent_bucket"],
            f"{row['answer_score']:.3f}",
            f"{row['rationale_score']:.3f}",
            f"{row['official_ar_score']:.3f}",
            row["question"],
        ]
        for row in rows
    ]


def intent_transition_rows(rows):
    counts = Counter((row["old_intent_bucket"], row["intent_bucket"]) for row in rows)
    return [
        [old_intent, new_intent, count]
        for (old_intent, new_intent), count in sorted(counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    ]


def build_rows(question_items, prediction_items, eval_items, intent_overrides):
    question_by_id = {item["id"]: item for item in question_items}
    prediction_by_idx = {int(idx): value for idx, value in prediction_items.items()}
    rows = []
    merged_items = []
    for eval_item in eval_items:
        idx = eval_item["idx"]
        prediction_item = prediction_by_idx[idx]
        override = intent_overrides.get(idx, {})
        question_id = (override.get("id") or "").strip() or f"q{idx + 1:06d}"
        question_item = question_by_id[question_id]
        old_intent_bucket = question_item.get("intent_bucket") or "Unknown"
        intent_bucket = (override.get("new_intent_bucket") or old_intent_bucket).strip()
        answer_score = eval_item["answer_score"]
        rationale_score = eval_item["rationale_score"]
        row = {
            "idx": idx,
            "id": question_item.get("id"),
            "question": question_item.get("Question") or question_item.get("question", ""),
            "topic": canonical_topic(eval_item.get("topic")),
            "intent_bucket": intent_bucket,
            "old_intent_bucket": old_intent_bucket,
            "recommended_retrieval_mode": question_item.get("recommended_retrieval_mode") or "Unknown",
            "answer_score": answer_score,
            "rationale_score": rationale_score,
            "official_ar_score": official_ar_score(answer_score, rationale_score),
            "balanced_score": (answer_score + rationale_score) / 2.0,
            "gold_answer": eval_item.get("answer", ""),
            "gold_rationale": eval_item.get("rationale", ""),
            "pred_answer": eval_item.get("predict_answer", ""),
            "pred_rationale": eval_item.get("predict_rationale", ""),
            "judge_failure_count": eval_item.get("judge_failure_count", 0),
            "intent_override_note": (override.get("note") or "").strip(),
        }
        rows.append(row)
        merged_items.append(
            {
                "idx": idx,
                "id": question_item.get("id"),
                "question": row["question"],
                "topic": eval_item.get("topic"),
                "intent_bucket": intent_bucket,
                "recommended_retrieval_mode": row["recommended_retrieval_mode"],
                "retrieval": None,
                "generation": {
                    "raw_response": prediction_item.get("prediction"),
                },
                "ground_truth": {
                    "gold_rationale": row["gold_rationale"],
                    "gold_answer": row["gold_answer"],
                },
                "evaluation": {
                    "rationale_score": rationale_score,
                    "answer_score": answer_score,
                    "official_ar_score": row["official_ar_score"],
                },
            }
        )
    rows.sort(key=lambda row: row["idx"])
    merged_items.sort(key=lambda item: item["idx"])
    return rows, merged_items


def write_csv(rows, path):
    fieldnames = [
        "idx",
        "id",
        "question",
        "topic",
        "intent_bucket",
        "old_intent_bucket",
        "recommended_retrieval_mode",
        "answer_score",
        "rationale_score",
        "official_ar_score",
        "balanced_score",
        "gold_answer",
        "pred_answer",
        "judge_failure_count",
        "intent_override_note",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    question_items = load_jsonl(args.question_file)
    prediction_items = load_json(args.prediction_file)
    eval_items = load_json(args.eval_progress)
    intent_overrides = load_intent_overrides(args.intent_overrides_csv)

    rows, merged_items = build_rows(question_items, prediction_items, eval_items, intent_overrides)
    overall = overall_summary(rows)
    intent_records = sort_group_records(aggregate_groups(rows, "intent_bucket"))
    topic_records = sort_group_records(aggregate_groups(rows, "topic"))
    answer_dist = score_distribution(rows, "answer_score")
    rationale_dist = score_distribution(rows, "rationale_score")
    official_ar_dist = score_distribution(rows, "official_ar_score")
    answer_by_intent = cross_tab_by_group_and_score(rows, "intent_bucket", "answer_score")
    rationale_by_intent = cross_tab_by_group_and_score(rows, "intent_bucket", "rationale_score")
    official_ar_by_intent = cross_tab_by_group_and_score(rows, "intent_bucket", "official_ar_score")

    cases = {
        "overall_low": top_cases(rows, lambda row: True, limit=8),
        "answer_low": top_cases(rows, lambda row: row["answer_score"] < 1, limit=8),
        "rationale_low": top_cases(rows, lambda row: row["rationale_score"] < 1, limit=8),
    }

    write_csv(rows, output_dir / "items.csv")
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "name": args.name,
                "intent_overrides_csv": args.intent_overrides_csv,
                "overall": overall,
                "grouped": {
                    "intent_bucket": intent_records,
                    "topic": topic_records,
                },
                "distributions": {
                    "answer_score": answer_dist,
                    "rationale_score": rationale_dist,
                    "official_ar_score": official_ar_dist,
                },
                "score_by_intent": {
                    "answer_score": answer_by_intent,
                    "rationale_score": rationale_by_intent,
                    "official_ar_score": official_ar_by_intent,
                },
                "intent_transitions": intent_transition_rows(rows),
                "retrieval_available": False,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    write_score_distribution_chart(output_dir / "score_distribution.svg", answer_dist, rationale_dist)
    write_grouped_horizontal_bar_chart(
        path=output_dir / "intent_bucket_scores.svg",
        title=f"{args.name}: Performance by Intent Bucket",
        records=intent_records,
        series=[
            ("answer_score", "Answer"),
            ("rationale_score", "Rationale"),
            ("official_ar_score", "Official AR"),
        ],
        x_max=1.0,
        subtitle="Prediction-only run grouped by relabeled intent buckets.",
    )
    write_grouped_horizontal_bar_chart(
        path=output_dir / "topic_scores.svg",
        title=f"{args.name}: Performance by Topic",
        records=topic_records,
        series=[
            ("answer_score", "Answer"),
            ("rationale_score", "Rationale"),
            ("official_ar_score", "Official AR"),
        ],
        x_max=1.0,
        subtitle="Prediction-only run grouped by canonicalized topic labels.",
    )

    answer_lookup = {str(item["score"]).rstrip("0").rstrip(".") if isinstance(item["score"], float) else str(item["score"]): item["count"] for item in answer_dist}
    rationale_lookup = {str(item["score"]).rstrip("0").rstrip(".") if isinstance(item["score"], float) else str(item["score"]): item["count"] for item in rationale_dist}
    official_lookup = {str(item["score"]).rstrip("0").rstrip(".") if isinstance(item["score"], float) else str(item["score"]): item["count"] for item in official_ar_dist}

    report = "\n".join(
        [
            f"# {args.name} Prediction-Only OE Analysis",
            "",
            "## Inputs",
            "",
            f"- Questions: `{args.question_file}`",
            f"- Predictions: `{args.prediction_file}`",
            f"- Eval progress: `{args.eval_progress}`",
            f"- Output dir: `{args.output_dir}`",
            f"- Intent overrides: `{args.intent_overrides_csv}`" if args.intent_overrides_csv else "",
            "",
            "## Overall",
            "",
            render_markdown_table(
                ["Questions", "Answer", "Rationale", "Official AR", "Balanced"],
                [[overall["count"], f"{overall['answer_score']:.3f}", f"{overall['rationale_score']:.3f}", f"{overall['official_ar_score']:.3f}", f"{overall['balanced_score']:.3f}"]],
            ),
            "",
            "- Retrieval traces are unavailable for this run, so retrieval/support metrics are intentionally omitted.",
            f"- Total judge failure count carried in per-item results: {overall['judge_failure_count']}",
            f"- Non-canonical judge scores: answer={overall['noncanonical_answer_count']}, rationale={overall['noncanonical_rationale_count']}, items={overall['noncanonical_items']}",
            "- Official AR follows `evaluator.py` exactly, so any non-canonical judge score such as `0.8` is collapsed to `0` in AR.",
            "",
            "## Score Distribution",
            "",
            render_markdown_table(
                ["Metric", "0", "0.25", "0.5", "0.7", "0.8", "1"],
                [
                    ["answer_score", answer_lookup.get("0", 0), "-", answer_lookup.get("0.5", 0), answer_lookup.get("0.7", 0), answer_lookup.get("0.8", 0), answer_lookup.get("1", 0)],
                    ["rationale_score", rationale_lookup.get("0", 0), "-", rationale_lookup.get("0.5", 0), rationale_lookup.get("0.7", 0), rationale_lookup.get("0.8", 0), rationale_lookup.get("1", 0)],
                    ["official_ar_score", official_lookup.get("0", 0), official_lookup.get("0.25", 0), official_lookup.get("0.5", 0), official_lookup.get("0.7", 0), official_lookup.get("0.8", 0), official_lookup.get("1", 0)],
                ],
            ),
            "",
            "## By Intent Bucket",
            "",
            render_markdown_table(["Intent", "n", "Answer", "Rationale", "Official AR"], summarize_group_rows(intent_records)),
            "",
            "## Answer Score By Intent",
            "",
            render_markdown_table(
                ["Intent", "n"] + answer_by_intent["scores"],
                [[record["group"], record["total"]] + [record["counts"][score] for score in answer_by_intent["scores"]] for record in answer_by_intent["rows"]],
            ),
            "",
            "## Rationale Score By Intent",
            "",
            render_markdown_table(
                ["Intent", "n"] + rationale_by_intent["scores"],
                [[record["group"], record["total"]] + [record["counts"][score] for score in rationale_by_intent["scores"]] for record in rationale_by_intent["rows"]],
            ),
            "",
            "## Official AR By Intent",
            "",
            render_markdown_table(
                ["Intent", "n"] + official_ar_by_intent["scores"],
                [[record["group"], record["total"]] + [record["counts"][score] for score in official_ar_by_intent["scores"]] for record in official_ar_by_intent["rows"]],
            ),
            "",
            "## Old To New Intent Transitions",
            "",
            render_markdown_table(["Old intent", "New intent", "Count"], intent_transition_rows(rows)),
            "",
            "## By Topic",
            "",
            render_markdown_table(["Topic", "n", "Answer", "Rationale", "Official AR"], summarize_group_rows(topic_records)),
            "",
            "## Representative Low-Score Cases",
            "",
            render_markdown_table(["idx", "Topic", "Intent", "Answer", "Rationale", "Official AR", "Question"], row_case_table(cases["overall_low"])),
            "",
            "## Low Answer Cases",
            "",
            render_markdown_table(["idx", "Topic", "Intent", "Answer", "Rationale", "Official AR", "Question"], row_case_table(cases["answer_low"])),
            "",
            "## Low Rationale Cases",
            "",
            render_markdown_table(["idx", "Topic", "Intent", "Answer", "Rationale", "Official AR", "Question"], row_case_table(cases["rationale_low"])),
            "",
        ]
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")

    merged_payload = {
        "name": args.name.replace("+gpt-5.4+qwen3.5-plus-relabeled", "_qwen35plus_oe_merged_analysis").replace("+", "_"),
        "description": args.description,
        "sources": {
            "question_file": args.question_file,
            "prediction_file": args.prediction_file,
            "evaluation_file": args.eval_progress,
        },
        "item_count": len(merged_items),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "retrieval_available": False,
        "items": merged_items,
    }
    merged_output = Path(args.merged_output)
    merged_output.parent.mkdir(parents=True, exist_ok=True)
    with merged_output.open("w", encoding="utf-8") as f:
        json.dump(merged_payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
