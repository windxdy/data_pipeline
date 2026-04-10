#!/usr/bin/env python3

import argparse
import csv
import html
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "because",
    "by",
    "can",
    "called",
    "could",
    "did",
    "do",
    "does",
    "each",
    "every",
    "for",
    "from",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "should",
    "that",
    "than",
    "the",
    "their",
    "then",
    "these",
    "this",
    "those",
    "to",
    "used",
    "using",
    "use",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "why",
    "will",
    "with",
    "would",
}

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
    parser = argparse.ArgumentParser(description="Analyze an OE baseline run without external dependencies.")
    parser.add_argument("--name", required=True, help="Display name for the baseline.")
    parser.add_argument("--retrieval", required=True, help="Path to OE_retrieval.json.")
    parser.add_argument("--eval-progress", required=True, help="Path to results_progress/*_OE.json.")
    parser.add_argument("--output-dir", required=True, help="Directory for markdown, csv, json, and svg outputs.")
    parser.add_argument("--topic-min-count", type=int, default=3, help="Minimum samples to include in the topic chart.")
    parser.add_argument(
        "--intent-overrides-csv",
        default="",
        help="Optional CSV with idx,id,old_intent_bucket,new_intent_bucket,note to override intent labels.",
    )
    return parser.parse_args()


def load_json(path_value):
    path = Path(path_value)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_intent_overrides(path_value):
    if not path_value:
        return {}
    path = Path(path_value)
    overrides = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx_text = (row.get("idx") or "").strip()
            if not idx_text:
                continue
            overrides[int(idx_text)] = row
    return overrides


def canonical_topic(topic):
    cleaned = (topic or "").strip()
    return TOPIC_ALIASES.get(cleaned.lower(), cleaned or "Unknown")


def normalize_text(text):
    text = unicodedata.normalize("NFKD", text or "")
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"\\[A-Za-z]+", " ", text)
    text = re.sub(r"\$+", " ", text)
    text = re.sub(r"[^a-z0-9+./_=:-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def unique_tokens(text):
    tokens = []
    seen = set()
    for token in re.findall(r"[a-z0-9+./_=:-]+", normalize_text(text)):
        if token in STOPWORDS:
            continue
        if len(token) <= 1 and not any(char.isdigit() for char in token):
            continue
        if token not in seen:
            tokens.append(token)
            seen.add(token)
    return tokens


def substring_support(gold_answer, chunk_text):
    gold_tokens = unique_tokens(gold_answer)
    chunk_norm = normalize_text(chunk_text)
    if not gold_tokens:
        gold_norm = normalize_text(gold_answer)
        return 1.0 if gold_norm and gold_norm in chunk_norm else 0.0
    hits = sum(1 for token in gold_tokens if token in chunk_norm)
    return hits / len(gold_tokens)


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


def percentile(values, p):
    if not values:
        return 0.0
    sorted_values = sorted(values)
    position = (len(sorted_values) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    lower_value = sorted_values[lower]
    upper_value = sorted_values[upper]
    return lower_value * (upper - position) + upper_value * (position - lower)


def format_score(value):
    if isinstance(value, int):
        return str(value)
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def support_bucket_name(value):
    if value == 0:
        return "0"
    if value <= 0.33:
        return "(0, 0.33]"
    if value <= 0.66:
        return "(0.33, 0.66]"
    return "(0.66, 1]"


def quartile_name(value, q1, q2, q3):
    if value <= q1:
        return "Q1"
    if value <= q2:
        return "Q2"
    if value <= q3:
        return "Q3"
    return "Q4"


def support_bucket_sort_key(name):
    order = {"0": 0, "(0, 0.33]": 1, "(0.33, 0.66]": 2, "(0.66, 1]": 3}
    return order.get(name, 99)


def quartile_sort_key(name):
    order = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
    return order.get(name, 99)


def build_rows(retrieval_items, eval_items, intent_overrides=None):
    intent_overrides = intent_overrides or {}
    retrieval_by_idx = {item["reference_index"]: item for item in retrieval_items}
    rows = []
    for eval_item in eval_items:
        idx = eval_item["idx"]
        retrieval_item = retrieval_by_idx[idx]
        chunks = retrieval_item.get("retrieved_chunks", [])
        top1 = chunks[0] if chunks else {}
        top1_meta = top1.get("metadata", {})
        support_values = [substring_support(eval_item["answer"], chunk.get("content", "")) for chunk in chunks]
        answer_score = eval_item["answer_score"]
        rationale_score = eval_item["rationale_score"]
        old_intent_bucket = retrieval_item.get("intent_bucket") or "Unknown"
        override = intent_overrides.get(idx, {})
        intent_bucket = (override.get("new_intent_bucket") or old_intent_bucket).strip()
        rows.append(
            {
                "idx": idx,
                "question": retrieval_item.get("question", ""),
                "topic": canonical_topic(eval_item.get("topic")),
                "intent_bucket": intent_bucket,
                "old_intent_bucket": old_intent_bucket,
                "recommended_retrieval_mode": retrieval_item.get("recommended_retrieval_mode") or "Unknown",
                "answer_score": answer_score,
                "rationale_score": rationale_score,
                "official_ar_score": official_ar_score(answer_score, rationale_score),
                "balanced_score": (answer_score + rationale_score) / 2.0,
                "top1_score": top1.get("score", 0.0),
                "top5_mean_score": mean([chunk.get("score", 0.0) for chunk in chunks]),
                "score_margin": (chunks[0].get("score", 0.0) - chunks[1].get("score", 0.0)) if len(chunks) > 1 else 0.0,
                "support_top1": support_values[0] if support_values else 0.0,
                "support_top5": max(support_values) if support_values else 0.0,
                "support_bucket": support_bucket_name(max(support_values) if support_values else 0.0),
                "question_token_count": len(unique_tokens(retrieval_item.get("question", ""))),
                "answer_token_count": len(unique_tokens(eval_item.get("answer", ""))),
                "top1_chapter": top1_meta.get("chapter") or "Unknown",
                "top1_section": top1_meta.get("section") or "Unknown",
                "top1_textbook": top1_meta.get("textbook") or "Unknown",
                "gold_answer": eval_item.get("answer", ""),
                "gold_rationale": eval_item.get("rationale", ""),
                "pred_answer": eval_item.get("predict_answer", ""),
                "pred_rationale": eval_item.get("predict_rationale", ""),
                "judge_failure_count": eval_item.get("judge_failure_count", 0),
                "intent_override_note": (override.get("note") or "").strip(),
            }
        )

    q1 = percentile([row["top1_score"] for row in rows], 0.25)
    q2 = percentile([row["top1_score"] for row in rows], 0.50)
    q3 = percentile([row["top1_score"] for row in rows], 0.75)
    for row in rows:
        row["top1_quartile"] = quartile_name(row["top1_score"], q1, q2, q3)
    return rows, {"q1": q1, "q2": q2, "q3": q3}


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
                "top1_score": mean([item["top1_score"] for item in items]),
                "support_top5": mean([item["support_top5"] for item in items]),
            }
        )
    return records


def sort_group_records(records):
    return sorted(records, key=lambda item: (item["official_ar_score"], item["answer_score"], -item["count"], item["group"]))


def score_distribution(rows, field_name):
    counts = Counter(row[field_name] for row in rows)
    return [{"score": score, "count": counts[score]} for score in sorted(counts)]


def overall_summary(rows):
    noncanonical_answer = [row for row in rows if row["answer_score"] not in {0, 0.5, 1}]
    noncanonical_rationale = [row for row in rows if row["rationale_score"] not in {0, 0.5, 1}]
    return {
        "count": len(rows),
        "answer_score": mean([row["answer_score"] for row in rows]),
        "rationale_score": mean([row["rationale_score"] for row in rows]),
        "official_ar_score": mean([row["official_ar_score"] for row in rows]),
        "balanced_score": mean([row["balanced_score"] for row in rows]),
        "top1_score": mean([row["top1_score"] for row in rows]),
        "top5_mean_score": mean([row["top5_mean_score"] for row in rows]),
        "support_top5": mean([row["support_top5"] for row in rows]),
        "judge_failure_count": sum(row["judge_failure_count"] for row in rows),
        "noncanonical_answer_count": len(noncanonical_answer),
        "noncanonical_rationale_count": len(noncanonical_rationale),
        "noncanonical_items": sorted({row["idx"] for row in noncanonical_answer + noncanonical_rationale}),
    }


def csv_fieldnames():
    return [
        "idx",
        "question",
        "topic",
        "intent_bucket",
        "old_intent_bucket",
        "recommended_retrieval_mode",
        "answer_score",
        "rationale_score",
        "official_ar_score",
        "balanced_score",
        "top1_score",
        "top5_mean_score",
        "score_margin",
        "support_top1",
        "support_top5",
        "support_bucket",
        "top1_quartile",
        "question_token_count",
        "answer_token_count",
        "top1_textbook",
        "top1_chapter",
        "top1_section",
        "gold_answer",
        "pred_answer",
        "judge_failure_count",
        "intent_override_note",
    ]


def write_csv(rows, path):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fieldnames())
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in csv_fieldnames()})


def markdown_escape(text):
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def render_markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(markdown_escape(cell) for cell in row) + " |")
    return "\n".join(lines)


def summarize_group_rows(records):
    return [
        [
            record["group"],
            record["count"],
            f"{record['answer_score']:.3f}",
            f"{record['rationale_score']:.3f}",
            f"{record['official_ar_score']:.3f}",
            f"{record['top1_score']:.3f}",
            f"{record['support_top5']:.3f}",
        ]
        for record in records
    ]


def top_cases(rows, condition, limit=6):
    filtered = [row for row in rows if condition(row)]
    filtered.sort(
        key=lambda row: (
            row["official_ar_score"],
            row["answer_score"],
            row["rationale_score"],
            -row["support_top5"],
            -row["top1_score"],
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
            f"{row['top1_score']:.3f}",
            f"{row['support_top5']:.3f}",
            row["top1_section"],
            row["question"],
        ]
        for row in rows
    ]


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
        parts.append(svg_text(tick_x, axis_y1 + 18, format_score(tick), font_size=10, anchor="middle", fill="#718096"))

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
            parts.append(
                svg_text(
                    axis_x + width + 6,
                    y + 12,
                    f"{value:.3f}",
                    font_size=10,
                    fill="#2d3748",
                )
            )

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_score_distribution_chart(path, answer_dist, rationale_dist):
    distribution_map = {}
    for record in answer_dist:
        distribution_map.setdefault(format_score(record["score"]), {"group": format_score(record["score"]), "count": 0, "answer_score": 0, "rationale_score": 0})
        distribution_map[format_score(record["score"])]["answer_score"] = record["count"]
        distribution_map[format_score(record["score"])]["count"] = max(distribution_map[format_score(record["score"])]["count"], record["count"])
    for record in rationale_dist:
        distribution_map.setdefault(format_score(record["score"]), {"group": format_score(record["score"]), "count": 0, "answer_score": 0, "rationale_score": 0})
        distribution_map[format_score(record["score"])]["rationale_score"] = record["count"]
        distribution_map[format_score(record["score"])]["count"] = max(distribution_map[format_score(record["score"])]["count"], record["count"])

    ordered_labels = sorted(distribution_map, key=lambda item: float(item))
    records = [distribution_map[label] for label in ordered_labels]
    x_max = max(
        [record["answer_score"] for record in records] + [record["rationale_score"] for record in records] + [1]
    )
    write_grouped_horizontal_bar_chart(
        path=path,
        title="Dense Score Distribution",
        records=records,
        series=[("answer_score", "Answer score count"), ("rationale_score", "Rationale score count")],
        x_max=float(x_max),
        subtitle="Counts of per-question judge scores. Non-canonical values remain visible here.",
        count_label=False,
    )


def write_summary_json(path, payload):
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def build_markdown_report(name, retrieval_path, eval_path, output_dir, overall, quartiles, distributions, grouped, cases, override_path="", transition_rows=None):
    score_levels = render_markdown_table(
        ["Metric", "0", "0.25", "0.5", "0.8", "1"],
        [
            [
                "answer_score",
                distributions["answer"].get("0", 0),
                "-",
                distributions["answer"].get("0.5", 0),
                distributions["answer"].get("0.8", 0),
                distributions["answer"].get("1", 0),
            ],
            [
                "rationale_score",
                distributions["rationale"].get("0", 0),
                "-",
                distributions["rationale"].get("0.5", 0),
                distributions["rationale"].get("0.8", 0),
                distributions["rationale"].get("1", 0),
            ],
            [
                "official_ar_score",
                distributions["official_ar"].get("0", 0),
                distributions["official_ar"].get("0.25", 0),
                distributions["official_ar"].get("0.5", 0),
                distributions["official_ar"].get("0.8", 0),
                distributions["official_ar"].get("1", 0),
            ],
        ],
    )

    overall_table = render_markdown_table(
        ["Questions", "Answer", "Rationale", "Official AR", "Balanced", "Avg top-1 sim", "Avg top-5 support"],
        [[
            overall["count"],
            f"{overall['answer_score']:.3f}",
            f"{overall['rationale_score']:.3f}",
            f"{overall['official_ar_score']:.3f}",
            f"{overall['balanced_score']:.3f}",
            f"{overall['top1_score']:.3f}",
            f"{overall['support_top5']:.3f}",
        ]],
    )

    noncanonical_line = (
        f"Non-canonical judge scores: answer={overall['noncanonical_answer_count']}, "
        f"rationale={overall['noncanonical_rationale_count']}, items={overall['noncanonical_items']}"
    )

    sections = [
        f"# {name} Dense Baseline Analysis",
        "",
        "## Inputs",
        "",
        f"- Retrieval: `{retrieval_path}`",
        f"- Eval progress: `{eval_path}`",
        f"- Output dir: `{output_dir}`",
    ]
    if override_path:
        sections.append(f"- Intent overrides: `{override_path}`")
    sections.extend(
        [
            "## Overall",
            "",
            overall_table,
            "",
            f"- Top-1 similarity quartiles: Q1<={quartiles['q1']:.3f}, Q2<={quartiles['q2']:.3f}, Q3<={quartiles['q3']:.3f}, Q4>{quartiles['q3']:.3f}",
            f"- Total judge failure count carried in per-item results: {overall['judge_failure_count']}",
            f"- {noncanonical_line}",
            "- Official AR follows `evaluator.py` exactly, so any non-canonical judge score such as `0.8` is collapsed to `0` in AR.",
            "",
            "## Score Distribution",
            "",
            score_levels,
            "",
            "## By Intent Bucket",
            "",
            render_markdown_table(
                ["Intent", "n", "Answer", "Rationale", "Official AR", "Avg top-1 sim", "Avg top-5 support"],
                summarize_group_rows(grouped["intent_bucket"]),
            ),
            "",
        ]
    )
    if transition_rows:
        sections.extend(
            [
                "## Old To New Intent Transitions",
                "",
                render_markdown_table(
                    ["Old intent", "New intent", "Count"],
                    transition_rows,
                ),
                "",
            ]
        )
    sections.extend(
        [
            "## By Topic",
            "",
            render_markdown_table(
                ["Topic", "n", "Answer", "Rationale", "Official AR", "Avg top-1 sim", "Avg top-5 support"],
                summarize_group_rows(grouped["topic"]),
            ),
            "",
            "## By Support Bucket",
            "",
            render_markdown_table(
                ["Support bucket", "n", "Answer", "Rationale", "Official AR", "Avg top-1 sim", "Avg top-5 support"],
                summarize_group_rows(grouped["support_bucket"]),
            ),
            "",
            "## By Top-1 Similarity Quartile",
            "",
            render_markdown_table(
                ["Quartile", "n", "Answer", "Rationale", "Official AR", "Avg top-1 sim", "Avg top-5 support"],
                summarize_group_rows(grouped["top1_quartile"]),
            ),
            "",
            "## Representative Low-Score Cases",
            "",
            render_markdown_table(
                ["idx", "Topic", "Intent", "Answer", "Rationale", "Official AR", "Top-1 sim", "Top-5 support", "Top-1 section", "Question"],
                row_case_table(cases["overall_low"]),
            ),
            "",
            "## Likely Retrieval Gaps",
            "",
            render_markdown_table(
                ["idx", "Topic", "Intent", "Answer", "Rationale", "Official AR", "Top-1 sim", "Top-5 support", "Top-1 section", "Question"],
                row_case_table(cases["retrieval_gap"]),
            ),
            "",
            "## Likely Synthesis Gaps",
            "",
            render_markdown_table(
                ["idx", "Topic", "Intent", "Answer", "Rationale", "Official AR", "Top-1 sim", "Top-5 support", "Top-1 section", "Question"],
                row_case_table(cases["synthesis_gap"]),
            ),
            "",
        ]
    )
    return "\n".join(sections)


def intent_transition_rows(rows):
    counts = Counter((row["old_intent_bucket"], row["intent_bucket"]) for row in rows)
    return [
        [old_intent, new_intent, count]
        for (old_intent, new_intent), count in sorted(counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    ]


def main():
    args = parse_args()
    retrieval_path = Path(args.retrieval)
    eval_path = Path(args.eval_progress)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    retrieval_items = load_json(retrieval_path)
    eval_items = load_json(eval_path)
    intent_overrides = load_intent_overrides(args.intent_overrides_csv)
    rows, quartiles = build_rows(retrieval_items, eval_items, intent_overrides=intent_overrides)
    rows.sort(key=lambda row: row["idx"])

    overall = overall_summary(rows)
    intent_records = sort_group_records(aggregate_groups(rows, "intent_bucket"))
    support_records = sorted(aggregate_groups(rows, "support_bucket"), key=lambda item: support_bucket_sort_key(item["group"]))
    quartile_records = sorted(aggregate_groups(rows, "top1_quartile"), key=lambda item: quartile_sort_key(item["group"]))

    topic_records_full = sort_group_records(aggregate_groups(rows, "topic"))
    topic_records_chart = [record for record in topic_records_full if record["count"] >= args.topic_min_count]
    topic_records_chart = sort_group_records(topic_records_chart)

    answer_dist = score_distribution(rows, "answer_score")
    rationale_dist = score_distribution(rows, "rationale_score")
    official_ar_dist = score_distribution(rows, "official_ar_score")

    grouped_payload = {
        "intent_bucket": intent_records,
        "topic": topic_records_full,
        "support_bucket": support_records,
        "top1_quartile": quartile_records,
    }
    cases = {
        "overall_low": top_cases(rows, lambda row: True, limit=8),
        "retrieval_gap": top_cases(rows, lambda row: row["answer_score"] < 1 and row["support_top5"] <= 0.33, limit=6),
        "synthesis_gap": top_cases(rows, lambda row: row["answer_score"] < 1 and row["support_top5"] > 0.66, limit=6),
    }

    write_csv(rows, output_dir / "items.csv")
    write_summary_json(
        output_dir / "summary.json",
        {
            "name": args.name,
            "intent_overrides_csv": args.intent_overrides_csv,
            "overall": overall,
            "quartiles": quartiles,
            "grouped": grouped_payload,
            "distributions": {
                "answer_score": answer_dist,
                "rationale_score": rationale_dist,
                "official_ar_score": official_ar_dist,
            },
            "intent_transitions": intent_transition_rows(rows),
        },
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
        subtitle="Answer/rationale means plus evaluator-consistent AR.",
    )
    write_grouped_horizontal_bar_chart(
        path=output_dir / "topic_scores.svg",
        title=f"{args.name}: Performance by Topic",
        records=topic_records_chart,
        series=[
            ("answer_score", "Answer"),
            ("rationale_score", "Rationale"),
            ("official_ar_score", "Official AR"),
        ],
        x_max=1.0,
        subtitle=f"Topics with at least {args.topic_min_count} questions after case-normalization.",
    )
    write_grouped_horizontal_bar_chart(
        path=output_dir / "support_bucket_scores.svg",
        title=f"{args.name}: Performance by Evidence Support Bucket",
        records=support_records,
        series=[
            ("answer_score", "Answer"),
            ("rationale_score", "Rationale"),
            ("official_ar_score", "Official AR"),
        ],
        x_max=1.0,
        subtitle="Support bucket = max lexical coverage of gold-answer tokens across top-5 retrieved chunks.",
    )
    write_grouped_horizontal_bar_chart(
        path=output_dir / "top1_quartile_scores.svg",
        title=f"{args.name}: Performance by Top-1 Similarity Quartile",
        records=quartile_records,
        series=[
            ("answer_score", "Answer"),
            ("rationale_score", "Rationale"),
            ("official_ar_score", "Official AR"),
        ],
        x_max=1.0,
        subtitle="Quartiles are computed from the dense retriever's top-1 similarity scores in this run.",
    )

    distribution_lookup = {
        "answer": {format_score(item["score"]): item["count"] for item in answer_dist},
        "rationale": {format_score(item["score"]): item["count"] for item in rationale_dist},
        "official_ar": {format_score(item["score"]): item["count"] for item in official_ar_dist},
    }
    report = build_markdown_report(
        name=args.name,
        retrieval_path=retrieval_path,
        eval_path=eval_path,
        output_dir=output_dir,
        overall=overall,
        quartiles=quartiles,
        distributions=distribution_lookup,
        grouped=grouped_payload,
        cases=cases,
        override_path=args.intent_overrides_csv,
        transition_rows=intent_transition_rows(rows),
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
