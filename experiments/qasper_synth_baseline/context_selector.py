from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from context_judge import JudgedContext


@dataclass
class SelectedContext:
    context_id: str
    doc_id: str
    title: str
    candidate_id: str
    candidate_type: str
    section_paths: List[str]
    paragraph_uids: List[str]
    context_texts: List[str]
    context_size: int
    overall_score: float
    reasoning_potential: float
    question_style: str
    why: str
    target_question_style: str
    difficulty_target: str
    avoid: List[str]
    metadata: Dict


def select_contexts(
    judged_contexts: List[JudgedContext],
    max_contexts_per_document: int = 4,
    min_overlap_ratio_for_dedup: float = 0.6,
) -> List[SelectedContext]:
    by_doc: Dict[str, List[JudgedContext]] = {}
    for judged in judged_contexts:
        by_doc.setdefault(judged.doc_id, []).append(judged)

    selected: List[SelectedContext] = []
    for doc_id, doc_contexts in by_doc.items():
        keepable = [ctx for ctx in doc_contexts if ctx.should_keep]
        keepable.sort(key=lambda ctx: ctx.overall_score, reverse=True)

        chosen: List[JudgedContext] = []
        chosen.extend(
            _pick_first_type(keepable, "local_chain", chosen, min_overlap_ratio_for_dedup)
        )
        chosen.extend(
            _pick_first_type(
                keepable, "section_bridge", chosen, min_overlap_ratio_for_dedup
            )
        )

        for ctx in keepable:
            if len(chosen) >= max_contexts_per_document:
                break
            if _has_high_overlap(chosen, ctx, min_overlap_ratio_for_dedup):
                continue
            chosen.append(ctx)

        for idx, ctx in enumerate(chosen, start=1):
            selected.append(
                SelectedContext(
                    context_id=f"{doc_id}::selected::{idx}",
                    doc_id=ctx.doc_id,
                    title=ctx.title,
                    candidate_id=ctx.candidate_id,
                    candidate_type=ctx.candidate_type,
                    section_paths=ctx.section_paths,
                    paragraph_uids=ctx.paragraph_uids,
                    context_texts=ctx.texts,
                    context_size=len(ctx.texts),
                    overall_score=ctx.overall_score,
                    reasoning_potential=ctx.reasoning_potential,
                    question_style=ctx.question_style,
                    why=ctx.why,
                    target_question_style=ctx.target_question_style,
                    difficulty_target=ctx.difficulty_target,
                    avoid=ctx.avoid,
                    metadata=ctx.metadata,
                )
            )

    return selected


def _pick_first_type(
    candidates: List[JudgedContext],
    candidate_type: str,
    chosen: List[JudgedContext],
    overlap_threshold: float,
) -> List[JudgedContext]:
    for ctx in candidates:
        if ctx.candidate_type != candidate_type:
            continue
        if _has_high_overlap(chosen, ctx, overlap_threshold):
            continue
        return [ctx]
    return []


def _has_high_overlap(
    chosen: List[JudgedContext],
    candidate: JudgedContext,
    overlap_threshold: float,
) -> bool:
    cand_set = set(candidate.paragraph_uids)
    for existing in chosen:
        existing_set = set(existing.paragraph_uids)
        overlap = len(cand_set & existing_set) / max(
            1, min(len(cand_set), len(existing_set))
        )
        if overlap >= overlap_threshold:
            return True
    return False
