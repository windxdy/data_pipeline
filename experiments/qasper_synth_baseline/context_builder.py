from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


INTRO_PATTERNS = ("introduction", "background")
METHOD_PATTERNS = ("method", "approach", "model", "learning")
EXPERIMENT_PATTERNS = ("experiment", "evaluation", "results", "analysis")
CONCLUSION_PATTERNS = ("conclusion", "discussion", "future work")
HYPOTHESIS_PATTERNS = ("hypothesis",)


def read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


@dataclass
class ParagraphChunk:
    uid: str
    doc_id: str
    split: str
    title: str
    path: str
    paragraph_index: int
    paragraph_text: str
    order: int
    depth: int
    section_title: str
    coarse_score: float = 0.0
    coarse_keep: bool = True
    coarse_filter_reasons: List[str] = field(default_factory=list)

    def to_context_text(self) -> str:
        return (
            f"Document Title: {self.title}\n"
            f"Document ID: {self.doc_id}\n"
            f"Section Path: {self.path}\n"
            f"Paragraph Index: {self.paragraph_index}\n"
            f"Paragraph: {self.paragraph_text}"
        )

    def section_key(self) -> Tuple[str, str]:
        return (self.doc_id, self.path)


@dataclass
class CandidateContext:
    doc_id: str
    candidate_id: str
    title: str
    candidate_type: str
    section_paths: List[str]
    paragraph_uids: List[str]
    texts: List[str]
    metadata: Dict


def iter_paragraph_chunks(
    nested_doc: Dict,
    min_paragraph_chars: int,
) -> Iterable[ParagraphChunk]:
    doc_id = nested_doc["doc_id"]
    split = nested_doc["split"]
    title = nested_doc["title"]
    order = 0

    def walk(nodes: Sequence[Dict], depth: int) -> Iterable[ParagraphChunk]:
        nonlocal order
        for node in nodes:
            path = node.get("path") or node.get("title") or ""
            section_title = node.get("title") or path
            for idx, paragraph in enumerate(node.get("paragraphs", [])):
                paragraph = (paragraph or "").strip()
                if len(paragraph) < min_paragraph_chars:
                    continue
                uid = f"{doc_id}::{path}::{idx}"
                yield ParagraphChunk(
                    uid=uid,
                    doc_id=doc_id,
                    split=split,
                    title=title,
                    path=path,
                    paragraph_index=idx,
                    paragraph_text=paragraph,
                    order=order,
                    depth=depth,
                    section_title=section_title,
                )
                order += 1
            yield from walk(node.get("children", []), depth + 1)

    yield from walk(nested_doc.get("children", []), depth=1)


def load_qasper_paragraphs(
    nested_jsonl_path: Path,
    split: str,
    min_paragraph_chars: int,
    max_docs: int,
    doc_ids: Optional[set[str]] = None,
) -> Tuple[List[ParagraphChunk], Dict[str, List[ParagraphChunk]]]:
    all_chunks: List[ParagraphChunk] = []
    chunks_by_doc: Dict[str, List[ParagraphChunk]] = defaultdict(list)

    docs_seen = 0
    for doc in read_jsonl(nested_jsonl_path):
        if doc.get("split") != split:
            continue
        if doc_ids and doc.get("doc_id") not in doc_ids:
            continue
        if max_docs > 0 and docs_seen >= max_docs:
            break
        doc_chunks = list(iter_paragraph_chunks(doc, min_paragraph_chars))
        if not doc_chunks:
            continue
        docs_seen += 1
        all_chunks.extend(doc_chunks)
        chunks_by_doc[doc["doc_id"]].extend(doc_chunks)

    return all_chunks, dict(chunks_by_doc)


def coarse_filter_paragraphs(chunks: List[ParagraphChunk]) -> List[ParagraphChunk]:
    filtered: List[ParagraphChunk] = []
    for chunk in chunks:
        reasons = _coarse_filter_reasons(chunk.paragraph_text)
        chunk.coarse_filter_reasons = reasons
        chunk.coarse_keep = len(reasons) == 0
        chunk.coarse_score = _coarse_priority_score(chunk)
        if chunk.coarse_keep:
            filtered.append(chunk)
    return filtered


def build_candidate_contexts(
    chunks: List[ParagraphChunk],
    embedder=None,
    max_local_candidates: int = 6,
    max_section_bridge_candidates: int = 6,
    max_semantic_bridge_candidates: int = 6,
    semantic_similarity_threshold: float = 0.35,
) -> List[CandidateContext]:
    candidates: List[CandidateContext] = []
    seen_keys = set()

    def add_candidate(candidate_type: str, selected: List[ParagraphChunk], metadata: Dict):
        if len(selected) < 2:
            return
        key = (candidate_type, tuple(chunk.uid for chunk in selected))
        if key in seen_keys:
            return
        seen_keys.add(key)
        candidate = CandidateContext(
            doc_id=selected[0].doc_id,
            candidate_id=f"{selected[0].doc_id}_ctx_{len(seen_keys):03d}",
            title=selected[0].title,
            candidate_type=candidate_type,
            section_paths=[chunk.path for chunk in selected],
            paragraph_uids=[chunk.uid for chunk in selected],
            texts=[chunk.to_context_text() for chunk in selected],
            metadata=metadata,
        )
        candidates.append(candidate)

    chunks_by_section: Dict[str, List[ParagraphChunk]] = defaultdict(list)
    for chunk in sorted(chunks, key=lambda item: item.order):
        chunks_by_section[chunk.path].append(chunk)

    for section_path, section_chunks in chunks_by_section.items():
        for idx in range(len(section_chunks) - 1):
            add_candidate(
                "local_chain",
                section_chunks[idx : idx + 2],
                {
                    "seed_para_id": section_chunks[idx].uid,
                    "window": 2,
                    "section_path": section_path,
                },
            )
        for idx in range(len(section_chunks) - 2):
            add_candidate(
                "local_chain",
                section_chunks[idx : idx + 3],
                {
                    "seed_para_id": section_chunks[idx + 1].uid,
                    "window": 3,
                    "section_path": section_path,
                },
            )
        if sum(1 for c in candidates if c.candidate_type == "local_chain") >= max_local_candidates:
            break

    section_groups = _group_sections_by_role(chunks_by_section)
    bridge_pairs = [
        ("introduction", "method"),
        ("method", "experiment"),
        ("method", "conclusion"),
        ("hypothesis", "result"),
    ]
    for left_role, right_role in bridge_pairs:
        left_chunks = section_groups.get(left_role, [])
        right_chunks = section_groups.get(right_role, [])
        if not left_chunks or not right_chunks:
            continue
        for left in left_chunks[:2]:
            for right in right_chunks[:2]:
                if left.path == right.path:
                    continue
                add_candidate(
                    "section_bridge",
                    [left, right],
                    {
                        "bridge_roles": [left_role, right_role],
                        "seed_para_id": left.uid,
                    },
                )
                if sum(1 for c in candidates if c.candidate_type == "section_bridge") >= max_section_bridge_candidates:
                    break
            if sum(1 for c in candidates if c.candidate_type == "section_bridge") >= max_section_bridge_candidates:
                break

    if embedder is not None and chunks:
        try:
            texts = [chunk.to_context_text() for chunk in chunks]
            embeddings = embedder.embed_texts(texts)
            semantic_pairs: List[Tuple[float, int, int]] = []
            for i in range(len(chunks)):
                for j in range(i + 1, len(chunks)):
                    if chunks[i].path == chunks[j].path:
                        continue
                    similarity = cosine_similarity(embeddings[i], embeddings[j])
                    if similarity >= semantic_similarity_threshold:
                        semantic_pairs.append((similarity, i, j))
            semantic_pairs.sort(reverse=True)
            for similarity, i, j in semantic_pairs[:max_semantic_bridge_candidates]:
                add_candidate(
                    "semantic_bridge",
                    [chunks[i], chunks[j]],
                    {
                        "seed_para_id": chunks[i].uid,
                        "semantic_similarity": similarity,
                    },
                )
        except Exception:
            pass

    return candidates


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _coarse_priority_score(chunk: ParagraphChunk) -> float:
    text = chunk.paragraph_text
    score = len(text) / 500.0
    if chunk.depth <= 2:
        score += 0.2
    if _looks_formula_only(text):
        score -= 0.8
    if _looks_visual_dependency(text):
        score -= 0.5
    return score


def _coarse_filter_reasons(text: str) -> List[str]:
    lowered = " ".join(text.lower().split())
    reasons: List[str] = []
    if len(text.strip()) < 120:
        reasons.append("too_short")
    if "the rest of the paper" in lowered or "the paper is organized as follows" in lowered:
        reasons.append("organizational_boilerplate")
    if _looks_citation_heap(lowered):
        reasons.append("citation_heavy")
    if _looks_formula_only(text):
        reasons.append("formula_fragment")
    if _looks_visual_dependency(lowered):
        reasons.append("visual_dependency")
    if _looks_generic_section_intro(lowered):
        reasons.append("section_intro")
    return reasons


def _looks_citation_heap(text: str) -> bool:
    return text.count("bibref") >= 3 or len(re.findall(r"\[[0-9,\s]+\]", text)) >= 3


def _looks_formula_only(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 30:
        return False
    symbol_count = len(re.findall(r"[$=+\\_^{}()<>/]", compact))
    return symbol_count / max(len(compact), 1) > 0.18


def _looks_visual_dependency(text: str) -> bool:
    markers = ("figure ", "fig. ", "table ", "shown in fig", "as shown in", "see fig", "see table")
    return any(marker in text for marker in markers)


def _looks_generic_section_intro(text: str) -> bool:
    markers = (
        "in this section",
        "we describe",
        "we present",
        "we briefly describe",
        "section 2",
        "section 3",
        "the following section",
    )
    if any(marker in text for marker in markers) and len(text.split()) < 60:
        return True
    return False


def _group_sections_by_role(
    chunks_by_section: Dict[str, List[ParagraphChunk]]
) -> Dict[str, List[ParagraphChunk]]:
    grouped: Dict[str, List[ParagraphChunk]] = defaultdict(list)
    for section_path, chunks in chunks_by_section.items():
        role = _section_role(section_path)
        ranked = sorted(chunks, key=lambda chunk: chunk.coarse_score, reverse=True)
        grouped[role].extend(ranked[:2])
        if role == "experiment":
            grouped["result"].extend(ranked[:2])
    return grouped


def _section_role(section_path: str) -> str:
    lowered = section_path.lower()
    if any(token in lowered for token in INTRO_PATTERNS):
        return "introduction"
    if any(token in lowered for token in METHOD_PATTERNS):
        return "method"
    if any(token in lowered for token in EXPERIMENT_PATTERNS):
        return "experiment"
    if any(token in lowered for token in CONCLUSION_PATTERNS):
        return "conclusion"
    if any(token in lowered for token in HYPOTHESIS_PATTERNS):
        return "hypothesis"
    return "other"
