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
    source_doc_ids: List[str]
    source_titles: List[str]
    candidate_type: str
    section_paths: List[str]
    paragraph_uids: List[str]
    texts: List[str]
    metadata: Dict


@dataclass
class DocProfile:
    doc_id: str
    title: str
    summary_text: str
    keywords: List[str]
    section_titles: List[str]
    task: str
    problem: str
    method_family: List[str]
    datasets_or_resources: List[str]
    key_concepts: List[str]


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
    max_cross_doc_bridge_candidates: int = 0,
    related_docs: Optional[Dict[str, List[ParagraphChunk]]] = None,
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
        merged_metadata = dict(metadata)
        merged_metadata["paragraph_orders"] = [chunk.order for chunk in selected]
        merged_metadata["paragraph_depths"] = [chunk.depth for chunk in selected]
        candidate = CandidateContext(
            doc_id=selected[0].doc_id,
            candidate_id=f"{selected[0].doc_id}_ctx_{len(seen_keys):03d}",
            title=selected[0].title,
            source_doc_ids=sorted({chunk.doc_id for chunk in selected}),
            source_titles=_ordered_unique([chunk.title for chunk in selected]),
            candidate_type=candidate_type,
            section_paths=[chunk.path for chunk in selected],
            paragraph_uids=[chunk.uid for chunk in selected],
            texts=[chunk.to_context_text() for chunk in selected],
            metadata=merged_metadata,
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

    if related_docs and max_cross_doc_bridge_candidates > 0:
        cross_doc_candidates = build_cross_doc_bridge_candidates(
            anchor_chunks=chunks,
            related_docs=related_docs,
            max_cross_doc_bridge_candidates=max_cross_doc_bridge_candidates,
        )
        for candidate in cross_doc_candidates:
            key = (candidate.candidate_type, tuple(candidate.paragraph_uids))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            candidates.append(candidate)

    return candidates


def build_doc_profiles(
    chunks_by_doc: Dict[str, List[ParagraphChunk]]
) -> Dict[str, DocProfile]:
    profiles: Dict[str, DocProfile] = {}
    for doc_id, chunks in chunks_by_doc.items():
        ordered = sorted(chunks, key=lambda chunk: chunk.order)
        title = ordered[0].title if ordered else doc_id
        summary_parts = []
        for chunk in ordered:
            if len(summary_parts) >= 4:
                break
            if "introduction" in chunk.path.lower() or chunk.depth <= 2:
                summary_parts.append(chunk.paragraph_text)
        if not summary_parts:
            summary_parts = [chunk.paragraph_text for chunk in ordered[:4]]
        summary_text = "\n".join(summary_parts)
        section_titles = _ordered_unique(
            [chunk.path for chunk in ordered if chunk.path]
        )
        profile_text = " ".join([title, summary_text] + section_titles)
        keywords = _extract_profile_keywords(profile_text)
        task = _infer_task(title, summary_text, section_titles)
        problem = _infer_problem(summary_text, ordered)
        method_family = _infer_method_family(summary_text, section_titles, ordered)
        datasets_or_resources = _infer_datasets_or_resources(summary_text, ordered)
        key_concepts = _ordered_unique(
            keywords + _extract_profile_keywords(summary_text, limit=6)
        )[:10]
        profiles[doc_id] = DocProfile(
            doc_id=doc_id,
            title=title,
            summary_text=summary_text,
            keywords=keywords,
            section_titles=section_titles,
            task=task,
            problem=problem,
            method_family=method_family,
            datasets_or_resources=datasets_or_resources,
            key_concepts=key_concepts,
        )
    return profiles


def build_profile_text(profile: DocProfile) -> str:
    return (
        f"Title: {profile.title}\n"
        f"Task: {profile.task}\n"
        f"Problem: {profile.problem}\n"
        f"Method family: {', '.join(profile.method_family)}\n"
        f"Datasets/resources: {', '.join(profile.datasets_or_resources)}\n"
        f"Key concepts: {', '.join(profile.key_concepts)}\n"
        f"Summary:\n{profile.summary_text}"
    )


def embed_doc_profiles(
    profiles: Dict[str, DocProfile],
    embedder,
) -> Tuple[List[str], List[List[float]]]:
    doc_ids = list(profiles.keys())
    texts = [build_profile_text(profiles[doc_id]) for doc_id in doc_ids]
    return doc_ids, embedder.embed_texts(texts)


def group_similar_docs(
    profiles: Dict[str, DocProfile],
    embedder,
    top_k_related_docs: int,
) -> Dict[str, List[str]]:
    if top_k_related_docs <= 0 or len(profiles) <= 1:
        return {doc_id: [] for doc_id in profiles}

    doc_ids, embeddings = embed_doc_profiles(profiles, embedder)
    related: Dict[str, List[str]] = {}
    for i, doc_id in enumerate(doc_ids):
        scored = []
        for j, other_doc_id in enumerate(doc_ids):
            if i == j:
                continue
            similarity = cosine_similarity(embeddings[i], embeddings[j])
            scored.append((similarity, other_doc_id))
        scored.sort(reverse=True)
        related[doc_id] = [other for _, other in scored[:top_k_related_docs]]
    return related


def build_similarity_rankings(
    profiles: Dict[str, DocProfile],
    embedder,
) -> Tuple[Dict[str, List[Tuple[float, str]]], Dict[str, List[float]]]:
    if not profiles:
        return {}, {}

    doc_ids, embeddings = embed_doc_profiles(profiles, embedder)
    embedding_map = {doc_id: embeddings[idx] for idx, doc_id in enumerate(doc_ids)}
    rankings: Dict[str, List[Tuple[float, str]]] = {}
    for i, doc_id in enumerate(doc_ids):
        scored = []
        for j, other_doc_id in enumerate(doc_ids):
            if i == j:
                continue
            scored.append((cosine_similarity(embeddings[i], embeddings[j]), other_doc_id))
        scored.sort(reverse=True)
        rankings[doc_id] = scored
    return rankings, embedding_map


def build_topic_clusters(
    profiles: Dict[str, DocProfile],
    embedder,
    similarity_threshold: float = 0.42,
) -> Tuple[Dict[str, List[str]], Dict[str, int], Dict[int, List[str]]]:
    rankings, _ = build_similarity_rankings(profiles, embedder)
    adjacency: Dict[str, List[str]] = {doc_id: [] for doc_id in profiles}
    for doc_id, scored in rankings.items():
        for similarity, other_doc_id in scored:
            if similarity < similarity_threshold:
                break
            adjacency[doc_id].append(other_doc_id)

    cluster_by_doc: Dict[str, int] = {}
    members_by_cluster: Dict[int, List[str]] = {}
    next_cluster_id = 0
    for doc_id in profiles:
        if doc_id in cluster_by_doc:
            continue
        stack = [doc_id]
        members = []
        while stack:
            current = stack.pop()
            if current in cluster_by_doc:
                continue
            cluster_by_doc[current] = next_cluster_id
            members.append(current)
            for neighbor in adjacency.get(current, []):
                if neighbor not in cluster_by_doc:
                    stack.append(neighbor)
            for other_doc_id, other_neighbors in adjacency.items():
                if current in other_neighbors and other_doc_id not in cluster_by_doc:
                    stack.append(other_doc_id)
        members_by_cluster[next_cluster_id] = sorted(members)
        next_cluster_id += 1
    cluster_members_by_doc = {
        doc_id: members_by_cluster[cluster_by_doc[doc_id]]
        for doc_id in profiles
    }
    return cluster_members_by_doc, cluster_by_doc, members_by_cluster


def group_similar_docs_in_clusters(
    profiles: Dict[str, DocProfile],
    embedder,
    top_k_related_docs: int,
    cluster_similarity_threshold: float = 0.42,
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, int]]:
    rankings, _ = build_similarity_rankings(profiles, embedder)
    cluster_members_by_doc, cluster_by_doc, _ = build_topic_clusters(
        profiles=profiles,
        embedder=embedder,
        similarity_threshold=cluster_similarity_threshold,
    )
    related: Dict[str, List[str]] = {}
    for doc_id, scored in rankings.items():
        cluster_members = set(cluster_members_by_doc.get(doc_id, []))
        related[doc_id] = [
            other_doc_id
            for _, other_doc_id in scored
            if other_doc_id in cluster_members
        ][:top_k_related_docs]
    return related, cluster_members_by_doc, cluster_by_doc


def build_seed_recall_groups(
    profiles: Dict[str, DocProfile],
    embedder,
    seed_doc_id: str,
    top_k_candidates: int,
) -> Tuple[Dict[str, List[str]], List[str]]:
    if seed_doc_id not in profiles:
        raise ValueError(f"Seed doc id not found: {seed_doc_id}")
    rankings, _ = build_similarity_rankings(profiles, embedder)
    recalled = [
        other_doc_id
        for _, other_doc_id in rankings.get(seed_doc_id, [])
    ][:top_k_candidates]
    related = {doc_id: [] for doc_id in profiles}
    related[seed_doc_id] = recalled
    return related, [seed_doc_id] + recalled


def build_cross_doc_bridge_candidates(
    anchor_chunks: List[ParagraphChunk],
    related_docs: Dict[str, List[ParagraphChunk]],
    max_cross_doc_bridge_candidates: int,
) -> List[CandidateContext]:
    if not anchor_chunks or not related_docs:
        return []

    anchor_doc_id = anchor_chunks[0].doc_id
    candidates: List[CandidateContext] = []
    seen = set()
    anchor_sections = _group_sections_by_role(_group_by_section(anchor_chunks))

    bridge_patterns = [
        ("problem_method", "introduction", "method"),
        ("method_limitation", "method", "conclusion"),
        ("concept_bridge", "other", "method"),
    ]

    for related_doc_id, related_chunks in related_docs.items():
        related_sections = _group_sections_by_role(_group_by_section(related_chunks))
        for bridge_name, left_role, right_role in bridge_patterns:
            left_candidates = anchor_sections.get(left_role, []) or anchor_chunks[:2]
            right_candidates = related_sections.get(right_role, []) or related_chunks[:2]
            for left in left_candidates[:2]:
                for right in right_candidates[:2]:
                    if left.doc_id == right.doc_id:
                        continue
                    paragraph_uids = (left.uid, right.uid)
                    if paragraph_uids in seen:
                        continue
                    seen.add(paragraph_uids)
                    candidates.append(
                        CandidateContext(
                            doc_id=anchor_doc_id,
                            candidate_id=f"{anchor_doc_id}_ctx_cross_{len(candidates)+1:03d}",
                            title=f"{left.title} + {right.title}",
                            source_doc_ids=[left.doc_id, right.doc_id],
                            source_titles=_ordered_unique([left.title, right.title]),
                            candidate_type="cross_doc_bridge",
                            section_paths=[left.path, right.path],
                            paragraph_uids=[left.uid, right.uid],
                            texts=[left.to_context_text(), right.to_context_text()],
                            metadata={
                                "bridge_pattern": bridge_name,
                                "anchor_doc_id": anchor_doc_id,
                                "related_doc_id": related_doc_id,
                                "paragraph_orders": [left.order, right.order],
                                "paragraph_depths": [left.depth, right.depth],
                            },
                        )
                    )
                    if len(candidates) >= max_cross_doc_bridge_candidates:
                        return candidates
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


def _group_by_section(
    chunks: List[ParagraphChunk]
) -> Dict[str, List[ParagraphChunk]]:
    grouped: Dict[str, List[ParagraphChunk]] = defaultdict(list)
    for chunk in sorted(chunks, key=lambda item: item.order):
        grouped[chunk.path].append(chunk)
    return grouped


def _ordered_unique(values: List[str]) -> List[str]:
    seen = set()
    ordered = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _extract_profile_keywords(text: str, limit: int = 8) -> List[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "this",
        "to",
        "using",
        "we",
        "with",
        "paper",
        "study",
        "results",
        "result",
        "method",
        "methods",
        "model",
        "models",
        "approach",
        "approaches",
        "introduction",
        "conclusion",
        "experiment",
        "experiments",
        "analysis",
        "data",
    }
    counts: Dict[str, int] = defaultdict(int)
    for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text.lower()):
        if token.startswith("bibref"):
            continue
        if token in stopwords:
            continue
        counts[token] += 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [token for token, _ in ranked[:limit]]


def _infer_task(title: str, summary_text: str, section_titles: List[str]) -> str:
    text = " ".join([title, summary_text] + section_titles).lower()
    task_patterns = [
        ("question answering", "question answering"),
        ("dialog systems", "dialog systems"),
        ("text classification", "text classification"),
        ("argumentation mining", "argumentation mining"),
        ("summarization evaluation", "summarization evaluation"),
        ("summarization", "summarization"),
        ("semantic role induction", "semantic role induction"),
        ("semantic role labeling", "semantic role labeling"),
        ("prepositional attachment disambiguation", "prepositional attachment disambiguation"),
        ("document clustering", "document clustering"),
        ("quality evaluation", "text quality evaluation"),
        ("persuasion prediction", "persuasion prediction"),
        ("debate analysis", "debate analysis"),
    ]
    for pattern, label in task_patterns:
        if pattern in text:
            return label
    keywords = _extract_profile_keywords(text, limit=4)
    return " / ".join(keywords) if keywords else "unknown NLP task"


def _infer_problem(summary_text: str, chunks: List[ParagraphChunk]) -> str:
    for chunk in chunks:
        lowered = chunk.paragraph_text.lower()
        if any(token in lowered for token in ("we address", "we study", "we investigate", "this paper", "we propose")):
            return _truncate_sentence(chunk.paragraph_text)
    return _truncate_sentence(summary_text)


def _infer_method_family(
    summary_text: str,
    section_titles: List[str],
    chunks: List[ParagraphChunk],
) -> List[str]:
    text = " ".join([summary_text] + section_titles + [chunk.paragraph_text for chunk in chunks[:6]]).lower()
    methods = []
    method_patterns = [
        ("bayesian", "bayesian modeling"),
        ("embedding", "embedding-based"),
        ("word embeddings", "embedding-based"),
        ("encoder-decoder", "encoder-decoder"),
        ("attention", "attention-based"),
        ("classification", "classification"),
        ("clustering", "clustering"),
        ("regularization", "regularization"),
        ("generalized expectation", "generalized expectation"),
        ("semantic fingerprint", "semantic fingerprint"),
        ("alignment", "alignment-based"),
        ("dialog", "dialog-based"),
        ("annotation", "annotation/labeling"),
    ]
    for pattern, label in method_patterns:
        if pattern in text and label not in methods:
            methods.append(label)
    return methods[:6] or ["unspecified NLP method"]


def _infer_datasets_or_resources(
    summary_text: str,
    chunks: List[ParagraphChunk],
) -> List[str]:
    text = " ".join([summary_text] + [chunk.paragraph_text for chunk in chunks[:8]])
    explicit_resources = []
    lowered = text.lower()
    canonical_markers = [
        ("freebase", "Freebase"),
        ("wikidata", "Wikidata"),
        ("wikipedia", "Wikipedia"),
        ("rouge", "ROUGE"),
        ("qasper", "QASPER"),
        ("oxford-style debate", "Oxford-style debates"),
        ("oxford style debate", "Oxford-style debates"),
        ("knowledge base", "knowledge base"),
        ("parallel corpora", "parallel corpora"),
        ("comparable corpora", "comparable corpora"),
        ("scientific articles", "scientific articles"),
        ("academic texts", "academic texts"),
        ("medical articles", "medical articles"),
        ("web discourse", "web discourse"),
        ("user-generated web discourse", "user-generated web discourse"),
    ]
    for marker, label in canonical_markers:
        if marker in lowered:
            explicit_resources.append(label)

    phrase_matches = re.findall(
        r"\b([A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+){0,3}\s+(?:dataset|datasets|corpus|corpora|benchmark|benchmarks|kb|article|articles|debates))\b",
        text,
        flags=re.IGNORECASE,
    )
    explicit_resources.extend(match.strip() for match in phrase_matches)
    return _ordered_unique(explicit_resources)[:6]


def _extract_named_resources(text: str) -> List[str]:
    return []


def _truncate_sentence(text: str, limit: int = 240) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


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
