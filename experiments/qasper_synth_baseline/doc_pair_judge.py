from __future__ import annotations

from dataclasses import dataclass
from typing import List

from pydantic import BaseModel

from context_builder import DocProfile


class DocPairJudgeResponse(BaseModel):
    same_task_score: float
    concept_overlap_score: float
    method_family_overlap_score: float
    bridgeability_score: float
    redundancy_risk: float
    shared_concepts: List[str]
    bridge_type: str
    reason: str


@dataclass
class JudgedDocPair:
    anchor_doc_id: str
    candidate_doc_id: str
    anchor_title: str
    candidate_title: str
    same_task_score: float
    concept_overlap_score: float
    method_family_overlap_score: float
    bridgeability_score: float
    redundancy_risk: float
    overall_score: float
    shared_concepts: List[str]
    bridge_type: str
    reason: str
    should_keep: bool
    should_keep_strict: bool
    should_keep_exploratory: bool


class DocPairJudge:
    def __init__(
        self,
        critic_model,
        keep_threshold: float = 0.68,
        exploratory_keep_threshold: float = 0.40,
    ):
        self.critic_model = critic_model
        self.keep_threshold = keep_threshold
        self.exploratory_keep_threshold = exploratory_keep_threshold

    def judge_pair(
        self,
        anchor: DocProfile,
        candidate: DocProfile,
    ) -> JudgedDocPair:
        prompt = build_doc_pair_judge_prompt(anchor, candidate)
        response = self.critic_model.generate(prompt, schema=DocPairJudgeResponse)
        overall_score = compute_overall_score(response)
        should_keep_strict = overall_score >= self.keep_threshold and (
            response.same_task_score >= 0.55
            or response.concept_overlap_score >= 0.70
        )
        should_keep_exploratory = overall_score >= self.exploratory_keep_threshold and (
            response.bridgeability_score >= 0.30
            or response.concept_overlap_score >= 0.40
            or response.same_task_score >= 0.30
        )
        return JudgedDocPair(
            anchor_doc_id=anchor.doc_id,
            candidate_doc_id=candidate.doc_id,
            anchor_title=anchor.title,
            candidate_title=candidate.title,
            same_task_score=response.same_task_score,
            concept_overlap_score=response.concept_overlap_score,
            method_family_overlap_score=response.method_family_overlap_score,
            bridgeability_score=response.bridgeability_score,
            redundancy_risk=response.redundancy_risk,
            overall_score=overall_score,
            shared_concepts=[concept.strip() for concept in response.shared_concepts if concept.strip()],
            bridge_type=response.bridge_type.strip(),
            reason=response.reason.strip(),
            should_keep=should_keep_strict,
            should_keep_strict=should_keep_strict,
            should_keep_exploratory=should_keep_exploratory,
        )


def compute_overall_score(response: DocPairJudgeResponse) -> float:
    score = (
        0.30 * response.same_task_score
        + 0.25 * response.concept_overlap_score
        + 0.20 * response.method_family_overlap_score
        + 0.35 * response.bridgeability_score
        - 0.25 * response.redundancy_risk
    )
    return max(0.0, min(1.0, score))


def build_doc_pair_judge_prompt(anchor: DocProfile, candidate: DocProfile) -> str:
    return f"""You are evaluating whether two research papers can be naturally combined into a multi-document QA context.

Judge whether a question that requires information from BOTH papers would feel natural, useful, and non-forced.

Be strict:
- Do NOT give high scores just because both papers are in the same broad field.
- Prefer pairs that share a task, a concrete problem, a key concept, or a complementary method/result relation.
- Penalize pairs that are topic-adjacent but do not create meaningful information gain when combined.
- If the pair would create a forced or artificial cross-document question, give low scores.

Return JSON only.

JSON schema:
{{
  "same_task_score": 0.0,
  "concept_overlap_score": 0.0,
  "method_family_overlap_score": 0.0,
  "bridgeability_score": 0.0,
  "redundancy_risk": 0.0,
  "shared_concepts": ["concept 1", "concept 2"],
  "bridge_type": "same-task complementary",
  "reason": "Short explanation."
}}

Anchor paper:
Doc ID: {anchor.doc_id}
Title: {anchor.title}
Task: {anchor.task}
Problem: {anchor.problem}
Method family: {anchor.method_family}
Datasets/resources: {anchor.datasets_or_resources}
Key concepts: {anchor.key_concepts}
Summary: {anchor.summary_text}
Keywords: {anchor.keywords}
Sections: {anchor.section_titles}

Candidate paper:
Doc ID: {candidate.doc_id}
Title: {candidate.title}
Task: {candidate.task}
Problem: {candidate.problem}
Method family: {candidate.method_family}
Datasets/resources: {candidate.datasets_or_resources}
Key concepts: {candidate.key_concepts}
Summary: {candidate.summary_text}
Keywords: {candidate.keywords}
Sections: {candidate.section_titles}
"""
