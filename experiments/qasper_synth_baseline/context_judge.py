from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List

from pydantic import BaseModel

from context_builder import CandidateContext


JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", re.DOTALL)


class ContextJudgeResponse(BaseModel):
    answerability: float
    reasoning_potential: float
    complementarity: float
    natural_question_likelihood: float
    visual_dependency_risk: float
    cross_doc_consistency: float
    question_style: str
    why: str


@dataclass
class JudgedContext:
    candidate_id: str
    doc_id: str
    title: str
    source_doc_ids: List[str]
    source_titles: List[str]
    candidate_type: str
    section_paths: List[str]
    paragraph_uids: List[str]
    texts: List[str]
    metadata: Dict
    answerability: float
    reasoning_potential: float
    complementarity: float
    natural_question_likelihood: float
    visual_dependency_risk: float
    cross_doc_consistency: float
    overall_score: float
    question_style: str
    why: str
    should_keep: bool
    target_question_style: str
    difficulty_target: str
    avoid: List[str]


class ContextJudge:
    def __init__(self, critic_model, keep_threshold: float = 0.65):
        self.critic_model = critic_model
        self.keep_threshold = keep_threshold

    def judge_context(self, candidate: CandidateContext) -> JudgedContext:
        prompt = build_context_judge_prompt(candidate)
        response = self.critic_model.generate(prompt, schema=ContextJudgeResponse)
        overall_score = compute_overall_score(response)
        question_style = response.question_style.strip() or _default_question_style(
            candidate.candidate_type
        )
        should_keep = overall_score >= self.keep_threshold
        return JudgedContext(
            candidate_id=candidate.candidate_id,
            doc_id=candidate.doc_id,
            title=candidate.title,
            source_doc_ids=candidate.source_doc_ids,
            source_titles=candidate.source_titles,
            candidate_type=candidate.candidate_type,
            section_paths=candidate.section_paths,
            paragraph_uids=candidate.paragraph_uids,
            texts=candidate.texts,
            metadata=candidate.metadata,
            answerability=response.answerability,
            reasoning_potential=response.reasoning_potential,
            complementarity=response.complementarity,
            natural_question_likelihood=response.natural_question_likelihood,
            visual_dependency_risk=response.visual_dependency_risk,
            cross_doc_consistency=response.cross_doc_consistency,
            overall_score=overall_score,
            question_style=question_style,
            why=response.why.strip(),
            should_keep=should_keep,
            target_question_style=question_style,
            difficulty_target=_difficulty_target(overall_score),
            avoid=[
                "simple definition question",
                "single sentence paraphrase",
                "question requiring figures/tables",
            ],
        )


def compute_overall_score(response: ContextJudgeResponse) -> float:
    score = (
        0.28 * response.answerability
        + 0.30 * response.reasoning_potential
        + 0.22 * response.complementarity
        + 0.20 * response.natural_question_likelihood
        + 0.12 * response.cross_doc_consistency
        - 0.25 * response.visual_dependency_risk
    )
    return max(0.0, min(1.0, score))


def build_context_judge_prompt(candidate: CandidateContext) -> str:
    texts = "\n\n".join(
        f"Paragraph {idx + 1}:\n{text}"
        for idx, text in enumerate(candidate.texts)
    )
    return f"""You are judging whether a context is good for generating a high-quality QASPER-style question.

Document title: {candidate.title}
Anchor document id: {candidate.doc_id}
Source document ids: {candidate.source_doc_ids}
Source titles: {candidate.source_titles}
Context type: {candidate.candidate_type}
Section paths: {candidate.section_paths}

Evaluate the context on these dimensions from 0 to 1:
1. answerability: can this context support a specific question and answer?
2. reasoning_potential: does answering require combining multiple paragraphs rather than reading just one sentence?
3. complementarity: are the paragraphs complementary rather than repetitive?
4. natural_question_likelihood: could a human naturally ask a meaningful question from this context?
5. visual_dependency_risk: does the context depend on figures, tables, or missing visual references?
6. cross_doc_consistency: if this context spans multiple documents, are they clearly in the same problem space and meaningfully connectable? If it is single-document, use 1.0.

Return strict JSON only. Do not include markdown.

JSON schema:
{{
  "answerability": 0.0,
  "reasoning_potential": 0.0,
  "complementarity": 0.0,
  "natural_question_likelihood": 0.0,
  "visual_dependency_risk": 0.0,
  "cross_doc_consistency": 0.0,
  "question_style": "cross-section reasoning",
  "why": "Short explanation."
}}

Use "question_style" values like:
- "local reasoning"
- "cross-section reasoning"
- "semantic bridge reasoning"
- "method-result reasoning"
- "cross-document reasoning"

Context:
{texts}
"""


def _default_question_style(candidate_type: str) -> str:
    mapping = {
        "local_chain": "local reasoning",
        "section_bridge": "cross-section reasoning",
        "semantic_bridge": "semantic bridge reasoning",
        "cross_doc_bridge": "cross-document reasoning",
    }
    return mapping.get(candidate_type, "multi-paragraph reasoning")


def _difficulty_target(overall_score: float) -> str:
    if overall_score >= 0.82:
        return "hard"
    if overall_score >= 0.65:
        return "medium-hard"
    return "medium"
