#!/usr/bin/env python3
import argparse
import asyncio
import httpx
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_VENDOR_DIR = (
    REPO_ROOT / "experiments" / "deepeval_oe_test" / "vendor"
)
if DEFAULT_VENDOR_DIR.exists():
    sys.path.append(str(DEFAULT_VENDOR_DIR))

from dotenv import load_dotenv
from pydantic import BaseModel

from deepeval.metrics.utils import (
    initialize_embedding_model,
    initialize_model,
    is_native_model,
    trimAndLoadJson,
)
from deepeval.models import (
    DeepEvalBaseEmbeddingModel,
    DeepEvalBaseLLM,
    OpenAIEmbeddingModel,
)
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig
from deepeval.synthesizer.templates.template import FilterTemplate
from openai import AsyncOpenAI, OpenAI
from sentence_transformers import SentenceTransformer

import context_builder as qasper_context_builder
import context_judge as qasper_context_judge
import context_selector as qasper_context_selector


class ContextScore(BaseModel):
    clarity: float
    depth: float
    structure: float
    relevance: float


JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", re.DOTALL)


def get_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def get_env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


DEFAULT_REQUEST_RETRIES = max(1, get_env_int("QASPER_SYNTH_RETRIES", 6))
DEFAULT_TIMEOUT = max(
    5.0, get_env_float("QASPER_SYNTH_TIMEOUT_SECONDS", 120.0)
)
DEFAULT_CONNECT_TIMEOUT = max(
    1.0, get_env_float("QASPER_SYNTH_CONNECT_TIMEOUT_SECONDS", 20.0)
)
DEFAULT_RETRY_BASE = max(
    0.0, get_env_float("QASPER_SYNTH_RETRY_BASE_SECONDS", 3.0)
)
DEFAULT_RETRY_MAX = max(
    DEFAULT_RETRY_BASE,
    get_env_float("QASPER_SYNTH_RETRY_MAX_SECONDS", 30.0),
)
DEFAULT_RETRY_JITTER = max(
    0.0, get_env_float("QASPER_SYNTH_RETRY_JITTER_SECONDS", 1.0)
)
DEFAULT_MIN_REQUEST_INTERVAL = max(
    0.0,
    get_env_float("QASPER_SYNTH_MIN_REQUEST_INTERVAL_SECONDS", 0.0),
)


def normalize_base_url(base_url: Optional[str]) -> Optional[str]:
    if not base_url:
        return None
    base_url = base_url.strip().rstrip("/")
    if not base_url:
        return None
    parsed = urlparse(base_url)
    path = parsed.path.rstrip("/")
    if not path:
        return base_url + "/v1"
    return base_url


def create_sync_http_client() -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(DEFAULT_TIMEOUT, connect=DEFAULT_CONNECT_TIMEOUT),
        trust_env=False,
    )


def create_async_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(DEFAULT_TIMEOUT, connect=DEFAULT_CONNECT_TIMEOUT),
        trust_env=False,
    )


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
    return re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", text)


def robust_json_loads(text: str):
    candidate = _extract_json_candidate(text)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        repaired = _repair_json_string(candidate)
        return json.loads(repaired)


class OpenAICompatibleJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        max_retries: int = DEFAULT_REQUEST_RETRIES,
        retry_base_seconds: float = DEFAULT_RETRY_BASE,
        retry_max_seconds: float = DEFAULT_RETRY_MAX,
        retry_jitter_seconds: float = DEFAULT_RETRY_JITTER,
        min_request_interval_seconds: float = DEFAULT_MIN_REQUEST_INTERVAL,
    ):
        self._model_name = model
        self._api_key = api_key
        self._base_url = normalize_base_url(base_url)
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._retry_base_seconds = retry_base_seconds
        self._retry_max_seconds = retry_max_seconds
        self._retry_jitter_seconds = retry_jitter_seconds
        self._min_request_interval_seconds = min_request_interval_seconds
        self._sync_client = None
        self._async_client = None
        self._last_request_at = 0.0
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
                max_retries=0,
                http_client=create_sync_http_client(),
            )
        return self._sync_client

    def _get_async_client(self) -> AsyncOpenAI:
        if self._async_client is None:
            self._async_client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                max_retries=0,
                http_client=create_async_http_client(),
            )
        return self._async_client

    def _sleep_before_request(self):
        if self._min_request_interval_seconds <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_request_at
        if elapsed < self._min_request_interval_seconds:
            time.sleep(self._min_request_interval_seconds - elapsed)

    async def _async_sleep_before_request(self):
        if self._min_request_interval_seconds <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_request_at
        if elapsed < self._min_request_interval_seconds:
            await asyncio.sleep(self._min_request_interval_seconds - elapsed)

    def _next_retry_sleep_seconds(self, attempt: int) -> float:
        sleep_seconds = min(
            self._retry_base_seconds * (2 ** (attempt - 1)),
            self._retry_max_seconds,
        )
        if self._retry_jitter_seconds > 0:
            sleep_seconds += random.uniform(0, self._retry_jitter_seconds)
        return sleep_seconds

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
                self._sleep_before_request()
                response = self._get_sync_client().chat.completions.create(
                    model=self._model_name,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                )
                self._last_request_at = time.monotonic()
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
                self._last_request_at = time.monotonic()
                if attempt == self._max_retries:
                    raise
                sleep_seconds = self._next_retry_sleep_seconds(attempt)
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)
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
                await self._async_sleep_before_request()
                response = await self._get_async_client().chat.completions.create(
                    model=self._model_name,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                )
                self._last_request_at = time.monotonic()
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
                self._last_request_at = time.monotonic()
                if attempt == self._max_retries:
                    raise
                sleep_seconds = self._next_retry_sleep_seconds(attempt)
                if sleep_seconds > 0:
                    await asyncio.sleep(sleep_seconds)
        raise last_error


class LocalSentenceTransformerEmbeddingModel(DeepEvalBaseEmbeddingModel):
    def __init__(self, model_path: Union[str, Path]):
        self._model_path = str(model_path)
        self._model = None
        super().__init__(self._model_path)

    def load_model(self):
        if self._model is None:
            self._model = SentenceTransformer(self._model_path)
        return self._model

    def get_model_name(self):
        return self._model_path

    def embed_text(self, text: str) -> List[float]:
        model = self.load_model()
        vector = model.encode([text], normalize_embeddings=True)[0]
        return vector.tolist()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        model = self.load_model()
        vectors = model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    async def a_embed_text(self, text: str) -> List[float]:
        return self.embed_text(text)

    async def a_embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self.embed_texts(texts)


@dataclass
class ParagraphChunk:
    uid: str
    doc_id: str
    split: str
    title: str
    path: str
    paragraph_index: int
    paragraph_text: str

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
class BuiltContext:
    context_id: str
    doc_id: str
    title: str
    seed_chunk_uid: str
    seed_score: float
    context_chunk_uids: List[str]
    context_paths: List[str]
    context_texts: List[str]
    context_size: int
    similarity_scores: List[float]


def load_env() -> None:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(SCRIPT_DIR / ".env", override=True)


def read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def iter_paragraph_chunks(
    nested_doc: Dict,
    min_paragraph_chars: int,
) -> Iterable[ParagraphChunk]:
    doc_id = nested_doc["doc_id"]
    split = nested_doc["split"]
    title = nested_doc["title"]

    def walk(nodes: Sequence[Dict]) -> Iterable[ParagraphChunk]:
        for node in nodes:
            path = node.get("path") or node.get("title") or ""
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
                )
            yield from walk(node.get("children", []))

    yield from walk(nested_doc.get("children", []))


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


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class ParagraphContextBuilder:
    def __init__(
        self,
        critic_model: Optional[Union[str, DeepEvalBaseLLM]],
        embedding_model: Optional[
            Union[str, DeepEvalBaseEmbeddingModel]
        ],
        context_quality_threshold: float,
        context_similarity_threshold: float,
        max_retries: int,
        random_seed: int,
    ):
        self.critic_model, self.using_native_model = initialize_model(
            critic_model
        )
        self.embedder: DeepEvalBaseEmbeddingModel = initialize_embedding_model(
            embedding_model
        )
        self.context_quality_threshold = context_quality_threshold
        self.context_similarity_threshold = context_similarity_threshold
        self.max_retries = max_retries
        self.rng = random.Random(random_seed)

    def _generate_schema(self, prompt: str, schema: BaseModel) -> BaseModel:
        if is_native_model(self.critic_model):
            result, _ = self.critic_model.generate(prompt, schema=schema)
            return result
        try:
            return self.critic_model.generate(prompt, schema=schema)
        except TypeError:
            raw = self.critic_model.generate(prompt)
            data = trimAndLoadJson(raw, self)
            return schema(**data)

    def score_context_text(self, text: str) -> Tuple[float, Dict[str, float]]:
        prompt = FilterTemplate.evaluate_context(text)
        score_obj: ContextScore = self._generate_schema(prompt, ContextScore)
        details = {
            "clarity": score_obj.clarity,
            "depth": score_obj.depth,
            "structure": score_obj.structure,
            "relevance": score_obj.relevance,
        }
        avg_score = sum(details.values()) / 4.0
        return avg_score, details

    def select_seed_chunks(
        self,
        chunks: List[ParagraphChunk],
        max_contexts_per_document: int,
    ) -> List[Tuple[int, float, Dict[str, float]]]:
        if not chunks:
            return []
        n_contexts = min(max_contexts_per_document, len(chunks))
        sample_size = (
            n_contexts * self.max_retries
            if len(chunks) >= n_contexts * self.max_retries
            else n_contexts
        )
        sampled_indices = self.rng.sample(range(len(chunks)), sample_size)

        scored: List[Tuple[int, float, Dict[str, float]]] = []
        if len(chunks) < n_contexts * self.max_retries:
            for idx in sampled_indices:
                chunk_text = chunks[idx].to_context_text()
                score, details = self.score_context_text(chunk_text)
                scored.append((idx, score, details))
            return scored

        retry_count = 0
        for idx in sampled_indices:
            chunk_text = chunks[idx].to_context_text()
            score, details = self.score_context_text(chunk_text)
            if score > self.context_quality_threshold:
                scored.append((idx, score, details))
                retry_count = 0
            else:
                retry_count += 1
                if retry_count == self.max_retries:
                    scored.append((idx, score, details))
                    retry_count = 0
            if len(scored) == n_contexts:
                break

        return scored

    def build_doc_contexts(
        self,
        chunks: List[ParagraphChunk],
        max_contexts_per_document: int,
        max_context_size: int,
    ) -> List[BuiltContext]:
        if not chunks:
            return []

        seeded = self.select_seed_chunks(chunks, max_contexts_per_document)
        if not seeded:
            return []

        all_texts = [chunk.to_context_text() for chunk in chunks]
        all_embeddings: Optional[List[List[float]]] = None
        embedding_error: Optional[Exception] = None
        try:
            all_embeddings = self.embedder.embed_texts(all_texts)
        except Exception as exc:
            embedding_error = exc
            print(
                "Embedding lookup failed; falling back to local adjacency-based "
                f"context construction: {exc}"
            )

        built: List[BuiltContext] = []
        for seed_index, seed_score, _ in seeded:
            selected_indices = [seed_index]
            similarity_scores: List[float] = []
            if all_embeddings is not None:
                seed_embedding = all_embeddings[seed_index]
                similar: List[Tuple[float, int]] = []
                for idx, embedding in enumerate(all_embeddings):
                    if idx == seed_index:
                        continue
                    similarity = cosine_similarity(seed_embedding, embedding)
                    if similarity > self.context_similarity_threshold:
                        similar.append((similarity, idx))
                similar.sort(key=lambda item: item[0], reverse=True)

                for similarity, idx in similar[: max(0, max_context_size - 1)]:
                    selected_indices.append(idx)
                    similarity_scores.append(similarity)
            else:
                for idx in self._select_adjacent_indices(
                    chunks=chunks,
                    seed_index=seed_index,
                    max_context_size=max_context_size,
                ):
                    selected_indices.append(idx)
                    similarity_scores.append(0.0)

            context_chunks = [chunks[idx] for idx in selected_indices]
            seed_chunk = chunks[seed_index]
            built.append(
                BuiltContext(
                    context_id=f"{seed_chunk.uid}::ctx",
                    doc_id=seed_chunk.doc_id,
                    title=seed_chunk.title,
                    seed_chunk_uid=seed_chunk.uid,
                    seed_score=seed_score,
                    context_chunk_uids=[chunk.uid for chunk in context_chunks],
                    context_paths=[chunk.path for chunk in context_chunks],
                    context_texts=[
                        chunk.to_context_text() for chunk in context_chunks
                    ],
                    context_size=len(context_chunks),
                    similarity_scores=similarity_scores,
                )
            )
        return built

    def _select_adjacent_indices(
        self,
        chunks: List[ParagraphChunk],
        seed_index: int,
        max_context_size: int,
    ) -> List[int]:
        if max_context_size <= 1:
            return []

        seed_chunk = chunks[seed_index]
        same_section: List[Tuple[int, int]] = []
        for idx, chunk in enumerate(chunks):
            if idx == seed_index:
                continue
            if chunk.section_key() != seed_chunk.section_key():
                continue
            distance = abs(chunk.paragraph_index - seed_chunk.paragraph_index)
            same_section.append((distance, idx))
        same_section.sort(key=lambda item: (item[0], item[1]))

        selected = [idx for _, idx in same_section[: max_context_size - 1]]
        if len(selected) >= max_context_size - 1:
            return selected

        same_doc: List[Tuple[int, int]] = []
        for idx, chunk in enumerate(chunks):
            if idx == seed_index or idx in selected:
                continue
            distance = abs(chunk.paragraph_index - seed_chunk.paragraph_index)
            same_doc.append((distance, idx))
        same_doc.sort(key=lambda item: (item[0], item[1]))

        for _, idx in same_doc:
            selected.append(idx)
            if len(selected) >= max_context_size - 1:
                break
        return selected


def build_run_dir(base_dir: Path, run_name: Optional[str]) -> Path:
    name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qasper paragraph-level baseline synthesizer pipeline."
    )
    parser.add_argument(
        "--nested-jsonl",
        type=Path,
        default=REPO_ROOT / "qasper" / "qasper_all.nested.jsonl",
        help="Path to qasper_all.nested.jsonl.",
    )
    parser.add_argument(
        "--split",
        default="dev",
        choices=["train", "dev", "test"],
        help="Dataset split to process.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional run directory name.",
    )
    parser.add_argument(
        "--doc-id",
        action="append",
        default=[],
        help="Restrict processing to specific doc_id values. Can be passed multiple times.",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=5,
        help="Maximum number of docs to process. Use 0 for all docs in split.",
    )
    parser.add_argument(
        "--min-paragraph-chars",
        type=int,
        default=80,
        help="Drop paragraphs shorter than this many characters.",
    )
    parser.add_argument(
        "--max-contexts-per-document",
        type=int,
        default=2,
        help="Target number of contexts to build per document.",
    )
    parser.add_argument(
        "--max-context-size",
        type=int,
        default=3,
        help="Maximum number of paragraphs per context.",
    )
    parser.add_argument(
        "--context-quality-threshold",
        type=float,
        default=0.5,
        help="Paragraph quality threshold used during seed selection.",
    )
    parser.add_argument(
        "--context-similarity-threshold",
        type=float,
        default=0.35,
        help="Cosine similarity threshold for semantic bridge candidate generation.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Matches DeepEval's candidate sampling multiplier.",
    )
    parser.add_argument(
        "--judge-model",
        default=os.getenv("OPENAI_EVAL_MODEL"),
        help="LLM used for chunk quality scoring and synthesis.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY"),
        help="OpenAI-compatible API key override.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL"),
        help="OpenAI-compatible base URL override.",
    )
    parser.add_argument(
        "--critic-model",
        default=None,
        help="Optional dedicated critic model. Defaults to --judge-model.",
    )
    parser.add_argument(
        "--embedding-model",
        default="text-embedding-3-small",
        help="Embedding model for paragraph similarity retrieval.",
    )
    parser.add_argument(
        "--local-embedding-model-path",
        type=Path,
        default=None,
        help="Optional local SentenceTransformer model directory to use instead of remote embeddings.",
    )
    parser.add_argument(
        "--max-goldens-per-context",
        type=int,
        default=1,
        help="Maximum number of goldens to synthesize per context.",
    )
    parser.add_argument(
        "--num-evolutions",
        type=int,
        default=0,
        help="Number of DeepEval evolutions to apply per qualified input.",
    )
    parser.add_argument(
        "--include-expected-output",
        action="store_true",
        help="Generate expected outputs for synthesized questions.",
    )
    parser.add_argument(
        "--skip-synthesis",
        action="store_true",
        help="Only build paragraph contexts and stop before calling DeepEval.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for candidate sampling.",
    )
    parser.add_argument(
        "--max-local-candidates",
        type=int,
        default=6,
        help="Maximum local-chain candidates per document.",
    )
    parser.add_argument(
        "--max-section-bridge-candidates",
        type=int,
        default=6,
        help="Maximum section-bridge candidates per document.",
    )
    parser.add_argument(
        "--max-semantic-bridge-candidates",
        type=int,
        default=6,
        help="Maximum semantic-bridge candidates per document.",
    )
    parser.add_argument(
        "--context-judge-threshold",
        type=float,
        default=0.65,
        help="Minimum judged overall score for retaining a candidate context.",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=1,
        help="Maximum concurrent synthesis tasks. Use 1 for unstable endpoints.",
    )
    return parser.parse_args()


def main() -> int:
    load_env()
    args = parse_args()

    if not args.judge_model:
        raise SystemExit(
            "No judge model found. Set OPENAI_EVAL_MODEL in .env or pass --judge-model."
        )
    if not args.api_key:
        raise SystemExit(
            "No API key found. Set OPENAI_API_KEY in .env or pass --api-key."
        )

    run_dir = build_run_dir(SCRIPT_DIR, args.run_name)
    api_key = args.api_key
    base_url = normalize_base_url(args.base_url)
    judge_model = OpenAICompatibleJudge(
        model=args.judge_model,
        api_key=api_key,
        base_url=base_url,
    )
    critic_model = (
        OpenAICompatibleJudge(
            model=args.critic_model,
            api_key=api_key,
            base_url=base_url,
        )
        if args.critic_model and args.critic_model != args.judge_model
        else judge_model
    )
    if args.local_embedding_model_path is not None:
        embedding_model = LocalSentenceTransformerEmbeddingModel(
            args.local_embedding_model_path
        )
    else:
        embedding_model = OpenAIEmbeddingModel(
            model=args.embedding_model,
            api_key=api_key,
            base_url=base_url,
            max_retries=0,
            http_client=create_sync_http_client(),
        )

    paragraphs, chunks_by_doc = qasper_context_builder.load_qasper_paragraphs(
        nested_jsonl_path=args.nested_jsonl,
        split=args.split,
        min_paragraph_chars=args.min_paragraph_chars,
        max_docs=args.max_docs,
        doc_ids=set(args.doc_id) if args.doc_id else None,
    )
    if not paragraphs:
        raise SystemExit("No eligible paragraphs found for the selected split.")

    paragraph_rows = [asdict(chunk) for chunk in paragraphs]
    write_jsonl(run_dir / "paragraph_chunks.jsonl", paragraph_rows)
    filtered_paragraphs = []
    candidate_contexts = []
    judged_contexts = []
    selected_contexts = []

    context_judge = qasper_context_judge.ContextJudge(
        critic_model=critic_model,
        keep_threshold=args.context_judge_threshold,
    )

    for doc_id in sorted(chunks_by_doc):
        filtered_doc_chunks = qasper_context_builder.coarse_filter_paragraphs(
            chunks_by_doc[doc_id]
        )
        filtered_paragraphs.extend(filtered_doc_chunks)

        doc_candidates = qasper_context_builder.build_candidate_contexts(
            chunks=filtered_doc_chunks,
            embedder=embedding_model,
            max_local_candidates=args.max_local_candidates,
            max_section_bridge_candidates=args.max_section_bridge_candidates,
            max_semantic_bridge_candidates=args.max_semantic_bridge_candidates,
            semantic_similarity_threshold=args.context_similarity_threshold,
        )
        candidate_contexts.extend(doc_candidates)

        doc_judged = [
            context_judge.judge_context(candidate) for candidate in doc_candidates
        ]
        judged_contexts.extend(doc_judged)

        doc_selected = qasper_context_selector.select_contexts(
            doc_judged,
            max_contexts_per_document=args.max_contexts_per_document,
        )
        selected_contexts.extend(doc_selected)

    if not selected_contexts:
        raise SystemExit("No contexts were built.")

    write_jsonl(
        run_dir / "filtered_paragraphs.jsonl",
        (asdict(chunk) for chunk in filtered_paragraphs),
    )
    write_jsonl(
        run_dir / "candidate_contexts.jsonl",
        (asdict(candidate) for candidate in candidate_contexts),
    )
    write_jsonl(
        run_dir / "judged_contexts.jsonl",
        (asdict(judged) for judged in judged_contexts),
    )
    write_jsonl(
        run_dir / "selected_contexts.jsonl",
        (asdict(selected) for selected in selected_contexts),
    )
    write_jsonl(
        run_dir / "contexts.jsonl",
        (asdict(context) for context in selected_contexts),
    )

    summary = {
        "split": args.split,
        "max_docs": args.max_docs,
        "doc_ids": args.doc_id,
        "processed_docs": len(chunks_by_doc),
        "paragraph_count": len(paragraphs),
        "filtered_paragraph_count": len(filtered_paragraphs),
        "candidate_context_count": len(candidate_contexts),
        "judged_context_count": len(judged_contexts),
        "context_count": len(selected_contexts),
        "judge_model": args.judge_model,
        "critic_model": args.critic_model or args.judge_model,
        "embedding_model": (
            str(args.local_embedding_model_path)
            if args.local_embedding_model_path is not None
            else args.embedding_model
        ),
        "base_url": base_url,
        "max_contexts_per_document": args.max_contexts_per_document,
        "max_context_size": args.max_context_size,
        "context_quality_threshold": args.context_quality_threshold,
        "context_similarity_threshold": args.context_similarity_threshold,
        "context_judge_threshold": args.context_judge_threshold,
        "skip_synthesis": args.skip_synthesis,
    }

    if args.skip_synthesis:
        write_json(run_dir / "summary.json", summary)
        print(f"Saved paragraph chunks and contexts to {run_dir}")
        return 0

    synthesizer = Synthesizer(
        model=judge_model,
        async_mode=True,
        max_concurrent=max(1, args.max_concurrent),
        cost_tracking=True,
        filtration_config=FiltrationConfig(critic_model=critic_model),
        evolution_config=EvolutionConfig(num_evolutions=args.num_evolutions),
    )

    contexts = [context.context_texts for context in selected_contexts]
    source_files = [context.doc_id for context in selected_contexts]
    context_scores = [context.overall_score for context in selected_contexts]

    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        include_expected_output=args.include_expected_output,
        max_goldens_per_context=args.max_goldens_per_context,
        source_files=source_files,
        _context_scores=context_scores,
    )

    context_lookup = {
        (context.doc_id, tuple(context.context_texts)): context
        for context in selected_contexts
    }
    golden_rows = []
    for golden in goldens:
        key = (golden.source_file, tuple(golden.context or []))
        context_meta = context_lookup.get(key)
        golden_rows.append(
            {
                "input": golden.input,
                "expected_output": golden.expected_output,
                "context": golden.context,
                "source_file": golden.source_file,
                "additional_metadata": golden.additional_metadata,
                "context_metadata": (
                    asdict(context_meta) if context_meta is not None else None
                ),
            }
        )

    write_jsonl(run_dir / "goldens.jsonl", golden_rows)
    summary["golden_count"] = len(golden_rows)
    write_json(run_dir / "summary.json", summary)
    print(f"Saved paragraph chunks, contexts, and goldens to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
