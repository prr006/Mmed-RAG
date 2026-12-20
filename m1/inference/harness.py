"""RAG / no-RAG inference harness — evidence assembly, prompts, backends.

Implements the locally implementable half of the paper's Sec. 3.3 comparison:
the *harness* that turns a frozen ranking into an evidence packet, a
deterministic prompt for either condition (``rag`` carries the retrieved
summaries, ``no_rag`` does not), and a recorded, digest-stamped request/result
schema. What it deliberately does **not** do is invent a model or a score:

* the generative model (LLaVA-Med-1.5 7B, NF4 ≈ 4.7–5.7 GB > the 4 GB card) is
  an :class:`m1.inference.harness.UnavailableBackend` unless the operator
  supplies a backend — issues #41/#46/#48: no weights, no inference code were
  ever released;
* factual-accuracy judging needs a judge model too; :func:`evaluate_results`
  requires a supplied judge callable and refuses without one, so no number is
  ever produced by a stand-in that would silently change the methodology.

Both conditions share one prompt template with an evidence block, so the only
difference between arms is the evidence — that is the ablation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from m1.data.schema import M1Error


class InferenceError(M1Error):
    """A request, packet, or evaluation violates the harness contract."""


class InferenceUnavailableError(InferenceError):
    """The model/judge is an external dependency that is not present here."""


RAG = "rag"
NO_RAG = "no_rag"
CONDITIONS = (RAG, NO_RAG)

PROMPT_TEMPLATE = """\
Answer the medical question using only the provided evidence when it is present.
Question: {question}
{evidence_block}"""

EVIDENCE_BLOCK = "Evidence:\n{evidence}"


@dataclass(frozen=True, slots=True)
class EvidencePacket:
    """Retrieved summaries for one query — the only thing RAG adds."""

    query_id: str
    document_ids: tuple[str, ...]
    texts: tuple[str, ...]
    k: int
    gamma: float | None = None
    corpus_artifact_sha256: str = ""
    rankings_digest: str = ""

    def __post_init__(self) -> None:
        if len(self.document_ids) != len(self.texts):
            raise InferenceError(
                f"query {self.query_id}: {len(self.document_ids)} ids vs "
                f"{len(self.texts)} texts — evidence must be aligned"
            )
        if self.k < 0:
            raise InferenceError(f"k must be >= 0, got {self.k}")
        if len(self.document_ids) > self.k:
            raise InferenceError(
                f"query {self.query_id}: {len(self.document_ids)} items exceed k={self.k}"
            )
        if len(set(self.document_ids)) != len(self.document_ids):
            raise InferenceError(f"query {self.query_id}: duplicate document in evidence")
        if self.gamma is not None and self.gamma < 0:
            raise InferenceError(f"gamma must be >= 0, got {self.gamma}")

    @property
    def digest(self) -> str:
        payload = {
            "query_id": self.query_id,
            "document_ids": list(self.document_ids),
            "texts": list(self.texts),
            "k": self.k,
            "gamma": self.gamma,
            "corpus_artifact_sha256": self.corpus_artifact_sha256,
            "rankings_digest": self.rankings_digest,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    """One (query, condition) cell of the experiment."""

    request_id: str
    query_id: str
    question: str
    condition: str
    packet: EvidencePacket | None = None

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise InferenceError(
                f"condition {self.condition!r} not in {list(CONDITIONS)}"
            )
        if not self.question.strip():
            raise InferenceError(f"request {self.request_id}: empty question")
        if self.condition == RAG and self.packet is None:
            raise InferenceError(
                f"request {self.request_id}: RAG condition without an evidence packet"
            )
        if self.condition == NO_RAG and self.packet is not None:
            raise InferenceError(
                f"request {self.request_id}: no_rag condition must not carry evidence "
                "(leaking evidence into the control arm invalidates the ablation)"
            )
        if self.packet is not None and self.packet.query_id != self.query_id:
            raise InferenceError(
                f"request {self.request_id}: packet is for query "
                f"{self.packet.query_id!r}, not {self.query_id!r}"
            )


def build_prompt(request: InferenceRequest) -> str:
    """Deterministic prompt: identical template, evidence block only for RAG."""
    if request.condition == RAG:
        assert request.packet is not None  # guarded in __post_init__
        joined = "\n".join(
            f"[{doc_id}] {text}"
            for doc_id, text in zip(request.packet.document_ids, request.packet.texts)
        )
        evidence_block = EVIDENCE_BLOCK.format(evidence=joined)
    else:
        evidence_block = "(no evidence provided)"
    return PROMPT_TEMPLATE.format(
        question=request.question, evidence_block=evidence_block
    )


def prompt_digest(request: InferenceRequest) -> str:
    return hashlib.sha256(build_prompt(request).encode("utf-8")).hexdigest()


class UnavailableBackend:
    """The default 'backend': a named refusal, never a silent local stand-in."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def complete(self, prompt: str) -> str:  # noqa: ARG002 - signature parity
        raise InferenceUnavailableError(
            f"no generative backend here ({self.reason}); supply one explicitly — "
            "an improvised substitute would change the methodology"
        )


@dataclass(frozen=True, slots=True)
class InferenceResult:
    request_id: str
    condition: str
    prompt_sha256: str
    evidence_sha256: str | None
    model_id: str
    output_text: str
    latency_s: float

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "condition": self.condition,
            "prompt_sha256": self.prompt_sha256,
            "evidence_sha256": self.evidence_sha256,
            "model_id": self.model_id,
            "output_text_sha256": hashlib.sha256(self.output_text.encode("utf-8")).hexdigest(),
            "latency_s": self.latency_s,
        }


def run_requests(
    requests: Sequence[InferenceRequest],
    *,
    backend,
    model_id: str,
) -> list[InferenceResult]:
    """Execute requests through a supplied backend; results are digest-stamped."""
    if not requests:
        raise InferenceError("no requests to run")
    seen: set[str] = set()
    results: list[InferenceResult] = []
    import time

    for request in requests:
        if request.request_id in seen:
            raise InferenceError(f"duplicate request_id {request.request_id!r}")
        seen.add(request.request_id)
        prompt = build_prompt(request)
        started = time.perf_counter()
        output = backend.complete(prompt)
        latency = time.perf_counter() - started
        if not isinstance(output, str) or not output.strip():
            raise InferenceError(
                f"backend returned no text for {request.request_id!r}"
            )
        results.append(
            InferenceResult(
                request_id=request.request_id,
                condition=request.condition,
                prompt_sha256=prompt_digest(request),
                evidence_sha256=None if request.packet is None else request.packet.digest,
                model_id=model_id,
                output_text=output,
                latency_s=round(latency, 6),
            )
        )
    return results


def evaluate_results(
    results: Sequence[InferenceResult],
    *,
    judge: Callable[[str, str], float] | None,
    questions: Mapping[str, str],
) -> dict:
    """Score factual accuracy with a *supplied* judge; refuse without one.

    ``judge(question, output) -> score in [0, 1]``. Without a judge this raises
    :class:`InferenceUnavailableError` — there is no default judge, because a
    stand-in judge would silently become the metric.
    """
    if judge is None:
        raise InferenceUnavailableError(
            "no judge supplied; factual accuracy cannot be scored here — the judge "
            "model is an external dependency and must be provided explicitly"
        )
    if not results:
        raise InferenceError("no results to score")
    by_condition: dict[str, list[float]] = {}
    for result in results:
        question = questions.get(result.request_id)
        if question is None:
            raise InferenceError(
                f"no question recorded for request {result.request_id!r}"
            )
        score = float(judge(question, result.output_text))
        if not 0.0 <= score <= 1.0:
            raise InferenceError(
                f"judge score {score} for {result.request_id!r} outside [0, 1]"
            )
        by_condition.setdefault(result.condition, []).append(score)

    means = {
        condition: sum(values) / len(values)
        for condition, values in sorted(by_condition.items())
    }
    delta = None
    if RAG in means and NO_RAG in means:
        delta = means[RAG] - means[NO_RAG]
    return {
        "n": len(results),
        "means": means,
        "rag_minus_no_rag": delta,
        "n_by_condition": {c: len(v) for c, v in sorted(by_condition.items())},
    }
