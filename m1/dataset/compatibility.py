"""Embedding/retrieval compatibility against a WP1 spec (WP5, additive).

The generalized path: given a dataset's declared ``EmbeddingSpec`` +
``RetrievalConfig`` (+ its tasks and WP2 canonical records), answer
"would these embed and rank coherently?" — with no FairVLMed default
anywhere: every function takes the spec explicitly.

Two layers, kept distinct:

* :func:`validate_dataset_spec` (WP1) checks the spec *declares* supported
  vocabulary. This module checks the declarations are *coherent with each
  other and with the tasks/records*: a cosine metric over unnormalized
  vectors, a retrieval depth shallower than the deepest declared metric
  (``R@10`` needs ``k_store >= 10``), a paired-text task with no declared
  text field, records whose dataset/splits/labels don't match the spec.

Violations are reported as a tuple of strings (empty = compatible), in the
house style of ``validate_retrieval_record``; :func:`require_compatible`
raises :class:`CompatibilityError` for callers that want refusal semantics.
Existing engines (``m1.embedding``, ``m1.retrieval``, ``m1.experiment``)
are untouched — they keep their FairVLMed-pinned defaults and legacy APIs;
this is the path new datasets validate through before those engines are
generalized onto it (WP5 follow-on).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

from m1.data.schema import M1Error
from m1.dataset.records import CanonicalRecord
from m1.dataset.spec import (
    _SIMILARITY_METRIC_PAIRS,
    DatasetSpec,
)


class CompatibilityError(M1Error):
    """An embedding/retrieval binding is incoherent with its spec/tasks."""

    def __init__(self, violations: Iterable[str], *, context: str = "embedding/retrieval compatibility") -> None:
        self.violations = tuple(violations)
        super().__init__(f"{context}: " + "; ".join(self.violations))


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    """The retrieval half of a compatible binding, as engines consume it."""

    similarity: str
    metric: str
    tie_break: str
    k_store: int
    similarity_transform: str | None = None


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _required_depth(metric_name: str) -> int | None:
    """The ranking depth a metric name needs stored: ``R@10``/``MRR@10``/``P@5`` → k."""
    match = re.fullmatch(r"(?:R|MRR|P)@(\d+)", metric_name.strip())
    return int(match.group(1)) if match else None


def validate_embedding_retrieval_compatibility(spec: DatasetSpec) -> tuple[str, ...]:
    """Every incoherence between embedding binding, retrieval config, and tasks.

    Assumes the spec's vocabulary is WP1-supported (run
    :func:`m1.dataset.spec.validate_dataset_spec` for that layer); the
    checks here are re-derived defensively so an unvalidated legacy spec
    is reported, not trusted.
    """
    violations: list[str] = []
    embedding = spec.embedding
    retrieval = spec.retrieval
    prefix = f"dataset {spec.dataset_id!r}"

    for field_name, value in (
        ("embedding.model_id", embedding.model_id),
        ("embedding.tokenizer_id", embedding.tokenizer_id),
        ("embedding.dtype", embedding.dtype),
        ("embedding.precision", embedding.precision),
    ):
        if not isinstance(value, str) or not value.strip():
            violations.append(f"{prefix}: {field_name} must be a non-empty string, got {value!r}")
    for field_name, value in (
        ("embedding.dim", embedding.dim),
        ("embedding.context_len", embedding.context_len),
        ("embedding.text_count", embedding.text_count),
    ):
        if not _is_int(value) or int(value) < 1:
            violations.append(f"{prefix}: {field_name} must be a positive int, got {value!r}")
    if not _is_finite_number(embedding.tol) or float(embedding.tol) < 0:
        violations.append(
            f"{prefix}: embedding.tol must be a finite non-negative number, got {embedding.tol!r}"
        )

    if (retrieval.similarity, retrieval.metric) not in _SIMILARITY_METRIC_PAIRS:
        violations.append(
            f"{prefix}: retrieval similarity/metric pair "
            f"{(retrieval.similarity, retrieval.metric)!r} is incompatible; "
            f"supported: {sorted(_SIMILARITY_METRIC_PAIRS)}"
        )
    if retrieval.metric == "cosine" and embedding.normalization != "l2":
        violations.append(
            f"{prefix}: retrieval metric 'cosine' over embedding.normalization "
            f"{embedding.normalization!r} — cosine ranking assumes unit-norm rows; "
            "declare normalization='l2' or use an inner-product metric"
        )
    if not _is_int(retrieval.k_store) or int(retrieval.k_store) < 1:
        violations.append(
            f"{prefix}: retrieval.k_store must be a positive int, got {retrieval.k_store!r}"
        )

    needs_text_field = any(
        task.kind == "paired_image_text" for task in spec.eval.tasks
    )
    if needs_text_field and not (
        isinstance(embedding.text_field, str) and embedding.text_field.strip()
    ):
        violations.append(
            f"{prefix}: a paired_image_text task is declared but "
            f"embedding.text_field is {embedding.text_field!r} — name the annotation "
            "column the paired texts are read from"
        )

    if _is_int(retrieval.k_store) and int(retrieval.k_store) >= 1:
        for task in spec.eval.tasks:
            for metric in task.metrics:
                depth = _required_depth(metric)
                if depth is not None and int(retrieval.k_store) < depth:
                    violations.append(
                        f"{prefix}: task {task.task_id!r} metric {metric!r} needs "
                        f"rankings stored to depth {depth} but retrieval.k_store="
                        f"{retrieval.k_store} — stored rankings cannot be extended "
                        "after the fact"
                    )
    return tuple(violations)


def require_compatible(spec: DatasetSpec) -> RetrievalSettings:
    """Return the spec's :class:`RetrievalSettings`, refusing incoherent bindings."""
    violations = validate_embedding_retrieval_compatibility(spec)
    if violations:
        raise CompatibilityError(violations, context=f"dataset {spec.dataset_id!r}")
    retrieval = spec.retrieval
    return RetrievalSettings(
        similarity=retrieval.similarity,
        metric=retrieval.metric,
        tie_break=retrieval.tie_break,
        k_store=int(retrieval.k_store),
        similarity_transform=retrieval.similarity_transform,
    )


def describe_binding(spec: DatasetSpec) -> dict[str, Any]:
    """Provenance-friendly summary of the declared embedding/retrieval binding."""
    embedding = spec.embedding
    retrieval = spec.retrieval
    return {
        "dataset_id": spec.dataset_id,
        "contract_version": spec.contract_version,
        "embedding": {
            "model_id": embedding.model_id,
            "display_name": embedding.display_name,
            "tokenizer_id": embedding.tokenizer_id,
            "dim": embedding.dim,
            "dtype": embedding.dtype,
            "precision": embedding.precision,
            "tol": embedding.tol,
            "normalization": embedding.normalization,
            "preprocessing_profile": embedding.preprocessing_profile,
            "model_revision": embedding.model_revision,
            "checkpoint_sha256": embedding.checkpoint_sha256,
            "context_len": embedding.context_len,
            "text_count": embedding.text_count,
            "text_field": embedding.text_field,
        },
        "retrieval": {
            "similarity": retrieval.similarity,
            "metric": retrieval.metric,
            "tie_break": retrieval.tie_break,
            "k_store": retrieval.k_store,
            "similarity_transform": retrieval.similarity_transform,
        },
    }


def validate_records_against_spec(
    spec: DatasetSpec, records: Iterable[CanonicalRecord]
) -> tuple[str, ...]:
    """Every WP2 canonical record must speak this spec's vocabulary.

    Checks dataset identity, canonical splits, declared labels, and the
    uniform metadata width the canonical builder produces. Records built
    by :func:`m1.dataset.records.canonicalize_record` satisfy this by
    construction; the check guards records assembled by hand or by another
    dataset's builder.
    """
    violations: list[str] = []
    canonical_splits = {spec.splits.train, spec.splits.validation, spec.splits.test}
    declared_labels = {label.name for label in spec.labels}
    declared_fields = {field.name for field in spec.metadata.fields}
    seen = 0
    for record in records:
        seen += 1
        if record.dataset_id != spec.dataset_id:
            violations.append(
                f"record {record.record_id!r}: dataset_id {record.dataset_id!r} "
                f"!= spec {spec.dataset_id!r}"
            )
        if record.split not in canonical_splits:
            violations.append(
                f"record {record.record_id!r}: split {record.split!r} is not a "
                f"canonical split {sorted(canonical_splits)}"
            )
        undeclared_labels = sorted(set(record.labels) - declared_labels)
        if undeclared_labels:
            violations.append(
                f"record {record.record_id!r}: undeclared label(s) {undeclared_labels}; "
                f"declared: {sorted(declared_labels)}"
            )
        record_fields = {item.field for item in record.metadata_values}
        if record_fields != declared_fields:
            violations.append(
                f"record {record.record_id!r}: metadata fields "
                f"{sorted(record_fields)} != declared {sorted(declared_fields)}"
            )
    if seen == 0:
        violations.append(f"dataset {spec.dataset_id!r}: no canonical records supplied")
    return tuple(violations)
