"""Generic dataset task execution (WP8 runtime wiring, WP9 operator path).

One execution path for any dataset that declares WP1 descriptors and loads
WP2 canonical records — the chain the FairVLMed P1/P2 driver cannot serve
because ``RankingPlan`` pins the frozen-run contract (k_store >= 15,
``score_desc,id_asc`` only, P1/P2 tracks, integer ids, the FairVLMed
records.jsonl format). Those pins stay exactly as they are for the frozen
P1/P2 workflow; this runner implements the *declared* settings instead:

1. WP5 compatibility — :func:`require_compatible` refuses incoherent
   embedding/retrieval bindings before anything runs;
2. WP2 records — :func:`validate_records_against_spec` refuses records
   outside the spec's vocabulary;
3. WP6 contract — the task's metrics/label-kind pairing is resolved and
   refused when incoherent (``task_contract``);
4. WP4 images — when a provider is given, every corpus/query image is
   loaded through it (layout validated by the provider);
5. ranking — settings-driven (similarity/metric/tie-break/k_store from
   the spec), top-kNN label transfer for binary/multiclass/multilabel
   contracts, label-relevance R@k/MRR for retrieval contracts;
6. provenance — a manifest carrying WP7 dataset identity, the WP5 binding
   and its fingerprint, scores, input digests, and output digests; ``summary.json`` +
   ``rankings.jsonl`` written under the spec's artifact hints when
   ``out_dir`` is given.

Vectors are caller-supplied (the frozen embedding pass output, keyed by
canonical record id) — this runner never embeds anything itself, matching
the platform rule that no path here recomputes a frozen pass. Existing
FairVLMed P1/P2 execution (``s4_driver``, ``tools/m1_s4.py``) is untouched.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from m1.data.schema import M1Error
from m1.dataset.compatibility import (
    RetrievalSettings,
    describe_binding,
    require_compatible,
    validate_records_against_spec,
)
from m1.dataset.images import ImageProvider
from m1.dataset.records import CanonicalRecord
from m1.dataset.spec import DatasetSpec, LabelSpec
from m1.eval import metrics as eval_metrics
from m1.eval.tasks import (
    RETRIEVAL_TASK_KINDS,
    MetricDescriptor,
    MetricRegistry,
    TaskContract,
    task_contract,
)


class GenericRunError(M1Error):
    """A generic run cannot proceed as declared — refuse, don't guess."""


@dataclass(frozen=True, slots=True)
class GenericRunResult:
    """Outcome of one generic run: scores plus the provenance manifest."""

    dataset_id: str
    task_id: str
    scores: dict[str, float]
    manifest: dict[str, Any]
    summary_path: Path | None = None
    summary_sha256: str | None = None
    rankings_path: Path | None = None
    rankings_sha256: str | None = None


def _finite_vector(spec: DatasetSpec, record_id: str, vector: Sequence[Any]) -> list[float]:
    dim = int(spec.embedding.dim)
    if isinstance(vector, (bytes, bytearray, memoryview, str)):
        raise GenericRunError(
            f"record {record_id!r}: vector must be a sequence of numbers, "
            f"not {type(vector).__name__}"
        )
    try:
        values = list(vector)
    except TypeError:
        raise GenericRunError(
            f"record {record_id!r}: vector must be a sequence of numbers, "
            f"got {type(vector).__name__}"
        ) from None
    if len(values) != dim:
        raise GenericRunError(
            f"record {record_id!r}: vector length {len(values)} != "
            f"embedding.dim {dim} for dataset {spec.dataset_id!r}"
        )
    out: list[float] = []
    for value in values:
        # numbers.Real admits int/float/Fraction and (when NumPy is the
        # caller's source) NumPy integer/floating scalars; bool is excluded
        # explicitly because it is an Integral subclass.
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise GenericRunError(
                f"record {record_id!r}: non-numeric vector entry {value!r}"
            )
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise GenericRunError(
                f"record {record_id!r}: vector entry {value!r} overflows float"
            ) from None
        if not math.isfinite(number):
            raise GenericRunError(
                f"record {record_id!r}: non-finite vector entry {value!r}"
            )
        out.append(number)
    return out


def _score(metric: str, query: Sequence[float], corpus: Sequence[float]) -> float:
    if metric == "ip":
        return sum(q * c for q, c in zip(query, corpus))
    # cosine (WP5 pairs it only with cosine similarity)
    dot = sum(q * c for q, c in zip(query, corpus))
    q_norm = math.sqrt(sum(q * q for q in query))
    c_norm = math.sqrt(sum(c * c for c in corpus))
    if q_norm == 0.0 or c_norm == 0.0:
        raise GenericRunError("cosine similarity over a zero vector — refusing")
    return dot / (q_norm * c_norm)


def _label_spec(spec: DatasetSpec, contract: TaskContract) -> LabelSpec | None:
    if contract.label_name is None:
        return None
    for label in spec.labels:
        if label.name == contract.label_name:
            return label
    raise GenericRunError(  # pragma: no cover - task_contract already refused
        f"task {contract.task_id!r} label {contract.label_name!r} not in spec"
    )


def _record_code(record: CanonicalRecord, label_name: str, *, role: str) -> Any:
    label = record.label(label_name)
    if label is None:
        raise GenericRunError(
            f"{role} record {record.record_id!r} carries no {label_name!r} label — "
            "cannot score it"
        )
    return label.code


_DEPTH_RE = re.compile(r"@(\d+)$")


def run_generic_task(
    spec: DatasetSpec,
    records: Sequence[CanonicalRecord],
    *,
    task_id: str,
    vectors: Mapping[str, Sequence[Any]],
    image_provider: ImageProvider | None = None,
    out_dir: str | Path | None = None,
    knn_k: int = 5,
    registry: MetricRegistry | None = None,
    force: bool = False,
) -> GenericRunResult:
    """Execute one declared task over canonical records; see module docstring."""
    settings = require_compatible(spec)  # WP5 gate, refuses incoherent bindings
    if settings.similarity_transform not in (None, "none"):
        raise GenericRunError(
            f"dataset {spec.dataset_id!r}: similarity_transform "
            f"{settings.similarity_transform!r} is declared but the generic "
            "runner does not implement similarity transforms — refusing "
            "rather than silently scoring untransformed similarities"
        )
    violations = validate_records_against_spec(spec, records)
    if violations:
        raise GenericRunError(
            f"dataset {spec.dataset_id!r}: records violate the spec: "
            + "; ".join(violations)
        )
    contract = task_contract(spec, task_id, registry)  # WP6 gate
    if not isinstance(knn_k, int) or isinstance(knn_k, bool) or knn_k < 1:
        raise GenericRunError(f"knn_k must be a positive int, got {knn_k!r}")

    corpus_split = contract.corpus_split or spec.splits.train
    query_split = contract.query_split or spec.splits.test

    # Identity + split safety: record ids are the vector-alignment key, so
    # duplicates make alignment ambiguous; the spec's reserved splits are
    # never consumable; a retrieval task scored over its own corpus split
    # would only ever self-match.
    seen_ids: dict[str, int] = {}
    for record in records:
        seen_ids[record.record_id] = seen_ids.get(record.record_id, 0) + 1
    duplicates = sorted(rid for rid, n in seen_ids.items() if n > 1)
    if duplicates:
        shown = duplicates[:5]
        raise GenericRunError(
            f"duplicate record_id(s) {shown}"
            + (f" (+{len(duplicates) - 5} more)" if len(duplicates) > 5 else "")
            + " — record ids must be unique before vector alignment"
        )
    for split_name, role in ((corpus_split, "corpus_split"), (query_split, "query_split")):
        if split_name in spec.splits.reserved:
            raise GenericRunError(
                f"task {task_id!r}: {role} {split_name!r} is reserved by the "
                f"{spec.dataset_id!r} spec (reserved={sorted(spec.splits.reserved)}) "
                "— reserved splits cannot be consumed by generic runs"
            )
    if corpus_split == query_split and contract.kind in RETRIEVAL_TASK_KINDS:
        raise GenericRunError(
            f"task {task_id!r}: query split equals corpus split ({query_split!r}) "
            "— a retrieval task would score self-matches; declare distinct splits"
        )
    corpus = [r for r in records if r.split == corpus_split]
    queries = [r for r in records if r.split == query_split]
    if not corpus:
        raise GenericRunError(
            f"task {task_id!r}: corpus split {corpus_split!r} has no records"
        )
    if not queries:
        raise GenericRunError(
            f"task {task_id!r}: query split {query_split!r} has no records"
        )

    label_spec = _label_spec(spec, contract)
    label_name = contract.label_name

    corpus_vectors: list[list[float]] = []
    for record in corpus:
        if record.record_id not in vectors:
            raise GenericRunError(
                f"corpus record {record.record_id!r} has no embedding vector supplied"
            )
        corpus_vectors.append(
            _finite_vector(spec, record.record_id, vectors[record.record_id])
        )
    query_vectors: list[list[float]] = []
    for record in queries:
        if record.record_id not in vectors:
            raise GenericRunError(
                f"query record {record.record_id!r} has no embedding vector supplied"
            )
        query_vectors.append(
            _finite_vector(spec, record.record_id, vectors[record.record_id])
        )

    images_loaded = 0
    if image_provider is not None:
        for record in (*corpus, *queries):
            if record.image_ref is None:
                raise GenericRunError(
                    f"record {record.record_id!r} has no image_ref — the image "
                    "provider cannot load it"
                )
            try:
                image_provider.load(record.image_ref)
            except M1Error as exc:
                raise GenericRunError(
                    f"image load failed for record {record.record_id!r}: {exc}"
                ) from None
            images_loaded += 1

    depth = min(settings.k_store, len(corpus))
    window = min(knn_k, depth)
    rankings: list[list[tuple[int, float]]] = []
    for vector in query_vectors:
        scored = [
            (index, _score(settings.metric, vector, corpus_vectors[index]))
            for index in range(len(corpus))
        ]
        if settings.tie_break == "score_desc,id_asc":
            scored.sort(key=lambda item: (-item[1], corpus[item[0]].record_id))
        else:  # score_desc,id_desc (WP5 vocabulary is closed)
            scored.sort(key=lambda item: corpus[item[0]].record_id, reverse=True)
            scored.sort(key=lambda item: -item[1])  # stable: id_desc kept within ties
        rankings.append(scored[:depth])

    needs_labels = label_name is not None
    corpus_codes: list[Any] = []
    query_codes: list[Any] = []
    if needs_labels:
        assert label_name is not None and label_spec is not None
        corpus_codes = [
            _record_code(r, label_name, role="corpus") for r in corpus
        ]
        query_codes = [
            _record_code(r, label_name, role="query") for r in queries
        ]

    label_kind = contract.label_kind
    binary_scores: list[float] = []
    binary_pred: list[int] = []
    binary_true: list[int] = []
    class_pred: list[Any] = []
    multi_pred: list[frozenset[Any]] = []
    if needs_labels and label_kind == "binary":
        assert label_spec is not None and label_name is not None
        if not label_spec.positive_codes or not label_spec.negative_codes:
            raise GenericRunError(
                f"label {label_name!r} is binary but declares no positive/negative "
                "codes in the spec — cannot encode scores"
            )
        positive = label_spec.positive_codes[0]
        encoded_corpus = [1 if code == positive else 0 for code in corpus_codes]
        binary_true = [1 if code == positive else 0 for code in query_codes]
        for ranked in rankings:
            neighbour_codes = [encoded_corpus[i] for i, _ in ranked]
            fraction = eval_metrics.knn_score(neighbour_codes, window)
            binary_scores.append(fraction)
            binary_pred.append(1 if fraction >= 0.5 else 0)
    elif needs_labels and label_kind == "multiclass":
        for ranked in rankings:
            counts = Counter(corpus_codes[i] for i, _ in ranked[:window])
            top = max(counts.values())
            winners = sorted(
                (code for code, n in counts.items() if n == top), key=repr
            )
            class_pred.append(winners[0])
    elif needs_labels and label_kind == "multilabel":
        universe: set[Any] = set()
        for code in (*corpus_codes, *query_codes):
            universe |= set(code)
        for ranked in rankings:
            neighbour_sets = [set(corpus_codes[i]) for i, _ in ranked[:window]]
            predicted = frozenset(
                code
                for code in universe
                if sum(1 for s in neighbour_sets if code in s) / len(neighbour_sets) >= 0.5
            )
            multi_pred.append(predicted)

    scores: dict[str, float] = {}
    for descriptor in contract.metrics:
        try:
            if descriptor.family == "retrieval":
                if not needs_labels:
                    raise GenericRunError(
                        f"task {task_id!r} metric {descriptor.name!r}: generic "
                        "retrieval scoring needs a label_name for relevance "
                        "(paired-text scoring stays on the legacy P1 path)"
                    )
                ranks: list[int | None] = []
                for position, ranked in enumerate(rankings):
                    target = query_codes[position]
                    rank = next(
                        (
                            r
                            for r, (index, _) in enumerate(ranked, start=1)
                            if corpus_codes[index] == target
                        ),
                        None,
                    )
                    ranks.append(rank)
                match = _DEPTH_RE.search(descriptor.name)
                if descriptor.name.startswith("MRR"):
                    cut = int(match.group(1)) if match else None
                    value = eval_metrics.mean_reciprocal_rank(ranks, cut)
                else:
                    if match is None:
                        raise GenericRunError(
                            f"retrieval metric {descriptor.name!r} carries no @k depth"
                        )
                    value = eval_metrics.recall_at_k_mean(ranks, int(match.group(1)))
            elif label_kind == "binary":
                assert descriptor.implementation is not None
                if descriptor.name == "AUROC":
                    value = descriptor.implementation(binary_scores, binary_true)
                else:
                    value = descriptor.implementation(binary_true, binary_pred)
            elif label_kind == "multiclass":
                assert descriptor.implementation is not None
                value = descriptor.implementation(query_codes, class_pred)
            elif label_kind == "multilabel":
                assert descriptor.implementation is not None
                value = descriptor.implementation(
                    [frozenset(c) for c in query_codes], multi_pred
                )
            else:
                raise GenericRunError(
                    f"task {task_id!r}: label kind {label_kind!r} has no generic "
                    "scoring route (binary/multiclass/multilabel are supported)"
                )
        except GenericRunError:
            raise
        except Exception as exc:  # UndefinedMetric / ValueError from an impl
            raise GenericRunError(
                f"task {task_id!r} metric {descriptor.name!r} could not be scored: {exc}"
            ) from None
        scores[descriptor.name] = float(value)

    # Input identities: digests over exactly the records and validated
    # vectors used, canonicalised by record_id so they are invariant to
    # input row order (as the rankings themselves are).
    used_records = sorted((*corpus, *queries), key=lambda r: r.record_id)
    records_digest = hashlib.sha256(
        "".join(
            json.dumps(record.to_dict(), sort_keys=True, default=str) + "\n"
            for record in used_records
        ).encode("utf-8")
    ).hexdigest()
    vector_rows = sorted(
        [(r.record_id, v) for r, v in zip(corpus, corpus_vectors)]
        + [(r.record_id, v) for r, v in zip(queries, query_vectors)],
        key=lambda item: item[0],
    )
    vectors_digest = hashlib.sha256(
        json.dumps(vector_rows, sort_keys=True).encode("utf-8")
    ).hexdigest()

    binding = describe_binding(spec)
    binding_sha256 = hashlib.sha256(
        json.dumps(binding, sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest: dict[str, Any] = {
        "schema": "m1.generic.run/1",
        "dataset_id": spec.dataset_id,
        "contract_version": spec.contract_version,
        "task_id": contract.task_id,
        "task_kind": contract.kind,
        "label_name": contract.label_name,
        "label_kind": contract.label_kind,
        "metrics": contract.metric_names(),
        "scores": scores,
        "query_count": len(queries),
        "corpus_count": len(corpus),
        "records_total": len(records),
        "query_split": query_split,
        "corpus_split": corpus_split,
        "knn_k": window,
        "knn_k_requested": knn_k,
        "depth": depth,
        "inputs": {
            "records_sha256": records_digest,
            "vectors_sha256": vectors_digest,
            "records_used": len(used_records),
        },
        "settings": {
            "similarity": settings.similarity,
            "metric": settings.metric,
            "tie_break": settings.tie_break,
            "k_store": settings.k_store,
            "similarity_transform": settings.similarity_transform,
        },
        "binding": binding,
        "binding_sha256": binding_sha256,
        "image_provider": (
            None if image_provider is None else type(image_provider).__name__
        ),
        "images_loaded": images_loaded,
    }

    summary_path: Path | None = None
    summary_sha256: str | None = None
    rankings_path: Path | None = None
    rankings_sha256: str | None = None
    if out_dir is not None:
        directory = Path(out_dir)
        if not force:
            existing = [
                name
                for name in (spec.artifact_hints.rankings, spec.artifact_hints.summary)
                if (directory / name).exists()
            ]
            if existing:
                raise GenericRunError(
                    f"refusing to overwrite existing output(s) {existing} in "
                    f"{directory} — pass force=True (--force on the CLI) only "
                    "for a deliberate re-run into the same directory"
                )
        directory.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        # Canonical query order (record_id) so the rankings file is
        # byte-identical for any input row permutation.
        for position in sorted(range(len(queries)), key=lambda i: queries[i].record_id):
            ranked = rankings[position]
            for index, score in ranked:
                lines.append(
                    json.dumps(
                        {
                            "q": queries[position].record_id,
                            "r": corpus[index].record_id,
                            "score": score,
                        },
                        sort_keys=True,
                    )
                )
        ranking_bytes = (
            "".join(line + "\n" for line in lines).encode("utf-8")
            if lines
            else b""
        )
        rankings_path = directory / spec.artifact_hints.rankings
        rankings_path.write_bytes(ranking_bytes)
        rankings_sha256 = hashlib.sha256(ranking_bytes).hexdigest()
        manifest["outputs"] = {
            "rankings": rankings_path.name,
            "rankings_sha256": rankings_sha256,
            "summary": spec.artifact_hints.summary,
        }
        summary_path = directory / spec.artifact_hints.summary
        body = (
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        summary_path.write_bytes(body)
        summary_sha256 = hashlib.sha256(body).hexdigest()

    return GenericRunResult(
        dataset_id=spec.dataset_id,
        task_id=contract.task_id,
        scores=scores,
        manifest=manifest,
        summary_path=summary_path,
        summary_sha256=summary_sha256,
        rankings_path=rankings_path,
        rankings_sha256=rankings_sha256,
    )
