"""Evaluation task & metric registry (WP6, additive).

The generalized contract layer over WP1's descriptive ``TaskSpec``s: a
metric registry (name → family, applicable label kinds, implementation
where the architecture has one) and task contracts resolved from a spec's
declared tasks. Incoherent declarations are refused by name — ``AUROC``
over a multiclass label, a retrieval metric on a label-transfer task, an
unknown metric — instead of being discovered mid-scoring.

Existing engines are untouched: ``m1.experiment.s4_driver.score_p1`` /
``score_p2`` keep their exact FairVLMed behavior (the full suite pins it).
This module is the path new datasets' tasks validate through; the
multilabel implementations here are new pure-Python functions (the
existing binary/multiclass implementations in :mod:`m1.eval.metrics` are
referenced, not modified).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

from m1.data.schema import M1Error
from m1.dataset.spec import DatasetSpec, LabelSpec, TaskSpec
from m1.eval import metrics as _metrics

#: Task kinds whose metrics are label-free (retrieval over pairs/corpus).
RETRIEVAL_TASK_KINDS: frozenset[str] = frozenset({"paired_image_text", "image_image"})


class TaskRegistryError(M1Error):
    """A task/metric declaration cannot be resolved — refuse, don't guess."""


# --------------------------------------------------------------------------- #
# Multilabel implementations (new; binary/multiclass live in m1.eval.metrics)
# --------------------------------------------------------------------------- #
def _label_rows(values: Sequence[Iterable[Any]], role: str) -> list[frozenset[Any]]:
    rows: list[frozenset[Any]] = []
    for index, row in enumerate(values):
        try:
            rows.append(frozenset(row))
        except TypeError:
            raise TaskRegistryError(
                f"{role}[{index}] is not an iterable of hashable label codes: {row!r}"
            ) from None
    return rows


def _paired_rows(
    y_true: Sequence[Iterable[Any]], y_pred: Sequence[Iterable[Any]]
) -> tuple[list[frozenset[Any]], list[frozenset[Any]]]:
    if len(y_true) != len(y_pred):
        raise TaskRegistryError(
            f"y_true/y_pred length mismatch: {len(y_true)} != {len(y_pred)}"
        )
    if not y_true:
        raise TaskRegistryError("no rows to score — refusing to invent a value")
    return _label_rows(y_true, "y_true"), _label_rows(y_pred, "y_pred")


def multilabel_hamming_loss(
    y_true: Sequence[Iterable[Any]], y_pred: Sequence[Iterable[Any]]
) -> float:
    """Fraction of (row, label) cells that disagree, over the observed label universe.

    The universe is the union of codes appearing on either side; when both
    sides are entirely label-free the loss is defined as 0.0 (perfect
    agreement on an empty universe).
    """
    true_rows, pred_rows = _paired_rows(y_true, y_pred)
    universe: set[Any] = set()
    for row in (*true_rows, *pred_rows):
        universe |= row
    if not universe:
        return 0.0
    errors = sum(len(t ^ p) for t, p in zip(true_rows, pred_rows))
    return errors / (len(true_rows) * len(universe))


def multilabel_subset_accuracy(
    y_true: Sequence[Iterable[Any]], y_pred: Sequence[Iterable[Any]]
) -> float:
    """Fraction of rows whose label set matches exactly (no partial credit)."""
    true_rows, pred_rows = _paired_rows(y_true, y_pred)
    exact = sum(1 for t, p in zip(true_rows, pred_rows) if t == p)
    return exact / len(true_rows)


def _paired_codes(
    y_true: Sequence[Any], y_pred: Sequence[Any]
) -> tuple[list[Any], list[Any]]:
    if len(y_true) != len(y_pred):
        raise TaskRegistryError(
            f"y_true/y_pred length mismatch: {len(y_true)} != {len(y_pred)}"
        )
    if not y_true:
        raise TaskRegistryError("no rows to score — refusing to invent a value")
    return list(y_true), list(y_pred)


def _f1_for_class(y_true: Sequence[Any], y_pred: Sequence[Any], cls: Any) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def multiclass_macro_f1(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Mean per-class F1 over the classes present in ``y_true`` (any hashable codes).

    WP8 correction: :func:`m1.eval.metrics.macro_f1` is binary-only
    (classes 0/1 hard-coded), so the registry's macro-F1 descriptor points
    here. On binary 0/1 data the values agree with the legacy function.
    """
    true_list, pred_list = _paired_codes(y_true, y_pred)
    classes = sorted(set(true_list), key=repr)
    return sum(_f1_for_class(true_list, pred_list, cls) for cls in classes) / len(classes)


def multiclass_balanced_accuracy(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Mean per-class recall over the classes present in ``y_true``.

    Same WP8 correction as :func:`multiclass_macro_f1` (the legacy
    ``balanced_accuracy`` hard-codes classes 0/1 and raises when one is
    absent; here absent classes simply do not enter the mean).
    """
    true_list, pred_list = _paired_codes(y_true, y_pred)
    classes = sorted(set(true_list), key=repr)
    recalls = []
    for cls in classes:
        idx = [i for i, t in enumerate(true_list) if t == cls]
        recalls.append(sum(1 for i in idx if pred_list[i] == cls) / len(idx))
    return sum(recalls) / len(recalls)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class MetricDescriptor:
    """One scored quantity: its family, the label kinds it applies to, its code.

    ``label_kinds`` empty means a label-free (retrieval) metric.
    ``implementation`` is None where the architecture computes the metric
    inside a larger routine (the P1 endpoints) — the descriptor still
    records the contract.
    """

    name: str
    family: str
    label_kinds: frozenset[str] = frozenset()
    implementation: Callable[..., float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise TaskRegistryError(f"metric name must be a non-empty string, got {self.name!r}")
        if bool(self.label_kinds) != (self.family != "retrieval"):
            raise TaskRegistryError(
                f"metric {self.name!r}: family {self.family!r} disagrees with "
                f"label_kinds {sorted(self.label_kinds)} — retrieval metrics carry "
                "no label kinds, label metrics must name theirs"
            )


class MetricRegistry:
    """Known metrics. Registration validates; lookup refuses unknown names."""

    def __init__(self, descriptors: Iterable[MetricDescriptor] = ()) -> None:
        self._descriptors: dict[str, MetricDescriptor] = {}
        for descriptor in descriptors:
            self.register(descriptor)

    def register(self, descriptor: MetricDescriptor) -> None:
        if descriptor.name in self._descriptors:
            raise TaskRegistryError(
                f"metric {descriptor.name!r} is already registered — refusing to replace it"
            )
        self._descriptors[descriptor.name] = descriptor

    def get(self, name: str) -> MetricDescriptor:
        try:
            return self._descriptors[name]
        except KeyError:
            known = ", ".join(sorted(self._descriptors)) or "<none>"
            raise TaskRegistryError(
                f"unknown metric {name!r} — refusing to guess; registered: {known}"
            ) from None

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._descriptors))

    def __contains__(self, name: object) -> bool:
        return name in self._descriptors


def default_registry() -> MetricRegistry:
    """The built-in metric vocabulary shared by every dataset."""
    retrieval = [
        MetricDescriptor(name, "retrieval")
        for name in ("R@1", "R@5", "R@10", "MRR@10")
    ]
    return MetricRegistry(
        [
            *retrieval,
            MetricDescriptor("AUROC", "binary", frozenset({"binary"}), _metrics.auroc),
            MetricDescriptor("F1", "binary", frozenset({"binary"}), _metrics.f1_score),
            MetricDescriptor(
                "accuracy", "classification",
                frozenset({"binary", "multiclass"}), _metrics.accuracy,
            ),
            MetricDescriptor(
                "balanced_accuracy", "classification",
                frozenset({"binary", "multiclass"}), multiclass_balanced_accuracy,
            ),
            MetricDescriptor(
                "macro-F1", "classification",
                frozenset({"binary", "multiclass"}), multiclass_macro_f1,
            ),
            MetricDescriptor(
                "hamming_loss", "multilabel", frozenset({"multilabel"}),
                multilabel_hamming_loss,
            ),
            MetricDescriptor(
                "subset_accuracy", "multilabel", frozenset({"multilabel"}),
                multilabel_subset_accuracy,
            ),
        ]
    )


# --------------------------------------------------------------------------- #
# Task contracts resolved from a spec
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class TaskContract:
    """One declared task with its metrics resolved against the registry."""

    task_id: str
    kind: str
    query_split: str | None
    corpus_split: str | None
    label_name: str | None
    label_kind: str | None
    metrics: tuple[MetricDescriptor, ...]
    claim_scope: str | None
    deferred: bool

    def metric_names(self) -> tuple[str, ...]:
        return tuple(m.name for m in self.metrics)


def _label_by_name(spec: DatasetSpec, name: str) -> LabelSpec:
    for label in spec.labels:
        if label.name == name:
            return label
    raise TaskRegistryError(
        f"dataset {spec.dataset_id!r}: task references undeclared label {name!r}; "
        f"declared: {[label.name for label in spec.labels]}"
    )


def task_contract(
    spec: DatasetSpec,
    task_id: str,
    registry: MetricRegistry | None = None,
) -> TaskContract:
    """Resolve one declared task, refusing incoherent metric/label pairings."""
    active = registry if registry is not None else default_registry()
    task: TaskSpec | None = None
    for candidate in spec.eval.tasks:
        if candidate.task_id == task_id:
            task = candidate
            break
    if task is None:
        known = [item.task_id for item in spec.eval.tasks] or "<none declared>"
        raise TaskRegistryError(
            f"dataset {spec.dataset_id!r}: unknown task {task_id!r}; declared: {known}"
        )

    label_spec: LabelSpec | None = None
    if task.label_name is not None:
        label_spec = _label_by_name(spec, task.label_name)
    if task.kind == "label_transfer" and label_spec is None:
        raise TaskRegistryError(
            f"dataset {spec.dataset_id!r}: task {task.task_id!r} is label_transfer "
            "but declares no label_name — it has nothing to transfer"
        )

    resolved: list[MetricDescriptor] = []
    for metric_name in task.metrics:
        descriptor = active.get(metric_name)  # unknown names refused by name
        if descriptor.label_kinds:
            if label_spec is None:
                raise TaskRegistryError(
                    f"dataset {spec.dataset_id!r}: task {task.task_id!r} declares "
                    f"label metric {metric_name!r} but no label_name to score it against"
                )
            if label_spec.kind not in descriptor.label_kinds:
                raise TaskRegistryError(
                    f"dataset {spec.dataset_id!r}: task {task.task_id!r} metric "
                    f"{metric_name!r} applies to label kinds "
                    f"{sorted(descriptor.label_kinds)}, but label {label_spec.name!r} "
                    f"is {label_spec.kind!r}"
                )
        elif task.kind not in RETRIEVAL_TASK_KINDS:
            raise TaskRegistryError(
                f"dataset {spec.dataset_id!r}: task {task.task_id!r} kind "
                f"{task.kind!r} cannot carry retrieval metric {metric_name!r} "
                f"(retrieval tasks are {sorted(RETRIEVAL_TASK_KINDS)})"
            )
        resolved.append(descriptor)

    return TaskContract(
        task_id=task.task_id,
        kind=task.kind,
        query_split=task.query_split,
        corpus_split=task.corpus_split,
        label_name=None if label_spec is None else label_spec.name,
        label_kind=None if label_spec is None else label_spec.kind,
        metrics=tuple(resolved),
        claim_scope=task.claim_scope,
        deferred=task.deferred,
    )


def declared_task_contracts(
    spec: DatasetSpec, registry: MetricRegistry | None = None
) -> tuple[TaskContract, ...]:
    """Contracts for every task the spec declares (empty when it declares none)."""
    active = registry if registry is not None else default_registry()
    return tuple(
        task_contract(spec, task.task_id, active) for task in spec.eval.tasks
    )
