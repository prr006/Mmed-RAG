"""WP6 — evaluation task & metric registry.

GATE: G-METRICS. Stdlib harness (no pytest). FairVLMed's declared P1/P2
tasks resolve to their historical contracts (retrieval metrics; binary
AUROC over glaucoma) with no engine changes. A synthetic multiclass +
multilabel spec resolves through the same registry; incoherent pairings
(AUROC on multiclass, R@k on label transfer, unknown metrics/tasks) are
refused by name. Multilabel implementations are pinned with hand-computed
values; binary/multiclass implementations are the existing
``m1.eval.metrics`` functions, referenced not modified.
"""

from __future__ import annotations

from dataclasses import replace

from m1.dataset import (
    FAIRVLMED,
    ArtifactLayout,
    DatasetSpec,
    EmbeddingSpec,
    EvalEndpoints,
    ImageSpec,
    LabelSpec,
    LicenseSpec,
    MetadataSchema,
    RetrievalConfig,
    SplitSpec,
    TaskSpec,
)
from m1.eval.tasks import (
    MetricDescriptor,
    MetricRegistry,
    TaskRegistryError,
    declared_task_contracts,
    default_registry,
    multilabel_hamming_loss,
    multilabel_subset_accuracy,
    task_contract,
)

GATE = "G-METRICS"


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _synthetic_spec(tasks: tuple[TaskSpec, ...]) -> DatasetSpec:
    return DatasetSpec(
        dataset_id="synthetic-files",
        display_name="Synthetic Files",
        modality="synthetic radiograph file",
        license=LicenseSpec(
            name="CC0-1.0", url="https://example.invalid", terms="test fixture"
        ),
        splits=SplitSpec(
            train="fit", validation="dev", test="holdout",
            aliases={"fit": "fit", "train": "fit", "dev": "dev",
                     "holdout": "holdout", "test": "holdout"},
            reserved=frozenset()
        ),
        image=ImageSpec(
            member="pixels", dtype="uint8", shape=None,
            description="synthetic files", container="file-images",
            decoder="jpeg-file", path_pattern="images/*.jpg",
            channels=3, channel_order="RGB",
        ),
        metadata=MetadataSchema(
            fields=(), age_min=0, age_max=120, codebook_source="synthetic fixture"
        ),
        labels=(
            LabelSpec(
                name="grade", sources=("sidecar:grades.json",), codebook={},
                role="synthetic multiclass target", kind="multiclass",
                string_codebook={"0": "zero", "1": "one", "2": "two"},
            ),
            LabelSpec(
                name="findings", sources=("sidecar:findings.json",), codebook={},
                role="synthetic multilabel target", kind="multilabel",
                multi_label=True,
                string_codebook={"present": "present", "absent": "absent"},
            ),
            LabelSpec(
                name="flag", sources=("sidecar:flag.json",), codebook={0: "no", 1: "yes"},
                role="synthetic binary target", kind="binary",
                positive_codes=(1,), negative_codes=(0,),
            ),
        ),
        embedding=EmbeddingSpec(
            model_id="toy-model", display_name="Toy-Model",
            tokenizer_id="toy-tokenizer", dim=8, dtype="float32",
            precision="FP32", tol=1e-3, context_len=16, text_count=4,
            normalization="l2", text_field="note",
        ),
        retrieval=RetrievalConfig(
            similarity="cosine", metric="cosine", k_store=10
        ),
        eval=EvalEndpoints(
            p1="synthetic paired task", p2="synthetic classification task",
            subset_endpoints=(), subgroup_keys=(), expected_counts={},
            tasks=tasks,
        ),
        artifact_hints=ArtifactLayout(
            records="records.json", rankings="rankings.jsonl",
            summary="summary.json", test_labels="labels.json",
        ),
    )


def _good_tasks() -> tuple[TaskSpec, ...]:
    return (
        TaskSpec(
            task_id="X1", kind="paired_image_text",
            query_split="fit", corpus_split="fit",
            metrics=("R@1", "R@10", "MRR@10"), claim_scope="synthetic_only",
        ),
        TaskSpec(
            task_id="X2", kind="label_transfer",
            query_split="holdout", corpus_split="fit", label_name="grade",
            metrics=("macro-F1", "accuracy"), claim_scope="synthetic_only",
        ),
        TaskSpec(
            task_id="X3", kind="label_transfer",
            query_split="holdout", corpus_split="fit", label_name="findings",
            metrics=("hamming_loss", "subset_accuracy"),
        ),
        TaskSpec(
            task_id="X4", kind="label_transfer",
            query_split="holdout", corpus_split="fit", label_name="flag",
            metrics=("AUROC", "F1"),
        ),
    )


def test_registry_vocabulary_and_refusals() -> None:
    registry = default_registry()
    for name in ("R@1", "R@5", "R@10", "MRR@10", "AUROC", "F1", "accuracy",
                 "balanced_accuracy", "macro-F1", "hamming_loss", "subset_accuracy"):
        assert name in registry, name
    assert registry.get("AUROC").label_kinds == frozenset({"binary"})
    assert registry.get("macro-F1").label_kinds == frozenset({"binary", "multiclass"})
    assert registry.get("R@10").label_kinds == frozenset()
    assert registry.get("hamming_loss").family == "multilabel"

    _raises(TaskRegistryError, lambda: registry.get("bogus"), match="unknown metric")
    _raises(
        TaskRegistryError,
        lambda: registry.register(MetricDescriptor("AUROC", "binary", frozenset({"binary"}))),
        match="already registered",
    )
    _raises(
        TaskRegistryError,
        lambda: MetricDescriptor("X", "retrieval", frozenset({"binary"})),
        match="disagrees",
    )
    empty = MetricRegistry()
    assert empty.names() == ()
    _raises(TaskRegistryError, lambda: empty.get("AUROC"), match="unknown metric")


def test_fairvlmed_task_contracts_match_legacy_p1_p2() -> None:
    contracts = {c.task_id: c for c in declared_task_contracts(FAIRVLMED)}
    assert set(contracts) == {"P1", "P2"}

    p1 = contracts["P1"]
    assert p1.kind == "paired_image_text"
    assert p1.label_name is None and p1.label_kind is None
    assert p1.metric_names() == ("R@1", "R@5", "R@10", "MRR@10")
    assert p1.query_split == "training" and p1.corpus_split == "training"
    assert all(m.family == "retrieval" for m in p1.metrics)

    p2 = contracts["P2"]
    assert p2.kind == "label_transfer"
    assert p2.label_name == "glaucoma" and p2.label_kind == "binary"
    assert p2.metric_names() == ("AUROC",)
    assert p2.query_split == "test" and p2.corpus_split == "training"
    assert p2.metrics[0].implementation is not None  # the existing auroc


def test_synthetic_multiclass_and_multilabel_contracts() -> None:
    spec = _synthetic_spec(_good_tasks())
    contracts = {c.task_id: c for c in declared_task_contracts(spec)}
    assert contracts["X1"].metric_names() == ("R@1", "R@10", "MRR@10")
    assert contracts["X1"].label_kind is None
    assert contracts["X2"].label_kind == "multiclass"
    assert contracts["X2"].metric_names() == ("macro-F1", "accuracy")
    assert contracts["X3"].label_kind == "multilabel"
    assert contracts["X3"].metric_names() == ("hamming_loss", "subset_accuracy")
    assert contracts["X4"].label_kind == "binary"
    assert contracts["X4"].metric_names() == ("AUROC", "F1")


def test_incoherent_task_declarations_are_refused() -> None:
    good = _good_tasks()

    def with_task(index: int, **changes) -> DatasetSpec:
        tasks = list(good)
        tasks[index] = replace(tasks[index], **changes)
        return _synthetic_spec(tuple(tasks))

    # AUROC is binary-only; grade is multiclass.
    _raises(
        TaskRegistryError,
        lambda: task_contract(with_task(1, metrics=("AUROC",)), "X2"),
        match="applies to label kinds",
    )
    # Hamming loss is multilabel-only; grade is multiclass.
    _raises(
        TaskRegistryError,
        lambda: task_contract(with_task(1, metrics=("hamming_loss",)), "X2"),
        match="applies to label kinds",
    )
    # Retrieval metrics do not belong on a label-transfer task.
    _raises(
        TaskRegistryError,
        lambda: task_contract(with_task(1, metrics=("R@1",)), "X2"),
        match="cannot carry retrieval metric",
    )
    # A label metric with no label declared.
    _raises(
        TaskRegistryError,
        lambda: task_contract(with_task(0, metrics=("AUROC",)), "X1"),
        match="no label_name",
    )
    # Label transfer with nothing to transfer.
    _raises(
        TaskRegistryError,
        lambda: task_contract(with_task(1, label_name=None), "X2"),
        match="nothing to transfer",
    )
    # Undeclared label reference.
    _raises(
        TaskRegistryError,
        lambda: task_contract(with_task(1, label_name="outcome"), "X2"),
        match="undeclared label",
    )
    # Unknown metric and unknown task.
    spec = _synthetic_spec(good)
    _raises(
        TaskRegistryError,
        lambda: task_contract(with_task(3, metrics=("bogus-metric",)), "X4"),
        match="unknown metric",
    )
    _raises(
        TaskRegistryError,
        lambda: task_contract(spec, "nope"),
        match="unknown task",
    )


def test_metric_implementations() -> None:
    registry = default_registry()
    macro_f1 = registry.get("macro-F1").implementation
    assert macro_f1([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    assert macro_f1([0, 1, 2], [1, 2, 0]) == 0.0

    auroc = registry.get("AUROC").implementation
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0

    # Hand-computed multilabel values.
    y_true = [{"a", "b"}, {"a"}]
    y_pred = [{"a"}, {"a", "c"}]
    # universe {a,b,c}; row diffs {b} and {c} -> 2 / (2*3) = 1/3.
    assert abs(multilabel_hamming_loss(y_true, y_pred) - (1 / 3)) < 1e-12
    assert multilabel_subset_accuracy(y_true, y_pred) == 0.0
    assert multilabel_hamming_loss(y_true, y_true) == 0.0
    assert multilabel_subset_accuracy(y_true, y_true) == 1.0
    # Codes need not be strings.
    assert multilabel_subset_accuracy([[1, 2], [3]], [[2, 1], [3]]) == 1.0
    # All-label-free rows agree perfectly on an empty universe.
    assert multilabel_hamming_loss([[], []], [[], []]) == 0.0

    _raises(
        TaskRegistryError,
        lambda: multilabel_hamming_loss([{"a"}], [{"a"}, {"b"}]),
        match="length mismatch",
    )
    _raises(
        TaskRegistryError,
        lambda: multilabel_subset_accuracy([], []),
        match="no rows",
    )
    _raises(
        TaskRegistryError,
        lambda: multilabel_hamming_loss([[{"nested"}]], [[{"nested"}]]),
        match="not an iterable of hashable",
    )
