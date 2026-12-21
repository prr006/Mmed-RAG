"""WP8 runtime integration tests: the generic runner serves declared
contracts end-to-end (compatibility gate -> records validation -> image
load -> ranking -> task scoring -> provenance), and the Explorer serves
spec-derived descriptors/labels additively.

Synthetic fixtures only — no real dataset, no downloads. Fixture specs are
derived from the registered FairVLMed spec by ``dataclasses.replace`` so
every required declaration stays valid; only the dataset-varying parts
(identity, image layout, embedding dim, retrieval binding, labels, tasks)
are overridden.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

from m1.dataset import FAIRVLMED
from m1.dataset.compatibility import CompatibilityError
from m1.dataset.images import FileImageProvider
from m1.dataset.records import canonicalize_record
from m1.dataset.spec import (
    ImageSpec,
    LabelSpec,
    RetrievalConfig,
    TaskSpec,
)
from m1.experiment.generic_run import GenericRunError, run_generic_task


def _synthetic_spec() -> object:
    image = ImageSpec(
        member="pixels",
        dtype="uint8",
        shape=None,
        description="synthetic RGB fixture images",
        container="file-images",
        path_pattern="{record_id}.png",
        channels=3,
        channel_order="RGB",
    )
    retrieval = RetrievalConfig(
        similarity="cosine",
        metric="cosine",
        k_store=15,
        tie_break="score_desc,id_asc",
        similarity_transform="none",
    )
    labels = (
        LabelSpec(
            name="grade",
            sources=("synthetic-fixture",),
            codebook={0: "grade 0", 1: "grade 1", 2: "grade 2"},
            role="target",
            kind="multiclass",
            display_name="Grade",
        ),
    )
    ev = replace(
        FAIRVLMED.eval,
        tasks=(
            TaskSpec(
                task_id="grade",
                kind="label_transfer",
                label_name="grade",
                query_split=None,
                corpus_split=None,
                metrics=("macro-F1", "balanced_accuracy"),
                claim_scope="synthetic fixture only",
            ),
        ),
    )
    return replace(
        FAIRVLMED,
        dataset_id="synth-retina",
        display_name="Synthetic Retina (test fixture)",
        modality="fundus-tabular",
        image=image,
        embedding=replace(FAIRVLMED.embedding, dim=4),
        retrieval=retrieval,
        labels=labels,
        eval=ev,
    )


def _binary_spec() -> object:
    base = _synthetic_spec()
    labels = (
        LabelSpec(
            name="disease",
            sources=("synthetic-fixture",),
            codebook={0: "absent", 1: "present"},
            role="target",
            kind="binary",
            display_name="Disease",
            positive_codes=(1,),
            negative_codes=(0,),
        ),
    )
    ev = replace(
        base.eval,
        tasks=(
            TaskSpec(
                task_id="screen",
                kind="label_transfer",
                label_name="disease",
                query_split=None,
                corpus_split=None,
                metrics=("AUROC", "balanced_accuracy"),
                claim_scope="synthetic fixture only",
            ),
        ),
    )
    return replace(base, dataset_id="synth-binary", labels=labels, eval=ev)


def _records(spec, layout, root: Path | None = None):
    records = []
    for record_id, split, label_name, code in layout:
        ref = f"{record_id}.png"
        if root is not None:
            (root / ref).write_bytes(b"fake-image-bytes")
        records.append(
            canonicalize_record(
                spec,
                record_id=record_id,
                split=split,
                image_ref=ref,
                labels={label_name: code},
            )
        )
    return records


_VECTORS = {
    "c0": [1.0, 0.0, 0.0, 0.0], "c1": [0.99, 0.01, 0.0, 0.0],
    "c2": [0.0, 1.0, 0.0, 0.0], "c3": [0.01, 0.99, 0.0, 0.0],
    "c4": [0.0, 0.0, 1.0, 0.0], "c5": [0.0, 0.01, 0.99, 0.0],
    "q0": [1.0, 0.0, 0.0, 0.0], "q1": [0.0, 1.0, 0.0, 0.0], "q2": [0.0, 0.0, 1.0, 0.0],
}


def test_generic_runner_multiclass_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        spec = _synthetic_spec()
        records = _records(
            spec,
            [
                ("c0", "train", "grade", 0), ("c1", "train", "grade", 0),
                ("c2", "train", "grade", 1), ("c3", "train", "grade", 1),
                ("c4", "train", "grade", 2), ("c5", "train", "grade", 2),
                ("q0", "test", "grade", 0), ("q1", "test", "grade", 1),
                ("q2", "test", "grade", 2),
            ],
            root=root,
        )
        provider = FileImageProvider(
            spec, root, decoder=lambda path: ("rgb-bytes", path.suffix)
        )
        out = root / "run"
        result = run_generic_task(
            spec, records, task_id="grade", vectors=_VECTORS,
            image_provider=provider, out_dir=out, knn_k=3,
        )
        assert result.scores["macro-F1"] == 1.0
        assert result.scores["balanced_accuracy"] == 1.0
        assert result.manifest["dataset_id"] == "synth-retina"
        assert result.manifest["task_id"] == "grade"
        assert result.manifest["label_kind"] == "multiclass"
        assert result.manifest["images_loaded"] == 9
        assert result.manifest["query_count"] == 3
        assert result.manifest["corpus_count"] == 6
        summary = json.loads(result.summary_path.read_text())
        assert summary["dataset_id"] == "synth-retina"
        assert summary["outputs"]["rankings_sha256"] == result.rankings_sha256
        rankings = [
            json.loads(line)
            for line in result.rankings_path.read_text().splitlines()
        ]
        assert len(rankings) == 18  # 3 queries x 6 stored (k_store capped by corpus)
        assert rankings[0]["q"] == "q0" and rankings[0]["r"] in ("c0", "c1")


def test_generic_runner_binary_scores():
    spec = _binary_spec()
    records = _records(
        spec,
        [
            ("c0", "train", "disease", 0), ("c1", "train", "disease", 1),
            ("c2", "train", "disease", 0), ("c3", "train", "disease", 1),
            ("q0", "test", "disease", 1), ("q1", "test", "disease", 0),
        ],
    )
    vectors = {
        "c0": [1.0, 0.0, 0.0, 0.0], "c1": [0.0, 1.0, 0.0, 0.0],
        "c2": [0.9, 0.1, 0.0, 0.0], "c3": [0.1, 0.9, 0.0, 0.0],
        "q0": [0.0, 1.0, 0.0, 0.0], "q1": [1.0, 0.0, 0.0, 0.0],
    }
    result = run_generic_task(
        spec, records, task_id="screen", vectors=vectors, knn_k=1
    )
    assert result.scores["AUROC"] == 1.0
    assert result.scores["balanced_accuracy"] == 1.0
    assert result.summary_path is None


def test_generic_runner_refuses_incoherent_binding():
    spec = _synthetic_spec()
    bad = replace(
        spec,
        retrieval=RetrievalConfig(
            similarity="cosine", metric="ip", k_store=15,
            tie_break="score_desc,id_asc", similarity_transform="none",
        ),
    )
    records = _records(
        spec,
        [("c0", "train", "grade", 0), ("q0", "test", "grade", 0)],
    )
    try:
        run_generic_task(bad, records, task_id="grade", vectors=_VECTORS)
    except CompatibilityError as exc:
        assert "metric" in str(exc)
    else:
        raise AssertionError("incoherent binding must be refused by the WP5 gate")


def test_generic_runner_refuses_missing_vector_and_foreign_records():
    spec = _synthetic_spec()
    records = _records(
        spec,
        [
            ("c0", "train", "grade", 0), ("c1", "train", "grade", 1),
            ("q0", "test", "grade", 0), ("q1", "test", "grade", 1),
        ],
    )
    vectors = {
        "c0": [1.0, 0.0, 0.0, 0.0], "c1": [0.0, 1.0, 0.0, 0.0],
        "q0": [1.0, 0.0, 0.0, 0.0],
    }
    try:
        run_generic_task(spec, records, task_id="grade", vectors=vectors)
    except GenericRunError as exc:
        assert "q1" in str(exc)
    else:
        raise AssertionError("missing vector must be refused")

    foreign = replace(spec, dataset_id="someone-elses-dataset")
    try:
        run_generic_task(foreign, records, task_id="grade", vectors=_VECTORS)
    except GenericRunError as exc:
        assert "dataset_id" in str(exc)
    else:
        raise AssertionError("records from another dataset must be refused")


def test_explorer_descriptor_is_spec_derived_and_additive():
    from app.explorer import ExplorerService
    from app.settings import Settings

    service = ExplorerService(Settings())
    descriptor = service.dataset_descriptor()
    assert descriptor["dataset_id"] == FAIRVLMED.dataset_id == "fairvlmed"
    label_names = [label["name"] for label in descriptor["labels"]]
    assert "glaucoma" in label_names
    task_ids = [task["task_id"] for task in descriptor["tasks"]]
    assert "P1" in task_ids and "P2" in task_ids
    p2 = next(t for t in descriptor["tasks"] if t["task_id"] == "P2")
    assert p2["label_name"] == "glaucoma" and p2["label_kind"] == "binary"
    assert "AUROC" in p2["metrics"]
    assert descriptor["retrieval"]["similarity"] == "cosine"
    assert descriptor["embedding"]["dim"] == FAIRVLMED.embedding.dim
    cached = service.dataset_descriptor()
    assert cached is descriptor  # cached per instance (spec-only, no I/O)

    health = service.status()
    assert health["dataset_id"] == "fairvlmed"


def test_explorer_generic_label_companion():
    from app.explorer import ExplorerService
    from app.settings import Settings

    service = ExplorerService(Settings())
    positive = service._generic_label(1)
    assert positive is not None
    assert positive["name"] == "glaucoma"
    assert positive["kind"] == "binary"
    assert positive["code"] == 1
    negative = service._generic_label(0)
    assert negative["meaning"] != positive["meaning"]


def test_fairvlmed_image_provider_serves_explorer_shape():
    from app.explorer import ExplorerService
    from app.settings import Settings

    service = ExplorerService(Settings())
    provider = service._image_provider()
    assert provider is not None
    assert type(provider).__name__ == "NpzMemberImageProvider"


# --------------------------------------------------------------------- #
# Post-audit hardening (duplicate ids, split safety, determinism,       #
# provenance inputs, transform honesty, overwrite guard, vector types)  #
# --------------------------------------------------------------------- #

def _grade_layout():
    return [
        ("c0", "train", "grade", 0), ("c1", "train", "grade", 0),
        ("c2", "train", "grade", 1), ("c3", "train", "grade", 1),
        ("c4", "train", "grade", 2), ("c5", "train", "grade", 2),
        ("q0", "test", "grade", 0), ("q1", "test", "grade", 1),
        ("q2", "test", "grade", 2),
    ]


def test_generic_runner_refuses_duplicate_record_ids():
    spec = _synthetic_spec()
    records = _records(
        spec,
        [("c0", "train", "grade", 0), ("c0", "train", "grade", 2),
         ("c1", "train", "grade", 1), ("q0", "test", "grade", 0)],
    )
    try:
        run_generic_task(spec, records, task_id="grade", vectors=_VECTORS)
    except GenericRunError as exc:
        assert "duplicate" in str(exc) and "c0" in str(exc)
    else:
        raise AssertionError("duplicate record ids must be refused")


def test_generic_runner_refuses_retrieval_self_split():
    spec = _synthetic_spec()
    ev = replace(
        spec.eval,
        tasks=(TaskSpec(task_id="self", kind="image_image", label_name="grade",
                        query_split="training", corpus_split="training",
                        metrics=("R@1",), claim_scope="probe"),),
    )
    spec_self = replace(spec, eval=ev)
    records = _records(spec, _grade_layout())
    try:
        run_generic_task(spec_self, records, task_id="self", vectors=_VECTORS)
    except GenericRunError as exc:
        assert "self-match" in str(exc)
    else:
        raise AssertionError("retrieval over its own corpus split must be refused")


def test_generic_runner_refuses_reserved_split():
    spec = _synthetic_spec()  # inherits FairVLMed reserved={'validation'}
    ev = replace(
        spec.eval,
        tasks=(TaskSpec(task_id="res", kind="label_transfer", label_name="grade",
                        query_split="validation", corpus_split="training",
                        metrics=("macro-F1",), claim_scope="probe"),),
    )
    spec_res = replace(spec, eval=ev)
    records = _records(spec, _grade_layout()[:2] + [("v0", "validation", "grade", 0)])
    vectors = dict(_VECTORS)
    vectors["v0"] = [1.0, 0.0, 0.0, 0.0]
    try:
        run_generic_task(spec_res, records, task_id="res", vectors=vectors)
    except GenericRunError as exc:
        assert "reserved" in str(exc)
    else:
        raise AssertionError("reserved split must not be consumable")


def test_generic_runner_refuses_unsupported_transform():
    spec = _synthetic_spec()
    spec_t = replace(
        spec, retrieval=replace(spec.retrieval, similarity_transform="exp")
    )
    records = _records(spec, _grade_layout()[:2])
    try:
        run_generic_task(spec_t, records, task_id="grade", vectors=_VECTORS)
    except GenericRunError as exc:
        assert "similarity_transform" in str(exc)
    else:
        raise AssertionError("unsupported transform must be refused, not ignored")


def test_generic_runner_vector_container_validation():
    from fractions import Fraction

    spec = _synthetic_spec()
    records = _records(spec, _grade_layout())

    bad_int = dict(_VECTORS)
    bad_int["q0"] = 5
    try:
        run_generic_task(spec, records, task_id="grade", vectors=bad_int)
    except GenericRunError as exc:
        assert "sequence of numbers" in str(exc)
    else:
        raise AssertionError("int vector must raise GenericRunError")

    bad_bytes = dict(_VECTORS)
    bad_bytes["q0"] = bytes([1, 0, 0, 0])
    try:
        run_generic_task(spec, records, task_id="grade", vectors=bad_bytes)
    except GenericRunError as exc:
        assert "not bytes" in str(exc)
    else:
        raise AssertionError("bytes vector must be refused")

    frac = dict(_VECTORS)
    frac["q0"] = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
    result = run_generic_task(spec, records, task_id="grade", vectors=frac, knn_k=1)
    assert result.scores["macro-F1"] == 1.0

    try:
        import numpy as np
    except ImportError:
        return  # numbers.Real path already covered by the Fraction case
    np_vec = dict(_VECTORS)
    np_vec["q0"] = np.array([1.0, 0.0, 0.0, 0.0])
    np_vec["q1"] = [np.float32(0), np.float32(1), np.float32(0), np.float32(0)]
    np_vec["q2"] = [np.float32(0), np.float32(0), np.float32(1), np.float32(0)]
    result = run_generic_task(spec, records, task_id="grade", vectors=np_vec, knn_k=1)
    assert result.scores["macro-F1"] == 1.0


def _rankings_by_query(path):
    grouped: dict[str, list] = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            grouped.setdefault(row["q"], []).append((row["r"], row["score"]))
    return grouped


def test_generic_runner_permutation_invariance_and_id_tiebreak():
    spec = _synthetic_spec()
    records = _records(spec, _grade_layout())
    with tempfile.TemporaryDirectory() as tmp:
        first = run_generic_task(
            spec, records, task_id="grade", vectors=_VECTORS,
            out_dir=Path(tmp) / "a", knn_k=3,
        )
        second = run_generic_task(
            spec, list(reversed(records)), task_id="grade", vectors=_VECTORS,
            out_dir=Path(tmp) / "b", knn_k=3,
        )
        assert first.scores == second.scores
        assert first.summary_sha256 == second.summary_sha256
        assert _rankings_by_query(first.rankings_path) == _rankings_by_query(
            second.rankings_path
        )
        assert first.rankings_path.read_bytes() == second.rankings_path.read_bytes()
        assert first.manifest["inputs"] == second.manifest["inputs"]

    # Exact ties are broken by record_id (score_desc,id_asc), not position.
    tie_records = _records(
        spec,
        [("b", "train", "grade", 1), ("a", "train", "grade", 0),
         ("q0", "test", "grade", 0)],
    )
    tie_vectors = {"a": [1.0, 0, 0, 0], "b": [1.0, 0, 0, 0], "q0": [1.0, 0, 0, 0]}
    result = run_generic_task(
        spec, tie_records, task_id="grade", vectors=tie_vectors, knn_k=1
    )
    assert result.scores["macro-F1"] == 1.0  # 'a' (grade 0) wins the tie


def test_generic_runner_overwrite_guard_and_force():
    spec = _synthetic_spec()
    records = _records(spec, _grade_layout())
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run"
        out.mkdir()
        sentinel = out / spec.artifact_hints.summary
        sentinel.write_text("SENTINEL")
        try:
            run_generic_task(
                spec, records, task_id="grade", vectors=_VECTORS, out_dir=out
            )
        except GenericRunError as exc:
            assert "overwrite" in str(exc)
        else:
            raise AssertionError("existing outputs must be preserved by default")
        assert sentinel.read_text() == "SENTINEL"
        result = run_generic_task(
            spec, records, task_id="grade", vectors=_VECTORS,
            out_dir=out, force=True,
        )
        assert result.summary_path.is_file()
        assert "SENTINEL" not in result.summary_path.read_text()


def test_generic_runner_manifest_inputs_and_depth():
    spec = _synthetic_spec()
    records = _records(spec, _grade_layout())
    result = run_generic_task(
        spec, records, task_id="grade", vectors=_VECTORS, knn_k=99
    )
    assert result.manifest["depth"] == 6  # min(k_store=15, corpus=6)
    assert result.manifest["knn_k_requested"] == 99
    assert result.manifest["knn_k"] == 6
    inputs = result.manifest["inputs"]
    assert inputs["records_used"] == 9
    assert len(inputs["records_sha256"]) == 64
    assert len(inputs["vectors_sha256"]) == 64
    assert inputs["records_sha256"] != inputs["vectors_sha256"]
