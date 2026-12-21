"""WP9 synthetic second-dataset end-to-end proof.

A complete synthetic dataset — file-backed images, multiclass labels —
flows through every platform layer without any FairVLMed assumption:

    discovery (WP1 spec validation)
      -> source audit (WP5 records-vs-spec + WP4 provider layout over
         every record)
      -> WP2 canonical records
      -> WP4 file-image loading
      -> WP5 embedding/retrieval compatibility gate
      -> WP6 task-contract evaluation (via the WP8 generic runner)
      -> WP7-style provenance manifest (dataset_id, binding fingerprint,
         output digests)

Synthetic fixtures only: tiny byte files and stub decoders, no downloads,
no second real dataset.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path

from m1.dataset import FAIRVLMED
from m1.dataset.compatibility import (
    require_compatible,
    validate_records_against_spec,
)
from m1.dataset.images import FileImageProvider
from m1.dataset.records import canonicalize_record
from m1.dataset.spec import (
    ImageSpec,
    LabelSpec,
    RetrievalConfig,
    TaskSpec,
    validate_dataset_spec,
)
from m1.eval.tasks import declared_task_contracts
from m1.experiment.generic_run import run_generic_task


def _second_dataset_spec():
    """A synthetic fundus dataset: file images, 3-class grade label."""
    image = ImageSpec(
        member="pixels",
        dtype="uint8",
        shape=None,
        description="synthetic RGB fixture photographs",
        container="file-images",
        path_pattern="images/{record_id}.png",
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
            codebook={0: "no DR", 1: "mild DR", 2: "severe DR"},
            role="target",
            kind="multiclass",
            display_name="DR grade",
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
                claim_scope="synthetic fixture only — no clinical claim",
            ),
            TaskSpec(
                task_id="grade-retrieval",
                kind="image_image",
                label_name="grade",
                query_split=None,
                corpus_split=None,
                metrics=("R@1", "R@5", "MRR@10"),
                claim_scope="synthetic fixture only — no clinical claim",
            ),
        ),
        expected_counts={"train": 6, "test": 3},
    )
    return replace(
        FAIRVLMED,
        dataset_id="synth-fundus",
        display_name="Synthetic Fundus (WP9 fixture)",
        modality="fundus-tabular",
        image=image,
        embedding=replace(FAIRVLMED.embedding, dim=4),
        retrieval=retrieval,
        labels=labels,
        eval=ev,
    )


# Class-prototype geometry: each query sits on its own class prototype, so
# nearest-neighbour transfer and label-relevance ranks are both perfect.
_VECTORS = {
    "c0": [1.0, 0.02, 0.0, 0.0], "c1": [0.98, 0.0, 0.02, 0.0],
    "c2": [0.02, 1.0, 0.0, 0.0], "c3": [0.0, 0.99, 0.02, 0.0],
    "c4": [0.0, 0.02, 1.0, 0.0], "c5": [0.02, 0.0, 0.99, 0.0],
    "q0": [1.0, 0.0, 0.0, 0.0], "q1": [0.0, 1.0, 0.0, 0.0], "q2": [0.0, 0.0, 1.0, 0.0],
}
_LAYOUT = [
    ("c0", "train", 0), ("c1", "train", 0),
    ("c2", "train", 1), ("c3", "train", 1),
    ("c4", "train", 2), ("c5", "train", 2),
    ("q0", "test", 0), ("q1", "test", 1), ("q2", "test", 2),
]


def test_synthetic_second_dataset_end_to_end():
    spec = _second_dataset_spec()

    # 1. Discovery: the WP1 opt-in validator accepts the declaration.
    assert validate_dataset_spec(spec) is spec

    # 2. WP6 contracts resolve from the declaration alone.
    contracts = {c.task_id: c for c in declared_task_contracts(spec)}
    assert contracts["grade"].label_kind == "multiclass"
    assert contracts["grade-retrieval"].label_kind == "multiclass"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "images").mkdir()

        # 3+4. Source tree + WP2 canonical records; WP4 loads every image.
        records = []
        for record_id, split, grade in _LAYOUT:
            (root / "images" / f"{record_id}.png").write_bytes(
                b"synthetic-image:" + record_id.encode()
            )
            records.append(
                canonicalize_record(
                    spec,
                    record_id=record_id,
                    split=split,
                    image_ref=f"images/{record_id}.png",
                    labels={"grade": grade},
                )
            )
        provider = FileImageProvider(
            spec, root, decoder=lambda path: path.read_bytes()
        )
        for record in records:
            image = provider.load(record.image_ref)
            assert image.payload.startswith(b"synthetic-image:")

        # 5. Source audit: records speak the spec vocabulary; binding coheres.
        assert validate_records_against_spec(spec, records) == ()
        settings = require_compatible(spec)
        assert (settings.similarity, settings.metric, settings.k_store) == (
            "cosine", "cosine", 15,
        )

        # 6. Task evaluation through the generic runner (both tasks).
        out = root / "runs" / "grade"
        result = run_generic_task(
            spec, records, task_id="grade", vectors=_VECTORS,
            image_provider=provider, out_dir=out, knn_k=3,
        )
        assert result.scores == {"macro-F1": 1.0, "balanced_accuracy": 1.0}

        retrieval = run_generic_task(
            spec, records, task_id="grade-retrieval", vectors=_VECTORS,
            image_provider=provider,
        )
        assert retrieval.scores["R@1"] == 1.0
        assert retrieval.scores["R@5"] == 1.0
        assert retrieval.scores["MRR@10"] == 1.0

        # 7. Provenance: identity + binding fingerprint + digests verify.
        summary = json.loads(result.summary_path.read_text())
        assert summary["dataset_id"] == "synth-fundus"
        assert summary["schema"] == "m1.generic.run/1"
        assert summary["label_kind"] == "multiclass"
        assert summary["images_loaded"] == 9
        fingerprint = hashlib.sha256(
            json.dumps(summary["binding"], sort_keys=True).encode("utf-8")
        ).hexdigest()
        assert fingerprint == summary["binding_sha256"]
        rankings_bytes = result.rankings_path.read_bytes()
        assert hashlib.sha256(rankings_bytes).hexdigest() == result.rankings_sha256
        top = [
            json.loads(line)
            for line in rankings_bytes.decode().splitlines()
            if line
        ]
        assert top[0]["q"] == "q0" and top[0]["score"] > 0.99

        # The records file the operator would ship alongside the run.
        records_path = root / "records.jsonl"
        records_path.write_text(
            "".join(
                json.dumps(record.to_dict(), sort_keys=True) + "\n"
                for record in records
            )
        )
        assert records_path.is_file()


def test_synthetic_manifest_carries_input_digests_and_depth():
    spec = _second_dataset_spec()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "images").mkdir()
        records = []
        for record_id, split, grade in _LAYOUT:
            (root / "images" / f"{record_id}.png").write_bytes(b"synthetic-image")
            records.append(
                canonicalize_record(
                    spec, record_id=record_id, split=split,
                    image_ref=f"images/{record_id}.png", labels={"grade": grade},
                )
            )
        grade_run = run_generic_task(
            spec, records, task_id="grade", vectors=_VECTORS, knn_k=3,
            out_dir=root / "run-grade",
        )
        retr_run = run_generic_task(
            spec, records, task_id="grade-retrieval", vectors=_VECTORS,
        )
        assert grade_run.manifest["depth"] == 6
        assert grade_run.manifest["inputs"]["records_used"] == 9
        # Same inputs scored by two tasks -> identical input identities.
        assert grade_run.manifest["inputs"] == retr_run.manifest["inputs"]
