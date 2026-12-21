"""Bundle one validated artefact set into a runnable, provenance-carrying object (S4.1).

A bundle is the only thing the evaluation driver accepts. It answers, in one place,
the questions a run must be able to answer afterwards: which payload, which digest,
which records, which rows belong to which filename and split, and what was refused.

Construction is fail-closed. Every artefact is inspected (K15/K16), the annotations
are reconciled by filename (S2), the reserved split is reported as *present but
forbidden* rather than quietly excluded, and the resulting provenance block carries
the digests a manifest will later repeat. Nothing here reads a dataset path of its
own: the caller supplies specs, and the paths are whatever the specs say.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from m1.data.schema import M1Error
from m1.dataset.fairvlmed import FAIRVLMED
from m1.dataset.spec import EmbeddingSpec
from m1.embedding.alignment import Alignment, Records, build_alignment, parse_records
from m1.embedding.artifacts import ArtifactInfo, ArtifactSpec, inspect_all
from m1.embedding.store import EmbeddingStore

BUNDLE_SCHEMA = "m1.s4.bundle/1"


class BundleError(M1Error):
    """The artefacts cannot be assembled into a runnable bundle."""


@dataclass(frozen=True, slots=True)
class Bundle:
    """A validated image (+ optional text) payload, its records, and its provenance."""

    image: ArtifactInfo
    alignment: Alignment
    store: EmbeddingStore
    text: ArtifactInfo | None
    checkpoint_identifier: str
    checkpoint_sha256: str
    checkpoint_verified: bool
    records_path: str
    records_sha256: str
    #: The embedding binding provenance and validation are stated against
    #: (defaults to the FairVLMed spec; injected by ``build_bundle``).
    embedding: EmbeddingSpec = FAIRVLMED.embedding
    #: WP7: the dataset whose artefacts these are, recorded in provenance.
    #: Defaults to FairVLMed so existing constructions are unchanged.
    dataset_id: str = FAIRVLMED.dataset_id

    # ------------------------------------------------------------------ views
    @property
    def image_count(self) -> int:
        return self.image.count

    @property
    def text_count(self) -> int:
        return self.text.count if self.text is not None else 0

    def split_counts(self) -> dict[str, int]:
        return self.alignment.counts()

    def forbidden_present(self) -> dict[str, int]:
        return self.store.forbidden_present()

    def provenance(self) -> dict:
        """Everything a manifest repeats, in one canonical structure."""
        image = {
            "path": str(self.image.path),
            "file_sha256": self.image.file_sha256,
            "array_sha256": self.image.array_sha256,
            "shape": list(self.image.shape),
            "dtype": self.image.dtype,
            "nbytes": self.image.nbytes,
            "count": self.image.count,
        }
        text = None
        if self.text is not None:
            text = {
                "path": str(self.text.path),
                "file_sha256": self.text.file_sha256,
                "array_sha256": self.text.array_sha256,
                "shape": list(self.text.shape),
                "dtype": self.text.dtype,
                "nbytes": self.text.nbytes,
                "count": self.text.count,
            }
        return {
            "schema": BUNDLE_SCHEMA,
            "dataset_id": self.dataset_id,
            "embed_dim": self.embedding.dim,
            "embed_dtype": self.embedding.dtype,
            "embed_tol": self.embedding.tol,
            "image_emb": image,
            "text_emb": text,
            "records": {
                "path": self.records_path,
                "file_sha256": self.records_sha256,
                "count": self.alignment.count,
            },
            "checkpoint": {
                "identifier": self.checkpoint_identifier,
                "sha256": self.checkpoint_sha256,
                "verified": self.checkpoint_verified,
            },
            "split_counts": dict(sorted(self.split_counts().items())),
            "forbidden_present": dict(sorted(self.forbidden_present().items())),
            "digest_policy": "K15: every payload, records and checkpoint digest is required; no override",
        }

    def provenance_json(self) -> str:
        return json.dumps(self.provenance(), indent=2, sort_keys=True) + "\n"

    def write_provenance(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.provenance_json(), encoding="utf-8")
        return target


def build_bundle(
    *,
    image_spec: ArtifactSpec,
    record_rows: Sequence[Mapping[str, object]],
    csv_rows: Sequence[Mapping[str, object]],
    records_path: str,
    records_sha256: str,
    checkpoint_identifier: str,
    checkpoint_sha256: str,
    checkpoint_verified: bool,
    text_spec: ArtifactSpec | None = None,
    check_values: bool = True,
    embedding: EmbeddingSpec = FAIRVLMED.embedding,
    dataset_id: str = FAIRVLMED.dataset_id,
) -> Bundle:
    """Inspect, reconcile and bundle. Any deviation raises before a run can start."""
    if not records_sha256:
        raise BundleError("records digest absent — K15 requires one and there is no override")
    if not checkpoint_sha256:
        raise BundleError("checkpoint digest absent — K15 requires one")
    if not checkpoint_identifier:
        raise BundleError("checkpoint identifier absent")

    records: Records = parse_records(record_rows)
    specs = [image_spec] + ([text_spec] if text_spec is not None else [])
    infos = inspect_all(specs, check_values=check_values)
    image_info = infos[0]
    text_info = infos[1] if text_spec is not None else None

    if image_info.count != records.count:
        raise BundleError(
            f"image payload has {image_info.count} rows but the records describe "
            f"{records.count} filenames"
        )
    if text_info is not None and text_info.count != embedding.text_count:
        raise BundleError(
            f"text payload has {text_info.count} rows; P1 requires TEXT_COUNT="
            f"{embedding.text_count}"
        )

    alignment = build_alignment(csv_rows, records)
    store = EmbeddingStore(artifact=image_info, records=records, embedding=embedding)

    return Bundle(
        image=image_info,
        alignment=alignment,
        store=store,
        text=text_info,
        checkpoint_identifier=checkpoint_identifier,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_verified=bool(checkpoint_verified),
        records_path=records_path,
        records_sha256=records_sha256,
        embedding=embedding,
        dataset_id=dataset_id,
    )
