"""Fixtures for the S4 gates: synthetic artefacts, records and vectors.

Everything here is built in a temporary directory from numbers the tests choose, so
no dataset, embedding payload or checkpoint is ever touched. The ``.npy`` writer is
deliberately minimal (v1.0, C order, little-endian float32) because that is the real
layout S4 must accept; producing it byte-for-byte is what makes the integrity tests
meaningful rather than tautological.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
from typing import Iterable, Sequence

from m1 import config
from m1.embedding.alignment import Records, parse_records
from m1.embedding.artifacts import ArtifactInfo, ArtifactSpec, inspect
from m1.embedding.store import EmbeddingStore

_NPY_MAGIC = b"\x93NUMPY"

_USE_OF = {config.TRAIN: "Training", config.VAL: "Validation", config.TEST: "Test"}


# --------------------------------------------------------------------------- #
# .npy writing
# --------------------------------------------------------------------------- #
def npy_bytes(rows: Sequence[Sequence[float]], *, dtype: str = "<f4") -> bytes:
    """Serialise rows as a v1.0 C-order ``.npy`` payload."""
    matrix = [list(row) for row in rows]
    count = len(matrix)
    dim = len(matrix[0]) if matrix else 0
    for row in matrix:
        if len(row) != dim:
            raise ValueError("ragged rows")
    header = (
        "{'descr': '%s', 'fortran_order': False, 'shape': (%d, %d), }" % (dtype, count, dim)
    )
    padding = 16 - ((10 + len(header) + 1) % 16)
    full_header = (header + " " * padding + "\n").encode("latin1")
    if dtype == "<f4":
        payload = b"".join(struct.pack(f"<{dim}f", *row) for row in matrix)
    elif dtype == "<f8":
        payload = b"".join(struct.pack(f"<{dim}d", *row) for row in matrix)
    else:  # pragma: no cover - only the two dtypes tests need
        raise ValueError(f"unsupported dtype {dtype}")
    return _NPY_MAGIC + bytes([1, 0]) + struct.pack("<H", len(full_header)) + full_header + payload


def write_npy(path: Path, rows: Sequence[Sequence[float]], *, dtype: str = "<f4") -> Path:
    Path(path).write_bytes(npy_bytes(rows, dtype=dtype))
    return Path(path)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spec_for(
    path: Path, rows: Sequence[Sequence[float]], *, role: str = "image", array_sha: bool = False
) -> ArtifactSpec:
    """An acceptable declaration for a file just written."""
    matrix = [list(row) for row in rows]
    shape = (len(matrix), len(matrix[0]) if matrix else 0)
    return ArtifactSpec(
        path=Path(path),
        expected_shape=shape,
        file_sha256=sha(path),
        array_sha256=None,
        role=role,
    )


def artifact(
    directory: Path, rows: Sequence[Sequence[float]], *, name: str = "embeddings.npy", role: str = "image"
) -> tuple[ArtifactSpec, ArtifactInfo]:
    """Write an artefact and validate it, returning its spec and info."""
    path = write_npy(Path(directory) / name, rows)
    spec = spec_for(path, rows, role=role)
    return spec, inspect(spec)


# --------------------------------------------------------------------------- #
# vectors and records
# --------------------------------------------------------------------------- #
def one_hot(count: int, dim: int) -> list[list[float]]:
    """Unit-norm, mutually orthogonal rows — cosine 0 between any two."""
    return [[1.0 if j == i % dim else 0.0 for j in range(dim)] for i in range(count)]


def unit_rows(count: int, dim: int, *, phase: float = 0.37) -> list[list[float]]:
    """Distinct unit rows with non-degenerate cosines."""
    rows = []
    for i in range(count):
        row = [math.cos(phase * (i + 1) * (j + 1)) for j in range(dim)]
        norm = math.sqrt(math.fsum(x * x for x in row))
        rows.append([x / norm for x in row])
    return rows


def records_rows(train: int, val: int, tests: int, *, prefix: str = "data_") -> list[dict]:
    rows: list[dict] = []
    index = 0
    for split, count in ((config.TRAIN, train), (config.VAL, val), (config.TEST, tests)):
        for _ in range(count):
            rows.append({"filename": f"{prefix}{index:05d}.npz", "split": split})
            index += 1
    return rows


def records(train: int = 4, val: int = 2, tests: int = 3) -> Records:
    return parse_records(records_rows(train, val, tests))


def csv_rows(recs: Records, *, use_of: dict[str, str] | None = None) -> list[dict]:
    """The annotation CSV as the aligner sees it: filename + ``use`` only."""
    mapping = use_of or {}
    return [
        {"filename": entry.filename, "use": mapping.get(entry.filename, _USE_OF[entry.split])}
        for entry in recs.entries
    ]


def store(directory: Path, *, train: int = 4, val: int = 2, tests: int = 3) -> EmbeddingStore:
    """A store with a full-width (EMBED_DIM) artefact over a small record set."""
    count = train + val + tests
    rows = unit_rows(count, config.EMBED_DIM)
    spec, info = artifact(directory, rows)
    recs = parse_records(records_rows(train, val, tests))
    return EmbeddingStore(artifact=info, records=recs)


def payload_dict(path: Path, rows: Sequence[Sequence[float]]) -> dict:
    """The manifest's view of a payload, for the run-record tests."""
    matrix = [list(row) for row in rows]
    return {
        "path": str(path),
        "file_sha256": sha(path),
        "count": len(matrix),
        "shape": (len(matrix), len(matrix[0]) if matrix else 0),
        "dtype": config.EMBED_DTYPE,
        "nbytes": len(matrix) * config.EMBED_DIM * 4,
        "array_sha256": None,
    }


def flatten(iterables: Iterable[Iterable[int]]) -> list[int]:
    return [item for group in iterables for item in group]


# --------------------------------------------------------------------------- #
# Run-record builders
# --------------------------------------------------------------------------- #
def payload_ref(count: int, *, name: str = "embeddings.npy", digest: str = "a" * 64) -> dict:
    return {
        "path": f"/derived/{name}",
        "file_sha256": digest,
        "count": count,
        "shape": (count, config.EMBED_DIM),
        "dtype": config.EMBED_DTYPE,
        "nbytes": count * config.EMBED_DIM * 4,
        "array_sha256": "b" * 64,
    }


def _record_kwargs(track: str) -> dict:
    from m1.experiment.retrieval_run import (
        CheckpointRef,
        CodeRef,
        OutputsRef,
        PayloadRef,
        RecordsRef,
        TokenizerRef,
    )

    kwargs = {
        "run_id": f"{track.lower()}-2026-12-19T00:00:00Z",
        "track": track,
        "arm": "A",
        "claim_scope": "frozen_alignment" if track == "P1" else "knn_confirmatory",
        "image_emb": PayloadRef(**payload_ref(10_000)),
        "records": RecordsRef(
            path="/derived/records.csv", file_sha256="c" * 64, count=10_000, unique_filenames=10_000
        ),
        "checkpoint": CheckpointRef(identifier="RN50-CC12M", sha256="d" * 64, verified=False),
        "code": CodeRef(sha="e" * 40, dirty=False),
        "outputs": OutputsRef(
            per_query_jsonl="per_query.jsonl",
            summary_json="summary.json",
            per_query_sha256="f" * 64,
            summary_sha256="0" * 64,
        ),
        "query_count": 7_000 if track == "P1" else 2_000,
        "corpus_count": 7_000,
        "query_split": config.TRAIN if track == "P1" else config.TEST,
    }
    if track == "P1":
        kwargs["text_emb"] = PayloadRef(**payload_ref(7_000, name="text_embeddings.npy", digest="1" * 64))
        kwargs["tokenizer"] = TokenizerRef(
            identifier="hf-hub:thaottn/OpenCLIP-resnet50-CC12M",
            context_length=config.TEXT_CONTEXT_LEN,
            expected_context_length=config.TEXT_CONTEXT_LEN,
            vocab_sha256="2" * 64,
        )
    return kwargs


def run_record(track: str = "P1", **overrides):
    """A record that validates cleanly, with optional field overrides."""
    from m1.experiment.retrieval_run import RetrievalRunRecord

    kwargs = _record_kwargs(track)
    kwargs.update(overrides)
    return RetrievalRunRecord(**kwargs)


def p1_record(**overrides):
    return run_record("P1", **overrides)


def p2_record(**overrides):
    return run_record("P2", **overrides)
