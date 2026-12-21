"""Embedding artefact integrity — digest, shape, dtype and norm validation (S4.0).

Implements K15 (required digests, no override), K16 (shared dimension and
precision) and the G-RETR group A invariants. Everything here **fails closed**:
a missing, mismatched, malformed or ambiguous artefact raises, it never warns
and it never substitutes a permissive default.

NumPy is imported *inside* functions only (G9 / G-RETR E1): this module imports
cleanly on a machine without numpy, which is the environment the whole gate
suite runs in. Row-by-row access falls back to :mod:`struct` for small arrays and
raises :class:`NumpyRequired` — a named error, never a silent boxed-float path —
above :data:`FALLBACK_MAX_VALUES`.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

from m1.dataset.fairvlmed import FAIRVLMED
from m1.data.npz import MAX_HEADER_BYTES, NpzError, parse_npy_header
from m1.data.schema import M1Error

#: Bytes per float32. The only precision S4 accepts (K16). The struct
#: readers below are deliberately float32-only: float32 is the platform's
#: supported payload dtype (``EmbeddingSpec.dtype``), not an arbitrary-dtype
#: claim — other dtypes remain refused by header/shape validation.
FP32_ITEMSIZE = 4

#: Values the ``struct`` fallback will unpack without numpy (256 KiB of float32).
#: Above this, callers must have numpy; the alternative would be ~290 MB of boxed
#: Python floats for the 10.24 M-value payload.
FALLBACK_MAX_VALUES = 1 << 16

_CHUNK = 1 << 20


class ArtifactError(M1Error):
    """An embedding artefact is missing, malformed, mismatched or ambiguous."""


class NumpyRequired(M1Error):
    """Bulk access needs numpy; the stdlib fallback refuses rather than crawl."""


@dataclass(frozen=True, slots=True)
class ArtifactSpec:
    """What an artefact is *declared* to be, including the digest it must carry."""

    path: Path
    expected_shape: tuple[int, int]
    file_sha256: str | None = None
    array_sha256: str | None = None
    role: str = "image"
    expected_dtype: str = FAIRVLMED.embedding.dtype


@dataclass(frozen=True, slots=True)
class ArtifactInfo:
    """An artefact that has passed validation, with the facts a manifest records."""

    path: Path
    role: str
    shape: tuple[int, int]
    dtype: str
    nbytes: int
    data_offset: int
    file_sha256: str
    array_sha256: str

    @property
    def count(self) -> int:
        return int(self.shape[0])

    @property
    def dim(self) -> int:
        return int(self.shape[1])


@dataclass(frozen=True, slots=True)
class ValueCheck:
    """Result of the finiteness / unit-norm scan."""

    rows: int
    min_norm: float
    max_norm_dev: float


def _numpy() -> object | None:
    """numpy if importable, else ``None`` — the import lives here, not at module scope."""
    try:  # pragma: no cover - exercised only where numpy exists
        import numpy  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - any import failure means "not available"
        return None
    return numpy


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, streamed."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def read_header(path: str | Path) -> tuple[object, int]:
    """Parse the ``.npy`` header without reading the payload; return ``(header, offset)``."""
    path = Path(path)
    try:
        with open(path, "rb") as handle:
            raw = handle.read(12 + MAX_HEADER_BYTES)
            header = parse_npy_header(raw)
            prefix = 10 if raw[6] == 1 else 12
            length = struct.unpack("<H" if raw[6] == 1 else "<I", raw[8:prefix])[0]
    except NpzError as exc:
        raise ArtifactError(f"malformed .npy header in {path}: {exc}") from None
    except OSError as exc:
        raise ArtifactError(f"cannot read {path}: {exc}") from None
    return header, prefix + length


def sha256_array(path: str | Path, *, offset: int, nbytes: int) -> str:
    """SHA-256 over the raw C-order data buffer (header excluded)."""
    digest = hashlib.sha256()
    remaining = nbytes
    with open(path, "rb") as handle:
        handle.seek(offset)
        while remaining:
            block = handle.read(min(_CHUNK, remaining))
            if not block:
                raise ArtifactError(f"{path}: payload ended {remaining} bytes early")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def inspect(spec: ArtifactSpec, *, check_values: bool = False) -> ArtifactInfo:
    """Validate an artefact against its declaration. Raises on any deviation."""
    path = Path(spec.path)
    role = spec.role
    if not path.is_file():
        raise ArtifactError(f"{role}: artefact missing at {path}")

    header, offset = read_header(path)
    if header.structured:
        raise ArtifactError(f"{role}: structured dtype {header.descr} is not an embedding matrix")
    if header.fortran_order:
        raise ArtifactError(f"{role}: fortran-order payload; C order is required")
    if header.kind != "f4":
        raise ArtifactError(
            f"{role}: dtype {header.descr} is not float32 — K16 requires a shared precision"
        )
    if header.descr.strip().strip("'\"").startswith(">"):
        raise ArtifactError(f"{role}: big-endian payload {header.descr}; little-endian is required")

    expected = (int(spec.expected_shape[0]), int(spec.expected_shape[1]))
    if tuple(header.shape) != expected:
        raise ArtifactError(
            f"{role}: declared shape {tuple(header.shape)} != expected {expected} — "
            "a reshaped or transposed payload is refused (A1)"
        )

    nbytes = header.size * FP32_ITEMSIZE
    actual = path.stat().st_size - offset
    if actual != nbytes:
        raise ArtifactError(
            f"{role}: payload is {actual} bytes, header declares {nbytes} — "
            "truncated or padded copy refused (A5)"
        )

    file_sha = sha256_file(path)
    if spec.file_sha256 is None:
        raise ArtifactError(
            f"{role}: no digest declared for {path.name} — K15 requires one and there is "
            "no override"
        )
    if file_sha.lower() != str(spec.file_sha256).lower():
        raise ArtifactError(
            f"{role}: digest mismatch for {path.name} — declared {spec.file_sha256}, "
            f"computed {file_sha} (K15: refusing the run)"
        )

    array_sha = sha256_array(path, offset=offset, nbytes=nbytes)
    if spec.array_sha256 is not None and array_sha.lower() != str(spec.array_sha256).lower():
        raise ArtifactError(
            f"{role}: array digest mismatch — declared {spec.array_sha256}, computed {array_sha}"
        )

    info = ArtifactInfo(
        path=path,
        role=role,
        shape=(int(header.shape[0]), int(header.shape[1])),
        dtype="float32",
        nbytes=nbytes,
        data_offset=offset,
        file_sha256=file_sha,
        array_sha256=array_sha,
    )
    if check_values:
        check_finite_and_unit_norm(info)
    return info


def iter_rows(info: ArtifactInfo, *, limit: int | None = None) -> Iterator[tuple[float, ...]]:
    """Yield rows as float tuples, using numpy when present and ``struct`` otherwise."""
    rows = info.count if limit is None else min(int(limit), info.count)
    numpy = _numpy()
    if numpy is not None:  # pragma: no cover - numpy-free in this environment
        matrix = numpy.load(info.path)
        for row in matrix[:rows].astype("float64", copy=False):
            yield tuple(float(value) for value in row)
        return
    if info.count * info.dim > FALLBACK_MAX_VALUES:
        raise NumpyRequired(
            f"reading {info.count}×{info.dim} values needs numpy; the stdlib fallback is "
            f"limited to {FALLBACK_MAX_VALUES} values and will not crawl"
        )
    with open(info.path, "rb") as handle:
        handle.seek(info.data_offset)
        for _ in range(rows):
            block = handle.read(info.dim * FP32_ITEMSIZE)
            if len(block) != info.dim * FP32_ITEMSIZE:
                raise ArtifactError(f"{info.role}: payload ended mid-row")
            yield struct.unpack(f"<{info.dim}f", block)


def row_values(info: ArtifactInfo, row: int) -> tuple[float, ...]:
    """One row as float64 values, from disk (no numpy required)."""
    if not 0 <= row < info.count:
        raise ArtifactError(f"{info.role}: row {row} out of range 0..{info.count - 1}")
    with open(info.path, "rb") as handle:
        handle.seek(info.data_offset + row * info.dim * FP32_ITEMSIZE)
        block = handle.read(info.dim * FP32_ITEMSIZE)
    if len(block) != info.dim * FP32_ITEMSIZE:
        raise ArtifactError(f"{info.role}: payload ended mid-row at row {row}")
    return struct.unpack(f"<{info.dim}f", block)


def check_finite_and_unit_norm(
    info: ArtifactInfo, *, tol: float | None = None
) -> ValueCheck:
    """Every value finite (A6) and every row within ``EMBED_TOL`` of unit norm (A7)."""
    tolerance = FAIRVLMED.embedding.tol if tol is None else float(tol)
    numpy = _numpy()
    if numpy is not None:  # pragma: no cover - numpy-free in this environment
        matrix = numpy.load(info.path)
        if not numpy.isfinite(matrix).all():
            raise ArtifactError(f"{info.role}: payload contains NaN or Inf (A6)")
        norms = numpy.linalg.norm(matrix.astype("float64"), axis=1)
        min_norm, max_dev = float(norms.min()), float(numpy.abs(norms - 1.0).max())
    else:
        if info.count * info.dim > FALLBACK_MAX_VALUES:
            raise NumpyRequired(
                f"scanning {info.count}×{info.dim} values needs numpy; the stdlib fallback is "
                f"limited to {FALLBACK_MAX_VALUES} values"
            )
        min_norm, max_dev = math.inf, 0.0
        for row in iter_rows(info):
            for value in row:
                if not math.isfinite(value):
                    raise ArtifactError(f"{info.role}: payload contains NaN or Inf (A6)")
            norm = math.sqrt(math.fsum(value * value for value in row))
            min_norm = min(min_norm, norm)
            max_dev = max(max_dev, abs(norm - 1.0))
    if max_dev > tolerance:
        raise ArtifactError(
            f"{info.role}: |‖v‖ − 1| = {max_dev:.3e} exceeds EMBED_TOL {tolerance:.0e} (A7) — "
            "an un-normalised export would silently turn cosine into a dot product"
        )
    return ValueCheck(rows=info.count, min_norm=min_norm, max_norm_dev=max_dev)


def inspect_all(
    specs: Sequence[ArtifactSpec], *, check_values: bool = False
) -> tuple[ArtifactInfo, ...]:
    """Validate several artefacts, enforcing the K16 shared-dimension invariant."""
    infos = tuple(inspect(spec, check_values=check_values) for spec in specs)
    if infos:
        dim = infos[0].dim
        for info in infos[1:]:
            if info.dim != dim:
                raise ArtifactError(
                    f"{info.role}: dim {info.dim} != {infos[0].role} dim {dim} (K16)"
                )
    return infos
