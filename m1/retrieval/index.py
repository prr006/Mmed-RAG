"""S5-core — exact nearest-neighbour retrieval, pure stdlib.

Scope and honest limits
-----------------------
This is the **reference implementation**: it defines the semantics that FAISS must
reproduce, and it is the oracle the parity harness compares against.

**MEASURED at full size** (`make m1-bench`: 7,000 × 1,024, 20 queries, seed
20251219, Environment A, 2 vCPU, float64):

* one query over 7,000 candidates: **0.3457 s** (min 0.3352, max 0.4016)
* index construction: **5.03 s** — 1,391 vectors/s; tracemalloc peak **113 MB**;
  RSS +112 MB
* 2,000-query pass ≈ **11.5 min**; 7,000-query P1 sweep ≈ **40 min**

The 12-minute figure was carried as PROVISIONAL after S5 because it was a 1,000-row
measurement extrapolated 7×. The full-size synthetic benchmark now measures the real
shape and confirms it at **0.99×**; the provisional label is retired.

Still a model where it says "≈": the per-query cost is measured, the pass-level
totals are that measurement multiplied by a query count. The 600 × 64 smoke workload
would have predicted a figure ~100× too small — which is exactly why the full-size
run was required before trusting the number.

What survives any plausible correction to that number:

* FAISS is an **accelerator, not a dependency**. Even a 3× error leaves the stdlib
  path inside a single working session, so M1 does not hard-depend on `faiss-cpu`.
* The earlier claim that this class could never execute the real experiments was
  **wrong**, and is withdrawn.

Memory is 8 B/dim/item in an ``array('d')``: 7,000 × 1,024 ≈ 57 MB resident.

Determinism (K03)
-----------------
Dot products use ``math.fsum``, which is correctly rounded, so the result is
**independent of summation order**: permuting the index rows cannot change a single
bit of any score. Cosine normalisation is therefore also order-independent. Ranking
ties are broken by ascending item id (C8, shared with :mod:`m1.retrieval.ranking`).

Metric semantics
----------------
* ``metric="cosine"`` — score = ``q·v / (‖q‖·‖v‖)``, the paper's similarity before
  ``logit_scale``. ``logit_scale > 0`` is a positive scalar, so it cannot change any
  ranking; it is only needed when ratios of scores are taken (S6's business).
* ``metric="ip"`` — plain inner product, which is exactly what
  ``faiss.IndexFlatIP`` computes. Building with ``metric="ip"`` **asserts** that
  every vector is already unit-norm, because that is the only condition under which
  IP and cosine agree. Making that assumption explicit is the whole point: a
  silently un-normalised index is the classic way these two disagree.
"""

from __future__ import annotations

import hashlib
import json
import math
import operator
import sys
from array import array
from pathlib import Path
from typing import Iterable, Sequence

from m1.data.schema import M1Error
from m1.retrieval.ranking import Ranked, rank_candidates

_MAGIC = "M1-EXACT-INDEX"
_VERSION = 1
_UNIT_TOL = 1e-6
_BACKENDS = ("cosine", "ip")


class IndexConfigError(M1Error):
    """The index or a query violates the contract; never absorbed silently."""


def _as_vector(vector: Iterable[float], *, where: str) -> tuple[float, ...]:
    try:
        values = tuple(float(x) for x in vector)
    except (TypeError, ValueError) as exc:
        raise IndexConfigError(f"{where}: not a numeric vector ({exc})") from None
    if not values:
        raise IndexConfigError(f"{where}: empty vector")
    for idx, value in enumerate(values):
        if not math.isfinite(value):
            raise IndexConfigError(f"{where}: non-finite component at position {idx} ({value!r})")
    return values


def l2_norm(values: Sequence[float]) -> float:
    return math.sqrt(math.fsum(x * x for x in values))


class ExactIndex:
    """Brute-force exact index over float64 vectors, with id-stable ties."""

    __slots__ = ("_ids", "_flat", "_dim", "_metric", "_norms")

    # ------------------------------------------------------------------ build
    def __init__(
        self,
        ids: Sequence[int],
        vectors: Sequence[Sequence[float]],
        *,
        metric: str = "cosine",
    ) -> None:
        self._metric = self._check_metric(metric)
        keys = tuple(int(i) for i in ids)
        if len(keys) != len(vectors):
            raise IndexConfigError(f"{len(keys)} ids vs {len(vectors)} vectors")
        if len(set(keys)) != len(keys):
            dupes = sorted({k for k in keys if keys.count(k) > 1})[:5]
            raise IndexConfigError(f"duplicate ids in index, e.g. {dupes}")

        rows = [_as_vector(v, where=f"vector[{k}]") for k, v in zip(keys, vectors)]
        dim = len(rows[0]) if rows else 0
        for key, row in zip(keys, rows):
            if len(row) != dim:
                raise IndexConfigError(f"vector[{key}] has dim {len(row)}, expected {dim}")

        flat = array("d")
        norms: list[float] = []
        for key, row in zip(keys, rows):
            norm = l2_norm(row)
            if norm == 0.0:
                raise IndexConfigError(f"vector[{key}] is all zeros; cosine is undefined")
            if self._metric == "ip" and abs(norm - 1.0) > _UNIT_TOL:
                raise IndexConfigError(
                    f"vector[{key}] has ‖v‖ = {norm:.9f}, not 1 ± {_UNIT_TOL}: "
                    "inner product only equals cosine on unit vectors"
                )
            norms.append(norm)
            flat.extend(row)

        self._ids = keys
        self._flat = flat
        self._dim = dim
        self._norms = tuple(norms)

    @staticmethod
    def _check_metric(metric: str) -> str:
        if metric not in _BACKENDS:
            raise IndexConfigError(f"unknown metric {metric!r}; use one of {_BACKENDS}")
        return metric

    @classmethod
    def from_flat(
        cls,
        ids: Sequence[int],
        flat: array,
        dim: int,
        metric: str = "cosine",
    ) -> "ExactIndex":
        """Reconstruct without re-padding row tuples (used by :meth:`load`)."""
        keys = tuple(int(i) for i in ids)
        if dim <= 0:
            raise IndexConfigError("dim must be positive")
        if len(flat) != len(keys) * dim:
            raise IndexConfigError(f"{len(flat)} values cannot form {len(keys)} × {dim}")
        obj = object.__new__(cls)
        obj._metric = cls._check_metric(metric)
        obj._ids = keys
        obj._flat = flat
        obj._dim = dim
        obj._norms = tuple(
            math.sqrt(math.fsum(flat[r * dim + j] ** 2 for j in range(dim)))
            for r in range(len(keys))
        )
        return obj

    # -------------------------------------------------------------- properties
    def __len__(self) -> int:
        return len(self._ids)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def metric(self) -> str:
        return self._metric

    @property
    def ids(self) -> tuple[int, ...]:
        return self._ids

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"ExactIndex(n={len(self)}, dim={self._dim}, metric={self._metric!r})"

    # ----------------------------------------------------------------- search
    def _row_score(self, query: tuple[float, ...], query_norm: float, row: int) -> float:
        base = row * self._dim
        dot = math.fsum(map(operator.mul, self._flat[base : base + self._dim], query))
        if self._metric == "ip":
            return dot
        return dot / (query_norm * self._norms[row])

    def scores_against(self, query: Iterable[float]) -> list[float]:
        """Scores for every indexed item, aligned with :attr:`ids`."""
        if not self._ids:
            raise IndexConfigError("cannot search an empty index")
        values = _as_vector(query, where="query")
        if len(values) != self._dim:
            raise IndexConfigError(f"query dim {len(values)} != index dim {self._dim}")
        norm = l2_norm(values)
        if self._metric == "cosine" and norm == 0.0:
            raise IndexConfigError("query is all zeros; cosine is undefined")
        return [self._row_score(values, norm, row) for row in range(len(self._ids))]

    def search(
        self,
        query: Iterable[float],
        k: int,
        *,
        exclude_ids: Iterable[int] = frozenset(),
    ) -> list[Ranked]:
        """Exact top-``k`` by descending score, ties broken by ascending id.

        ``exclude_ids`` exists so a caller can ask about an item that is itself in
        the index (a self-match would silently inflate a kNN score). Excluded items
        consume no slots: ``k`` counts the *returned* neighbours.
        """
        if k < 1:
            raise IndexConfigError(f"k must be >= 1, got {k}")
        scores = self.scores_against(query)
        excluded = {int(i) for i in exclude_ids}

        ids: list[int] = []
        kept: list[float] = []
        for item_id, score in zip(self._ids, scores):
            if item_id in excluded:
                continue
            ids.append(item_id)
            kept.append(score)

        if not ids:
            raise IndexConfigError("every candidate was excluded")
        if k > len(ids):
            # never clamp: a short result looks like agreement and is not (X-C5)
            raise IndexConfigError(f"k={k} exceeds {len(ids)} searchable candidates")
        return rank_candidates(ids, kept)[:k]

    def search_many(
        self, queries: Sequence[Sequence[float]], k: int, *, exclude_ids: Iterable[int] = frozenset()
    ) -> list[list[Ranked]]:
        return [self.search(q, k, exclude_ids=exclude_ids) for q in queries]

    # ------------------------------------------------------------ persistence
    def _meta(self) -> dict:
        return {
            "version": _VERSION,
            "metric": self._metric,
            "dim": self._dim,
            "count": len(self),
            "ids": list(self._ids),
            "byteorder": "little",
            "dtype": "float64",
        }

    def save(self, path: str | Path) -> str:
        """Write header + little-endian float64 payload; returns the digest."""
        payload = self._flat.tobytes()
        if sys.byteorder == "big":  # normalise to little-endian on disk
            swapped = array("d", self._flat)
            swapped.byteswap()
            payload = swapped.tobytes()

        meta_bytes = json.dumps(self._meta(), sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(meta_bytes + payload).hexdigest()
        header = dict(self._meta(), magic=_MAGIC, sha256=digest)

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            handle.write(json.dumps(header, sort_keys=True).encode() + b"\n")
            handle.write(payload)
        return digest

    @classmethod
    def load(cls, path: str | Path) -> "ExactIndex":
        raw = Path(path).read_bytes()
        head, sep, payload = raw.partition(b"\n")
        if not sep:
            raise IndexConfigError(f"{path}: missing header")
        try:
            header = json.loads(head)
        except json.JSONDecodeError as exc:
            raise IndexConfigError(f"{path}: undecodable header ({exc})") from None
        if header.get("magic") != _MAGIC:
            raise IndexConfigError(f"{path}: not an M1 index (magic={header.get('magic')!r})")
        if header.get("version") != _VERSION:
            raise IndexConfigError(f"{path}: unsupported version {header.get('version')!r}")

        meta = {k: header[k] for k in ("version", "metric", "dim", "count", "ids", "byteorder", "dtype")}
        meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
        expected = hashlib.sha256(meta_bytes + payload).hexdigest()
        if expected != header.get("sha256"):
            raise IndexConfigError(
                f"{path}: checksum mismatch — file is corrupt or was edited "
                f"(expected {expected[:12]}…, header says {str(header.get('sha256'))[:12]}…)"
            )

        dim, count = int(header["dim"]), int(header["count"])
        if len(payload) != count * dim * 8:
            raise IndexConfigError(f"{path}: payload is {len(payload)} B, expected {count * dim * 8} B")

        flat = array("d")
        flat.frombytes(payload)
        if sys.byteorder == "big":
            flat.byteswap()
        return cls.from_flat(header["ids"], flat, dim, metric=header["metric"])
