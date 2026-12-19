"""S5 — search backends and the FAISS-versus-stdlib parity harness.

FAISS is **not installed** in this phase (condition: no installations). What ships
here is the harness that will certify it later, plus a stdlib backend to certify it
*against*. The harness is itself tested with deliberately broken backends, so that
"parity passed" can never mean "nothing was compared".

Why a tolerance ladder rather than exact equality: FAISS computes in float32 while
:class:`~m1.retrieval.index.ExactIndex` computes in float64, so scores legitimately
differ in the last few digits. Two independent constants encode the two different
questions:

* ``PARITY_SCORE_ATOL`` — how far a *reported score* may drift (fp32 noise).
* ``PARITY_TIE_TOL``  — how close two candidates must be before a *rank swap*
                       between them is legitimate rather than a bug.

``PARITY_TIE_TOL`` is deliberately 10× the score tolerance: a swap is only excused
when the candidates are genuinely tied, not merely within rounding error.

These are verification tolerances, not scientific constants. Changing them cannot
change any reported metric — only whether a backend is declared trustworthy.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Iterable, Protocol, Sequence, runtime_checkable

from m1.data.schema import M1Error
from m1.retrieval.index import ExactIndex
from m1.retrieval.ranking import Ranked

PARITY_SCORE_ATOL = 1e-5
PARITY_TIE_TOL = 1e-4


class BackendUnavailable(M1Error):
    """The requested search backend cannot be constructed in this environment."""


@runtime_checkable
class SearchBackend(Protocol):
    """Anything that can return an exact top-k by descending score."""

    def search(self, query: Iterable[float], k: int) -> list[Ranked]: ...


class StdlibBackend:
    """Adapter exposing :class:`ExactIndex` through the backend protocol."""

    def __init__(self, index: ExactIndex) -> None:
        self.index = index

    def search(self, query: Iterable[float], k: int) -> list[Ranked]:
        return self.index.search(query, k)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"StdlibBackend({self.index!r})"


def faiss_available() -> bool:
    """True only if both numpy and faiss are importable."""
    return all(importlib.util.find_spec(m) is not None for m in ("numpy", "faiss"))


class FaissBackend:
    """``IndexFlatIP`` over L2-normalised vectors — the production search path.

    Equivalence with :class:`StdlibBackend` requires **unit-norm vectors**: on unit
    vectors ``q·v`` equals cosine, which is what makes ``IndexFlatIP`` a cosine
    index. :class:`ExactIndex` already refuses to build with ``metric="ip"`` unless
    that holds, and this adapter normalises its input before handing it to FAISS.

    Not executed in this phase (no numpy, no faiss, no installs permitted). The
    construction below is short on purpose: fewer untested lines is a feature.
    """

    def __init__(self, ids: Sequence[int], vectors: Sequence[Sequence[float]], *, dim: int) -> None:
        if not faiss_available():
            raise BackendUnavailable(
                "FaissBackend needs both 'numpy' and 'faiss'; neither is importable "
                f"here (numpy={_present('numpy')}, faiss={_present('faiss')}). "
                "This is expected: S5-core is deliberately installation-free. Enable it "
                "on Environment B with 'pip install numpy faiss-cpu', then run the parity "
                "harness before any result depends on it."
            )
        self._ids = [int(i) for i in ids]
        self._dim = dim
        self._index = self._build(vectors)  # pragma: no cover - needs numpy+faiss

    def _build(self, vectors: Sequence[Sequence[float]]):  # pragma: no cover
        import numpy as np
        import faiss

        matrix = np.asarray(vectors, dtype="float32")
        if matrix.ndim != 2 or matrix.shape[1] != self._dim:
            raise BackendUnavailable(f"expected (n, {self._dim}) float32 matrix, got {matrix.shape}")
        faiss.normalize_L2(matrix)  # unit norm => inner product == cosine
        index = faiss.IndexFlatIP(self._dim)
        index.add(matrix)
        return index

    def search(self, query: Iterable[float], k: int) -> list[Ranked]:  # pragma: no cover
        import numpy as np

        vector = np.asarray([list(query)], dtype="float32")
        faiss_rows, cols = self._index.search(vector, k)
        return [
            Ranked(item_id=self._ids[int(cols[0][rank])], score=float(faiss_rows[0][rank]), rank=rank + 1)
            for rank in range(len(cols[0]))
            if int(cols[0][rank]) != -1
        ]


def _present(module: str) -> str:
    return "importable" if importlib.util.find_spec(module) is not None else "absent"


# --------------------------------------------------------------------------- #
# Parity harness
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class QueryVerdict:
    position: int
    status: str          # "strict" | "tie" | "fail"
    reason: str = ""
    max_score_delta: float = 0.0


@dataclass(frozen=True, slots=True)
class ParityResult:
    ok: bool
    strict_ok: bool
    query_count: int
    strict_count: int
    tie_count: int
    fail_count: int
    max_score_delta: float
    verdicts: tuple[QueryVerdict, ...] = field(default_factory=tuple)

    def summary(self) -> str:
        return (
            f"parity {'PASS' if self.ok else 'FAIL'}: {self.query_count} queries "
            f"(strict {self.strict_count}, tie-tolerated {self.tie_count}, failed {self.fail_count}); "
            f"max score delta {self.max_score_delta:.3e} "
            f"(atol {PARITY_SCORE_ATOL:g}, tie_tol {PARITY_TIE_TOL:g})"
        )


def compare_topk(
    reference: SearchBackend,
    candidate: SearchBackend,
    queries: Sequence[Sequence[float]],
    k: int,
    *,
    atol: float = PARITY_SCORE_ATOL,
    tie_tol: float = PARITY_TIE_TOL,
) -> ParityResult:
    """Compare ``candidate`` against ``reference`` over ``queries``.

    A query passes only if all four hold:

    1. the same number of neighbours is returned;
    2. the candidate returns no duplicate ids;
    3. the **id sets are identical** — this is what stops "right scores, wrong ids"
       from masquerading as a legitimate tie;
    4. for every id, the candidate's score agrees within ``atol``.

    Given 1–4, a different *order* is accepted only when every id that moved is
    mutually within ``tie_tol`` of the others that moved, i.e. the reference itself
    considers them tied. Anything else is a real reordering and fails.
    """
    if k < 1:
        raise BackendUnavailable(f"k must be >= 1, got {k}")
    verdicts: list[QueryVerdict] = []
    max_delta = 0.0

    for position, query in enumerate(queries):
        try:
            got_ref = reference.search(query, k)
            got_cand = candidate.search(query, k)
        except Exception as exc:  # noqa: BLE001 - a backend that raises is a failure
            verdicts.append(QueryVerdict(position, "fail", f"raised: {type(exc).__name__}: {exc}"))
            continue

        if len(got_cand) != len(got_ref):
            verdicts.append(
                QueryVerdict(position, "fail", f"returned {len(got_cand)} of {len(got_ref)} neighbours")
            )
            continue

        cand_ids = [row.item_id for row in got_cand]
        if len(set(cand_ids)) != len(cand_ids):
            verdicts.append(QueryVerdict(position, "fail", "duplicate ids in candidate result"))
            continue

        ref_scores = {row.item_id: row.score for row in got_ref}
        cand_scores = {row.item_id: row.score for row in got_cand}
        if set(ref_scores) != set(cand_scores):
            missing = sorted(set(ref_scores) - set(cand_scores))[:3]
            extra = sorted(set(cand_scores) - set(ref_scores))[:3]
            verdicts.append(
                QueryVerdict(position, "fail", f"different id sets (missing {missing}, extra {extra})")
            )
            continue

        local_delta = max(abs(ref_scores[i] - cand_scores[i]) for i in ref_scores)
        max_delta = max(max_delta, local_delta)
        if local_delta > atol:
            verdicts.append(
                QueryVerdict(position, "fail", f"score for a shared id differs by {local_delta:.3e} > atol", local_delta)
            )
            continue

        ref_ids = [row.item_id for row in got_ref]
        if ref_ids == cand_ids:
            verdicts.append(QueryVerdict(position, "strict", "", local_delta))
            continue

        moved = [ref_scores[i] for i, j in zip(ref_ids, cand_ids) if i != j]
        spread = max(moved) - min(moved) if moved else 0.0
        if spread <= tie_tol:
            verdicts.append(QueryVerdict(position, "tie", "", local_delta))
        else:
            verdicts.append(
                QueryVerdict(
                    position,
                    "fail",
                    f"rank disagreement among ids {spread:.3e} apart (> tie_tol)",
                    local_delta,
                )
            )

    strict_count = sum(1 for v in verdicts if v.status == "strict")
    tie_count = sum(1 for v in verdicts if v.status == "tie")
    fail_count = sum(1 for v in verdicts if v.status == "fail")
    ok = fail_count == 0 and max_delta <= atol
    return ParityResult(
        ok=ok,
        strict_ok=strict_count == len(verdicts),
        query_count=len(verdicts),
        strict_count=strict_count,
        tie_count=tie_count,
        fail_count=fail_count,
        max_score_delta=max_delta,
        verdicts=tuple(verdicts),
    )


def assert_parity(
    reference: SearchBackend,
    candidate: SearchBackend,
    queries: Sequence[Sequence[float]],
    k: int,
    *,
    label: str = "candidate",
) -> ParityResult:
    """``compare_topk`` that raises on failure — the form a gate uses."""
    result = compare_topk(reference, candidate, queries, k)
    if not result.ok:
        worst = [v for v in result.verdicts if v.status == "fail"][:3]
        detail = "; ".join(f"q{v.position}: {v.reason}" for v in worst)
        raise AssertionError(f"{label} failed parity with the stdlib reference — {result.summary()} — {detail}")
    return result
