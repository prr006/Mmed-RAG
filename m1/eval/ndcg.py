"""Binary-gain nDCG@K (S4.3 diagnostic, U3).

Kept out of ``metrics.py`` on purpose: that module is a frozen 12-test surface, and
nDCG is an **exploratory diagnostic** — it may never enter a confirmatory table, feed
model or γ selection, or influence a primary conclusion. A separate module with a
separate test file makes that boundary visible in the code layout as well as in the
report.

Conventions, fixed here and nowhere else:

* relevance is **binary** (a document is relevant or it is not);
* gain = 1, discount = ``log2(position + 1)`` for 1-based ``position``;
* ``IDCG = 0`` when nothing relevant exists in the pool, in which case the metric is
  **undefined** and reported as ``None`` with a reason — never as 0.0, which would
  read as "retrieved nothing relevant" rather than "nothing relevant to retrieve".
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def dcg(gains: Sequence[float]) -> float:
    """Discounted cumulative gain over 1-based positions."""
    return sum(gain / math.log2(position + 1) for position, gain in enumerate(gains, start=1))


def idcg(n_relevant: int, k: int) -> float:
    """Best achievable DCG@K with ``n_relevant`` unit gains available."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return dcg([1.0] * min(int(n_relevant), int(k)))


def ndcg_at_k(ordered_ids: Sequence[int], relevant: Iterable[int], k: int) -> float | None:
    """nDCG@K with binary relevance, or ``None`` when the gain is undefined."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    relevant_set = {int(i) for i in relevant}
    if not relevant_set:
        return None
    gains = [1.0 if int(item) in relevant_set else 0.0 for item in list(ordered_ids)[:k]]
    ideal = idcg(len(relevant_set), k)
    if ideal == 0.0:  # pragma: no cover - guarded by the empty check above
        return None
    return dcg(gains) / ideal


def ndcg_undefined_reason(relevant: Iterable[int]) -> str | None:
    """Why an nDCG value may be undefined, in the words the report will print."""
    if not list(relevant):
        return "no relevant document in the pool (IDCG = 0)"
    return None
