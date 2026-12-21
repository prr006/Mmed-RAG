"""Turn stored rankings into endpoints and diagnostics (S4.3).

Endpoints are the D18 set and nothing else: R@1, R@5, R@10, MRR@10. Diagnostics
(Precision@K, nDCG@K) are computed here too, but they are returned in a *separate*
block and :func:`split_summary` refuses to let one masquerade as the other. U3 is
enforced by structure, not by remembering.

The functions consume what :mod:`m1.retrieval.rank_run` persisted — ordered ids per
query — so re-deriving a metric never re-ranks. Fold dispersion is post-processing
over the same rows, which is why the pooled number and the mean of fold means agree
exactly (plan §5.3): one query, one contribution.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.eval import metrics, ndcg
from m1.eval.retrieval import LABEL_NAME, Pair, Pooled, pooled_and_fold_means

#: The only metrics allowed to appear in a confirmatory table (D18).
ENDPOINT_KEYS: tuple[str, ...] = ("recall@1", "recall@5", "recall@10", "mrr@10")

#: Exploratory only (U3): never an endpoint, never an input to selection.
DIAGNOSTIC_KEYS: tuple[str, ...] = (
    "precision@1", "precision@5", "precision@10",
    "ndcg@1", "ndcg@5", "ndcg@10",
)


class MetricsError(M1Error):
    """Rankings cannot be scored as asked."""


def rank_of(ordered_ids: Sequence[int], target: int) -> int | None:
    """1-based position of ``target`` in a descending ranking, or ``None``."""
    for position, item in enumerate(ordered_ids, start=1):
        if int(item) == int(target):
            return position
    return None


def _ordered(rankings: Mapping[str, Sequence[int]], key: str) -> list[int]:
    try:
        return [int(i) for i in rankings[key]]
    except KeyError:
        raise MetricsError(f"no ranking stored for query {key!r}") from None


def p1_endpoints(
    rankings: Mapping[str, Sequence[int]],
    pairs: Sequence[Pair],
    *,
    fold_of: Mapping[str, int] | None = None,
) -> dict:
    """Pooled R@1/5/10 and MRR@10 over the paired reports, plus fold dispersion.

    ``rankings`` is keyed by the query id; ``pairs`` supplies the relevant (paired)
    document for each query, exactly one pair per query.

    A paired report absent from the stored ranking — the P1 ``k_store=15`` cut
    placing it beyond the window, for instance — is a legitimate **miss**, not an
    error: that query scores 0.0 on all four endpoints, stays in the denominator,
    and lands in the ``beyond10`` bucket of the rank distribution. Refusing the
    score would discard exactly the queries on which the retriever did worst.

    The rev-2 *construction* (a corpus built without the paired report) remains
    refused — separately, by ``assert_paired_in_corpus`` and the frozen pair
    manifest adapter, where the absence is a structural defect rather than a
    ranking outcome. A query with no stored ranking row at all is still an error
    (``_ordered``): scoring must never silently drop a query the plan says exists.
    """
    if not pairs:
        raise MetricsError("no P1 pairs to score")
    per_query: dict[str, dict[str, float]] = {}
    seen: set[str] = set()
    for pair in pairs:
        if pair.query in seen:
            raise MetricsError(
                f"query {pair.query!r} has more than one pair — exactly one pair per "
                "query is required"
            )
        seen.add(pair.query)
        ordered = _ordered(rankings, pair.query)
        relevant = int(pair.document) if pair.document.isdigit() else pair.document
        rank = rank_of(ordered, relevant)  # type: ignore[arg-type]
        # rank is None → miss: zeros below, denominator kept (see docstring).
        per_query[pair.query] = {
            "recall@1": metrics.recall_at_k(rank, 1),
            "recall@5": metrics.recall_at_k(rank, 5),
            "recall@10": metrics.recall_at_k(rank, 10),
            "mrr@10": metrics.reciprocal_rank(rank, 10),
        }

    endpoints = {
        key: sum(row[key] for row in per_query.values()) / len(per_query)
        for key in ENDPOINT_KEYS
    }
    out: dict = {
        "n_queries": len(per_query),
        "endpoints": endpoints,
        "rank_distribution": _rank_histogram(per_query),
    }
    if fold_of is not None:
        dispersion = {}
        for key in ENDPOINT_KEYS:
            values = {name: row[key] for name, row in per_query.items()}
            pooled: Pooled = pooled_and_fold_means(values, fold_of)
            mean_of_means = sum(pooled.fold_means.values()) / len(pooled.fold_means)
            dispersion[key] = {
                "pooled": pooled.pooled,
                "fold_means": pooled.fold_means,
                "mean_of_fold_means": mean_of_means,
                "identity_holds": abs(mean_of_means - pooled.pooled) < 1e-12,
            }
        out["fold_dispersion"] = dispersion
    return out


def _rank_histogram(per_query: Mapping[str, Mapping[str, float]]) -> dict[str, int]:
    """How many queries placed their paired report at rank 1, 2–5, 6–10, or beyond."""
    buckets = {"rank1": 0, "rank2_5": 0, "rank6_10": 0, "beyond10": 0}
    for row in per_query.values():
        if row["recall@1"] == 1.0:
            buckets["rank1"] += 1
        elif row["recall@5"] == 1.0:
            buckets["rank2_5"] += 1
        elif row["recall@10"] == 1.0:
            buckets["rank6_10"] += 1
        else:
            buckets["beyond10"] += 1
    return buckets


def p2_knn_scores(
    rankings: Mapping[str, Sequence[int]],
    corpus_labels: Mapping[int, int],
    *,
    queries: Iterable[str] | None = None,
    k: int = config.PRIMARY_K,
    label_name: str = LABEL_NAME,
) -> dict[str, float]:
    """Top-``k`` recorded-label fraction per query, from *corpus* labels only (D17).

    ``label_name`` names the label in messages only (default: the spec's label —
    FairVLMed: "glaucoma").
    """
    names = list(queries) if queries is not None else list(rankings)
    out: dict[str, float] = {}
    for name in names:
        ordered = _ordered(rankings, name)
        ids = [int(i) for i in ordered[:k]]
        if len(ids) < k:
            raise MetricsError(f"query {name!r} has only {len(ids)} neighbours for k={k}")
        missing = [i for i in ids if i not in corpus_labels]
        if missing:
            raise MetricsError(f"query {name!r}: neighbour(s) {missing[:3]} have no {label_name} label")
        out[name] = sum(int(corpus_labels[i]) for i in ids) / float(k)
    return out


def diagnostics(
    rankings: Mapping[str, Sequence[int]],
    relevance: Mapping[str, Sequence[int]],
    *,
    ks: Sequence[int] = config.RETR_DIAG_K,
) -> dict[str, float | None]:
    """Exploratory Precision@K and nDCG@K. Never an endpoint (U3)."""
    out: dict[str, float | None] = {}
    for k in ks:
        precision_values: list[float] = []
        ndcg_values: list[float | None] = []
        for name, relevant in relevance.items():
            ordered = _ordered(rankings, name)
            precision_values.append(_precision(ordered, relevant, k))
            ndcg_values.append(ndcg.ndcg_at_k(ordered, relevant, k))
        out[f"precision@{k}"] = sum(precision_values) / len(precision_values)
        defined = [v for v in ndcg_values if v is not None]
        out[f"ndcg@{k}"] = (sum(defined) / len(defined)) if defined else None
    return out


def _precision(ordered: Sequence[int], relevant: Iterable[int], k: int) -> float:
    relevant_set = {int(i) for i in relevant}
    hits = sum(1 for item in list(ordered)[:k] if int(item) in relevant_set)
    return hits / float(k)


def split_summary(summary: Mapping[str, object]) -> tuple[dict, dict]:
    """Separate endpoints from diagnostics, refusing any cross-contamination."""
    endpoints = dict(summary.get("endpoints", {}))  # type: ignore[arg-type]
    diag = dict(summary.get("diagnostics", {}))  # type: ignore[arg-type]
    leaked = [key for key in diag if key in ENDPOINT_KEYS]
    if leaked:
        raise MetricsError(
            f"diagnostic key(s) {leaked} sit among the endpoints; a diagnostic is not an "
            "endpoint (U3)"
        )
    missing = [key for key in ENDPOINT_KEYS if key not in endpoints]
    if missing:
        raise MetricsError(f"endpoint(s) {missing} are absent from the summary (D18)")
    intruder = [key for key in endpoints if key not in ENDPOINT_KEYS]
    if intruder:
        raise MetricsError(
            f"{intruder} appear among the endpoints but are not pre-registered (D18); "
            "a diagnostic is not an endpoint (U3)"
        )
    stray = [key for key in diag if key not in DIAGNOSTIC_KEYS]
    if stray:
        raise MetricsError(f"{stray} are neither endpoints nor declared diagnostics (D18)")
    return endpoints, diag
