"""P2 plan construction: the train split as corpus, the full test split as queries.

P2's confirmatory contract (D17, plan §6) lives or dies on *which rows* enter the
plan, so the construction is a function of the records file alone and nothing
else — no labels, no embeddings, no rankings are in scope here:

* corpus = every record with split ``train`` (image rows, ascending);
* queries = every record with split ``test`` (image rows, ascending);
* the two id sets are disjoint by construction (splits are disjoint) and the
  plan constructor re-asserts it;
* validation rows are never selectable: they appear in neither side.

Order is ascending row id so the plan digest is independent of records-file
scanning order. ``strict=True`` additionally requires the production image
counts — the dataset spec's ``eval.expected_counts`` (FairVLMed: 7,000 / 2,000,
re-exported as :mod:`m1.config.EXPECTED_COUNTS`) — which the CLI uses; tests may
build smaller plans with ``strict=False`` or pass their own ``expected_counts``
mapping (a toy spec's counts) without touching global configuration.
"""

from __future__ import annotations

from typing import Mapping

from m1 import config
from m1.data.schema import M1Error
from m1.dataset.fairvlmed import FAIRVLMED
from m1.embedding.alignment import Records
from m1.retrieval.rank_run import RankingPlan, plan_fingerprint


class P2PlanError(M1Error):
    """The records cannot produce a valid P2 plan as asked."""


def build_p2_plan(
    *,
    records: Records,
    image_artifact_sha256: str,
    config_digest: str,
    strict: bool = True,
    expected_counts: Mapping[str, int] | None = None,
    chunk_queries: int | None = None,
    k_store: int | None = None,
) -> RankingPlan:
    """Build the P2 :class:`RankingPlan` from records; no label ever enters."""
    from m1.retrieval.rank_run import K_STORE  # local: keeps import order light

    corpus_ids = tuple(sorted(e.row for e in records.of_split(config.TRAIN)))
    query_ids = tuple(sorted(e.row for e in records.of_split(config.TEST)))
    val_count = len(records.of_split(config.VAL))

    if not corpus_ids:
        raise P2PlanError("records contain no training images — P2 corpus is empty")
    if not query_ids:
        raise P2PlanError(
            "records contain no test images — P2 queries are the official test split"
        )
    if strict:
        counts = config.EXPECTED_COUNTS if expected_counts is None else expected_counts
        want_corpus = counts["train_images"]
        want_queries = counts["test_images_full"]
        if len(corpus_ids) != want_corpus or len(query_ids) != want_queries:
            raise P2PlanError(
                f"records give {len(corpus_ids)} train / {len(query_ids)} test rows; "
                f"the protocol requires {want_corpus} / {want_queries}"
            )
    overlap = set(corpus_ids) & set(query_ids)
    if overlap:  # splits are disjoint; belt and braces with a named refusal
        raise P2PlanError(
            f"{len(overlap)} row(s) appear in both train and test, e.g. "
            f"{sorted(overlap)[:3]}"
        )

    return RankingPlan(
        track="P2",
        corpus_ids=corpus_ids,
        query_ids=query_ids,
        corpus_artifact_sha256=image_artifact_sha256,
        corpus_fingerprint=plan_fingerprint(corpus_ids),
        query_fingerprint=plan_fingerprint(query_ids),
        config_digest=config_digest,
        k_store=K_STORE if k_store is None else k_store,
        chunk_queries=config.CHUNK_ROWS if chunk_queries is None else chunk_queries,
        metric=FAIRVLMED.retrieval.metric,
        tie_break="score_desc,id_asc",
    )


def plan_report(plan: RankingPlan, *, records: Records | None = None) -> dict:
    """What a P2 plan is, for the provenance block and the CLI's `plan` output."""
    report = {
        "track": plan.track,
        "plan_digest": plan.digest,
        "corpus": len(plan.corpus_ids),
        "queries": len(plan.query_ids),
        "corpus_fingerprint": plan.corpus_fingerprint,
        "query_fingerprint": plan.query_fingerprint,
        "k_store": plan.k_store,
        "disjoint": not (set(plan.corpus_ids) & set(plan.query_ids)),
    }
    if records is not None:
        report["validation_rows_excluded"] = len(records.of_split(config.VAL))
        report["splits"] = {
            split: len(records.of_split(split))
            for split in (config.TRAIN, config.VAL, config.TEST)
        }
    return report
