"""Frozen pair-manifest adapter: ``p1_pairs.jsonl`` → ``Pair`` rows, fully validated.

The manifest is written once by ``tools/s4_prepare_p1.py`` and then frozen: 7,000
rows (for the actual prepared plan) of

.. code-block:: json

    {"filename": "...", "query_id": 42, "image_row": 42,
     "corpus_id": 10042, "text_row": 42}

with the invariants ``query_id == image_row`` (the records row of the image) and
``corpus_id == 10000 + text_row`` (text rows are indexed after the 10,000 images).
This module is the only supported reader for scoring. It never repairs, never
fills in, never reorders by guesswork: every deviation from the plan raises
:class:`P1ManifestError` naming the row and the invariant broken.

Validation performed (each clause is tested):

* the plan is a P1 plan with a contiguous corpus id block and a disjoint,
  contiguous-enough id space (``query_id`` set and ``corpus_id`` set must be
  disjoint — asserted once up front);
* row count equals ``len(plan.query_ids)`` (7,000 for the actual prepared plan);
* each row is an object with exactly the five manifest keys, integer ids (never
  booleans, never digit-strings) and a non-empty string filename;
* ``query_id == image_row`` and ``corpus_id == corpus_base + text_row`` with
  ``0 <= text_row < len(plan.corpus_ids)``;
* no duplicate ``query_id``, no duplicate ``corpus_id``, no duplicate filename;
* the ``query_id`` set equals ``plan.query_ids`` and the ``corpus_id`` set equals
  ``plan.corpus_ids`` — no missing, no extra, no swapped mapping;
* every filename is consistent with its ids (one filename ↔ one query ↔ one
  corpus entry), so a row whose filename belongs to another record is refused.

The same :func:`validate_pairs` runs on the ``Pair`` rows handed to
``S4Driver.score_p1``, so the ranking endpoints and the P1 diagnostics are scored
from one validated mapping regardless of whether the caller loaded the manifest
through this adapter or built the pairs itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

from m1.data.schema import M1Error
from m1.eval.retrieval import Pair
from m1.retrieval.rank_run import RankingPlan

#: The exact key set of a frozen manifest row — no more, no less.
MANIFEST_FIELDS: tuple[str, ...] = ("filename", "query_id", "image_row", "corpus_id", "text_row")


class P1ManifestError(M1Error):
    """The manifest row or the plan binding is invalid; nothing is scored."""


# --------------------------------------------------------------------------- #
# plan reconstruction (the plan file stores digests, not id lists)
# --------------------------------------------------------------------------- #
#: Scalar fields the prepared plan file carries; the id lists are re-derived.
PLAN_SCALAR_FIELDS: tuple[str, ...] = (
    "corpus_artifact_sha256",
    "corpus_fingerprint",
    "query_fingerprint",
    "config_digest",
    "k_store",
    "chunk_queries",
    "metric",
    "tie_break",
)


def reconstruct_p1_plan(
    *,
    records: object,
    text_order: Sequence[str],
    plan_doc: Mapping[str, object],
    recorded_digest: str,
    corpus_id_base: int | None = None,
) -> RankingPlan:
    """Rebuild the P1 plan's id lists from their authorities and check the digest.

    ``p1_plan.json`` stores scalars, counts and fingerprints — never the id lists
    themselves (they would duplicate the records/CSV authority). The lists are
    re-derived exactly as ``tools/s4_prepare_p1.py`` derived them:

    * ``query_ids = [records.row_of(name) for name in text_order]`` — the CSV
      training order joined to the embedding rows by filename;
    * ``corpus_ids = base + 0..n-1`` with ``base = image count`` (the records
      count; prepare asserted payload rows == records), or an explicit
      ``corpus_id_base`` from the prepare report when it recorded one.

    The rebuilt plan's digest must equal the digest frozen in the file — that
    equality is what proves the ids are the ones that were prepared. Nothing is
    repaired: any mismatch raises.
    """
    scalars = {}
    for field in PLAN_SCALAR_FIELDS:
        if field not in plan_doc:
            raise P1ManifestError(f"plan file is missing field {field!r}")
        scalars[field] = plan_doc[field]
    n = len(text_order)
    if plan_doc.get("query_count") != n:
        raise P1ManifestError(
            f"plan declares {plan_doc.get('query_count')} queries but the text order "
            f"has {n} — records/annotations are not the ones that were prepared"
        )
    if plan_doc.get("corpus_count") != n:
        raise P1ManifestError(
            f"plan declares {plan_doc.get('corpus_count')} corpus entries but P1 pairs "
            f"one text per query ({n})"
        )
    try:
        query_ids = tuple(int(records.row_of(name)) for name in text_order)
    except Exception as exc:  # noqa: BLE001 - AlignmentError or missing record
        raise P1ManifestError(f"cannot join text order to records: {exc}") from None
    base = int(records.count if corpus_id_base is None else corpus_id_base)
    corpus_ids = tuple(base + i for i in range(n))
    plan = RankingPlan(
        track="P1",
        corpus_ids=corpus_ids,
        query_ids=query_ids,
        **scalars,  # type: ignore[arg-type]
    )
    if plan.digest != recorded_digest:
        raise P1ManifestError(
            f"rebuilt plan digest {plan.digest[:12]}… != frozen "
            f"{str(recorded_digest)[:12]}… — records/annotations do not reproduce the "
            "prepared plan"
        )
    return plan


# --------------------------------------------------------------------------- #
# plan-side preconditions
# --------------------------------------------------------------------------- #
def plan_preconditions(plan: RankingPlan) -> int:
    """Validate the plan side of the contract; return the corpus id base."""
    if plan.track != "P1":
        raise P1ManifestError(
            f"the pair manifest is a P1 artefact; plan track is {plan.track!r}"
        )
    if not plan.query_ids:
        raise P1ManifestError("plan has no queries")
    corpus = sorted(plan.corpus_ids)
    base = corpus[0]
    expected = list(range(base, base + len(corpus)))
    if corpus != expected:
        raise P1ManifestError(
            "plan corpus ids must be a contiguous block starting at the image-row "
            f"base; got {corpus[:3]}…{corpus[-3:]} (n={len(corpus)})"
        )
    overlap = set(plan.query_ids) & set(plan.corpus_ids)
    if overlap:
        sample = sorted(overlap)[:3]
        raise P1ManifestError(
            f"plan query/corpus id spaces overlap (e.g. {sample}) — a pair could be "
            "its own corpus entry"
        )
    return base


def validate_pairs(pairs: Sequence[Pair], plan: RankingPlan) -> tuple[Pair, ...]:
    """Validate ``pairs`` against the plan; return them in ``plan.query_ids`` order.

    This is the mapping contract shared by the endpoints and the diagnostics:
    exactly one pair per planned query, canonical numeric ids, corpus membership,
    no duplicates, no extras, no missing rows. The input order never matters —
    the output is ordered by the plan, so scoring is deterministic.
    """
    base = plan_preconditions(plan)
    by_query: dict[str, Pair] = {}
    corpus_seen: set[str] = set()
    for index, pair in enumerate(pairs, start=1):
        query, document = pair.query, pair.document
        if not (query.isdigit() and document.isdigit()):
            raise P1ManifestError(
                f"pair {index}: ids must be canonical decimal strings, got "
                f"query={query!r} document={document!r}"
            )
        if str(int(query)) != query or str(int(document)) != document:
            raise P1ManifestError(
                f"pair {index}: non-canonical id {query!r}/{document!r} (no leading "
                "zeros, no sign)"
            )
        if query in by_query:
            raise P1ManifestError(f"query {query!r} has more than one pair")
        doc_int = int(document)
        if not (base <= doc_int < base + len(plan.corpus_ids)):
            raise P1ManifestError(
                f"pair {index}: document {document!r} is not in the planned corpus "
                f"[{base}…{base + len(plan.corpus_ids) - 1}]"
            )
        if document in corpus_seen:
            raise P1ManifestError(
                f"document {document!r} is paired more than once — one query, one "
                "paired report"
            )
        by_query[query] = pair
        corpus_seen.add(document)

    planned = {str(int(q)) for q in plan.query_ids}
    extra = sorted(set(by_query) - planned)
    if extra:
        raise P1ManifestError(
            f"{len(extra)} pair(s) name queries outside the plan, e.g. {extra[:5]}"
        )
    missing = sorted(planned - set(by_query))
    if missing:
        raise P1ManifestError(
            f"{len(missing)} planned query(ies) have no pair, e.g. {missing[:5]}"
        )
    order = {str(int(q)): i for i, q in enumerate(plan.query_ids)}
    return tuple(by_query[key] for key in sorted(by_query, key=order.__getitem__))


# --------------------------------------------------------------------------- #
# manifest rows → pairs
# --------------------------------------------------------------------------- #
def _row_fields(row: object, position: int) -> Mapping[str, object]:
    if not isinstance(row, dict):
        raise P1ManifestError(f"row {position}: expected a JSON object, got {type(row).__name__}")
    keys = set(row)
    missing = [f for f in MANIFEST_FIELDS if f not in keys]
    unexpected = sorted(keys - set(MANIFEST_FIELDS))
    if missing or unexpected:
        raise P1ManifestError(
            f"row {position}: manifest schema mismatch — missing {missing}, "
            f"unexpected {unexpected} (the frozen schema is {list(MANIFEST_FIELDS)})"
        )
    return row


def _strict_int(value: object, position: int, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise P1ManifestError(
            f"row {position}: {field} must be an integer, got "
            f"{type(value).__name__} {value!r}"
        )
    return int(value)


def pairs_from_rows(
    rows: Sequence[object],
    *,
    plan: RankingPlan,
    image_filenames: Mapping[int, str] | None = None,
    text_filenames: Mapping[int, str] | None = None,
) -> tuple[Pair, ...]:
    """Validate raw manifest rows against the plan and build ``Pair`` rows.

    ``image_filenames`` (image row → records filename) and ``text_filenames``
    (text row → annotation-CSV training-order filename), when supplied, add the
    filename↔id bindings: a row whose filename disagrees with either side is
    refused, which is what makes a *swapped* mapping detectable rather than merely
    internally consistent. The plan-level checks always run either way.
    """
    base = plan_preconditions(plan)
    n_queries = len(plan.query_ids)
    n_corpus = len(plan.corpus_ids)
    planned_query_rows = {int(q) for q in plan.query_ids}
    if len(rows) != n_queries:
        raise P1ManifestError(
            f"manifest has {len(rows)} rows; the plan requires exactly {n_queries} "
            "(one row per planned query)"
        )

    pairs: list[Pair] = []
    query_seen: set[int] = set()
    corpus_seen: set[int] = set()
    filename_seen: set[str] = set()
    filename_by_query: dict[int, str] = {}
    filename_by_corpus: dict[int, str] = {}

    for position, raw in enumerate(rows, start=1):
        row = _row_fields(raw, position)
        filename = row["filename"]
        if not isinstance(filename, str) or not filename:
            raise P1ManifestError(
                f"row {position}: filename must be a non-empty string, got {filename!r}"
            )
        query_id = _strict_int(row["query_id"], position, "query_id")
        image_row = _strict_int(row["image_row"], position, "image_row")
        corpus_id = _strict_int(row["corpus_id"], position, "corpus_id")
        text_row = _strict_int(row["text_row"], position, "text_row")

        if query_id != image_row:
            raise P1ManifestError(
                f"row {position}: query_id {query_id} != image_row {image_row} — "
                "the query id is the image row"
            )
        if image_row not in planned_query_rows:
            raise P1ManifestError(
                f"row {position}: image_row {query_id} is not a planned query row"
            )
        if corpus_id != base + text_row:
            raise P1ManifestError(
                f"row {position}: corpus_id {corpus_id} != base({base}) + "
                f"text_row {text_row} — text rows are indexed after the images"
            )
        if not (0 <= text_row < n_corpus):
            raise P1ManifestError(
                f"row {position}: text_row {text_row} outside [0, {n_corpus})"
            )
        if image_filenames is not None:
            expected_name = image_filenames.get(image_row)
            if expected_name is None:
                raise P1ManifestError(
                    f"row {position}: no records filename for image_row {image_row}"
                )
            if filename != expected_name:
                raise P1ManifestError(
                    f"row {position}: filename {filename!r} does not match the "
                    f"records entry for image_row {image_row} ({expected_name!r})"
                )
        if text_filenames is not None:
            expected_text = text_filenames.get(text_row)
            if expected_text is None:
                raise P1ManifestError(
                    f"row {position}: no annotation filename for text_row {text_row}"
                )
            if filename != expected_text:
                raise P1ManifestError(
                    f"row {position}: filename {filename!r} does not match the "
                    f"paired report for text_row {text_row} ({expected_text!r}) — "
                    "swapped or misjoined mapping"
                )
        if query_id in query_seen:
            raise P1ManifestError(f"row {position}: duplicate query_id {query_id}")
        if corpus_id in corpus_seen:
            raise P1ManifestError(f"row {position}: duplicate corpus_id {corpus_id}")
        if filename in filename_seen:
            raise P1ManifestError(f"row {position}: duplicate filename {filename!r}")
        if query_id in filename_by_query and filename_by_query[query_id] != filename:
            raise P1ManifestError(
                f"row {position}: query {query_id} already mapped to filename "
                f"{filename_by_query[query_id]!r}"
            )
        if corpus_id in filename_by_corpus and filename_by_corpus[corpus_id] != filename:
            raise P1ManifestError(
                f"row {position}: corpus {corpus_id} already mapped to filename "
                f"{filename_by_corpus[corpus_id]!r}"
            )

        query_seen.add(query_id)
        corpus_seen.add(corpus_id)
        filename_seen.add(filename)
        filename_by_query[query_id] = filename
        filename_by_corpus[corpus_id] = filename
        pairs.append(Pair(query=str(query_id), document=str(corpus_id)))

    planned_queries = {int(q) for q in plan.query_ids}
    planned_corpus = {int(c) for c in plan.corpus_ids}
    missing_q = sorted(planned_queries - query_seen)
    if missing_q:
        raise P1ManifestError(
            f"manifest is missing {len(missing_q)} planned query id(s), e.g. {missing_q[:5]}"
        )
    extra_q = sorted(query_seen - planned_queries)
    if extra_q:
        raise P1ManifestError(
            f"manifest carries {len(extra_q)} query id(s) outside the plan, e.g. {extra_q[:5]}"
        )
    missing_c = sorted(planned_corpus - corpus_seen)
    if missing_c:
        raise P1ManifestError(
            f"manifest is missing {len(missing_c)} planned corpus id(s), e.g. {missing_c[:5]}"
        )
    extra_c = sorted(corpus_seen - planned_corpus)
    if extra_c:
        raise P1ManifestError(
            f"manifest carries {len(extra_c)} corpus id(s) outside the plan, e.g. {extra_c[:5]}"
        )

    # validate_pairs re-checks the Pair view (shared with score_p1) and orders by plan.
    return validate_pairs(pairs, plan)


def load_p1_pairs(
    path: str | Path,
    *,
    plan: RankingPlan,
    image_filenames: Mapping[int, str] | None = None,
    text_filenames: Mapping[int, str] | None = None,
) -> tuple[Pair, ...]:
    """Read and validate a frozen ``p1_pairs.jsonl`` against ``plan``."""
    target = Path(path)
    if not target.is_file():
        raise P1ManifestError(f"pair manifest not found: {target}")
    rows: list[object] = []
    with target.open("r", encoding="utf-8") as handle:
        for position, line in enumerate(handle, start=1):
            if not line.strip():
                raise P1ManifestError(f"line {position}: blank line in the manifest")
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise P1ManifestError(f"line {position}: invalid JSON — {exc}") from None
    try:
        return pairs_from_rows(
            rows,
            plan=plan,
            image_filenames=image_filenames,
            text_filenames=text_filenames,
        )
    except P1ManifestError as exc:
        raise P1ManifestError(f"{target.name}: {exc}") from None
