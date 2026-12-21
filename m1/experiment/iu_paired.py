"""IU-Xray paired image→report retrieval evaluator (WP-β2).

A dedicated, auditable evaluation path — deliberately *not* the generic
runner, which cannot score paired-text relevance. This module never
computes embeddings: image and report vectors are operator-supplied
(``encoder_id`` is caller-declared provenance, never guessed), never tuned
against VQA answers (VQA is not read here at all), and never touch the
validation-derived alignment (DPO) pool except to exclude it.

Protocol (fixed, deterministic):

* **Queries** — one per IU *test* study, from its image embedding(s).
  The two stored images stay opaque views: mode ``first`` uses the first
  listed ref, ``second`` the second, ``mean`` averages the two
  L2-normalized view embeddings and renormalizes. ``mean`` requires both
  views; it never silently degrades to a single view. (No view-anatomy
  identity is asserted anywhere.)
* **Corpus** — report embeddings of the IU *train* split only (1,034
  studies on the pinned release). Validation, report-test, and the
  alignment pool are excluded and actively guarded against.
* **Relevance** — study retrieval of *verbatim-text twins*: a corpus
  study is relevant to a query iff its whitespace-normalized report text
  (WP-α1 method, case-sensitive) exactly equals the query study's own
  report text. The query's own report is absent from the corpus by
  design (disjoint splits), so there is no self-retrieval and no
  "gold report" rank. Metrics therefore measure twin retrieval from the
  train corpus — on the pinned release 236/590 test reports have a twin
  in the train split (274/590 in train∪validation) — and must never be
  read as report-text similarity quality, VQA accuracy, generation
  quality, or clinical validity.
* **Ordering** — cosine similarity (vectors L2-normalized at load),
  descending score, ties by study id ascending (the spec's declared
  ``score_desc,id_asc``). Duplicate report texts in the corpus are
  distinct studies and rank independently.
* **Missing data** — an absent vector excludes its study (counted and
  listed in provenance, never substituted); a present-but-invalid vector
  (non-finite, wrong dimension, zero norm) refuses the whole run.

Everything (config, encoder identity, input hashes, corpus/query id
hashes, exclusions, twin disclosure, code revision) lands in the summary
provenance, and artifacts refuse to overwrite without ``force=True``.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from m1.data.schema import M1Error
from m1.dataset.iuxray import IU_XRAY
from m1.dataset.records import CanonicalRecord
from m1.dataset.spec import DatasetSpec
from m1.eval.metrics import mean_reciprocal_rank, recall_at_k_mean

#: Aggregation modes compared by this evaluator (WP-β2 requirement 4).
MODES = ("first", "second", "mean")

_RECALL_KS = (1, 5, 10)
_MRR_K = 10
_ZERO_NORM_EPS = 1e-12


class IuPairedError(M1Error):
    """The paired evaluation cannot proceed honestly — refuse, don't guess."""


@dataclass(frozen=True, slots=True)
class IuPairedResult:
    """One completed evaluation: summary (with provenance) + per-query rows."""

    summary: dict[str, Any]
    per_query: tuple[dict[str, Any], ...]


# --------------------------------------------------------------------------- #
# Small helpers (mirroring generic_run's vector discipline)
# --------------------------------------------------------------------------- #
def _sha256_json(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _norm_text(text: str) -> str:
    """Whitespace-normalised exact text (the WP-α1 twin method)."""
    return " ".join(str(text).split())


def _validate_vector(key: str, vector: Any, *, dim: int | None, side: str) -> list[float]:
    """Finite numeric vector of consistent dimension; zero-norm refused."""
    where = f"{side} vector {key!r}"
    if isinstance(vector, (bytes, bytearray, memoryview, str)):
        raise IuPairedError(f"{where}: must be a sequence of numbers, not {type(vector).__name__}")
    try:
        values = list(vector)
    except TypeError:
        raise IuPairedError(f"{where}: must be a sequence of numbers, got {type(vector).__name__}") from None
    if dim is not None and len(values) != dim:
        raise IuPairedError(f"{where}: length {len(values)} != expected dim {dim}")
    out: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise IuPairedError(f"{where}: non-numeric entry {value!r}")
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise IuPairedError(f"{where}: entry {value!r} overflows float") from None
        if not math.isfinite(number):
            raise IuPairedError(f"{where}: non-finite entry {value!r}")
        out.append(number)
    if not out:
        raise IuPairedError(f"{where}: empty vector")
    if max(abs(v) for v in out) == 0.0:
        raise IuPairedError(f"{where}: zero-norm vector — cosine undefined, refusing")
    return out


def _normalize(values: Sequence[float]) -> list[float]:
    """L2-normalize with max-abs scaling.

    Scaling by the largest magnitude first keeps every intermediate finite
    for extreme-but-finite inputs (e.g. 1e308, where naive sum-of-squares
    overflows to inf and would silently zero the vector; symmetrically,
    1e-300-scale vectors normalize by direction instead of underflowing).
    Callers validate finiteness beforehand; a zero/non-finite scale refuses.
    """
    scale = max((abs(v) for v in values), default=0.0)
    if scale == 0.0 or not math.isfinite(scale):
        raise IuPairedError("cannot L2-normalize a zero or non-finite vector")
    scaled = [v / scale for v in values]
    norm = math.sqrt(sum(v * v for v in scaled))
    return [v / norm for v in scaled]


def _code_revision(explicit: str | None, *, repo_root: Path | None = None) -> str:
    """HEAD revision, suffixed ``-dirty`` when the tree has uncommitted changes.

    A bare HEAD hash would misleadingly imply the evaluated code is exactly
    that commit; the dirty marker keeps provenance honest for uncommitted
    work. ``repo_root`` defaults to this file's checkout (injectable for
    tests); any git failure falls back to an explicit "unknown".
    """
    if explicit:
        return explicit
    try:
        repo = (
            Path(repo_root)
            if repo_root is not None
            else Path(__file__).resolve().parents[2]
        )
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
            text=True, timeout=10, check=False,
        )
        rev = out.stdout.strip()
        if out.returncode == 0 and rev:
            status = subprocess.run(
                ["git", "status", "--porcelain"], cwd=repo,
                capture_output=True, text=True, timeout=10, check=False,
            )
            if status.returncode == 0 and status.stdout.strip():
                return f"{rev}-dirty"
            return rev
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown (no git revision available)"


def _study_facts(record: CanonicalRecord) -> dict[str, Any]:
    """Split/id/uid/text/images for one canonical record — refusals named."""
    uid_value = record.metadata.get("report_uid")
    uid = uid_value.value if uid_value is not None else None
    if not isinstance(uid, str) or not uid:
        raise IuPairedError(f"record {record.record_id!r}: missing report_uid metadata")
    images_text = record.texts.get("images", "")
    refs = [r for r in str(images_text).split("\n") if r]
    report = record.texts.get("report", "")
    if not isinstance(report, str) or not report.strip():
        raise IuPairedError(f"record {record.record_id!r}: missing report text")
    return {
        "id": record.record_id,
        "split": record.split,
        "report_uid": uid,
        "refs": refs,
        "report_norm": _norm_text(report),
    }


# --------------------------------------------------------------------------- #
# The evaluator
# --------------------------------------------------------------------------- #
def evaluate_iu_paired(
    records: Sequence[CanonicalRecord],
    *,
    text_vectors: Mapping[str, Any],
    image_vectors: Mapping[str, Any],
    encoder_id: str,
    modes: Sequence[str] = MODES,
    expected_dim: int | None = None,
    alignment_study_ids: Any = frozenset(),
    spec: DatasetSpec = IU_XRAY,
    code_revision: str | None = None,
) -> IuPairedResult:
    """Score paired image→report retrieval under the fixed protocol above.

    ``records`` are canonical IU records and must include validation-split
    records (mandatory — the exclusion guard is derived from them);
    the evaluator derives corpus/queries/forbidden sets itself and
    refuses unknown splits. ``alignment_study_ids`` are the authors'
    alignment-pool study
    keys (from ``IUxrayAdapter.load_alignment_pool``) — excluded and
    guarded. Returns the full auditable result; writes nothing.
    """
    if spec.dataset_id != IU_XRAY.dataset_id:
        raise IuPairedError(
            f"dedicated IU paired evaluator: spec {spec.dataset_id!r} is not "
            f"{IU_XRAY.dataset_id!r} — refusing to generalise silently"
        )
    if not isinstance(encoder_id, str) or not encoder_id.strip():
        raise IuPairedError("encoder_id must be a non-empty string (provenance is caller-declared, never guessed)")
    clean_modes = tuple(dict.fromkeys(modes))
    if not clean_modes:
        raise IuPairedError("at least one aggregation mode is required")
    unknown_modes = [m for m in clean_modes if m not in MODES]
    if unknown_modes:
        raise IuPairedError(f"unknown aggregation mode(s) {unknown_modes}; supported: {list(MODES)}")
    if expected_dim is not None and (not isinstance(expected_dim, int) or expected_dim < 1):
        raise IuPairedError(f"expected_dim must be a positive int or None, got {expected_dim!r}")

    # ---- partition records; derive forbidden sets ------------------------ #
    splits = spec.splits
    by_split: dict[str, list[dict[str, Any]]] = {
        splits.train: [], splits.validation: [], splits.test: [],
    }
    seen_ids: dict[str, str] = {}
    for record in records:
        facts = _study_facts(record)
        if facts["id"] in seen_ids:
            raise IuPairedError(f"duplicate record id {facts['id']!r} — refusing ambiguous identity")
        seen_ids[facts["id"]] = facts["split"]
        if facts["split"] not in by_split:
            raise IuPairedError(
                f"record {facts['id']!r}: unexpected split {facts['split']!r} "
                f"(expected train/validation/test) — refusing"
            )
        by_split[facts["split"]].append(facts)
    train_facts = by_split[splits.train]
    test_facts = by_split[splits.test]
    if not train_facts:
        raise IuPairedError("no train records — corpus would be empty, refusing")
    if not test_facts:
        raise IuPairedError("no test records — no queries to score, refusing")
    # F9: validation records are mandatory — the validation-exclusion guard
    # is derived from them; without them contamination is undetectable.
    if not by_split[splits.validation]:
        raise IuPairedError(
            "validation records are mandatory for the IU paired evaluator: "
            "pass canonical records including the validation split so the "
            "validation-exclusion guard can be derived — refusing to "
            "evaluate without it"
        )

    def _uid_map(facts: list[dict[str, Any]], split_name: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for f in facts:
            if f["report_uid"] in out:
                raise IuPairedError(
                    f"report_uid {f['report_uid']!r} duplicated within {split_name} "
                    f"({out[f['report_uid']]!r} and {f['id']!r}) — refusing"
                )
            out[f["report_uid"]] = f["id"]
        return out

    train_uids = _uid_map(train_facts, "train")
    test_uids = _uid_map(test_facts, "test")
    val_uids = _uid_map(by_split[splits.validation], "validation")

    train_ids = {f["id"] for f in train_facts}
    test_ids = {f["id"] for f in test_facts}
    val_ids = {f["id"] for f in by_split[splits.validation]}
    align_ids = {str(s) for s in alignment_study_ids}
    align_uids = {s.split("_")[0] for s in align_ids}

    shared_ids = train_ids & test_ids
    shared_uids = set(train_uids) & set(test_uids)
    if shared_ids or shared_uids:
        raise IuPairedError(
            "LEAKAGE: train corpus and test queries overlap "
            f"(shared ids={sorted(shared_ids)[:5]}, shared report_uids={sorted(shared_uids)[:5]}) "
            "— self-retrieval would be possible, refusing"
        )
    forbidden_ids = val_ids | align_ids
    forbidden_uids = set(val_uids) | align_uids
    for label, ids in (("corpus", train_ids), ("queries", test_ids)):
        hit = sorted(ids & forbidden_ids)
        if hit:
            raise IuPairedError(
                f"LEAKAGE: {label} contains validation/alignment-pool studies {hit[:5]} — refusing"
            )
    for label, uids in (("corpus", set(train_uids)), ("queries", set(test_uids))):
        hit = sorted(uids & forbidden_uids)
        if hit:
            raise IuPairedError(
                f"LEAKAGE: {label} shares report_uids with validation/alignment pool {hit[:5]} — refusing"
            )

    # ---- vectors: strict key discipline, validated values ---------------- #
    dim = expected_dim
    unknown_text = sorted(set(text_vectors) - train_ids)
    if unknown_text:
        raise IuPairedError(
            f"text_vectors contain {len(unknown_text)} ids that are not train-corpus studies "
            f"(first: {unknown_text[:5]}) — supply train-corpus report vectors only; "
            "filter upstream, never contaminate the corpus"
        )
    test_refs: set[str] = set()
    for f in test_facts:
        test_refs.update(f["refs"])
    unknown_image = sorted(set(image_vectors) - test_refs)
    if unknown_image:
        raise IuPairedError(
            f"image_vectors contain {len(unknown_image)} refs that belong to no test study "
            f"(first: {unknown_image[:5]}) — supply test-study image vectors only"
        )

    corpus: dict[str, list[float]] = {}       # study_id -> normalized text vector
    corpus_excluded_missing: list[str] = []
    for f in sorted(train_facts, key=lambda x: x["id"]):
        raw = text_vectors.get(f["id"])
        if raw is None:
            corpus_excluded_missing.append(f["id"])
            continue
        vec = _validate_vector(f["id"], raw, dim=dim, side="text")
        dim = dim or len(vec)
        corpus[f["id"]] = _normalize(vec)
    if not corpus:
        raise IuPairedError("every train study lacks a text vector — corpus empty, refusing")

    image_vec: dict[str, list[float]] = {}
    for ref in sorted(set(image_vectors)):
        vec = _validate_vector(ref, image_vectors[ref], dim=dim, side="image")
        image_vec[ref] = _normalize(vec)

    # ---- twins (relevance), computed over scored corpus + disclosed ------ #
    train_by_norm: dict[str, list[str]] = {}
    for f in train_facts:
        train_by_norm.setdefault(f["report_norm"], []).append(f["id"])
    corpus_by_norm: dict[str, list[str]] = {}
    for sid in corpus:
        row = next(f for f in train_facts if f["id"] == sid)
        corpus_by_norm.setdefault(row["report_norm"], []).append(sid)
    duplicate_text_groups = sum(1 for ids in corpus_by_norm.values() if len(ids) > 1)

    # ---- per-mode scoring ------------------------------------------------- #
    # Twin-eligible queries: ≥1 twin in the *scored* corpus (before any
    # per-mode vector exclusion). Reported per mode so metric denominators
    # are explicit even when missing vectors shrink the scored subset.
    twin_eligible_ids = {
        f["id"] for f in test_facts if corpus_by_norm.get(f["report_norm"])
    }
    per_query: list[dict[str, Any]] = []
    mode_summaries: dict[str, Any] = {}
    any_twin_scored = False
    for mode in clean_modes:
        ranks: list[int] = []
        n_scored = 0
        exclusions: dict[str, list[str]] = {}
        for f in sorted(test_facts, key=lambda x: x["id"]):
            refs = f["refs"]
            needed: list[str] = []
            reason: str | None = None
            if mode == "first":
                needed = refs[:1]
                if not needed or needed[0] not in image_vec:
                    reason = "missing_first_view_vector"
            elif mode == "second":
                needed = refs[1:2]
                if not needed or needed[0] not in image_vec:
                    reason = "missing_second_view_vector"
            else:  # mean
                needed = refs[:2]
                if len(needed) < 2:
                    reason = "missing_second_view_ref"
                elif any(r not in image_vec for r in needed):
                    reason = "missing_view_vector"
            twins_train = sorted(train_by_norm.get(f["report_norm"], []))
            twins_scored = sorted(corpus_by_norm.get(f["report_norm"], []))
            entry: dict[str, Any] = {
                "query_study_id": f["id"],
                "report_uid": f["report_uid"],
                "mode": mode,
                "image_refs": refs,
                "twins_in_train_split": twins_train,
                "twins_in_scored_corpus": twins_scored,
                "scored": False,
                "exclusion_reason": reason,
                "first_twin_rank": None,
                "ranking": [],
            }
            if reason is not None:
                exclusions.setdefault(reason, []).append(f["id"])
                per_query.append(entry)
                continue
            if mode == "mean":
                mean_vec = [
                    (image_vec[needed[0]][i] + image_vec[needed[1]][i]) / 2.0
                    for i in range(dim or 0)
                ]
                if math.sqrt(sum(v * v for v in mean_vec)) < _ZERO_NORM_EPS:
                    entry["exclusion_reason"] = "mean_of_views_is_zero_vector"
                    exclusions.setdefault("mean_of_views_is_zero_vector", []).append(f["id"])
                    per_query.append(entry)
                    continue
                query_vec = _normalize(mean_vec)
            else:
                query_vec = image_vec[needed[0]]
            scored_pairs = sorted(
                (
                    (sum(q * c for q, c in zip(query_vec, corpus[sid])), sid)
                    for sid in corpus
                ),
                key=lambda p: (-p[0], p[1]),
            )
            ranking = [[sid, score] for score, sid in scored_pairs]
            twin_set = set(twins_scored)
            first_rank: int | None = None
            for position, (_score, sid) in enumerate(scored_pairs, start=1):
                if sid in twin_set:
                    first_rank = position
                    break
            entry["scored"] = True
            entry["ranking"] = ranking
            entry["first_twin_rank"] = first_rank
            n_scored += 1
            if first_rank is not None:
                ranks.append(first_rank)
                any_twin_scored = True
            per_query.append(entry)
        excluded_twin_ids = sorted(
            {qid for ids in exclusions.values() for qid in ids} & twin_eligible_ids
        )
        mode_summary: dict[str, Any] = {
            "n_queries_total": len(test_facts),
            "n_scored": n_scored,
            "n_excluded": len(test_facts) - n_scored,
            "exclusions": {k: sorted(v) for k, v in sorted(exclusions.items())},
            "n_scored_with_twin": len(ranks),
            "n_twin_eligible_queries": len(twin_eligible_ids),
            "n_twin_eligible_excluded": len(excluded_twin_ids),
            "twin_eligible_excluded_query_ids": excluded_twin_ids,
            "metric_denominator_n_scored_with_twin": len(ranks),
        }
        if ranks:
            mode_summary.update(
                {
                    "recall_at_1": recall_at_k_mean(ranks, 1),
                    "recall_at_5": recall_at_k_mean(ranks, 5),
                    "recall_at_10": recall_at_k_mean(ranks, 10),
                    "mrr_at_10": mean_reciprocal_rank(ranks, _MRR_K),
                    "median_first_twin_rank": statistics.median(ranks),
                }
            )
        else:
            mode_summary.update(
                {
                    "recall_at_1": None,
                    "recall_at_5": None,
                    "recall_at_10": None,
                    "mrr_at_10": None,
                    "median_first_twin_rank": None,
                }
            )
        mode_summaries[mode] = mode_summary

    if not any_twin_scored:
        raise IuPairedError(
            "no scored query has a verbatim-text twin in the scored corpus — "
            "twin-retrieval metrics are undefined, refusing to emit vacuous numbers"
        )

    # ---- summary + provenance -------------------------------------------- #
    twin_query_ids = sorted(
        {f["id"] for f in test_facts if corpus_by_norm.get(f["report_norm"])}
    )
    # Twin eligibility over the full train split, before vector availability:
    # the denominator the scored-corpus subset is drawn from.
    train_split_twin_ids = sorted(
        {f["id"] for f in test_facts if train_by_norm.get(f["report_norm"])}
    )
    only_unscored_twins = sorted(
        f["id"]
        for f in test_facts
        if train_by_norm.get(f["report_norm"]) and not corpus_by_norm.get(f["report_norm"])
    )
    provenance: dict[str, Any] = {
        "encoder_id": encoder_id,
        "spec_dataset_id": spec.dataset_id,
        "spec_contract_version": spec.contract_version,
        "similarity": "cosine",
        "normalization": "l2 at load; mean mode averages the two normalized view vectors then renormalizes",
        "tie_break": "score_desc,study_id_asc",
        "modes": list(clean_modes),
        "expected_dim": dim,
        "recall_ks": list(_RECALL_KS),
        "mrr_cutoff": _MRR_K,
        "relevance_definition": (
            "verbatim-text twin study retrieval: a train-corpus study is relevant "
            "iff its whitespace-normalized report text exactly equals the query "
            "study's own report text; the query's own report is absent from the "
            "corpus by design (disjoint splits) — these metrics are NOT gold-report "
            "retrieval, text-similarity quality, VQA accuracy, generation quality, "
            "or clinical validity"
        ),
        "twin_text_method": "whitespace-normalized exact equality, case-sensitive (WP-α1 method)",
        "text_vectors_sha256": _sha256_json({k: list(map(float, v)) for k, v in sorted(text_vectors.items())}),
        "image_vectors_sha256": _sha256_json({k: list(map(float, v)) for k, v in sorted(image_vectors.items())}),
        "corpus_study_ids_sha256": _sha256_json(sorted(corpus)),
        "query_study_ids_sha256": _sha256_json(sorted(test_ids)),
        "validation_study_ids_sha256": _sha256_json(sorted(val_ids)),
        "alignment_study_ids_sha256": _sha256_json(sorted(align_ids)),
        "alignment_study_count": len(align_ids),
        "records_sha256": _sha256_json(
            [
                [f["id"], f["split"], f["report_uid"], f["report_norm"], f["refs"]]
                for f in sorted(
                    (train_facts + test_facts + by_split[splits.validation]),
                    key=lambda x: x["id"],
                )
            ]
        ),
        "code_revision": _code_revision(code_revision),
    }
    summary: dict[str, Any] = {
        "dataset_id": spec.dataset_id,
        "task_id": "IU-PAIRED",
        "claim_scope": "paired_retrieval_descriptive_only",
        "metrics_note": (
            "Recall@K / MRR@10 / median rank are computed over "
            "metric_denominator_n_scored_with_twin: scored queries with at least "
            "one verbatim-text twin in the scored train corpus (first-twin rank). "
            "Per mode, n_twin_eligible_queries counts twin queries before vector "
            "exclusion and twin_eligible_excluded_query_ids names those dropped "
            "for missing vectors, so every denominator is explicit; queries "
            "without any train-split twin are counted in twin_disclosure. Study "
            "retrieval (image -> twin report studies), not report-text similarity "
            "scoring."
        ),
        "modes": mode_summaries,
        "corpus": {
            "split": splits.train,
            "n_train_studies": len(train_facts),
            "n_scored_studies": len(corpus),
            "excluded_missing_text_vector": sorted(corpus_excluded_missing),
            "duplicate_text_groups_in_corpus": duplicate_text_groups,
        },
        "queries": {
            "split": splits.test,
            "n_test_studies": len(test_facts),
        },
        "twin_disclosure": {
            "n_test_studies_total": len(test_facts),
            "n_with_train_split_twin": len(train_split_twin_ids),
            "query_ids_with_train_split_twin": train_split_twin_ids,
            "n_without_train_split_twin": len(test_facts) - len(train_split_twin_ids),
            "twin_coverage_train_split": (
                len(train_split_twin_ids) / len(test_facts) if test_facts else None
            ),
            "n_queries_with_twin_in_scored_corpus": len(twin_query_ids),
            "query_ids_with_twin": twin_query_ids,
            "twin_coverage_scored_corpus": (
                len(twin_query_ids) / len(test_facts) if test_facts else None
            ),
            "queries_whose_twins_all_lacked_vectors": only_unscored_twins,
            "note": (
                "On the pinned release, 236/590 test reports have a verbatim twin "
                "in the train split (274/590 in train\u222avalidation; all <=50 "
                "words, templated normals); any IU retrieval number must disclose "
                "this corpus property."
            ),
        },
        "provenance": provenance,
    }
    return IuPairedResult(summary=summary, per_query=tuple(per_query))


# --------------------------------------------------------------------------- #
# Artifact writing (mirrors generic_run's refuse-unless-force discipline)
# --------------------------------------------------------------------------- #
def write_iu_paired_artifacts(
    result: IuPairedResult, out_dir: str | Path, *, force: bool = False
) -> dict[str, Any]:
    """Write ``iu_paired_summary.json`` + ``iu_paired_per_query.jsonl``.

    Existing outputs refuse unless ``force=True`` — an evaluation artifact
    is never silently overwritten. Returns paths and sha256 digests of the
    exact bytes written.
    """
    directory = Path(out_dir)
    summary_path = directory / "iu_paired_summary.json"
    per_query_path = directory / "iu_paired_per_query.jsonl"
    if not force:
        for target in (summary_path, per_query_path):
            if target.exists():
                raise IuPairedError(
                    f"refusing to overwrite existing artifact {target} — "
                    "pass force=True (--force on the CLI) only when replacing "
                    "an evaluation intentionally"
                )
    directory.mkdir(parents=True, exist_ok=True)
    summary_bytes = (
        json.dumps(result.summary, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    per_query_bytes = "".join(
        json.dumps(row, sort_keys=True) + "\n" for row in result.per_query
    ).encode("utf-8")
    summary_path.write_bytes(summary_bytes)
    per_query_path.write_bytes(per_query_bytes)
    return {
        "summary_path": str(summary_path),
        "per_query_path": str(per_query_path),
        "summary_sha256": hashlib.sha256(summary_bytes).hexdigest(),
        "per_query_sha256": hashlib.sha256(per_query_bytes).hexdigest(),
    }
