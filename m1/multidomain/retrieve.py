"""Search, context selection and the evidence a person can check.

The search is the paper's: the image looks up texts in its domain's index, and the list is
cut where the score drops (:func:`m1.retrieval.context_selection.select_context`). Added
here: a lowest useful score taken from validation images, a rule for records that must not
be found, and warnings when the evidence is missing, thin or contradicts itself.

A score is a cosine between two vectors. It is not a probability and says nothing about how
likely a diagnosis is.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from m1 import config
from m1.multidomain.index import DomainIndex
from m1.multidomain.schema import MultiDomainError
from m1.retrieval.context_selection import DEFAULT_GAMMA, RULE, select_context

#: What the query is, and which side of the index it searches.
DIRECTIONS = {
    "image_to_text": ("image", "texts"), "image_to_image": ("image", "images"),
    "text_to_image": ("text", "images"), "text_to_text": ("text", "texts"),
}
DEFAULT_DIRECTION = "image_to_text"                       # the paper's
#: In a corpus of bare labels every record of a class has the same text. Searching the texts
#: would return one class again and again, whatever the image; so images are compared.
LABELS_ONLY_DIRECTION = "image_to_image"
#: The kept records agree when at least this share of them carries the same diagnosis.
AGREEMENT = 2 / 3
SNIPPET = 300
SCORE_NOTE = "cosine similarity between embeddings; not a probability or a medical confidence"

UNCERTAINTY = {
    "insufficient": "high: nothing relevant was retrieved",
    "conflicting": "high: the retrieved records disagree",
    "thin": "raised: only one source",
    "agreement_not_checked": "unknown: the records have no diagnosis to compare",
    "consistent": "not raised by the retrieved records",
}


@dataclass(frozen=True)
class RetrieverSettings:
    """One domain's retriever. ``min_score`` holds one value per direction, or none."""

    direction: str = DEFAULT_DIRECTION
    k_max: int = config.K_MAX
    gamma: float = DEFAULT_GAMMA
    min_score: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise MultiDomainError(f"unknown direction {self.direction!r}")
        if self.k_max < 1 or self.gamma < 0:
            raise MultiDomainError("k_max must be at least 1 and gamma at least 0")


def default_direction(index: DomainIndex) -> str:
    return LABELS_ONLY_DIRECTION if set(index.meta["text_types"]) == {"diagnostic_label"} \
        else DEFAULT_DIRECTION


@dataclass(frozen=True)
class QueryIdentity:
    """What is known about a query that comes from a dataset, so its own record is skipped."""

    record_id: str | None = None
    group: str | None = None
    image_checksum: str | None = None
    written_text: str | None = None


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def rows_to_skip(index: DomainIndex, query: QueryIdentity) -> dict[int, str]:
    """Rows that belong to the query's own patient or repeat its own words, with the reason."""
    text = _norm(query.written_text) if query.written_text else None
    out = {}
    for i, row in enumerate(index.rows):
        if query.record_id and row["record_id"] == query.record_id:
            out[i] = "the query itself"
        elif query.image_checksum and row["image_checksum"] == query.image_checksum:
            out[i] = "the same image file"
        elif query.group and row["group"] == query.group:
            out[i] = "the same patient, study, article or near-identical image"
        elif text and row["text_type"] != "diagnostic_label" \
                and _norm(row["original_text"]) == text:
            out[i] = "repeats the query record's own text"
    return out


def search(index: DomainIndex, vector: Any, scale: float, settings: RetrieverSettings,
           *, direction: str | None = None, query: QueryIdentity = QueryIdentity()
           ) -> dict[str, Any]:
    """Search one index and decide what is kept; every candidate comes back with the reason."""
    direction = direction or settings.direction
    kind, side = DIRECTIONS[direction]
    skipped = rows_to_skip(index, query)
    if len(skipped) >= len(index.rows):
        raise MultiDomainError("nothing is left to search after leaving out the query's own "
                               "records")
    hits = index.search(vector, side, settings.k_max, leave_out=skipped)
    floor = (settings.min_score or {}).get(direction)
    passing = [h for h in hits if floor is None or h[1] >= floor]
    selection = select_context([s for _, s in passing], scale=scale, gamma=settings.gamma,
                               k_max=settings.k_max) if passing else None
    kept = selection.k if selection else 0

    candidates, shown = [], {}
    for rank, (row, score) in enumerate(hits, 1):
        record, label = index.rows[row], None
        if rank <= kept:
            why = "kept"
            # Identical texts reach the model once; it is told how many there were.
            label = shown.setdefault(_norm(record["original_text"]), f"R{len(shown) + 1}")
        elif rank > len(passing):
            why = f"below the lowest useful score {floor:.3f}"
        else:
            why = "after a drop in the score"
        candidates.append({
            "rank": rank, "score": score, "kept": rank <= kept, "reason": why, "shown_as": label,
            "snippet": record["original_text"][:SNIPPET], "text": record["original_text"],
            "generated_text": record["text_type"] == "generated_description",
            "provenance": record["metadata_provenance"],
            **{k: record[k] for k in (
                "record_id", "source_id", "domain", "dataset", "text_type", "diagnosis", "group",
                "license", "article_id", "study_id", "image_path")}})
    return {
        "index": {k: index.meta[k] for k in ("name", "files", "count", "substitute_data")},
        "direction": direction, "score_note": SCORE_NOTE, "candidates": candidates, "kept": kept,
        "left_out": [{"record_id": index.rows[i]["record_id"], "reason": why}
                     for i, why in sorted(skipped.items())],
        "selection": {
            "rule": RULE, "gamma": settings.gamma, "scale": scale, "k_max": settings.k_max,
            "min_score": floor, "gaps": list(selection.gaps) if selection else [],
            "explanation": explain(hits, passing, floor, selection)},
        "evidence": judge(candidates),
    }


def explain(hits: Sequence[Any], passing: Sequence[Any], floor: float | None, selection: Any
            ) -> str:
    if selection is None:
        return (f"None of the {len(hits)} closest records reaches the lowest useful score "
                f"{floor:.3f}, so no evidence is used.")
    text = f"{selection.k} of the {len(hits)} closest records are used. "
    i = selection.cut_index
    if i is None:
        text += "There is no sharp drop in the score among them."
    else:
        text += (f"The score drops from {passing[i][1]:.3f} to {passing[i + 1][1]:.3f} "
                 f"after rank {i + 1}.")
    if len(passing) < len(hits):
        text += f" {len(hits) - len(passing)} scored below {floor:.3f}."
    return text


def judge(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Whether the kept records are enough and agree. Counts records, not medical truth."""
    kept = [c for c in candidates if c["kept"]]
    diagnoses = Counter(c["diagnosis"] for c in kept if c["diagnosis"])
    labelled = sum(diagnoses.values())
    groups = len({c["group"] for c in kept})
    warnings = []
    if not kept:
        status = "insufficient"
        warnings.append("No retrieved record is similar enough. The answer uses the image alone.")
    elif labelled >= 2 and max(diagnoses.values()) / labelled < AGREEMENT:
        status = "conflicting"
        warnings.append("The retrieved records carry different diagnoses: " + ", ".join(
            f"{name} ({n})" for name, n in diagnoses.most_common()) + ".")
    elif groups < 2:
        status = "thin"
        warnings.append("All evidence comes from a single patient or article.")
    elif not diagnoses:
        status = "agreement_not_checked"
    else:
        status = "consistent"
    if any(c["generated_text"] for c in kept):
        warnings.append("Some of the retrieved text is a GPT-4 summary, not a clinician's words.")
    if kept and all(c["text_type"] == "diagnostic_label" for c in kept):
        warnings.append("This corpus has diagnosis labels only, no written reports.")
    return {
        "status": status, "uncertainty": UNCERTAINTY[status], "warnings": warnings,
        "diagnoses": dict(diagnoses.most_common()), "patients_or_articles": groups,
        "note": "describes the retrieved records only; it is not a calibrated uncertainty",
    }


def calibrate(
    indexes: Mapping[str, DomainIndex], queries: Mapping[str, Mapping[str, Any]],
    *, percentile: float = 95.0,
) -> dict[str, dict[str, Any]]:
    """The lowest useful score per domain and direction, from validation queries.

    It is the score that the best match from the *wrong* domains stays under for 95% of a
    domain's validation queries: a hit below it is no better than an unrelated record.
    ``queries[domain]`` holds the ``image`` and ``text`` vectors.
    """
    import numpy

    out: dict[str, dict[str, Any]] = {}
    for domain, vectors in queries.items():
        others = [i for name, i in indexes.items() if name != domain]
        if not others or not len(vectors["image"]):
            continue
        out[domain] = {}
        for direction, (kind, side) in DIRECTIONS.items():
            wrong = [max(i.search(v, side, 1)[0][1] for i in others) for v in vectors[kind]]
            right = [indexes[domain].search(v, side, 1)[0][1] for v in vectors[kind]]
            floor = float(numpy.percentile(wrong, percentile))
            out[domain][direction] = {
                "min_score": floor, "queries": len(wrong), "percentile": percentile,
                "right_domain_best_match_passes": float(numpy.mean([s >= floor for s in right]))}
    return out
