"""Retrieval task construction and label discipline (S4.0, G-RETR groups F, G).

This module builds the *sets* — which images query, which documents are candidates,
which labels may be read when — and nothing else. It performs no I/O, opens no
artefact and runs no evaluation, so it cannot accidentally touch the dataset.

The two approved constructions are encoded as code rather than prose:

**P1 (Option A, approved)** — 7,000 training images query a 7,000-document corpus of
the *same* training summaries, and each query's paired report is present in the
corpus. The rev-2 construction that excluded it is not representable here:
:func:`p1_pairs` and :func:`p1_corpus` derive both sides from one train split, and
:func:`assert_paired_in_corpus` fails loudly if a paired document is ever missing.

**P2** — the 7,000 training images are the corpus, the 2,000 official test images
are the queries, and labels are unreachable until the ranking has been frozen
(:class:`RankingFreeze`). The 713 subset endpoint is deferred and refuses to run
(:func:`request_subset_713`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.dataset.fairvlmed import FAIRVLMED
from m1.embedding.alignment import Records
from m1.eval.metrics import auroc

#: The recorded label this evaluation reads (from the dataset spec — FairVLMed:
#: "glaucoma"). Error messages and defaults derive from it, so a different spec
#: never emits the wrong label name.
LABEL_NAME: str = FAIRVLMED.labels[0].name if FAIRVLMED.labels else "label"

P1_TRACK = "P1"
P2_TRACK = "P2"


class RetrievalEvalError(M1Error):
    """The requested task cannot be constructed under the approved protocol."""


class EndpointDeferred(RetrievalEvalError):
    """The 713-image secondary endpoint is deferred (plan §17) and refuses to run."""


class LabelsLocked(RetrievalEvalError):
    """Labels were requested before the ranking was frozen (D17 label discipline)."""


# --------------------------------------------------------------------------- #
# P1 — frozen image-text alignment, Option A
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Pair:
    """One query image and the report that belongs to it."""

    query: str
    document: str


def p1_pairs(records: Records, *, document_of: Mapping[str, str] | None = None) -> tuple[Pair, ...]:
    """Every training image paired with its own report, joined by filename."""
    mappings = document_of or {}
    pairs = []
    for entry in records.entries:
        if entry.split != config.TRAIN:
            continue
        document = mappings.get(entry.filename, entry.filename)
        pairs.append(Pair(query=entry.filename, document=document))
    return tuple(pairs)


def p1_corpus(records: Records, *, document_of: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The 7,000 training report documents that form the candidate pool."""
    mappings = document_of or {}
    return tuple(
        mappings.get(entry.filename, entry.filename)
        for entry in records.entries
        if entry.split == config.TRAIN
    )


def assert_paired_in_corpus(pairs: Sequence[Pair], corpus: Iterable[str]) -> None:
    """Option A's defining property: every query's paired document is rankable."""
    pool = set(corpus)
    missing = [pair.query for pair in pairs if pair.document not in pool]
    if missing:
        raise RetrievalEvalError(
            f"{len(missing)} query pair(s) have no document in the corpus, e.g. {missing[:3]} — "
            "this is the rev-2 construction, where Recall@1 was capped at 0"
        )


@dataclass(frozen=True, slots=True)
class CollisionReport:
    """Exact-text collisions between *different* images' summaries (U1)."""

    n_queries: int
    n_colliding_queries: int
    multiplicity_histogram: dict[int, int]

    def as_dict(self) -> dict[str, object]:
        return {
            "n_queries": self.n_queries,
            "n_colliding_queries": self.n_colliding_queries,
            "multiplicity_histogram": dict(sorted(self.multiplicity_histogram.items())),
        }


def duplicate_collisions(
    pairs: Sequence[Pair],
    corpus: Sequence[str],
    *,
    text_of: Mapping[str, str],
) -> CollisionReport:
    """Count corpus documents whose text is byte-identical but whose image differs.

    Reporting only: the primary relevance stays paired-only no matter what this
    count turns out to be (U1), which is why this never returns a metric.
    """
    by_text: dict[str, set[str]] = {}
    for document in corpus:
        text = text_of.get(document)
        if text is None:
            raise RetrievalEvalError(f"no text for corpus document {document!r}")
        by_text.setdefault(text, set()).add(document)

    histogram: dict[int, int] = {}
    colliding = 0
    for pair in pairs:
        text = text_of.get(pair.document)
        if text is None:
            raise RetrievalEvalError(f"no text for paired document {pair.document!r}")
        others = len(by_text.get(text, set()) - {pair.document})
        histogram[others] = histogram.get(others, 0) + 1
        if others:
            colliding += 1
    return CollisionReport(
        n_queries=len(pairs),
        n_colliding_queries=colliding,
        multiplicity_histogram=histogram,
    )


@dataclass(frozen=True, slots=True)
class Pooled:
    """The pooled primary number and the fold dispersion display (plan §5.3)."""

    pooled: float
    fold_means: dict[int, float]
    n: int


def pooled_and_fold_means(
    values: Mapping[str, float], fold_of: Mapping[str, int]
) -> Pooled:
    """Pooled mean over queries, plus per-fold means that must average back to it."""
    if set(values) != set(fold_of):
        missing = sorted(set(values) ^ set(fold_of))[:3]
        raise RetrievalEvalError(f"query sets disagree between values and folds, e.g. {missing}")
    if not values:
        raise RetrievalEvalError("no per-query values to aggregate")
    pooled = sum(float(v) for v in values.values()) / len(values)
    buckets: dict[int, list[float]] = {}
    for name, value in values.items():
        buckets.setdefault(int(fold_of[name]), []).append(float(value))
    fold_means = {fold: sum(vs) / len(vs) for fold, vs in sorted(buckets.items())}
    return Pooled(pooled=pooled, fold_means=fold_means, n=len(values))


# --------------------------------------------------------------------------- #
# P2 — image→image glaucoma kNN
# --------------------------------------------------------------------------- #
def p2_corpus(records: Records) -> tuple[str, ...]:
    """The 7,000 training images; nothing else may enter the searchable pool."""
    corpus = tuple(e.filename for e in records.entries if e.split == config.TRAIN)
    if not corpus:
        raise RetrievalEvalError("no training images in the records — refusing an empty corpus")
    return corpus


def p2_queries(records: Records) -> tuple[str, ...]:
    """The official test images; count is whatever the records say, never assumed."""
    queries = tuple(e.filename for e in records.entries if e.split == config.TEST)
    if not queries:
        raise RetrievalEvalError("no test images in the records — nothing confirmatory to run")
    return queries


def assert_disjoint(corpus: Iterable[str], queries: Iterable[str]) -> None:
    """Corpus and queries must not overlap, or a query could neighbour itself."""
    overlap = sorted(set(corpus) & set(queries))
    if overlap:
        raise RetrievalEvalError(
            f"{len(overlap)} name(s) appear in both corpus and queries, e.g. {overlap[:3]}"
        )


def request_subset_713(*, provenance: str | None = None) -> None:
    """The 713 endpoint is deferred: refuse, never substitute.

    Plan §17 keeps it pre-registered but unexecutable until the original filename
    list *and* selection criterion are recovered. No replacement subset may be
    constructed, so this function can only ever raise.
    """
    detail = (
        "the original filename list and selection criterion have not been recovered"
        if not provenance
        else f"recorded provenance is not sufficient: {provenance}"
    )
    raise EndpointDeferred(
        f"{config.SUBSET_713} is deferred (plan §17): {detail}. "
        "No replacement subset will be constructed and no provenance invented."
    )


@dataclass
class RankingFreeze:
    """Gate between ranking and label access (D17 label discipline).

    Ranking receives vectors and ids only; it has no parameter through which a
    label could arrive. Labels become reachable only after :meth:`mark_ranked`.
    """

    stage: str = "P2"
    ranked: bool = False
    frozen_rankings: tuple[tuple[int, ...], ...] | None = field(default=None, repr=False)

    def mark_ranked(self, rankings: Sequence[Sequence[int]] | None = None) -> None:
        self.ranked = True
        if rankings is not None:
            self.frozen_rankings = tuple(tuple(int(i) for i in row) for row in rankings)

    def require_frozen(self) -> None:
        if not self.ranked:
            raise LabelsLocked(
                "labels requested before the ranking was frozen — ranking must complete and "
                "freeze first (D17)"
            )

    def labels_for(self, labels: Mapping[str, int], filename: str) -> int:
        self.require_frozen()
        if filename not in labels:
            raise RetrievalEvalError(f"no label recorded for {filename!r}")
        return int(labels[filename])


def glaucoma_fraction(
    neighbour_ids: Sequence[int],
    corpus_labels: Mapping[int, int],
    *,
    k: int = config.PRIMARY_K,
    label_name: str = LABEL_NAME,
) -> float:
    """Fraction of the top-``k`` *training neighbours* whose recorded label is 1.

    ``label_name`` names the label in messages only (default: the spec's label —
    FairVLMed: "glaucoma"). Only neighbour labels are consulted: there is no
    parameter through which the query's own label could enter, so the fraction
    cannot be contaminated by it.
    """
    if k < 1:
        raise RetrievalEvalError(f"k must be >= 1, got {k}")
    neighbours = list(neighbour_ids)[:k]
    if len(neighbours) < k:
        raise RetrievalEvalError(f"only {len(neighbours)} neighbours for k={k}; never pad a fraction")
    labels = []
    for item_id in neighbours:
        if item_id not in corpus_labels:
            raise RetrievalEvalError(f"neighbour {item_id} has no {label_name} label")
        labels.append(int(corpus_labels[item_id]))
    return sum(labels) / float(k)


def auroc_from_frozen(
    predictions: Mapping[str, float], labels: Mapping[str, int]
) -> float:
    """AUROC over frozen predictions joined to labels **by filename**.

    A positional join would silently pair the wrong label with the wrong image and
    still return a plausible number, so names must match exactly and the join is
    canonicalised by sorting the shared key set.
    """
    missing = sorted(set(labels) - set(predictions))
    extra = sorted(set(predictions) - set(labels))
    if missing or extra:
        raise RetrievalEvalError(
            f"prediction/label key mismatch: {len(missing)} unlabelled predictions "
            f"{missing[:3]}, {len(extra)} extra predictions {extra[:3]}"
        )
    names = sorted(predictions)
    if not names:
        raise RetrievalEvalError("no frozen predictions to score")
    return auroc([float(predictions[n]) for n in names], [int(labels[n]) for n in names])


def confusion_labels(alignment_split: str) -> str:
    """Guard used by tests: only train/test partitions may be requested."""
    return config.guard_split(alignment_split)
