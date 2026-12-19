"""Canonical record types for M1/S2, and the errors the adapter is allowed to raise.

Design notes
------------
* ``item_id`` is an ``int`` in the canonical record because the released JSONs mix
  ints and strings in the same field [V]. The untouched original value is kept in
  ``raw_id`` so nothing is lost and S1 can still join on it.
* Optional fields default to ``None``, never to ``""``: "absent" and "empty" are
  different facts and K07's subgroup rules depend on the distinction.
* ``ImageRecord.split`` is always canonical (``training`` / ``validation`` /
  ``test``) so downstream code never branches on spelling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class M1Error(Exception):
    """Base class for every error M1 raises on purpose."""


class SchemaError(M1Error):
    """A record violates the ingest contract."""


class ReservedSplitError(M1Error):
    """A caller tried to touch the reserved split (D03/K11)."""


class DataUnavailable(M1Error):
    """A domain/split that M1 refuses to serve (D25) — never a silent fallback."""


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """One image of the FairVLMed release, as far as M1 cares."""

    item_id: int
    raw_id: Any
    split: str
    glaucoma: int | None = None
    report: str | None = None
    gpt4_summary: str | None = None
    race: str | None = None
    gender: str | None = None
    ethnicity: str | None = None
    language: str | None = None
    source_file: str | None = None

    @property
    def has_label(self) -> bool:
        return self.glaucoma in (0, 1)

    @property
    def paired_text(self) -> str | None:
        """The text M1 uses as the retrieval *target* for this image.

        The paper's task is image -> report, so the report is the target. The
        GPT-4 summary is retained because the released files use it as the
        ``report``-equivalent for some domains; S1 decides which one is the
        target and records the decision.
        """
        return self.gpt4_summary if self.gpt4_summary is not None else self.report


@dataclass(frozen=True, slots=True)
class VQARecord:
    item_id: int
    question: str
    answer_raw: str
    answer_norm: str
    split: str = "test"

    @property
    def is_canonical(self) -> bool:
        return self.answer_norm in {"yes", "no"}


@dataclass(frozen=True, slots=True)
class PairRecord:
    """One preference-learning alignment record (RAG-PT). M1 only counts these."""

    item_id: int
    positive_ids: tuple[int, ...] = ()
    negative_ids: tuple[int, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CountSummary:
    """Reconciliation payload printed by S2 and compared against EXPECTED_COUNTS."""

    images: int = 0
    labelled: int = 0
    with_report: int = 0
    with_summary: int = 0
    vqa_items: int = 0
    vqa_images: int = 0
    vqa_yes: int = 0
    vqa_no: int = 0
    vqa_noncanonical: int = 0
    pairs: int = 0
    pair_images: int = 0
    by_split: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, int | dict[str, int]]:
        out: dict[str, int | dict[str, int]] = {
            "images": self.images,
            "labelled": self.labelled,
            "with_report": self.with_report,
            "with_summary": self.with_summary,
            "vqa_items": self.vqa_items,
            "vqa_images": self.vqa_images,
            "vqa_yes": self.vqa_yes,
            "vqa_no": self.vqa_no,
            "vqa_noncanonical": self.vqa_noncanonical,
            "pairs": self.pairs,
            "pair_images": self.pair_images,
        }
        out["by_split"] = dict(sorted(self.by_split.items()))
        return out
