"""S2 — annotation adapter: released JSON/JSONL -> canonical records.

This module is deliberately *dependency-free and data-free*: it parses text, it
does not know where the files live. That is what lets S2's gate run before the
dataset is on disk (only synthetic fixtures are used by the tests).

Three quirks of the released files are handled here, all verified by inspection [V]:

1. ``data/test/vqa/*.jsonl`` is not single-document JSON: ``json.load`` dies with
   ``Extra data``. Files may be one object per line *or* indented across lines, so
   a plain line-wise split is also unsafe. We therefore stream with
   ``JSONDecoder.raw_decode``, which accepts every layout.
2. ``id`` is sometimes an int, sometimes a string. ``re.sub(r'\\D','',x)`` used to
   raise ``TypeError`` on ints; ``normalise_id`` handles both.
3. ``report`` and ``gpt4_summary`` are byte-identical on 100% of records [V]. We
   *assert* that rather than assume it, because a silent divergence would change
   the retrieval target.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from m1 import config
from m1.data.schema import (
    CountSummary,
    ImageRecord,
    PairRecord,
    ReservedSplitError,
    SchemaError,
    VQARecord,
)

_WS = " \t\r\n"
_WS_RUN = re.compile(r"\s+")
_TRAILING_DOTS = re.compile(r"[.\u3002]+$")


# --------------------------------------------------------------------------- #
# Low-level readers
# --------------------------------------------------------------------------- #
def read_concatenated_json(path: str | Path) -> list[Any]:
    """Read a file containing one *or many* JSON documents, in any layout.

    Handles: a JSON array, a single object, JSONL, and pretty-printed records
    concatenated without separators (the released VQA files).
    """
    text = Path(path).read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    out: list[Any] = []
    i, n = 0, len(text)
    while True:
        while i < n and text[i] in _WS:
            i += 1
        if i >= n:
            return out
        try:
            obj, i = decoder.raw_decode(text, i)
        except json.JSONDecodeError as exc:  # pragma: no cover - defensive
            raise SchemaError(f"{path}: undecodable JSON at offset {i}: {exc}") from exc
        out.append(obj)


def _records(path: str | Path) -> list[dict[str, Any]]:
    """Flatten whatever the file contains into a list of dicts."""
    flat: list[dict[str, Any]] = []

    def push(obj: Any) -> None:
        if isinstance(obj, list):
            for item in obj:
                push(item)
        elif isinstance(obj, dict):
            flat.append(obj)
        else:
            raise SchemaError(f"unexpected JSON node of type {type(obj).__name__}")

    for doc in read_concatenated_json(path):
        push(doc)
    return flat


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Public wrapper over the flattening step: one dict per *record*, whatever the layout.

    ``read_concatenated_json`` returns one item per JSON *document*, so a file that
    is a single JSON array yields one document containing four records. Callers
    almost always want records, so the distinction is made explicit here rather
    than left as a trap.
    """
    return _records(path)


def normalise_id(value: Any) -> int:
    """Canonical integer id. Accepts int, float, or any string containing digits."""
    if isinstance(value, bool):
        raise SchemaError(f"id must not be a bool: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != int(value):
            raise SchemaError(f"non-integral id: {value!r}")
        return int(value)
    if isinstance(value, str):
        digits = re.sub(r"\D", "", value)
        if not digits:
            raise SchemaError(f"id has no digits: {value!r}")
        return int(digits)
    raise SchemaError(f"unsupported id type {type(value).__name__}: {value!r}")


def normalise_answer(value: Any) -> str:
    """Lower-case, trim, collapse internal whitespace, drop trailing full stops.

    Deliberately *lexical only*: ``"Cannot tell."`` becomes ``"cannot tell"`` and
    stays non-canonical, never coerced to yes/no (X2). An earlier revision of this
    function stripped whitespace runs instead of collapsing them, which silently
    turned ``"cannot tell"`` into ``"cannottell"`` — caught by the S2 gate.
    """
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ")
    text = _WS_RUN.sub(" ", text).strip()
    text = _TRAILING_DOTS.sub("", text).strip()
    return text.lower()


def _canonical_split(value: Any, *, allow_val: bool) -> str:
    raw = "" if value is None else str(value)
    try:
        split = config.resolve_split(raw) if raw else config.TRAIN
    except config.ConfigError as exc:
        raise SchemaError(str(exc)) from None
    if split in config.RESERVED_SPLITS and not allow_val:
        raise ReservedSplitError(
            f"record declares the reserved split {split!r} (D03); "
            "pass allow_val=True only from an explicit, audited caller"
        )
    return split


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text.strip() else None


def _as_int_label(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    try:
        label = int(value)
    except (TypeError, ValueError):
        raise SchemaError(f"{field_name} is not integral: {value!r}") from None
    if label not in (0, 1):
        raise SchemaError(f"{field_name} must be 0/1, got {label!r}")
    return label


# --------------------------------------------------------------------------- #
# Public loaders
# --------------------------------------------------------------------------- #
def load_images(
    path: str | Path,
    *,
    allow_val: bool = False,
    strict_pairs: bool = True,
) -> list[ImageRecord]:
    """Load an image-level annotation file into canonical records.

    ``strict_pairs`` enforces ``report == gpt4_summary`` when both are present.
    """
    records: list[ImageRecord] = []
    seen: dict[int, str | None] = {}

    for raw in _records(path):
        for key in ("id", "image_id", "img_id"):
            if key in raw:
                break
        else:
            raise SchemaError(f"{path}: record without an id field: {sorted(raw)[:6]}")

        item_id = normalise_id(raw[key])
        if item_id in seen:
            raise SchemaError(f"{path}: duplicate id {item_id}")
        seen[item_id] = None

        report = _opt_str(raw.get("report"))
        summary = _opt_str(raw.get("gpt4_summary"))
        if strict_pairs and report is not None and summary is not None and report != summary:
            raise SchemaError(
                f"{path}: id {item_id} has report != gpt4_summary; the retrieval "
                "target is ambiguous, refusing to guess"
            )

        records.append(
            ImageRecord(
                item_id=item_id,
                raw_id=raw[key],
                split=_canonical_split(raw.get("use", raw.get("split")), allow_val=allow_val),
                glaucoma=_as_int_label(raw.get("glaucoma"), "glaucoma"),
                report=report,
                gpt4_summary=summary,
                race=_opt_str(raw.get("race")),
                gender=_opt_str(raw.get("gender")),
                ethnicity=_opt_str(raw.get("ethnicity")),
                language=_opt_str(raw.get("language")),
                source_file=str(path),
            )
        )
    return records


def load_vqa(path: str | Path) -> list[VQARecord]:
    """Load VQA annotations. Used for reconciliation only until M2."""
    out: list[VQARecord] = []
    for raw in _records(path):
        for key in ("id", "image_id", "img_id"):
            if key in raw:
                break
        else:
            raise SchemaError(f"{path}: VQA record without an id field")
        question = raw.get("question") or raw.get("conversations")
        if question is None:
            raise SchemaError(f"{path}: VQA record {raw.get(key)!r} has no question")
        answer = raw.get("answer", raw.get("gpt4_summary", ""))
        out.append(
            VQARecord(
                item_id=normalise_id(raw[key]),
                question=str(question),
                answer_raw=str(answer),
                answer_norm=normalise_answer(answer),
            )
        )
    return out


def load_pairs(path: str | Path) -> list[PairRecord]:
    """Load alignment/preference records; M1 counts them only."""
    out: list[PairRecord] = []
    for raw in _records(path):
        if "id" not in raw:
            raise SchemaError(f"{path}: pair record without an id")
        pos = raw.get("positive", raw.get("chosen", []))
        neg = raw.get("negative", raw.get("rejected", []))
        out.append(
            PairRecord(
                item_id=normalise_id(raw["id"]),
                positive_ids=tuple(normalise_id(x) for x in _as_seq(pos)),
                negative_ids=tuple(normalise_id(x) for x in _as_seq(neg)),
                extra={k: v for k, v in raw.items() if k not in {"id", "positive", "negative"}},
            )
        )
    return out


def _as_seq(value: Any) -> Sequence[Any]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return value
    return (value,)


# --------------------------------------------------------------------------- #
# Reconciliation
# --------------------------------------------------------------------------- #
def summarise(
    images: Iterable[ImageRecord],
    vqa: Iterable[VQARecord] = (),
    pairs: Iterable[PairRecord] = (),
) -> CountSummary:
    """Count everything the S2 gate compares against the paper's tables."""
    by_split: dict[str, int] = {}
    n = labelled = rep = summ = 0
    for rec in images:
        n += 1
        by_split[rec.split] = by_split.get(rec.split, 0) + 1
        labelled += int(rec.has_label)
        rep += int(rec.report is not None)
        summ += int(rec.gpt4_summary is not None)

    vqa_items = vqa_yes = vqa_no = noncanon = 0
    vqa_ids: set[int] = set()
    for item in vqa:
        vqa_items += 1
        vqa_ids.add(item.item_id)
        if item.answer_norm == "yes":
            vqa_yes += 1
        elif item.answer_norm == "no":
            vqa_no += 1
        else:
            noncanon += 1

    pair_list = list(pairs)
    return CountSummary(
        images=n,
        labelled=labelled,
        with_report=rep,
        with_summary=summ,
        vqa_items=vqa_items,
        vqa_images=len(vqa_ids),
        vqa_yes=vqa_yes,
        vqa_no=vqa_no,
        vqa_noncanonical=noncanon,
        pairs=len(pair_list),
        pair_images=len({p.item_id for p in pair_list}),
        by_split=by_split,
    )


def check_disjoint(left: Iterable[ImageRecord], right: Iterable[ImageRecord], *, label: str = "") -> None:
    """Assert two id sets do not overlap. Used for corpus/test separation (G-SPLIT)."""
    a = {r.item_id for r in left}
    b = {r.item_id for r in right}
    overlap = a & b
    if overlap:
        sample = sorted(overlap)[:5]
        raise SchemaError(f"split overlap{' (' + label + ')' if label else ''}: {len(overlap)} ids, e.g. {sample}")


def enumerate_answers(vqa: Iterable[VQARecord]) -> dict[str, int]:
    """Histogram of normalised answers — the artefact M2 needs, never a coercion."""
    hist: dict[str, int] = {}
    for item in vqa:
        hist[item.answer_norm] = hist.get(item.answer_norm, 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: (-kv[1], kv[0])))
