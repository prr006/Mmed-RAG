"""Read-only ExplorerService: records, rankings, labels, images, evaluation.

Design rules this module exists to enforce:

* **Nothing loads at import or construction time.** Every artifact is read
  lazily, behind a lock, on first use — a cold start is a settings read.
* **Never recompute retrieval.** Rankings come only from the frozen
  ``rankings.jsonl``; embeddings are never scored, no vectors are loaded.
* **Never modify frozen results.** Every path here is opened for reading;
  no method in this class writes to a run directory or the dataset.
* **Verified mapping.** ``rankings.jsonl`` uses corpus/test *ids*; records
  map ids → files by position in ``records.json`` (row order is the
  authoritative embedding order). The join is validated against the labels
  and, when possible, recomputed against the frozen AUROC before any number
  is shown — a wrong join fails loudly instead of serving plausible rows.
* **Path-restricted file access.** Record paths must resolve inside the
  configured dataset root; anything else refuses to load.
"""

from __future__ import annotations

import functools
import json
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from app import npz_image
from app import png as pngmod
from app.settings import Settings, load_settings
from m1.dataset import (
    FAIRVLMED,
    REGISTRY,
    DatasetAdapter,
    build_adapter,
    describe_binding,
)
from m1.dataset.images import ImageProviderError
from m1.eval.tasks import TaskRegistryError, declared_task_contracts

# ---------------------------------------------------------------------------
# Spec-backed aliases (Phase 2 Stage 3). The single home for dataset facts
# is the dataset spec in ``m1.dataset``; the names below are references, not
# literals, so the decode contract stays byte-identical while the facts have
# one owner. Code-table verification provenance lives in
# ``FAIRVLMED.metadata.codebook_source`` (FairCLIP README, CVPR 2024).
# ---------------------------------------------------------------------------

#: The one image member of a FairVLMed NPZ (documented layout).
IMAGE_MEMBER = FAIRVLMED.image.member

#: Demographic members shown only on explicit request (sensitive fields).
#: Keys are the stable API/JSON names (kept for compatibility); values in
#: :data:`META_MEMBER_ALIASES` map them to the NPZ member names to try, in
#: order. The real Harvard-FairVLMed layout stores the marital field as
#: ``maritalstatus`` (no underscore); the demo fixture writes
#: ``marital_status`` — both are supported.
META_MEMBERS: tuple[str, ...] = tuple(
    field.name for field in FAIRVLMED.metadata.fields
)

META_MEMBER_ALIASES: dict[str, tuple[str, ...]] = FAIRVLMED.metadata.aliases()

#: Category-code translation, verified against the dataset maintainers'
#: authoritative data dictionary — see ``FAIRVLMED.metadata.codebook_source``.
#: Codes NOT listed here are NEVER guessed: they are preserved as raw
#: integers and shown verbatim.
FAIRVLMED_CODES: dict[str, dict[int, str]] = FAIRVLMED.metadata.codebooks()

#: Plausible human age bounds used to VALIDATE age values (text or numeric)
#: before display. Out-of-range or non-numeric values become explicit error
#: entries quoting the recorded value — never silently coerced, never
#: dropped. The dataset's own age distribution (60.9 ± 16.2 years, FairCLIP
#: paper) sits well inside this window.
AGE_MIN, AGE_MAX = FAIRVLMED.metadata.age_min, FAIRVLMED.metadata.age_max


def _validate_age(
    value: str | int | float,
    age_min: int | None = AGE_MIN,
    age_max: int | None = AGE_MAX,
) -> int | dict[str, str]:
    """Validate one recorded age; return an int or an explicit error entry.

    Text ages from the real dataset (``"62"``) are accepted only when they
    are integer-like and inside ``[AGE_MIN, AGE_MAX]``. Anything else —
    non-numeric text, fractional numbers, implausible ranges — becomes
    ``{"error": ...}`` quoting the recorded value: validated, not blindly
    coerced, and never confused with a *missing* field. A dataset that
    declares no age bounds (``None`` = not applicable, WP-α2) quotes the
    recorded value the same way rather than inventing a range.
    """
    if age_min is None or age_max is None:
        return {
            "error": f"age {value!r} quoted here — dataset declares no age "
            "bounds (not applicable)"
        }
    if isinstance(value, str):
        text = value.strip()
        if not re.fullmatch(r"\d{1,3}(?:\.0+)?", text):
            return {
                "error": f"age {value!r} is not a number — recorded value "
                         "quoted here, not coerced"
            }
        number = int(float(text))
    elif isinstance(value, float):
        if not value.is_integer():
            return {
                "error": f"age {value!r} is not an integer — recorded value "
                         "quoted here, not coerced"
            }
        number = int(value)
    else:
        number = int(value)
    if not (age_min <= number <= age_max):
        return {
            "error": f"age {number} is outside the plausible range "
                     f"{age_min}–{age_max} — recorded value quoted here"
        }
    return number


def _decode_categorical(
    key: str,
    value: str | int | float,
    codebooks: dict[str, dict[int, str]] | None = None,
) -> str | int | dict[str, str] | None:
    """Decode one demographic category field.

    * text values (the demo fixture stores words) pass through unchanged;
    * integer codes are translated ONLY when the code's meaning is verified
      in :data:`FAIRVLMED_CODES` — codes without documented meanings are
      preserved as raw integers so nothing is ever invented;
    * empty text means "not recorded" (``None``).
    """
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, float):
        if not value.is_integer():
            return {
                "error": f"{key} value {value!r} is not an integer category code"
            }
        value = int(value)
    code = int(value)
    return (codebooks or FAIRVLMED_CODES).get(key, {}).get(code, code)


def decode_record_metadata(path: str | Path, spec=FAIRVLMED) -> dict[str, Any]:
    """Decode the demographic members of one record NPZ, spec-driven (WP8).

    ``spec`` defaults to FairVLMed (the historical behaviour); the service
    passes its registered dataset's spec so members, aliases, codebooks
    and age bounds all come from the one owner. Returns the stable
    field-name mapping the API exposes (only on explicit ``meta=1``
    requests):

    * decoded value (``str``/``int``) when present and valid,
    * ``None`` when the member is absent from this record — shown as
      "not recorded",
    * ``{"error": "<reason>"}`` when the member exists but cannot be
      decoded or validated — deliberately distinct from ``None`` so the
      interface can tell missing data apart from a decode failure.

    Member lookup follows :data:`META_MEMBER_ALIASES` (real dataset name
    first, fixture alias second).
    """
    aliases = spec.metadata.aliases()
    codebooks = spec.metadata.codebooks()
    result: dict[str, Any] = {}
    for field in spec.metadata.fields:
        key = field.name
        result[key] = None
        for member in aliases[key]:
            try:
                raw_value = npz_image.read_scalar_member(path, member)
            except npz_image.MemberMissing:
                continue  # try the next alias for this field
            except npz_image.ImageReadError as exc:
                result[key] = {"error": str(exc)}  # present but unreadable
                break
            if isinstance(raw_value, str) and not raw_value.strip():
                result[key] = None  # present but empty → not recorded
                break
            if key == "age":
                result[key] = _validate_age(
                    raw_value, spec.metadata.age_min, spec.metadata.age_max
                )
            else:
                result[key] = _decode_categorical(key, raw_value, codebooks)
            break
    return result


#: Caps so a hostile or broken file cannot become a denial of service.
MAX_RECORDS_BYTES = 64 * 1024 * 1024
MAX_RANKING_LINES = 100_000
MAX_REPORT_BYTES = 1_048_576
MAX_JSON_BYTES = 32 * 1024 * 1024

SPLIT_ALIASES: Mapping[str, str] = {
    "training": "train", "train": "train",
    "validation": "validation", "valid": "validation", "val": "validation",
    "test": "test",
}
SPLIT_LABELS: Mapping[str, str] = {
    "train": "Training", "validation": "Validation", "test": "Test",
}


class ExplorerError(RuntimeError):
    """Base class for explorer failures (mapped to HTTP in ``routes.py``)."""


class ExplorerUnavailable(ExplorerError):
    """Configuration or artifact problem — HTTP 503 (try later / fix setup)."""


class ExplorerNotFound(ExplorerError):
    """Unknown row/query — HTTP 404."""


class ExplorerInvalid(ExplorerError):
    """Bad request parameter — HTTP 400."""


@dataclass(frozen=True, slots=True)
class Record:
    """One dataset row: position in ``records.json`` *is* the embedding row."""

    row: int
    filename: str
    split: str          # canonical: train | validation | test
    split_raw: str      # as written in records.json (display)
    path: Path          # absolute, validated inside the dataset root


def _read_json(path: Path, *, what: str) -> Any:
    if not path.is_file():
        raise ExplorerUnavailable(f"{what} not found: {path}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ExplorerUnavailable(f"{what} unreadable ({exc}): {path}") from None
    if size > MAX_JSON_BYTES:
        raise ExplorerUnavailable(f"{what} is {size} bytes (over cap): {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ExplorerUnavailable(f"{what} unreadable ({exc}): {path}") from None
    except json.JSONDecodeError as exc:
        raise ExplorerUnavailable(f"{what} is not valid JSON ({exc}): {path}") from None


def _finite_float(value: Any, *, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ExplorerUnavailable(f"{what}: expected a number, got {value!r}") from None
    if not math.isfinite(number):
        raise ExplorerUnavailable(f"{what}: non-finite number {value!r}")
    return number


class ExplorerService:
    """Lazy, thread-safe, read-only access to the frozen experiment assets."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        adapter: DatasetAdapter | None = None,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        # Dataset abstraction (Phase 2 Stage 3): the adapter carries the
        # spec; by default it is built for settings.dataset_id with this
        # application's decode seams injected (D21 — m1 never imports app).
        # Construction loads no artifacts — the lazy rule still holds.
        # WP8: the metadata decoder is bound to the *registered* spec (not
        # the module-level FairVLMed constants) so a future dataset's
        # members/codebooks drive decoding; FairVLMed values are identical.
        if adapter is None:
            registered_spec = REGISTRY.get(self.settings.dataset_id)
            adapter = build_adapter(
                self.settings.dataset_id,
                read_image=npz_image.read_image_member,
                decode_metadata=(
                    lambda path: decode_record_metadata(path, registered_spec)
                ),
            )
        self.adapter = adapter
        self.spec = adapter.spec
        self._provider = None
        self._descriptor: dict[str, Any] | None = None
        # Reentrant: an _ensure_* loader may call another (labels → records)
        # while holding the same lock on this thread.
        self._lock = threading.RLock()
        self._records: list[Record] | None = None
        self._by_split: dict[str, list[int]] | None = None
        self._rankings: dict[int, tuple[tuple[int, float, str], ...]] | None = None
        self._corpus_labels: dict[str, int] | None = None
        self._test_labels: dict[str, int] | None = None
        self._summary: dict[str, Any] | None = None
        self._summary_present = False
        self._provenance: dict[str, Any] | None = None
        self._report_md: str | None = None
        self._labels_attempted = False

    # ------------------------------------------------------------------ paths
    @property
    def files(self) -> dict[str, str]:
        return self.settings.explorer_files()

    def _run_dir(self) -> Path:
        return Path(self.files["p2_run_dir"])

    def _dataset_root(self) -> Path:
        return Path(self.files["dataset_root"])

    # --------------------------------------------------------------- records
    def _ensure_records(self) -> list[Record]:
        if self._records is not None:
            return self._records
        with self._lock:
            if self._records is not None:
                return self._records
            records = self._load_records()
            self._records = records
            by_split: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
            for rec in records:
                by_split[rec.split].append(rec.row)
            self._by_split = by_split
        return records

    def _load_records(self) -> list[Record]:
        path = Path(self.files["records_path"])
        if not path.is_file():
            raise ExplorerUnavailable(
                f"records file not found: {path} "
                "(set M1_APP_RECORDS or place records.json there)"
            )
        if path.stat().st_size > MAX_RECORDS_BYTES:
            raise ExplorerUnavailable(f"records file too large: {path}")
        data = _read_json(path, what="records.json")
        if isinstance(data, dict):
            data = data.get("records")
        if not isinstance(data, list) or not data:
            raise ExplorerUnavailable(
                f"records.json must be a non-empty list of entries, got "
                f"{type(data).__name__}"
            )
        root = self._dataset_root().resolve()
        records: list[Record] = []
        seen: set[str] = set()
        for index, entry in enumerate(data):
            if not isinstance(entry, dict):
                raise ExplorerUnavailable(
                    f"records.json[{index}] is {type(entry).__name__}, expected an object"
                )
            filename = entry.get("filename")
            raw_split = entry.get("split")
            raw_path = entry.get("path")
            if not isinstance(filename, str) or not filename:
                raise ExplorerUnavailable(f"records.json[{index}]: missing filename")
            if filename in seen:
                raise ExplorerUnavailable(f"records.json: duplicate filename {filename!r}")
            seen.add(filename)
            if not isinstance(raw_split, str) or raw_split.lower() not in SPLIT_ALIASES:
                raise ExplorerUnavailable(
                    f"records.json[{index}] ({filename}): unknown split {raw_split!r}"
                )
            if not isinstance(raw_path, str) or not raw_path:
                raise ExplorerUnavailable(f"records.json[{index}] ({filename}): missing path")
            split = SPLIT_ALIASES[raw_split.lower()]
            candidate = Path(raw_path)
            resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
            try:
                resolved.relative_to(root)
            except ValueError:
                raise ExplorerUnavailable(
                    f"records.json[{index}] ({filename}): path {raw_path!r} resolves "
                    f"outside the dataset root {root} — refusing"
                ) from None
            records.append(
                Record(row=index, filename=filename, split=split,
                       split_raw=raw_split, path=resolved)
            )
        # Cross-check against the embeddings header when both exist: a row
        # count mismatch means every id mapping is suspect.
        shape = self._probe_embeddings_shape()
        if shape is not None and shape and shape[0] != len(records):
            raise ExplorerUnavailable(
                f"embeddings declare {shape[0]} rows but records.json has "
                f"{len(records)} — refusing to serve an unverified id mapping"
            )
        return records

    def record(self, row: int) -> Record:
        records = self._ensure_records()
        if row < 0 or row >= len(records):
            raise ExplorerNotFound(f"no record for row {row} (0..{len(records) - 1})")
        return records[row]

    def split_rows(self, split: str) -> list[int]:
        self._ensure_records()
        assert self._by_split is not None
        if split not in self._by_split:
            raise ExplorerInvalid(f"unknown split {split!r} (train|validation|test)")
        return self._by_split[split]

    # ------------------------------------------------------------ embeddings
    @functools.lru_cache(maxsize=4)
    def _probe_embeddings_shape(self) -> tuple[int, ...] | None:
        """Header-only read of the embeddings .npy (never the payload)."""
        raw_path = self.files["embeddings_path"]
        if not raw_path:
            return None
        path = Path(raw_path)
        if not path.is_file():
            return None
        try:
            with open(path, "rb") as handle:
                head = handle.read(65536)
            from m1.data.npz import NpzError, declared_header_len, parse_npy_header
            _, _, prefix_len, header_len = declared_header_len(head)
            if prefix_len + header_len > len(head):
                with open(path, "rb") as handle:
                    head = handle.read(prefix_len + header_len)
            return parse_npy_header(head).shape
        except Exception:  # noqa: BLE001 — a bad header is reported as "absent"
            return None

    # -------------------------------------------------------------- rankings
    def _ensure_rankings(self) -> dict[int, tuple[tuple[int, float, str], ...]]:
        if self._rankings is not None:
            return self._rankings
        with self._lock:
            if self._rankings is not None:
                return self._rankings
            rankings = self._load_rankings()
            self._rankings = rankings
        return rankings

    def _load_rankings(self) -> dict[int, tuple[tuple[int, float, str], ...]]:
        path = self._run_dir() / self.spec.artifact_hints.rankings
        if not path.is_file():
            raise ExplorerUnavailable(
                f"rankings.jsonl not found: {path} (set M1_APP_P2_RUN)"
            )
        self._ensure_records()
        test_rows = set(self.split_rows("test"))
        train_rows = set(self.split_rows("train"))
        # One line per (query, neighbour) pair; queries may be grouped or
        # interleaved, so preserve file order per query key.
        out: dict[int, list[tuple[int, float, str]]] = {}
        seen_pairs: set[tuple[int, int]] = set()
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for lineno, line in enumerate(handle, start=1):
                    if lineno > MAX_RANKING_LINES:
                        raise ExplorerUnavailable(
                            f"rankings.jsonl has more than {MAX_RANKING_LINES} lines"
                        )
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ExplorerUnavailable(
                            f"rankings.jsonl:{lineno}: invalid JSON ({exc})"
                        ) from None
                    if not isinstance(row, dict):
                        raise ExplorerUnavailable(
                            f"rankings.jsonl:{lineno}: expected an object"
                        )
                    q, r, score = row.get("q"), row.get("r"), row.get("score")
                    if not isinstance(q, int) or isinstance(q, bool):
                        raise ExplorerUnavailable(
                            f"rankings.jsonl:{lineno}: q must be an integer id, got {q!r}"
                        )
                    if not isinstance(r, int) or isinstance(r, bool):
                        raise ExplorerUnavailable(
                            f"rankings.jsonl:{lineno}: r must be an integer id, got {r!r}"
                        )
                    if q not in test_rows:
                        raise ExplorerUnavailable(
                            f"rankings.jsonl:{lineno}: query id {q} is not a held-out "
                            "test row — the rankings do not match this records.json"
                        )
                    if r not in train_rows:
                        raise ExplorerUnavailable(
                            f"rankings.jsonl:{lineno}: neighbour id {r} is not a "
                            "training row — the rankings do not match this records.json"
                        )
                    if (q, r) in seen_pairs:
                        raise ExplorerUnavailable(
                            f"rankings.jsonl:{lineno}: duplicate pair q={q} r={r}"
                        )
                    seen_pairs.add((q, r))
                    score_str = score if isinstance(score, str) else repr(score)
                    score_f = _finite_float(score, what=f"rankings.jsonl:{lineno} score")
                    out.setdefault(q, []).append((r, score_f, score_str))
        except OSError as exc:
            raise ExplorerUnavailable(f"rankings.jsonl unreadable ({exc}): {path}") from None
        if not out:
            raise ExplorerUnavailable(f"rankings.jsonl is empty: {path}")
        ordered: dict[int, tuple[tuple[int, float, str], ...]] = {}
        for q, entries in out.items():
            scores = [entry[1] for entry in entries]
            if any(scores[i] < scores[i + 1] for i in range(len(scores) - 1)):
                raise ExplorerUnavailable(
                    f"rankings.jsonl: query {q} scores are not in descending order — "
                    "the frozen ranking file is inconsistent"
                )
            ordered[q] = tuple(entries)
        return ordered

    def ranked_query_rows(self) -> set[int]:
        return set(self._ensure_rankings().keys())

    # ---------------------------------------------------------------- labels
    def _load_label_file(self, path: Path, *, what: str) -> dict[str, int] | None:
        if not path.is_file():
            return None
        data = _read_json(path, what=what)
        if not isinstance(data, dict) or not data:
            raise ExplorerUnavailable(f"{what} must be a non-empty object: {path}")
        out: dict[str, int] = {}
        for key, value in data.items():
            if not isinstance(key, str):
                raise ExplorerUnavailable(f"{what}: non-string key {key!r}")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) not in (0, 1):
                raise ExplorerUnavailable(
                    f"{what}: label for {key!r} must be 0 or 1, got {value!r}"
                )
            out[key] = int(value)
        return out

    def _ensure_labels(self) -> tuple[dict[str, int] | None, dict[str, int] | None]:
        if self._corpus_labels is not None or self._labels_attempted:
            return self._corpus_labels, self._test_labels
        with self._lock:
            if self._labels_attempted:
                return self._corpus_labels, self._test_labels
            run = self._run_dir()
            test_name = self.spec.artifact_hints.test_labels
            corpus = self._load_label_file(run / "corpus_labels.json", what="corpus_labels.json")
            test = self._load_label_file(run / test_name, what=test_name)
            records = self._ensure_records()
            known = {rec.filename for rec in records}
            for name, mapping in (("corpus_labels.json", corpus), (test_name, test)):
                if mapping is None:
                    continue
                unknown = sorted(set(mapping) - known)
                if unknown:
                    raise ExplorerUnavailable(
                        f"{name}: {len(unknown)} filename(s) not in records.json "
                        f"(e.g. {unknown[:3]}) — labels and records do not match"
                    )
            self._corpus_labels, self._test_labels = corpus, test
            self._labels_attempted = True
        return self._corpus_labels, self._test_labels

    # ------------------------------------------------------- summary/prov/report
    def _ensure_summary(self) -> dict[str, Any] | None:
        if self._summary_present:
            return self._summary
        with self._lock:
            if self._summary_present:
                return self._summary
            path = self._run_dir() / self.spec.artifact_hints.summary
            if path.is_file():
                data = _read_json(path, what="P2 summary.json")
                if not isinstance(data, dict):
                    raise ExplorerUnavailable(f"P2 summary.json must be an object: {path}")
                if "auroc" in data:
                    _finite_float(data["auroc"], what="summary.auroc")
                self._summary = data
            self._summary_present = True
        return self._summary

    def _ensure_provenance(self) -> dict[str, Any] | None:
        if self._provenance is not None:
            return self._provenance
        with self._lock:
            if self._provenance is not None:
                return self._provenance
            raw = self.files["p2_provenance"]
            path = Path(raw) if raw else None
            if path is not None and path.is_file():
                data = _read_json(path, what="P2 provenance")
                if not isinstance(data, dict):
                    raise ExplorerUnavailable(f"P2 provenance must be an object: {path}")
                self._provenance = data
        return self._provenance

    def _ensure_report(self) -> str | None:
        if self._report_md is not None:
            return self._report_md
        with self._lock:
            if self._report_md is not None:
                return self._report_md
            path = self._run_dir() / "report.md"
            if path.is_file():
                if path.stat().st_size > MAX_REPORT_BYTES:
                    raise ExplorerUnavailable(f"report.md over {MAX_REPORT_BYTES} bytes: {path}")
                try:
                    self._report_md = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    raise ExplorerUnavailable(f"report.md unreadable ({exc}): {path}") from None
        return self._report_md

    # ------------------------------------------------------------ validation
    def _consistency_check(
        self,
        summary: Mapping[str, Any],
        corpus_labels: Mapping[str, int],
        test_labels: Mapping[str, int],
        rankings: Mapping[int, Sequence[tuple[int, float, str]]],
    ) -> dict[str, Any]:
        """Recompute the frozen AUROC from rankings + labels; must match."""
        from m1 import config
        from m1.eval.metrics import auroc
        from m1.eval.retrieval import glaucoma_fraction

        records = self._ensure_records()
        filename_by_row = {rec.row: rec.filename for rec in records}
        ranked_rows = sorted(rankings)
        label_rows = sorted(
            (rec.row for rec in records if rec.filename in test_labels),
        )
        if ranked_rows != label_rows:
            raise ExplorerUnavailable(
                f"ranked queries ({len(ranked_rows)}) and test_labels.json "
                f"({len(label_rows)}) cover different query sets — refusing to "
                "present a metric over an unverified join"
            )
        corpus_int = {
            rec.row: corpus_labels[rec.filename]
            for rec in records
            if rec.filename in corpus_labels
        }
        fractions: list[float] = []
        labels: list[int] = []
        for row in ranked_rows:
            ids = [entry[0] for entry in rankings[row]]
            fractions.append(
                glaucoma_fraction(ids, corpus_int, k=config.PRIMARY_K)
            )
            labels.append(int(test_labels[filename_by_row[row]]))
        recomputed = auroc(fractions, labels)
        reported = _finite_float(summary.get("auroc"), what="summary.auroc")
        diff = abs(recomputed - reported)
        if diff > 1e-12:
            raise ExplorerUnavailable(
                f"metric consistency check failed: summary.json reports AUROC "
                f"{reported!r} but recomputing from rankings.jsonl + labels gives "
                f"{recomputed!r} (abs diff {diff:g}) — refusing to display either"
            )
        return {
            "performed": True,
            "ok": True,
            "recomputed_auroc": recomputed,
            "reported_auroc": reported,
            "abs_diff": diff,
            "k": config.PRIMARY_K,
            "method": (
                "AUROC recomputed from rankings.jsonl top-k label transfer "
                "(glaucoma_fraction) joined to test_labels.json by filename; "
                "must equal summary.json"
            ),
        }

    # -------------------------------------------------------------- queries
    def list_queries(
        self, *, search: str = "", offset: int = 0, limit: int = 50
    ) -> dict[str, Any]:
        if offset < 0:
            raise ExplorerInvalid(f"offset must be >= 0, got {offset}")
        if limit < 1 or limit > 200:
            raise ExplorerInvalid(f"limit must be 1..200, got {limit}")
        records = self._ensure_records()
        ranked = self.ranked_query_rows()
        needle = search.strip().casefold()
        matched = [
            records[row] for row in self.split_rows("test")
            if not needle or needle in records[row].filename.casefold()
        ]
        window = matched[offset:offset + limit]
        return {
            "total": len(matched),
            "offset": offset,
            "limit": limit,
            "items": [
                {
                    "row": rec.row,
                    "filename": rec.filename,
                    "split": rec.split_raw,
                    "ranked": rec.row in ranked,
                    "thumb_url": f"/api/images/{rec.row}?size=thumb",
                }
                for rec in window
            ],
        }

    def query_detail(self, row: int, *, meta: bool = False) -> dict[str, Any]:
        rec = self.record(row)
        if rec.split != "test":
            raise ExplorerNotFound(
                f"row {row} is a {SPLIT_LABELS.get(rec.split, rec.split)} record — "
                "the explorer selects held-out test queries only"
            )
        detail: dict[str, Any] = {
            "row": rec.row,
            "filename": rec.filename,
            "split": rec.split_raw,
            "image_url": f"/api/images/{rec.row}?size=full",
            "thumb_url": f"/api/images/{rec.row}?size=thumb",
            "ranked": rec.row in self.ranked_query_rows(),
        }
        if meta:
            detail["metadata"] = self._metadata_for(rec)
            label = self._label_for(rec)
            if label is not None:
                detail["glaucoma_label"] = label          # legacy key (unchanged)
                detail["label"] = self._generic_label(label)  # WP8 generic companion
        return detail

    def record_detail(self, row: int, *, meta: bool = False) -> dict[str, Any]:
        """Detail for ANY row (training neighbour, validation, or query).

        Demographics are returned only when ``meta=True`` — the default view
        exposes filename/split/image only.
        """
        rec = self.record(row)
        detail: dict[str, Any] = {
            "row": rec.row,
            "filename": rec.filename,
            "split": rec.split_raw,
            "image_url": f"/api/images/{rec.row}?size=full",
            "thumb_url": f"/api/images/{rec.row}?size=thumb",
            "is_test_query": rec.split == "test",
        }
        if meta:
            detail["metadata"] = self._metadata_for(rec)
            label = self._label_for(rec)
            if label is not None:
                detail["glaucoma_label"] = label          # legacy key (unchanged)
                detail["label"] = self._generic_label(label)  # WP8 generic companion
        return detail

    def ranking(self, row: int, *, k: int = 5, meta: bool = False) -> dict[str, Any]:
        k_max = self.spec.retrieval.k_store
        if k < 1 or k > k_max:
            raise ExplorerInvalid(f"k must be 1..{k_max}, got {k}")
        query = self.query_detail(row)          # validates: test row, known row
        rankings = self._ensure_rankings()
        entries = rankings.get(row)
        if entries is None:
            raise ExplorerNotFound(
                f"no recorded ranking for test query {row} — the frozen run has "
                "no ranking for this id"
            )
        records = self._ensure_records()
        corpus_labels, _ = self._ensure_labels()
        neighbors: list[dict[str, Any]] = []
        for rank, (rid, score, score_str) in enumerate(entries[:k], start=1):
            nrec = records[rid]
            item: dict[str, Any] = {
                "rank": rank,
                "id": rid,
                "score": score,
                "score_text": score_str,
                "filename": nrec.filename,
                "split": nrec.split_raw,
                "thumb_url": f"/api/images/{rid}?size=thumb",
                "image_url": f"/api/images/{rid}?size=full",
            }
            if corpus_labels is not None:
                label = corpus_labels.get(nrec.filename)
                if label is not None:
                    item["glaucoma_label"] = label          # legacy key (unchanged)
                    item["label"] = self._generic_label(label)
            if meta:
                item["metadata"] = self._metadata_for(nrec)
            neighbors.append(item)
        return {
            "query": query,
            "k": k,
            "stored": len(entries),
            "neighbors": neighbors,
            "corpus": (
                "training split ("
                f"{self.spec.eval.expected_counts['train_images']:,} "
                "rows on the full dataset)"
            ),
        }

    # --------------------------------------------------------------- images
    def _image_provider(self):
        """WP4 provider for this adapter, built once (WP8 runtime wiring).

        Adapters implementing ``image_provider()`` (FairVLMed today) are
        served through the dataset-independent contract; other adapters
        fall back to ``read_image`` — same payload either way.
        """
        if self._provider is None:
            factory = getattr(self.adapter, "image_provider", None)
            self._provider = factory() if callable(factory) else False
        return self._provider or None

    @functools.lru_cache(maxsize=512)
    def _png_for(self, row: int, size: str) -> bytes:
        rec = self.record(row)
        if not rec.path.is_file():
            raise ExplorerNotFound(f"image file for row {row} is missing: {rec.path}")
        try:
            # WP4 seam: provider (spec member + injected reader) when the
            # adapter offers one; the FairVLMed payload tuple is unchanged.
            provider = self._image_provider()
            if provider is not None:
                width, height, pixels = provider.load(rec.path).payload
            else:
                width, height, pixels = self.adapter.read_image(rec.path)
        except (npz_image.ImageReadError, ImageProviderError) as exc:
            raise ExplorerUnavailable(str(exc)) from None
        try:
            if size == "thumb":
                return pngmod.thumbnail_png(width, height, pixels)
            return pngmod.encode_grayscale_png(width, height, pixels)
        except ValueError as exc:
            raise ExplorerUnavailable(f"row {row}: cannot encode image ({exc})") from None

    def image_png(self, row: int, *, size: str = "full") -> bytes:
        if size not in ("full", "thumb"):
            raise ExplorerInvalid(f"size must be full|thumb, got {size!r}")
        return self._png_for(row, size)

    # ------------------------------------------------------------- metadata
    @functools.lru_cache(maxsize=256)
    def _metadata_for(self, rec: Record) -> dict[str, Any]:
        """Six-key demographic mapping; values are str|int|None|{"error": …}.

        Only reached through an explicit ``meta=1`` request — never part of
        the default view. See :func:`decode_record_metadata` for the
        missing-vs-error and code-translation rules — the adapter holds that
        decoder as an injected seam (Stage 3).
        """
        return self.adapter.read_metadata(rec.path)

    def _label_for(self, rec: Record) -> int | None:
        corpus_labels, test_labels = self._ensure_labels()
        for mapping in (test_labels, corpus_labels):
            if mapping and rec.filename in mapping:
                return mapping[rec.filename]
        return None

    def _generic_label(self, code: int) -> dict[str, Any] | None:
        """WP8 generic companion to the legacy ``glaucoma_label`` key.

        Same value, spec vocabulary: the primary declared label's name,
        kind, and verified meaning (``None`` meaning = undocumented code,
        never guessed). Additive — legacy keys are unchanged everywhere.
        """
        if not self.spec.labels:
            return None
        label_spec = self.spec.labels[0]
        meaning = None
        if label_spec.codebook:
            meaning = label_spec.codebook.get(code)
        if meaning is None and label_spec.string_codebook:
            meaning = label_spec.string_codebook.get(str(code))
        return {
            "name": label_spec.name,
            "code": code,
            "meaning": meaning,
            "kind": label_spec.kind,
        }

    # --------------------------------------------------------------- dataset
    def dataset_descriptor(self) -> dict[str, Any]:
        """WP8: the served dataset described entirely from its WP1 spec.

        Identity, splits, metadata fields (with verified codebooks), labels
        (with kinds and meanings), image layout, WP5 binding, and WP6 task
        contracts — no dataset literal appears here, so the same payload
        shape serves any registered dataset. Computed from the spec only
        (no artifact I/O); cached per service instance.
        """
        if self._descriptor is not None:
            return self._descriptor
        spec = self.spec
        splits = []
        for canonical in (spec.splits.train, spec.splits.validation, spec.splits.test):
            short = SPLIT_ALIASES.get(canonical, canonical)
            splits.append(
                {
                    "canonical": canonical,
                    "label": (
                        spec.splits.display_names.get(canonical)
                        or SPLIT_LABELS.get(short)
                        or canonical
                    ),
                    "reserved": canonical in spec.splits.reserved,
                }
            )
        try:
            capabilities = sorted(self.adapter.capabilities)
        except TypeError:
            capabilities = sorted(str(c) for c in self.adapter.capabilities)
        binding = describe_binding(spec)
        descriptor: dict[str, Any] = {
            "dataset_id": spec.dataset_id,
            "contract_version": spec.contract_version,
            "display_name": spec.display_name,
            "modality": spec.modality,
            "license": {
                "name": spec.license.name,
                "url": spec.license.url,
                "terms": spec.license.terms,
            },
            "capabilities": capabilities,
            "splits": splits,
            "metadata_fields": [
                {
                    "name": field.name,
                    "display_label": field.display_label or field.name,
                    "kind": field.kind,
                    "value_type": field.value_type,
                    "subgroup": field.subgroup,
                    "codebook": (
                        {str(k): v for k, v in field.codebook.items()}
                        if field.codebook
                        else None
                    ),
                    "string_codebook": (
                        dict(field.string_codebook) if field.string_codebook else None
                    ),
                }
                for field in spec.metadata.fields
            ],
            "labels": [
                {
                    "name": label.name,
                    "display_name": label.display_name or label.name,
                    "kind": label.kind,
                    "role": label.role,
                    "codebook": (
                        {str(k): v for k, v in label.codebook.items()}
                        if label.codebook
                        else None
                    ),
                    "string_codebook": (
                        dict(label.string_codebook) if label.string_codebook else None
                    ),
                    "positive_codes": [str(c) for c in label.positive_codes],
                    "negative_codes": [str(c) for c in label.negative_codes],
                }
                for label in spec.labels
            ],
            "image": {
                "member": spec.image.member,
                "dtype": spec.image.dtype,
                "dims": spec.image.dims,
                "shape": list(spec.image.shape) if spec.image.shape else None,
                "description": spec.image.description,
                "container": spec.image.container,
                "channels": spec.image.channels,
                "channel_order": spec.image.channel_order,
            },
            "embedding": binding["embedding"],
            "retrieval": binding["retrieval"],
            "codebook_source": spec.metadata.codebook_source,
            "research_notes": list(spec.research_notes),
        }
        try:
            contracts = declared_task_contracts(spec)
        except TaskRegistryError as exc:
            descriptor["tasks"] = []
            descriptor["tasks_error"] = str(exc)
        else:
            descriptor["tasks"] = [
                {
                    "task_id": c.task_id,
                    "kind": c.kind,
                    "query_split": c.query_split,
                    "corpus_split": c.corpus_split,
                    "label_name": c.label_name,
                    "label_kind": c.label_kind,
                    "metrics": list(c.metric_names()),
                    "claim_scope": c.claim_scope,
                    "deferred": c.deferred,
                }
                for c in contracts
            ]
        self._descriptor = descriptor
        return descriptor

    def dataset_items(
        self, *, split: str = "", search: str = "", offset: int = 0, limit: int = 50
    ) -> dict[str, Any]:
        if offset < 0:
            raise ExplorerInvalid(f"offset must be >= 0, got {offset}")
        if limit < 1 or limit > 200:
            raise ExplorerInvalid(f"limit must be 1..200, got {limit}")
        records = self._ensure_records()
        if split and split not in ("train", "validation", "test", "all"):
            raise ExplorerInvalid(
                f"split must be train|validation|test|all, got {split!r}"
            )
        needle = search.strip().casefold()
        matched = [
            rec for rec in records
            if (not split or split == "all" or rec.split == split)
            and (not needle or needle in rec.filename.casefold())
        ]
        window = matched[offset:offset + limit]
        corpus_labels, test_labels = self._ensure_labels()
        items: list[dict[str, Any]] = []
        for rec in window:
            label_map = test_labels if rec.split == "test" else corpus_labels
            item: dict[str, Any] = {
                "row": rec.row,
                "filename": rec.filename,
                "split": rec.split_raw,
                "thumb_url": f"/api/images/{rec.row}?size=thumb",
            }
            if label_map and rec.filename in label_map:
                item["glaucoma_label"] = label_map[rec.filename]  # legacy key
                item["label"] = self._generic_label(label_map[rec.filename])
            items.append(item)
        return {"total": len(matched), "offset": offset, "limit": limit, "items": items}

    def dataset_stats(self) -> dict[str, Any]:
        records = self._ensure_records()
        corpus_labels, test_labels = self._ensure_labels()
        splits = {
            SPLIT_LABELS[name]: len(self.split_rows(name))
            for name in ("train", "validation", "test")
        }
        stats: dict[str, Any] = {
            "records_total": len(records),
            "splits": splits,
            "image": {
                "member": self.spec.image.member,
                "dtype": self.spec.image.dtype,
                "dims": self.spec.image.dims,
                # Stage 4: presentation description (additive) — lets the
                # frontend describe images without hard-coding facts.
                "description": self.spec.image.description,
            },
        }
        if corpus_labels is not None:
            stats["label_distribution"] = {
                "Training": {
                    "label_0": sum(1 for v in corpus_labels.values() if v == 0),
                    "label_1": sum(1 for v in corpus_labels.values() if v == 1),
                    "labeled": len(corpus_labels),
                }
            }
            if test_labels is not None:
                stats["label_distribution"]["Test"] = {
                    "label_0": sum(1 for v in test_labels.values() if v == 0),
                    "label_1": sum(1 for v in test_labels.values() if v == 1),
                    "labeled": len(test_labels),
                }
            stats["label_distribution"]["Validation"] = {
                "note": "not labelled for glaucoma in this release"
            }
        else:
            stats["label_distribution"] = None
        if corpus_labels is not None and self.spec.labels:
            # WP8 generic companion (additive): per-code counts under the
            # primary label's spec name/kind; legacy keys above unchanged.
            def _counts(mapping: Mapping[str, int]) -> dict[str, int]:
                counts: dict[str, int] = {}
                for code in mapping.values():
                    counts[str(code)] = counts.get(str(code), 0) + 1
                return counts

            primary = self.spec.labels[0]
            stats["labels"] = {
                primary.name: {
                    "kind": primary.kind,
                    "train": _counts(corpus_labels),
                    "test": _counts(test_labels) if test_labels else None,
                }
            }
        return stats

    # ------------------------------------------------------------ evaluation
    def evaluation(self) -> dict[str, Any]:
        records = self._ensure_records()
        summary = self._ensure_summary()
        corpus_labels, test_labels = self._ensure_labels()
        provenance = self._ensure_provenance()
        report_md = self._ensure_report()
        run_dir = self._run_dir()

        p2: dict[str, Any] = {
            "present": summary is not None,
            "run_dir": str(run_dir),
            "report_md": report_md,
            "provenance": provenance,
            "files": {
                "rankings": str(run_dir / self.spec.artifact_hints.rankings),
                "summary": str(run_dir / self.spec.artifact_hints.summary),
                "corpus_labels": str(run_dir / "corpus_labels.json"),
                "test_labels": str(run_dir / self.spec.artifact_hints.test_labels),
                "report": str(run_dir / "report.md"),
                "provenance": self.files["p2_provenance"],
            },
        }
        if summary is not None:
            auroc_value = _finite_float(summary.get("auroc"), what="summary.auroc")
            p2.update(
                auroc=auroc_value,
                n_queries=summary.get("n_queries"),
                backend=summary.get("rankings_backend"),
                plan_digest=summary.get("plan_digest"),
                rankings_sha256=summary.get("rankings_sha256"),
                frozen_ranking_digest=summary.get("frozen_ranking_digest"),
                schema=summary.get("schema"),
                summary=summary,
            )
            # Metric consistency: recompute when labels + rankings are all here.
            if corpus_labels is not None and test_labels is not None:
                try:
                    rankings = self._ensure_rankings()
                except ExplorerUnavailable:
                    p2["consistency"] = {
                        "performed": False,
                        "reason": "rankings.jsonl unavailable — recomputation skipped",
                    }
                else:
                    p2["consistency"] = self._consistency_check(
                        summary, corpus_labels, test_labels, rankings
                    )
            else:
                p2["consistency"] = {
                    "performed": False,
                    "reason": "label files unavailable — recomputation skipped",
                }

        # P1: optional, read-only, never fabricated.
        p1_dir_raw = self.files["p1_run_dir"]
        p1: dict[str, Any] = {"present": False, "run_dir": p1_dir_raw or None}
        candidates: list[Path] = []
        if p1_dir_raw:
            candidates.append(Path(p1_dir_raw))
        else:
            root = Path(self.settings.artifact_root)
            if root.is_dir():
                candidates.extend(sorted(p for p in root.iterdir() if p.is_dir()))
        for candidate in candidates:
            summary_path = candidate / self.spec.artifact_hints.summary
            if not summary_path.is_file():
                continue
            data = _read_json(summary_path, what=f"P1 summary ({candidate})")
            if isinstance(data, dict) and data.get("track") == "P1":
                report_path = candidate / "report.md"
                p1 = {
                    "present": True,
                    "run_dir": str(candidate),
                    "summary": data,
                    "report_md": (
                        report_path.read_text(encoding="utf-8")
                        if report_path.is_file() and report_path.stat().st_size <= MAX_REPORT_BYTES
                        else None
                    ),
                }
                break

        return {
            "p2": p2,
            "p1": p1,
            "records_total": len(records),
            # WP8: identity + descriptor ride along (additive); the frozen
            # provenance above is still passed through verbatim.
            "dataset_id": self.spec.dataset_id,
            "descriptor": self.dataset_descriptor(),
        }

    # -------------------------------------------------------------- dashboard
    def dashboard(self) -> dict[str, Any]:
        records = self._ensure_records()
        stats = self.dataset_stats()
        summary = self._ensure_summary()
        shape = self._probe_embeddings_shape()
        root = self._dataset_root()
        try:
            ranked = self.ranked_query_rows()
        except ExplorerUnavailable:
            ranked = set()
        p2_block: dict[str, Any] = {"present": summary is not None}
        if summary is not None:
            p2_block.update(
                auroc=_finite_float(summary.get("auroc"), what="summary.auroc"),
                n_queries=summary.get("n_queries"),
                backend=summary.get("rankings_backend"),
            )
        p2_block["ranked_queries"] = len(ranked)
        try:
            p1 = self.evaluation()["p1"]
        except ExplorerUnavailable:
            p1 = {"present": False}
        return {
            "demo": self.settings.demo_mode,
            "dataset_id": self.spec.dataset_id,
            "disclaimer": DISCLAIMER,
            "dataset": {
                **stats,
                "root": str(root),
                "root_present": root.is_dir(),
                "records_path": self.files["records_path"],
                # Stage 4 (additive): spec-backed presentation facts the
                # frontend renders instead of static dataset literals —
                # identity, modality, licence, metadata-codebook source.
                # Every pre-existing key above is unchanged.
                "display_name": self.spec.display_name,
                "modality": self.spec.modality,
                "license": {
                    "name": self.spec.license.name,
                    "url": self.spec.license.url,
                    "terms": self.spec.license.terms,
                },
                "codebook_source": self.spec.metadata.codebook_source,
                # WP8 (additive): full spec descriptor (identity, splits,
                # metadata codebooks, labels/kinds, binding, tasks) so the
                # frontend renders from the spec, not dataset literals.
                "descriptor": self.dataset_descriptor(),
            },
            "embeddings": {
                "path": self.files["embeddings_path"],
                "present": shape is not None,
                "shape": list(shape) if shape else None,
                "model": self.spec.embedding.display_name,
                "precision": self.spec.embedding.precision,
            },
            "retrieval": {
                "backend": p2_block.get("backend") or "numpy",
                "similarity": self.spec.retrieval.similarity,
                "k_stored": self.spec.retrieval.k_store,
                "frozen": True,
                "rankings_path": str(
                    self._run_dir() / self.spec.artifact_hints.rankings
                ),
            },
            "p1": {"present": bool(p1.get("present"))},
            "p2": p2_block,
            "limitations": self.spec.research_notes,
            "counts": {"records": len(records), **{
                SPLIT_LABELS[name]: len(self.split_rows(name))
                for name in ("train", "validation", "test")
            }},
        }

    # ---------------------------------------------------------------- health
    def status(self) -> dict[str, Any]:
        """Cheap-ish startup probe for /api/health (loads what exists)."""
        out: dict[str, Any] = {
            "ok": True,
            "demo": self.settings.demo_mode,
            "dataset_id": self.spec.dataset_id,
        }
        try:
            out["records"] = len(self._ensure_records())
            out["test_queries"] = len(self.split_rows("test"))
        except ExplorerError as exc:
            out["ok"] = False
            out["records_error"] = str(exc)
        try:
            out["ranked_queries"] = len(self._ensure_rankings())
        except ExplorerError as exc:
            out["ranked_queries"] = None
            out["rankings_error"] = str(exc)
        try:
            out["summary_present"] = self._ensure_summary() is not None
        except ExplorerError as exc:
            out["summary_present"] = None
            out["summary_error"] = str(exc)
        out["dataset_root_present"] = self._dataset_root().is_dir()
        return out


#: The exact disclaimer text required on every surface of the application.
DISCLAIMER = (
    "Research demonstration only. Not intended for diagnosis, clinical "
    "decisions, or patient care."
)

#: Research limitations shown on the dashboard and About page — factual,
#: drawn from the recorded P1/P2 design and the frozen baseline. Spec-backed
#: (``research_notes``); kept as a module name for existing imports/tests.
LIMITATIONS: tuple[str, ...] = FAIRVLMED.research_notes
