"""One record type for radiology, ophthalmology, pathology and dermatology.

``original_text`` is what the source published and is never rewritten. ``text_type`` says
what kind of text it is, so a class label is never mistaken for a report. The text that is
embedded comes from :func:`embedding_text`: for a label-only image that is a fixed template
around the label, and it is never stored as if the source had written it.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from m1.data.schema import M1Error

DOMAINS = ("radiology", "ophthalmology", "pathology", "dermatology")
SPLITS = ("train", "val", "test")
TEXT_TYPES = (
    "clinical_report", "image_caption", "diagnostic_label", "clinical_note",
    "generated_description",
)
#: Texts a person wrote about the patient or figure. A generated text is not one of them,
#: and a label is a class, not a description.
REFERENCE_TEXT_TYPES = ("clinical_report", "image_caption", "clinical_note")

SCHEMA = "mmed.record/1"
#: Named in every index, so an index built with other wording is never mixed in.
EMBEDDING_TEXT_VERSION = "label-template/1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class MultiDomainError(M1Error):
    """An input to the four-domain pipeline is missing, inconsistent or unsafe to use."""


class SchemaError(MultiDomainError):
    """A record does not follow the unified schema."""


@dataclass(frozen=True, slots=True)
class UnifiedRecord:
    record_id: str
    domain: str
    dataset: str
    #: POSIX path relative to the dataset's root. ``file.npz::member`` names an NPZ image.
    image_path: str
    original_text: str
    text_type: str
    labels: tuple[str, ...]
    source_id: str
    split: str
    license: str
    image_checksum: str
    metadata_provenance: Mapping[str, Any]
    diagnosis: str | None = None
    patient_id: str | None = None
    study_id: str | None = None
    article_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["labels"] = list(self.labels)
        out["metadata_provenance"] = dict(self.metadata_provenance)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "UnifiedRecord":
        known = {f.name for f in fields(cls)}
        if unknown := sorted(set(raw) - known):
            raise SchemaError(f"unknown record field(s): {unknown}")
        try:
            record = cls(**{**raw, "labels": tuple(raw.get("labels") or ())})
        except TypeError as exc:
            raise SchemaError(f"record {raw.get('record_id')!r}: {exc}") from None
        if problems := problems_in(record):
            raise SchemaError(f"record {record.record_id!r}: {'; '.join(problems)}")
        return record


def problems_in(record: UnifiedRecord) -> list[str]:
    """Everything wrong with one record, as readable sentences."""
    out = []
    for name in ("record_id", "domain", "dataset", "image_path", "original_text",
                 "text_type", "source_id", "split", "license", "image_checksum"):
        value = getattr(record, name)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{name} is empty")
    if record.domain not in DOMAINS:
        out.append(f"unknown domain {record.domain!r}")
    if record.text_type not in TEXT_TYPES:
        out.append(f"unknown text_type {record.text_type!r}")
    if record.split not in SPLITS:
        out.append(f"unknown split {record.split!r}")
    if not _SHA256.fullmatch(str(record.image_checksum)):
        out.append("image_checksum is not a sha256")
    path = str(record.image_path)
    if path.startswith("/") or "\\" in path or ":" in path.replace("::", "") \
            or ".." in path.split("/"):
        out.append(f"image_path {path!r} is not a safe relative POSIX path")
    if any(not isinstance(x, str) or not x.strip() for x in record.labels):
        out.append("labels contain an empty value")
    if len(set(record.labels)) != len(record.labels):
        out.append("labels are repeated")
    for name in ("diagnosis", "patient_id", "study_id", "article_id"):
        value = getattr(record, name)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            out.append(f"{name} must be null or a non-empty string")
    if record.text_type == "diagnostic_label" and not record.labels:
        out.append("a diagnostic_label record needs a label")
    if not isinstance(record.metadata_provenance, Mapping) or not record.metadata_provenance:
        out.append("metadata_provenance is empty")
    return out


def validate_records(records: Sequence[UnifiedRecord], root: Path | None = None) -> list[str]:
    """Problems across a set of records; with ``root``, also missing image files."""
    out: list[str] = []
    seen: set[str] = set()
    for record in records:
        out += [f"{record.record_id}: {problem}" for problem in problems_in(record)]
        if record.record_id in seen:
            out.append(f"{record.record_id}: record_id used twice")
        seen.add(record.record_id)
        if root is not None and not (Path(root) / record.image_path.split("::")[0]).is_file():
            out.append(f"{record.record_id}: image file missing: {record.image_path}")
    return out


#: What an image of each domain is called in a prompt and in the label template.
IMAGE_KINDS = {
    "radiology": "chest X-ray",
    "ophthalmology": "retinal fundus image",
    "pathology": "histopathology image",
    "dermatology": "dermatoscopic image",
}


def embedding_text(record: UnifiedRecord) -> str:
    """The text the encoder sees. Only a bare label is put into a template."""
    if record.text_type == "diagnostic_label":
        return f"{IMAGE_KINDS[record.domain]}, recorded label: {', '.join(record.labels)}"
    return " ".join(record.original_text.split())


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    write_kept(path, text.encode("utf-8"))


def write_json(path: Path, value: Any) -> None:
    write_kept(path, (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n").encode("utf-8"))


def write_kept(path: Path, data: bytes) -> None:
    """Write a file; a different earlier version is moved to ``history/``, never lost."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == data:
            return
        keep_old(path)
    temporary = path.with_name(path.name + ".new")
    temporary.write_bytes(data)
    temporary.replace(path)


def keep_old(path: Path) -> Path | None:
    """Move an existing file into ``history/`` beside it, under the first free number."""
    path = Path(path)
    if not path.exists():
        return None
    folder = path.parent / "history"
    folder.mkdir(exist_ok=True)
    number = 1
    while (target := folder / f"{path.stem}.{number:03d}{path.suffix}").exists():
        number += 1
    path.replace(target)
    return target


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise MultiDomainError(f"cannot read {path}: {exc}") from None
    return [json.loads(line) for line in lines if line.strip()]


def read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MultiDomainError(f"cannot read {path}: {exc}") from None


def load_records(path: Path) -> list[UnifiedRecord]:
    return [UnifiedRecord.from_dict(row) for row in read_jsonl(path)]
