"""Generic dataset source resolution and auditing (WP3, additive).

One audit path for every dataset, driven only by the WP1 spec and the
adapter protocol — no dataset name, split spelling, filename, or container
literal appears here. Evidence comes from the adapter (``discover`` /
``resolve_splits`` own the dataset-specific rules, e.g. FairVLMed's D28
precedence); expectations come from the adapter's declared capabilities
and the spec's image/label descriptors.

The audit is read-only and report-shaped: missing evidence becomes a named
failed check, never an exception mid-report — except a root that is not a
directory and malformed adapter capabilities, which are caller/contract
errors and are refused (``DatasetError`` / ``ValueError``) rather than
reported as data problems.

Deliberately untouched: the S1 tools (``tools/audit_dataset.py``,
``tools/preflight_dataset.py``, ``m1.data.audit``) verify the *acquired
FairVLMed release* against its official counts and escalation rules — that
receipt-level evidence stays dataset-specific by design. This module is
the generic pre-flight a future dataset's adapter plugs into.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from m1.data.schema import M1Error
from m1.dataset.adapter import (
    CAPABILITY_CSV_ANNOTATIONS,
    CAPABILITY_FILE_IMAGES,
    CAPABILITY_JSON_ANNOTATIONS,
    CAPABILITY_NPZ,
    CAPABILITY_SPLIT_DIRS,
    DatasetAdapter,
    validate_capabilities,
)
from m1.dataset.registry import DatasetError

#: Check statuses. ``declared`` = the spec/adapter states it exists; the
#: audit does not open payloads to verify it (labels, future containers).
STATUS_PRESENT = "present"
STATUS_MISSING = "missing"
STATUS_REFUSED = "refused"
STATUS_DECLARED = "declared"


@dataclass(frozen=True, slots=True)
class AuditCheck:
    """One named audit outcome — a check the caller can cite by name."""

    name: str
    status: str
    detail: str


@dataclass(frozen=True, slots=True)
class SourceAudit:
    """The audit report for one dataset root. ``ok`` means no check failed."""

    dataset_id: str
    root: Path
    checks: tuple[AuditCheck, ...]
    split_source: str | None = None
    split_detail: str = ""
    split_counts: Mapping[str, int] | None = None
    join_column: str | None = None
    split_dirs: tuple[str, ...] = ()
    csv_files: tuple[str, ...] = ()
    npz_count: int = 0
    json_count: int = 0

    @property
    def ok(self) -> bool:
        return all(
            check.status in (STATUS_PRESENT, STATUS_DECLARED) for check in self.checks
        )

    def failed(self) -> tuple[str, ...]:
        """Names of the checks that did not pass (missing or refused)."""
        return tuple(
            check.name
            for check in self.checks
            if check.status not in (STATUS_PRESENT, STATUS_DECLARED)
        )

    def check(self, name: str) -> AuditCheck | None:
        for item in self.checks:
            if item.name == name:
                return item
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "root": str(self.root),
            "ok": self.ok,
            "checks": [
                {"name": c.name, "status": c.status, "detail": c.detail}
                for c in self.checks
            ],
            "split": {
                "source": self.split_source,
                "detail": self.split_detail,
                "counts": dict(self.split_counts or {}),
                "join_column": self.join_column,
            },
            "discovery": {
                "split_dirs": list(self.split_dirs),
                "csv_files": list(self.csv_files),
                "npz_count": self.npz_count,
                "json_count": self.json_count,
            },
        }


def _annotation_check(capabilities: frozenset[str], *, csv_count: int, json_count: int) -> AuditCheck | None:
    claimed: list[str] = []
    missing: list[str] = []
    if CAPABILITY_CSV_ANNOTATIONS in capabilities:
        claimed.append("csv")
        if csv_count < 1:
            missing.append(f"claims {CAPABILITY_CSV_ANNOTATIONS!r} but no CSV found under the root")
    if CAPABILITY_JSON_ANNOTATIONS in capabilities:
        claimed.append("json")
        if json_count < 1:
            missing.append(f"claims {CAPABILITY_JSON_ANNOTATIONS!r} but no JSON found under the root")
    if not claimed:
        return None
    if missing:
        return AuditCheck("annotations", STATUS_MISSING, "; ".join(missing))
    return AuditCheck(
        "annotations",
        STATUS_PRESENT,
        f"found annotation kinds: {', '.join(claimed)}",
    )


def _image_container_check(
    adapter: DatasetAdapter, capabilities: frozenset[str], root: Path, *, npz_count: int
) -> AuditCheck:
    spec = adapter.spec
    if CAPABILITY_NPZ in capabilities:
        if npz_count > 0:
            return AuditCheck(
                "image-container", STATUS_PRESENT, f"{npz_count} *.npz under the root"
            )
        return AuditCheck(
            "image-container",
            STATUS_MISSING,
            f"claims {CAPABILITY_NPZ!r} but no *.npz found under the root",
        )
    if CAPABILITY_FILE_IMAGES in capabilities:
        pattern = spec.image.path_pattern
        if not pattern:
            return AuditCheck(
                "image-container",
                STATUS_REFUSED,
                f"claims {CAPABILITY_FILE_IMAGES!r} but the spec declares no "
                "image.path_pattern to look for",
            )
        try:
            matches = sorted(root.glob(pattern))
        except ValueError as exc:
            return AuditCheck(
                "image-container", STATUS_REFUSED, f"unusable image.path_pattern {pattern!r}: {exc}"
            )
        files = [p for p in matches if p.is_file()]
        if files:
            return AuditCheck(
                "image-container",
                STATUS_PRESENT,
                f"{len(files)} file(s) match image.path_pattern {pattern!r}",
            )
        return AuditCheck(
            "image-container",
            STATUS_MISSING,
            f"no file under the root matches image.path_pattern {pattern!r}",
        )
    return AuditCheck(
        "image-container",
        STATUS_DECLARED,
        f"spec declares container {spec.image.container!r}; no presence capability claimed",
    )


def _split_dirs_check(
    adapter: DatasetAdapter, capabilities: frozenset[str], split_dirs: tuple[str, ...]
) -> AuditCheck | None:
    if CAPABILITY_SPLIT_DIRS not in capabilities:
        return None
    spec = adapter.spec
    known = {
        name.lower()
        for name in (
            spec.splits.train,
            spec.splits.validation,
            spec.splits.test,
            *spec.splits.aliases.keys(),
            *spec.splits.aliases.values(),
        )
    }
    matched = sorted(d for d in split_dirs if d.lower() in known)
    if matched:
        return AuditCheck(
            "split-directories",
            STATUS_PRESENT,
            f"split directories present: {', '.join(matched)}",
        )
    return AuditCheck(
        "split-directories",
        STATUS_MISSING,
        f"claims {CAPABILITY_SPLIT_DIRS!r} but no split directory "
        f"(any of {sorted(known)}) found; seen: {list(split_dirs) or 'none'}",
    )


def audit_dataset_sources(adapter: DatasetAdapter, root: str | Path) -> SourceAudit:
    """Audit one dataset root through the adapter protocol and the spec.

    Raises :class:`~m1.dataset.registry.DatasetError` when ``root`` is not a
    directory and ``ValueError`` when the adapter's capabilities are
    malformed (via :func:`validate_capabilities`). Everything else is
    reported as checks.
    """
    spec = adapter.spec
    capabilities = validate_capabilities(adapter.capabilities)
    root_path = Path(root)
    if not root_path.is_dir():
        raise DatasetError(
            f"dataset {spec.dataset_id!r}: root {str(root_path)!r} is not a directory"
        )

    discovery = adapter.discover(root_path)
    json_count = sum(1 for _ in root_path.rglob("*.json"))

    checks: list[AuditCheck] = []

    split_source: str | None = None
    split_detail = ""
    split_counts: Mapping[str, int] | None = None
    join_column: str | None = None
    try:
        resolution = adapter.resolve_splits(root_path)
    except M1Error as exc:
        checks.append(
            AuditCheck("split-evidence", STATUS_REFUSED, f"adapter refused: {exc}")
        )
    else:
        split_source = resolution.source
        split_detail = resolution.detail
        split_counts = dict(resolution.counts)
        join_column = resolution.join_column
        checks.append(
            AuditCheck(
                "split-evidence",
                STATUS_PRESENT,
                f"{resolution.source}: {resolution.detail}",
            )
        )

    annotation = _annotation_check(
        capabilities, csv_count=len(discovery.csv_files), json_count=json_count
    )
    if annotation is not None:
        checks.append(annotation)

    checks.append(
        _image_container_check(adapter, capabilities, root_path, npz_count=discovery.npz_count)
    )

    split_dirs_check = _split_dirs_check(adapter, capabilities, discovery.split_dirs)
    if split_dirs_check is not None:
        checks.append(split_dirs_check)

    for label_spec in spec.labels:
        sources = "; ".join(label_spec.sources) if label_spec.sources else "no sources declared"
        checks.append(
            AuditCheck(f"label:{label_spec.name}", STATUS_DECLARED, sources)
        )

    return SourceAudit(
        dataset_id=spec.dataset_id,
        root=root_path,
        checks=tuple(checks),
        split_source=split_source,
        split_detail=split_detail,
        split_counts=split_counts,
        join_column=join_column,
        split_dirs=tuple(discovery.split_dirs),
        csv_files=tuple(p.name for p in discovery.csv_files),
        npz_count=int(discovery.npz_count),
        json_count=json_count,
    )
