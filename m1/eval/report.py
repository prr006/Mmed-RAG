"""Render an S4 stage report from evidence already on disk (S4.5).

Follows the S5/S8/S9 report structure so the stages read alike, and enforces three
things that a hand-written report tends to lose:

* **no number without a digest** — a report will not render unless the provenance
  block carries the payload and records digests that produced it;
* **no diagnostic among the endpoints** — U3 is structural, not editorial;
* **the claim scope is printed, not implied** — a P1 report states that it is a frozen
  pretrained image-text alignment evaluation, and that it is neither cross-validation
  nor a generalization estimate.

The renderer is deterministic: identical inputs give identical bytes, so a report can
be diffed and re-generated from its evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

from m1.data.schema import M1Error
from m1.dataset.fairvlmed import FAIRVLMED
from m1.eval.retrieval_metrics import ENDPOINT_KEYS, split_summary
from m1.experiment.retrieval_run import CLAIM_SCOPES

SECTION_ORDER: tuple[str, ...] = (
    "Scope and status",
    "Provenance",
    "Endpoints (pre-registered)",
    "Diagnostics (exploratory, not endpoints)",
    "Fold dispersion",
    "Deviations",
    "Decisions in force",
    "Verification evidence",
    "Artefacts",
)

#: Spec-backed counts rendered into the report prose. Formatting must stay
#: byte-identical for FairVLMed ("7,000" / "2,000" / "713").
_COUNTS = FAIRVLMED.eval.expected_counts
_TRAIN_IMG = f"{_COUNTS['train_images']:,}"
_TEST_IMG = f"{_COUNTS['test_images_full']:,}"
_SUBSET_N = str(_COUNTS["test_images"])

CLAIM_STATEMENTS: dict[str, str] = {
    "frozen_alignment": (
        f"P1 is a **frozen pretrained image-text alignment evaluation** over the {_TRAIN_IMG} training "
        "pairs. It is **not** cross-validation, **not** a held-out evaluation and **not** a "
        "generalization estimate: nothing is fitted, so nothing is held out."
    ),
    "knn_confirmatory": (
        f"P2 is the pre-registered confirmatory glaucoma endpoint: {_TRAIN_IMG} training images as the "
        f"corpus, the {_TEST_IMG} official test images as queries, rankings frozen before label access."
    ),
}


class ReportError(M1Error):
    """The evidence on hand is not sufficient to render a report."""


def _require_digests(provenance: Mapping[str, object]) -> None:
    problems: list[str] = []
    image = provenance.get("image_emb")
    records = provenance.get("records")
    checkpoint = provenance.get("checkpoint")
    if not isinstance(image, Mapping) or not image.get("file_sha256"):
        problems.append("image payload digest missing (K15)")
    if not isinstance(records, Mapping) or not records.get("file_sha256"):
        problems.append("records digest missing (K15)")
    if not isinstance(checkpoint, Mapping) or not checkpoint.get("sha256"):
        problems.append("checkpoint digest missing (K15)")
    if problems:
        raise ReportError("refusing to render a report without evidence: " + "; ".join(problems))


def _fmt(value: object) -> str:
    if value is None:
        return "undefined (no relevant document in the pool)"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def render_report(
    *,
    track: str,
    summary: Mapping[str, object],
    provenance: Mapping[str, object],
    verification: Sequence[str],
    deviations: Sequence[str] = (),
    artefacts: Sequence[Mapping[str, str]] = (),
) -> str:
    """Render the report text. Raises when the evidence is incomplete."""
    _require_digests(provenance)

    claim = str(summary.get("claim_scope", ""))
    if claim not in CLAIM_SCOPES:
        raise ReportError(f"claim_scope {claim!r} is outside {CLAIM_SCOPES} (D33)")
    if track == "P1" and claim != "frozen_alignment":
        raise ReportError("a P1 report must carry claim_scope='frozen_alignment'")
    if track == "P2" and claim != "knn_confirmatory":
        raise ReportError("a P2 report must carry claim_scope='knn_confirmatory'")

    endpoints, diagnostics = split_summary(summary) if "endpoints" in summary else ({}, {})

    lines: list[str] = []
    lines.append(f"# S4 — {track} retrieval report")
    lines.append("")
    lines.append(f"- track: **{track}**")
    lines.append(f"- claim scope: **`{claim}`**")
    lines.append(f"- queries: {summary.get('n_queries', '—')}")
    lines.append(f"- status: {'complete' if summary.get('complete', True) else 'PARTIAL — not reportable'}")
    lines.append("")

    lines.append(f"## {SECTION_ORDER[0]}")
    lines.append("")
    lines.append(CLAIM_STATEMENTS[claim])
    lines.append("")
    lines.append(
        f"The {_SUBSET_N}-image secondary endpoint is **inactive** (plan §17): deferred, not run, not "
        f"substituted, its provenance never invented. No {_SUBSET_N} artefact is referenced anywhere in "
        "this report, and no number here depends on one."
    )
    lines.append("")

    lines.append(f"## {SECTION_ORDER[1]}")
    lines.append("")
    lines.append("| artefact | digest |")
    lines.append("|---|---|")
    image = provenance["image_emb"]
    records = provenance["records"]
    checkpoint = provenance["checkpoint"]
    for label, block, key in (
        ("image payload", image, "file_sha256"),
        ("records", records, "file_sha256"),
        ("checkpoint", checkpoint, "sha256"),
    ):
        name = block.get("path") or block.get("identifier") or ""
        lines.append(f"| {label} `{name}` | `{block.get(key)}` |")  # type: ignore[union-attr]
    text = provenance.get("text_emb")
    if isinstance(text, Mapping):
        lines.append(f"| text payload `{text.get('path', '')}` | `{text.get('file_sha256')}` |")
    lines.append("")

    lines.append(f"## {SECTION_ORDER[2]}")
    lines.append("")
    if endpoints:
        lines.append("| metric | value |")
        lines.append("|---|---|")
        for key in ENDPOINT_KEYS:
            if key in endpoints:
                lines.append(f"| {key} | {_fmt(endpoints[key])} |")
        for key in sorted(k for k in endpoints if k not in ENDPOINT_KEYS):
            lines.append(f"| {key} | {_fmt(endpoints[key])} |")
    else:
        lines.append("| metric | value |")
        lines.append("|---|---|")
        for key in sorted(k for k in summary if k not in ("diagnostics", "fold_dispersion")):
            lines.append(f"| {key} | {_fmt(summary[key])} |")
    lines.append("")

    lines.append(f"## {SECTION_ORDER[3]}")
    lines.append("")
    lines.append(
        "Exploratory only (U3): these values may not enter a confirmatory table, may not "
        "influence model or γ selection, and may not be quoted as results."
    )
    lines.append("")
    if diagnostics:
        lines.append("| metric | value |")
        lines.append("|---|---|")
        for key in sorted(diagnostics):
            lines.append(f"| {key} | {_fmt(diagnostics[key])} |")
    else:
        lines.append("_none computed for this run_")
    lines.append("")

    lines.append(f"## {SECTION_ORDER[4]}")
    lines.append("")
    dispersion = summary.get("fold_dispersion")
    if isinstance(dispersion, Mapping) and dispersion:
        lines.append("| metric | pooled | fold means | mean of fold means | identity holds |")
        lines.append("|---|---|---|---|---|")
        for key in ENDPOINT_KEYS:
            row = dispersion.get(key)
            if not isinstance(row, Mapping):
                continue
            means = ", ".join(f"{k}: {_fmt(v)}" for k, v in sorted(row["fold_means"].items()))  # type: ignore[index]
            lines.append(
                f"| {key} | {_fmt(row['pooled'])} | {means} | "
                f"{_fmt(row['mean_of_fold_means'])} | {row['identity_holds']} |"
            )
        lines.append("")
        lines.append(
            "Folds are reporting partitions only. The pooled value is the primary number; the "
            "mean of fold means equals it exactly because each query contributes once."
        )
    else:
        lines.append("_not applicable to this track_")
    lines.append("")

    lines.append(f"## {SECTION_ORDER[5]}")
    lines.append("")
    if deviations:
        for item in deviations:
            lines.append(f"- {item}")
    else:
        lines.append("- none")
    lines.append("")

    lines.append(f"## {SECTION_ORDER[6]}")
    lines.append("")
    for item in (
        "D32 — eleven retrieval constants, append-only",
        "D33 — retrieval record + separate ledger, closed `claim_scope` allowlist",
        "K15 — required digests, no override",
        "K16 — shared dimension and precision",
        "D6 correction — `k > N` raises rather than clamping (X-C5)",
        f"U1 paired-only relevance · U2 no test-time P1 · U3 diagnostics only · U9 {_SUBSET_N} deferred",
    ):
        lines.append(f"- {item}")
    lines.append("")

    lines.append(f"## {SECTION_ORDER[7]}")
    lines.append("")
    if not verification:
        raise ReportError("verification evidence is empty; a report must carry it")
    for item in verification:
        lines.append(f"- {item}")
    lines.append("")

    lines.append(f"## {SECTION_ORDER[8]}")
    lines.append("")
    if artefacts:
        lines.append("| artefact | digest |")
        lines.append("|---|---|")
        for item in artefacts:
            lines.append(f"| {item.get('path', '')} | `{item.get('sha256', '')}` |")
    else:
        lines.append("_none recorded_")
    lines.append("")
    return "\n".join(lines)


def write_report(path: str | Path, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def report_digest(text: str) -> str:
    import hashlib  # noqa: PLC0415

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_summary(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
