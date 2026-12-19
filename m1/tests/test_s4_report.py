"""G-RETR — report rendering refuses unsupported claims (S4.5).

A report is the artefact that gets quoted, so the renderer is the last place to catch a
number that has no digest behind it, a diagnostic dressed as an endpoint, or a claim
scope that was never approved.
"""

from __future__ import annotations

from m1 import config
from m1.data.schema import M1Error
from m1.eval import retrieval_metrics as rm
from m1.eval import report as rep
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


def _provenance() -> dict:
    return {
        "image_emb": fx.payload_ref(10_000),
        "records": {"path": "/derived/records.csv", "file_sha256": "c" * 64, "count": 10_000},
        "checkpoint": {"identifier": "RN50-CC12M", "sha256": "d" * 64, "verified": True},
        "text_emb": fx.payload_ref(config.TEXT_COUNT, name="text_embeddings.npy", digest="9" * 64),
    }


def _summary(track: str = "P1") -> dict:
    if track == "P1":
        return {
            "claim_scope": "frozen_alignment",
            "n_queries": 7_000,
            "endpoints": {key: 0.5 for key in rm.ENDPOINT_KEYS},
            "diagnostics": {"ndcg@10": 0.42},
        }
    return {"claim_scope": "knn_confirmatory", "n_queries": 2_000, "auroc": 0.61}


def test_report_carries_digests_scope_and_the_713_note() -> None:
    """The rendered report names every digest, states the claim, and retires the 713 endpoint."""
    text = rep.render_report(
        track="P1",
        summary=_summary(),
        provenance=_provenance(),
        verification=["make m1-verify: 339 tests, 8 gates, 0 failures"],
        deviations=["text tower ran at batch 32 (recorded deviation)"],
    )
    assert "frozen_alignment" in text
    flat = text.replace("**", "")
    assert "not cross-validation" in flat
    assert "not a generalization estimate" in flat
    for digest in ("a" * 64, "c" * 64, "d" * 64, "9" * 64):
        assert digest in text, "every input digest must appear in the report"
    assert "inactive" in text and "713" in text
    assert config.SUBSET_713 not in text, "the retired subset name must not be cited"
    assert "Exploratory only" in text
    assert "mrr@10" in text
    assert "recorded deviation" in text


def test_report_refuses_missing_digest() -> None:
    """No records digest, no report."""
    provenance = _provenance()
    provenance["records"]["file_sha256"] = ""
    try:
        rep.render_report(track="P1", summary=_summary(), provenance=provenance, verification=["x"])
    except rep.ReportError as exc:
        assert "records digest missing" in str(exc)
    else:
        raise AssertionError("a report rendered without a records digest")


def test_report_refuses_diagnostic_among_endpoints() -> None:
    """A leaked diagnostic key stops the report instead of being printed as a result."""
    summary = _summary()
    summary["endpoints"]["ndcg@10"] = 0.42
    try:
        rep.render_report(track="P1", summary=summary, provenance=_provenance(), verification=["x"])
    except M1Error:
        pass
    else:
        raise AssertionError("a report rendered with a diagnostic among the endpoints")


def test_report_refuses_scope_track_mismatch() -> None:
    """A P1 report cannot carry the P2 confirmatory scope."""
    summary = _summary("P2")
    summary["claim_scope"] = "knn_confirmatory"
    try:
        rep.render_report(track="P1", summary=summary, provenance=_provenance(), verification=["x"])
    except rep.ReportError as exc:
        assert "frozen_alignment" in str(exc)
    else:
        raise AssertionError("a P1 report carried the P2 claim scope")

    bad = _summary("P2")
    bad["claim_scope"] = "internal_smoke"
    try:
        rep.render_report(track="P2", summary=bad, provenance=_provenance(), verification=["x"])
    except rep.ReportError as exc:
        assert "allowlist" in str(exc) or "outside" in str(exc)
    else:
        raise AssertionError("a report rendered with an unapproved claim scope")


def test_report_requires_verification_evidence() -> None:
    """A report without verification evidence is not a report."""
    try:
        rep.render_report(track="P1", summary=_summary(), provenance=_provenance(), verification=[])
    except rep.ReportError as exc:
        assert "verification" in str(exc)
    else:
        raise AssertionError("a report rendered with no verification evidence")


def test_report_is_deterministic() -> None:
    """Identical evidence renders identical bytes, so a report can be diffed."""
    first = rep.render_report(
        track="P1", summary=_summary(), provenance=_provenance(), verification=["v1", "v2"]
    )
    second = rep.render_report(
        track="P1", summary=_summary(), provenance=_provenance(), verification=["v1", "v2"]
    )
    assert first == second
    assert rep.report_digest(first) == rep.report_digest(second)
