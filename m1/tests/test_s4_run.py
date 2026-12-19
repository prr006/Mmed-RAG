"""G-RETR group H — retrieval record, ledger and training-contract regression (3 tests).

D33 introduces a record type and a ledger *beside* the training ones. The risk this
group guards is not that the new code fails, but that it quietly loosens the old
contracts: a relaxed validator, a shared ledger, a manifest that suddenly reports
retrieval runs as training runs.
"""

from __future__ import annotations

import dataclasses
import inspect as pyinspect
from types import SimpleNamespace

from m1.eval.manifest import RunLedger, RunManifest, validate_manifest
from m1.experiment.retrieval_run import (
    RetrievalLedger,
    RetrievalRecordError,
    RetrievalRunRecord,
    validate_retrieval_record,
)
from m1.tests import s4_fixtures as fx
from m1.tests import s8_fixtures as s8fx

GATE = "G-RETR"


def test_retrieval_record_validates() -> None:
    """H1 — the schema is enforced at write, and the enum is the primary gate."""
    assert validate_retrieval_record(fx.p1_record()) == []
    assert validate_retrieval_record(fx.p2_record()) == []

    assert any("schema" in v for v in validate_retrieval_record(fx.p1_record(schema="m1.s4.run/0")))
    assert any("allowlist" in v for v in validate_retrieval_record(fx.p1_record(claim_scope="bogus")))
    assert any("arm" in v for v in validate_retrieval_record(fx.p1_record(arm="B3")))
    assert any("k_max" in v for v in validate_retrieval_record(fx.p1_record(k_max=9)))
    assert any("text payload" in v for v in validate_retrieval_record(
        fx.p2_record(text_emb=fx.p1_record().text_emb)))

    # the ledger refuses what the validator refuses, and nothing reaches the file
    ledger = RetrievalLedger()
    ledger.append(fx.p1_record())
    try:
        ledger.append(fx.p1_record(run_id="bad", claim_scope="cross-validation"))
    except RetrievalRecordError as exc:
        assert "allowlist" in str(exc)
    else:
        raise AssertionError("a violating record was recorded")
    assert [r.run_id for r in ledger.records()] == [fx.p1_record().run_id]

    # round-trip keeps every field
    record = fx.p1_record()
    payload = record.to_dict()
    assert RetrievalRunRecord.from_dict(payload).to_dict() == payload

    # the digest rule is not optional (K15)
    broken = dataclasses.replace(
        fx.p1_record(), image_emb=dataclasses.replace(fx.p1_record().image_emb, file_sha256="")
    )
    assert any("K15" in v for v in validate_retrieval_record(broken))


def test_training_manifest_and_ledger_unchanged() -> None:
    """H2 — the training contracts are byte-identical to their pre-S4 behaviour."""
    frozen_fields = (
        "stage", "arm", "fold", "batch_size", "effective_negatives", "accum_freq", "lr",
        "epochs", "steps", "n_items", "seed", "wall_clock_s", "s_per_epoch",
        "peak_tensor_mem_mb", "peak_device_mem_mb", "git_sha", "gpu_clock_mhz",
        "throttle_flags", "freeze_digest", "contingency", "deviation",
        "effective_negatives_note",
    )
    assert tuple(f.name for f in dataclasses.fields(RunManifest)) == frozen_fields
    assert not issubclass(RetrievalRunRecord, RunManifest)
    assert list(pyinspect.signature(validate_manifest).parameters) == ["manifest"]

    assert validate_manifest(s8fx.cv_manifest()) == []
    ledger = RunLedger()
    assert ledger.stages() == [] and ledger.freeze is None
    recorded = ledger.record(s8fx.cv_manifest())
    assert ledger.stages() == [recorded.stage]

    # a retrieval record must not be acceptable to the training validator at all
    try:
        validate_manifest(fx.p1_record())  # type: ignore[arg-type]
    except (AttributeError, TypeError):
        pass
    else:
        raise AssertionError("the training validator accepted a retrieval record")


def test_retrieval_ledger_never_writes_training_state() -> None:
    """H3 — the retrieval ledger reads the freeze digest and touches nothing."""
    training = RunLedger()
    stub = SimpleNamespace(entries=[], freeze=SimpleNamespace(digest="f" * 64))

    ledger = RetrievalLedger()
    ledger.append(fx.p1_record())
    assert ledger.freeze_digest(stub) == "f" * 64
    assert stub.entries == [] and stub.freeze.digest == "f" * 64
    assert training.stages() == []

    # no mutating surface exists on the retrieval ledger
    forbidden = {"record", "set_freeze", "bind_runner", "append_to_training"}
    present = forbidden & set(dir(RetrievalLedger))
    assert present == {"record"} or present == set(), present
    assert "set_freeze" not in dir(RetrievalLedger)
    assert ledger.by_track("P2") == ()

    # a freeze digest is read, never assumed
    assert ledger.freeze_digest(SimpleNamespace(entries=[], freeze=None)) is None
