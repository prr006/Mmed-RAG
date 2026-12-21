"""Training protocol tests — specs, label-free fold pairs, checkpoints, preflight.

GATE: G-TRAIN. Stdlib harness (no pytest, no fixtures): temp dirs come from
``tempfile``, captured output from ``redirect_stdout``. Everything here is
stdlib (D29); the torch loop is exercised only through its refusal path.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from m1 import config
from m1.data.schema import M1Error
from m1.eval.partition import make_folds
from m1.train import protocol as P
from m1.tests.s4_fixtures import records as records_fixture

GATE = "G-TRAIN"


def _raises(exc_type, fn, *, match: str | None = None):
    """The suite's exception assertion (pytest is not installed here)."""
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _tmp() -> Path:
    return Path(tempfile.mkdtemp(prefix="m1-train-"))


def _spec(**over) -> P.TrainSpec:
    base = {"fold": 0, "temperature": 0.07}
    base.update(over)
    return P.TrainSpec(**base)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# spec
# --------------------------------------------------------------------------- #
def test_spec_defaults_are_the_approved_config() -> None:
    spec = _spec()
    assert spec.batch_size == config.BATCH_SIZE
    assert spec.lr == config.LR
    assert spec.epochs == config.EPOCHS
    assert spec.resolved_seed == config.FOLD_SEEDS[0]
    assert spec.effective_negatives == spec.batch_size


def test_accumulation_does_not_inflate_negatives() -> None:
    # K04: accum_freq=4 must NOT be reported as 4x the negatives.
    spec = _spec(accum_freq=4)
    assert spec.effective_negatives == spec.batch_size


def test_temperature_is_required_and_must_be_positive() -> None:
    _raises(P.TrainingProtocolError, lambda: P.TrainSpec.from_dict({"fold": 0}))
    assert any("temperature" in v for v in _spec(temperature=-1).validate())
    assert any("temperature" in v for v in _spec(temperature=0).validate())
    assert any("temperature" in v for v in _spec(temperature="fast").validate())  # type: ignore[arg-type]


def test_non_default_epochs_needs_a_deviation() -> None:
    violations = _spec(epochs=5).validate()
    assert any("deviation" in v for v in violations)
    assert _spec(epochs=5, deviation="paper A.1.2 alternative schedule").validate() == []


def test_pre_registered_batch_ladder_does_not_need_a_deviation() -> None:
    # D20: 96 with the linear-scaled lr is pre-registered, not a deviation.
    assert _spec(batch_size=96, lr=7.5e-5).validate() == []
    assert any("linear-scaling" in v for v in _spec(batch_size=96, lr=1e-4).validate())
    assert any("ladder" in v for v in _spec(batch_size=33, lr=1e-4).validate())


def test_fold_and_seed_are_guarded() -> None:
    assert any("fold" in v for v in _spec(fold=config.N_FOLDS).validate())
    assert any("fold" in v for v in _spec(fold="0").validate())  # type: ignore[arg-type]
    assert any("seed" in v for v in _spec(seed=0).validate())
    assert _spec(seed=42).resolved_seed == 42


def test_spec_digest_is_stable_and_sensitive() -> None:
    a, b = _spec(), _spec()
    assert a.digest() == b.digest()
    assert _spec(fold=1).digest() != a.digest()
    assert _spec(temperature=0.1).digest() != a.digest()


def test_spec_from_dict_roundtrip_and_unknown_fields() -> None:
    spec = _spec(deviation="D20 batch ladder")
    again = P.TrainSpec.from_dict(spec.to_dict())
    assert again.digest() == spec.digest()
    _raises(
        P.TrainingProtocolError,
        lambda: P.TrainSpec.from_dict({"fold": 0, "temperature": 0.07, "nope": 1}),
        match="unknown spec field",
    )
    _raises(P.TrainingProtocolError, lambda: P.TrainSpec.from_dict({"fold": 0}))


# --------------------------------------------------------------------------- #
# annotations reader (label-free by construction)
# --------------------------------------------------------------------------- #
def _annotations(path: Path, rows) -> Path:
    lines = ["filename,use,glaucoma,gpt4_summary"]
    for filename, use, label, text in rows:
        lines.append(f"{filename},{use},{label},{text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_read_training_texts_returns_only_filename_and_summary() -> None:
    path = _annotations(
        _tmp() / "annotations.csv",
        [
            ("a.png", "training", 1, "report a"),
            ("b.png", "validation", 0, "report b"),
            ("c.png", "Training", 1, "report c"),
        ],
    )
    texts = P.read_training_texts(path)
    assert texts == {"a.png": "report a", "c.png": "report c"}
    # the glaucoma column exists in the file but is not part of the mapping
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in texts.items())
    assert "1" not in texts.values()


def test_read_training_texts_refuses_missing_columns_and_duplicates() -> None:
    root = _tmp()
    no_summary = root / "nosummary.csv"
    no_summary.write_text("filename,use,glaucoma\na.png,training,1\n", encoding="utf-8")
    _raises(P.TrainingProtocolError, lambda: P.read_training_texts(no_summary),
            match="gpt4_summary")
    dup = root / "dup.csv"
    dup.write_text(
        "filename,use,glaucoma,gpt4_summary\n"
        "a.png,training,1,x\na.png,training,1,y\n",
        encoding="utf-8",
    )
    _raises(P.TrainingProtocolError, lambda: P.read_training_texts(dup),
            match="duplicate filename")
    _raises(P.TrainingProtocolError, lambda: P.read_training_texts(root / "absent.csv"),
            match="not found")


# --------------------------------------------------------------------------- #
# fold pairs
# --------------------------------------------------------------------------- #
def _pair_fixture(root: Path, *, n_train=20, n_val=3):
    records = records_fixture(n_train, n_val, 0)
    rows = []
    for entry in records.entries:
        use = "training" if str(entry.split) == config.TRAIN else "validation"
        rows.append((entry.filename, use, str(entry.row % 2), f"text of {entry.filename}"))
    path = _annotations(root / "annotations.csv", rows)
    texts = P.read_training_texts(path)
    train_ids = [e.row for e in records.entries if str(e.split) == config.TRAIN]
    labels = {i: i % 2 for i in train_ids}
    plan = make_folds(
        sorted(train_ids),
        labels=labels if config.PARTITION_STRATEGY == "stratified" else None,
    )
    return records, path, texts, plan


def test_fold_pairs_are_label_free_train_only_and_disjoint() -> None:
    records, _path, texts, plan = _pair_fixture(_tmp())
    pairs = P.fold_training_pairs(
        records=records, fold_plan=plan, fold=0, training_texts=texts
    )
    pairs.assert_label_free()                     # structural: no label field
    split = plan.training_split(0)
    assert pairs.n_items == len(split)            # every training id, once
    names = {f for f, _ in pairs.pairs}
    assert names == {records.entries[i].filename for i in split.item_ids}
    # the held-out half of this fold is queries, never training pairs
    assert not names & set(pairs.eval_queries)
    # validation rows exist in the fixture and are absent from both halves
    val_names = {e.filename for e in records.entries if str(e.split) == config.VAL}
    assert not names & val_names
    assert not set(pairs.eval_queries) & val_names
    assert all(text for _, text in pairs.pairs)


def test_fold_pairs_refuse_a_validation_id_inside_the_plan() -> None:
    # belt and braces: even a fold plan built by hand over a val row is refused
    records, _path, texts, plan = _pair_fixture(_tmp())
    val_row = next(e.row for e in records.entries if str(e.split) == config.VAL)
    train_rows = [e.row for e in records.entries if str(e.split) == config.TRAIN]
    poisoned = make_folds(
        sorted(train_rows + [val_row]),
        labels={i: i % 2 for i in train_rows + [val_row]}
        if config.PARTITION_STRATEGY == "stratified"
        else None,
    )
    _raises(
        M1Error,
        lambda: P.fold_training_pairs(
            records=records, fold_plan=poisoned, fold=0, training_texts=texts
        ),
        match="only training rows",
    )


def test_fold_pairs_refuse_missing_text_and_bad_fold() -> None:
    records, _path, texts, plan = _pair_fixture(_tmp())
    first = records.entries[plan.train_ids(0)[0]].filename
    thinned = dict(texts)
    thinned.pop(first)
    _raises(
        P.TrainingProtocolError,
        lambda: P.fold_training_pairs(
            records=records, fold_plan=plan, fold=0, training_texts=thinned
        ),
        match="no gpt4_summary",
    )
    _raises(  # PartitionError from _fold — an M1Error either way
        M1Error,
        lambda: P.fold_training_pairs(
            records=records, fold_plan=plan, fold=config.N_FOLDS,
            training_texts=texts,
        ),
    )
    # an id the records table has never heard of is refused by name
    orphan_ids = [900, 901, 902, 903, 904]
    orphan_plan = make_folds(
        orphan_ids,
        labels={i: i % 2 for i in orphan_ids}
        if config.PARTITION_STRATEGY == "stratified"
        else None,
    )
    _raises(
        P.TrainingProtocolError,
        lambda: P.fold_training_pairs(
            records=records, fold_plan=orphan_plan, fold=0, training_texts=texts
        ),
        match="no records entry",
    )


# --------------------------------------------------------------------------- #
# checkpoint integrity
# --------------------------------------------------------------------------- #
def test_checkpoint_manifest_roundtrip_and_tamper() -> None:
    root = _tmp()
    checkpoint = root / "fold0.pt"
    checkpoint.write_bytes(b"weights-v1")
    spec = _spec()
    manifest_path = P.write_checkpoint_manifest(
        root, checkpoint_path=checkpoint, spec=spec, code_sha="abc123", n_items=16
    )
    manifest = P.verify_checkpoint_manifest(
        manifest_path, checkpoint_path=checkpoint, spec=spec
    )
    assert manifest.fold == 0 and manifest.code_sha == "abc123"
    assert manifest.spec_digest == spec.digest()

    checkpoint.write_bytes(b"weights-v2")        # silent overwrite of a checkpoint
    _raises(
        P.TrainingProtocolError,
        lambda: P.verify_checkpoint_manifest(
            manifest_path, checkpoint_path=checkpoint, spec=spec
        ),
        match="the file changed",
    )

    checkpoint.write_bytes(b"weights-v1")
    _raises(
        P.TrainingProtocolError,
        lambda: P.verify_checkpoint_manifest(
            manifest_path, checkpoint_path=checkpoint, spec=_spec(fold=1)
        ),
        match="wrong config",
    )
    bad = root / "bad.manifest.json"
    bad.write_text("{not json", encoding="utf-8")
    _raises(
        P.TrainingProtocolError,
        lambda: P.verify_checkpoint_manifest(bad, checkpoint_path=checkpoint, spec=spec),
        match="unreadable",
    )
    _raises(
        P.TrainingProtocolError,
        lambda: P.verify_checkpoint_manifest(
            root / "absent.json", checkpoint_path=checkpoint, spec=spec
        ),
        match="not found",
    )


def test_write_checkpoint_manifest_needs_a_real_file() -> None:
    root = _tmp()
    _raises(
        P.TrainingProtocolError,
        lambda: P.write_checkpoint_manifest(
            root, checkpoint_path=root / "ghost.pt", spec=_spec(),
            code_sha="x", n_items=1,
        ),
        match="not found",
    )


# --------------------------------------------------------------------------- #
# environment preflight
# --------------------------------------------------------------------------- #
def test_preflight_reports_facts_and_never_raises() -> None:
    report = P.preflight_training_environment()
    assert set(report) >= {"ok", "missing", "probes", "vram_note"}
    assert report["ok"] is (not report["missing"])
    if report["missing"]:
        assert "torch" in report["missing"] or "open_clip" in report["missing"]
    assert "4 GB" in report["vram_note"]
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        assert report["ok"] is False and "torch" in report["missing"]


def test_train_refusal_names_what_is_missing() -> None:
    from m1.train.contrastive import TrainingEnvironmentError, require_training_env

    # Outcome-based, not find_spec-based: ``require_training_env`` needs the
    # whole stack (torch + open_clip + PIL), so keying this branch on torch
    # alone fails on any machine with a partial training stack. Either the
    # stack is complete here (and the importable torch module comes back) or
    # the refusal names what is missing — both are asserted for real.
    try:
        env = require_training_env()
    except TrainingEnvironmentError as exc:
        assert "nothing was trained" in str(exc)
        assert any(name in str(exc) for name in ("torch", "open_clip", "PIL")), exc
    else:
        assert "torch" in env


def test_contrastive_trainer_refuses_a_bad_spec_before_any_import() -> None:
    from m1.train.contrastive import ContrastiveTrainer

    _raises(
        P.TrainingProtocolError,
        lambda: ContrastiveTrainer(
            _spec(epochs=1),                      # undeclared deviation
            None,                                 # type: ignore[arg-type]
            image_root=".",
            base_checkpoint=None,
            work_dir=".",
            code_sha="x",
        ),
        match="spec refuses",
    )
