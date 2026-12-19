"""S2 gate — the annotation adapter (G-SPLIT + reconciliation).

Data-free and GPU-free by construction: every case is a synthetic file that
reproduces a verified quirk of the release.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from m1 import config
from m1.data import annotations as ann
from m1.data.schema import ReservedSplitError, SchemaError
from m1.tests import fixtures

GATE = "G-SPLIT"


# --------------------------------------------------------------------------- #
# Reader robustness
# --------------------------------------------------------------------------- #
def test_reader_accepts_all_three_release_layouts() -> None:
    for layout in ("jsonl", "concatenated_pretty", "array"):
        with fixtures.temp_json(fixtures.IMAGE_RECORDS, layout=layout) as path:
            records = ann.read_records(path)
        assert len(records) == len(fixtures.IMAGE_RECORDS), f"{layout}: {len(records)} records"


def test_reader_rejects_corrupt_json() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.json"
        path.write_text('{"id": 1} {"id": 2,}', encoding="utf-8")
        try:
            ann.read_concatenated_json(path)
        except SchemaError:
            return
    raise AssertionError("corrupt JSON was accepted silently")


# --------------------------------------------------------------------------- #
# Id normalisation (the int/str hazard that used to raise TypeError)
# --------------------------------------------------------------------------- #
def test_normalise_id_handles_int_str_and_filenames() -> None:
    assert ann.normalise_id(8003) == 8003
    assert ann.normalise_id("8003") == 8003
    assert ann.normalise_id("data_08003.npz") == 8003
    assert ann.normalise_id(8003.0) == 8003
    for bad in (True, None, "", "abc", 8003.5):
        try:
            ann.normalise_id(bad)
        except SchemaError:
            continue
        raise AssertionError(f"normalise_id accepted {bad!r}")


# --------------------------------------------------------------------------- #
# D03 / K11 — the reserved split
# --------------------------------------------------------------------------- #
def test_reserved_split_is_refused_by_default() -> None:
    payload = [{"id": 7001, "use": "validation", "glaucoma": 0, "report": "x", "gpt4_summary": "x"}]
    with fixtures.temp_json(payload) as path:
        try:
            ann.load_images(path)
        except ReservedSplitError:
            pass
        else:
            raise AssertionError("validation split was loaded without allow_val=True")
        records = ann.load_images(path, allow_val=True)
    assert records[0].split == config.VAL


def test_guard_split_matches_config() -> None:
    assert config.guard_split("test") == config.TEST
    assert config.guard_split("Train") == config.TRAIN
    for name in ("val", "validation"):
        try:
            config.guard_split(name)
        except config.ConfigError:
            continue
        raise AssertionError(f"{name} was not guarded")


# --------------------------------------------------------------------------- #
# Contract violations must be loud
# --------------------------------------------------------------------------- #
def test_report_summary_divergence_is_refused() -> None:
    payload = [{"id": 5, "use": "training", "report": "a", "gpt4_summary": "b"}]
    with fixtures.temp_json(payload) as path:
        try:
            ann.load_images(path)
        except SchemaError as exc:
            assert "retrieval target is ambiguous" in str(exc)
            return
    raise AssertionError("report != gpt4_summary was accepted")


def test_duplicate_id_is_refused() -> None:
    payload = [{"id": 5, "use": "training"}, {"id": "5", "use": "training"}]
    with fixtures.temp_json(payload) as path:
        try:
            ann.load_images(path)
        except SchemaError as exc:
            assert "duplicate" in str(exc)
            return
    raise AssertionError("duplicate id was accepted")


def test_bad_label_value_is_refused() -> None:
    payload = [{"id": 5, "use": "training", "glaucoma": 2}]
    with fixtures.temp_json(payload) as path:
        try:
            ann.load_images(path)
        except SchemaError:
            return
    raise AssertionError("glaucoma=2 was accepted")


def test_missing_id_is_refused() -> None:
    payload = [{"use": "training", "report": "x"}]
    with fixtures.temp_json(payload) as path:
        try:
            ann.load_images(path)
        except SchemaError:
            return
    raise AssertionError("record without id was accepted")


# --------------------------------------------------------------------------- #
# Answer hygiene (X2) — normalisation must be lexical, never semantic
# --------------------------------------------------------------------------- #
def test_answer_normalisation_is_lexical_only() -> None:
    assert ann.normalise_answer("Yes.") == "yes"
    assert ann.normalise_answer("YES") == "yes"
    assert ann.normalise_answer(" yes \n") == "yes"
    assert ann.normalise_answer("No.") == "no"
    assert ann.normalise_answer("Cannot tell.") == "cannot tell"
    assert ann.normalise_answer(None) == ""
    # the 23 upstream non-canonical answers must never be coerced to yes/no
    assert "cannot tell" not in config.CANONICAL_ANSWERS


def test_vqa_loading_and_histogram() -> None:
    with fixtures.temp_json(fixtures.VQA_RECORDS) as path:
        vqa = ann.load_vqa(path)
    hist = ann.enumerate_answers(vqa)
    assert hist["yes"] == 2 and hist["no"] == 1 and hist["cannot tell"] == 1
    assert sum(1 for r in vqa if not r.is_canonical) == 1


# --------------------------------------------------------------------------- #
# Reconciliation
# --------------------------------------------------------------------------- #
def test_summary_counts_match_the_fixture() -> None:
    with fixtures.temp_json(fixtures.IMAGE_RECORDS) as path:
        images = ann.load_images(path)
    with fixtures.temp_json(fixtures.VQA_RECORDS) as path:
        vqa = ann.load_vqa(path)
    got = ann.summarise(images, vqa).as_dict()

    assert got["images"] == 4
    assert got["by_split"] == {"test": 2, "training": 2}
    assert got["labelled"] == 4
    assert got["with_report"] == 4 and got["with_summary"] == 4
    assert got["vqa_items"] == 4
    assert got["vqa_images"] == 2
    assert got["vqa_yes"] == 2 and got["vqa_no"] == 1 and got["vqa_noncanonical"] == 1


def test_expected_counts_are_internally_consistent() -> None:
    exp = config.EXPECTED_COUNTS
    assert exp["vqa_yes"] + exp["vqa_no"] + exp["vqa_noncanonical"] == exp["vqa_items"]
    assert exp["glaucoma_test_pos"] + exp["glaucoma_test_neg"] == exp["test_images"]
    assert exp["test_images"] < exp["test_images_full"]


def test_split_disjointness_is_enforced() -> None:
    with fixtures.temp_json(fixtures.IMAGE_RECORDS) as path:
        images = ann.load_images(path)
    train = [r for r in images if r.split == config.TRAIN]
    test = [r for r in images if r.split == config.TEST]
    ann.check_disjoint(train, test, label="corpus/test")
    try:
        ann.check_disjoint(train, train + test, label="self")
    except SchemaError as exc:
        assert "overlap" in str(exc)
        return
    raise AssertionError("overlap was not detected")


def test_metadata_absent_is_not_unknown() -> None:
    payload = [
        {"id": 1, "use": "training", "race": "White"},
        {"id": 2, "use": "training", "race": "Unknown"},
        {"id": 3, "use": "training"},
    ]
    with fixtures.temp_json(payload) as path:
        images = ann.load_images(path)
    assert images[0].race == "White"
    assert images[1].race == "Unknown"
    assert images[2].race is None  # absent, distinct from the literal "Unknown" (K07)
