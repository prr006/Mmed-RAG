"""G-RETR — the frozen pair-manifest adapter (``p1_pairs.jsonl`` → ``Pair``).

The manifest is the join between the frozen P1 plan and the scoring code, so every
way it can be wrong gets a test here: wrong row count, duplicate or missing ids,
namespace violations (``query_id != image_row``, ``corpus_id != 10000 + text_row``),
swapped or out-of-plan mappings, schema drift, bad types, and non-canonical ids.
The final test runs the full adapter → ``score_p1`` chain on numeric IDs to prove
the mapping the endpoints see is the one the manifest declared.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from m1 import config
from m1.eval.retrieval import Pair
from m1.experiment import s4_driver as drv
from m1.experiment.p1_manifest import (
    MANIFEST_FIELDS,
    P1ManifestError,
    load_p1_pairs,
    pairs_from_rows,
    plan_preconditions,
    validate_pairs,
)
from m1.retrieval import rank_run as rr

GATE = "G-RETR"


def _plan(n: int = 4, *, track: str = "P1") -> rr.RankingPlan:
    """A plan shaped like the real one: image rows 0..n-1, corpus 10000..10000+n-1."""
    corpus = tuple(range(10_000, 10_000 + n))
    queries = tuple(range(n))
    return rr.RankingPlan(
        track=track,
        corpus_ids=corpus,
        query_ids=queries,
        corpus_artifact_sha256="e" * 64,
        corpus_fingerprint=rr.plan_fingerprint(corpus),
        query_fingerprint=rr.plan_fingerprint(queries),
        config_digest="f" * 64,
        k_store=rr.K_STORE,
        chunk_queries=max(1, n),
    )


def _rows(n: int = 4) -> list[dict]:
    """The identity manifest prepare would emit: query i ↔ text row i."""
    return [
        {
            "filename": f"data_{i:05d}.npz",
            "query_id": i,
            "image_row": i,
            "corpus_id": 10_000 + i,
            "text_row": i,
        }
        for i in range(n)
    ]


def _expect(fn, *args, **kwargs) -> P1ManifestError:
    try:
        fn(*args, **kwargs)
    except P1ManifestError as exc:
        return exc
    raise AssertionError(f"{getattr(fn, '__name__', fn)} accepted an invalid manifest")


def test_valid_manifest_loads_in_plan_order() -> None:
    plan = _plan()
    pairs = pairs_from_rows(_rows(), plan=plan)
    assert [p.query for p in pairs] == ["0", "1", "2", "3"]
    assert [p.document for p in pairs] == ["10000", "10001", "10002", "10003"]

    # input order never matters: shuffled rows produce the plan-ordered pairs
    shuffled = [_rows()[2], _rows()[0], _rows()[3], _rows()[1]]
    assert pairs_from_rows(shuffled, plan=plan) == pairs


def test_plan_preconditions_refuse_non_p1_plans() -> None:
    assert plan_preconditions(_plan()) == 10_000
    exc = _expect(plan_preconditions, _plan(track="P2"))
    assert "P1 artefact" in str(exc)

    # the id-space overlap a pair-join would break is already refused at plan
    # construction (D17): RankingPlan itself raises before any adapter sees it
    try:
        rr.RankingPlan(
            track="P1",
            corpus_ids=(10_000, 10_001),
            query_ids=(10_000, 5),
            corpus_artifact_sha256="e" * 64,
            corpus_fingerprint=rr.plan_fingerprint((10_000, 10_001)),
            query_fingerprint=rr.plan_fingerprint((10_000, 5)),
            config_digest="f" * 64,
            k_store=rr.K_STORE,
            chunk_queries=1,
        )
    except rr.RankRunError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("an overlapping id space produced a plan")


def test_row_count_must_match_the_plan() -> None:
    plan = _plan(4)
    exc = _expect(pairs_from_rows, _rows(3), plan=plan)
    assert "exactly 4" in str(exc)
    exc = _expect(pairs_from_rows, _rows(4) + [_rows(4)[0]], plan=plan)
    assert "exactly 4" in str(exc)
    # for the actual prepared plan that number is 7,000
    assert config.TEXT_COUNT == 7_000


def test_namespace_relations_are_enforced() -> None:
    plan = _plan()

    rows = _rows()
    rows[1]["query_id"] = 1
    rows[1]["image_row"] = 9  # query_id != image_row
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "query_id" in str(exc) and "image_row" in str(exc)

    rows = _rows()
    rows[2]["corpus_id"] = 10_003  # no longer base + text_row (text_row is 2)
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "base" in str(exc)

    rows = _rows()
    rows[0]["text_row"] = 4  # out of [0, 4)
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "text_row" in str(exc)

    rows = _rows()
    rows[0]["image_row"] = 4
    rows[0]["query_id"] = 4
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "image_row" in str(exc)


def test_duplicate_missing_and_extra_ids_are_refused() -> None:
    plan = _plan()

    rows = _rows()
    rows[3] = dict(rows[2])  # duplicate query_id, corpus_id and filename
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "duplicate" in str(exc)

    rows = _rows()
    rows[3] = dict(rows[3], query_id=7, image_row=7)  # query outside the plan
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "not a planned query row" in str(exc)

    rows = _rows()
    rows[3] = dict(rows[3], corpus_id=10_007, text_row=7)  # corpus row outside the plan
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "text_row" in str(exc)

    # filename shared by two rows
    rows = _rows()
    rows[3] = dict(rows[3], filename=rows[0]["filename"])
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "duplicate filename" in str(exc)

    # same ids re-appearing under a different filename is still a duplicate
    rows = _rows()
    rows[3] = dict(rows[2], filename="other.npz")
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "duplicate" in str(exc)


def test_schema_and_type_drift_is_refused() -> None:
    plan = _plan()

    rows = _rows()
    del rows[0]["text_row"]  # missing key
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "missing" in str(exc)

    rows = _rows()
    rows[0]["note"] = "extra"  # unexpected key
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "unexpected" in str(exc)

    rows = _rows()
    rows[0]["query_id"] = "0"  # digit-string, not int
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "integer" in str(exc)

    rows = _rows()
    rows[0]["corpus_id"] = True  # bool is not an id
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "integer" in str(exc)

    rows = _rows()
    rows[0]["filename"] = ""  # empty filename
    exc = _expect(pairs_from_rows, rows, plan=plan)
    assert "filename" in str(exc)

    bad_shape = _rows()
    bad_shape[2] = "not an object"
    exc = _expect(pairs_from_rows, bad_shape, plan=plan)
    assert "JSON object" in str(exc)


def test_load_p1_pairs_rejects_bad_files() -> None:
    plan = _plan()
    with tempfile.TemporaryDirectory() as tmp:
        missing = Path(tmp) / "nope.jsonl"
        exc = _expect(load_p1_pairs, missing, plan=plan)
        assert "not found" in str(exc)

        blank = Path(tmp) / "blank.jsonl"
        blank.write_bytes(b"\n")
        exc = _expect(load_p1_pairs, blank, plan=plan)
        assert "blank line" in str(exc)

        broken = Path(tmp) / "broken.jsonl"
        broken.write_bytes(b"{not json}\n")
        exc = _expect(load_p1_pairs, broken, plan=plan)
        assert "invalid JSON" in str(exc)

        # a well-formed file round-trips
        good = Path(tmp) / "p1_pairs.jsonl"
        body = "\n".join(json.dumps(r, sort_keys=True) for r in _rows()) + "\n"
        good.write_bytes(body.encode("utf-8"))
        pairs = load_p1_pairs(good, plan=plan)
        assert len(pairs) == 4 and pairs[0] == Pair(query="0", document="10000")


def test_validate_pairs_contract_shared_with_score_p1() -> None:
    plan = _plan()
    good = [
        Pair(query="0", document="10000"),
        Pair(query="1", document="10001"),
        Pair(query="2", document="10002"),
        Pair(query="3", document="10003"),
    ]
    assert list(validate_pairs(good, plan)) == good

    # one pair per query
    exc = _expect(validate_pairs, good[:3] + [good[0]], plan)
    assert "more than one pair" in str(exc)

    # missing planned query
    exc = _expect(validate_pairs, good[:3], plan)
    assert "have no pair" in str(exc)

    # query outside the plan
    stray = good[:3] + [Pair(query="9", document="10003")]
    exc = _expect(validate_pairs, stray, plan)
    assert "outside the plan" in str(exc)

    # document outside the corpus block
    oob = good[:3] + [Pair(query="3", document="10009")]
    exc = _expect(validate_pairs, oob, plan)
    assert "not in the planned corpus" in str(exc)

    # the same document paired twice
    twice = [good[0], good[1], good[2], Pair(query="3", document="10000")]
    exc = _expect(validate_pairs, twice, plan)
    assert "paired more than once" in str(exc)

    # non-canonical ids
    lead = [Pair(query="00", document="10000"), good[1], good[2], good[3]]
    exc = _expect(validate_pairs, lead, plan)
    assert "canonical" in str(exc)

    # non-numeric ids
    name = [Pair(query="data.npz", document="10000"), good[1], good[2], good[3]]
    exc = _expect(validate_pairs, name, plan)
    assert "decimal" in str(exc)


def test_manifest_to_scoring_integration_with_numeric_ids() -> None:
    """Adapter → score_p1: endpoints derived from the manifest's mapping, miss included.

    16 queries (the smallest shape that ranks with the frozen ``k_store=15``).
    Vectors give a known ranking: cosine 1 with corpus position 0, 0 with
    everything else, ties broken by ascending id — so the stored top-15 is
    exactly corpus positions 0–14. The identity manifest pairs every query with
    its own text row, which puts query 15's paired document at rank 16: absent
    from the stored window, a legitimate miss, while the other 15 pairs land at
    ranks 1–15. Every endpoint value is hand-computed from those ranks.
    """
    n = 16
    plan = _plan(n)
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "p1_pairs.jsonl"
        body = "\n".join(json.dumps(r, sort_keys=True) for r in _rows(n)) + "\n"
        manifest.write_bytes(body.encode("utf-8"))
        pairs = load_p1_pairs(manifest, plan=plan)
        assert len(pairs) == n

        dim = 8
        corpus: dict[int, list[float]] = {}
        for position, item in enumerate(plan.corpus_ids):
            row = [0.0] * dim
            row[0 if position == 0 else 1] = 1.0
            corpus[item] = row
        queries = {q: [1.0] + [0.0] * (dim - 1) for q in plan.query_ids}

        driver = drv.S4Driver(plan=plan, directory=Path(tmp) / "run")
        result = driver.rank(corpus_vectors=corpus, query_vectors=queries)
        assert result["state"] == "complete"
        rankings, _meta = driver.load()

        summary = driver.score_p1(
            {str(k): v for k, v in rankings.items()}, pairs, expected_pairs=n
        )
        # ranks: query r → rank r+1 for r = 0..14; query 15 → absent (rank 16)
        assert summary["pairs"] == n
        assert summary["n_queries"] == n, "the miss stays in the denominator"
        assert summary["endpoints"]["recall@1"] == 1 / n
        assert summary["endpoints"]["recall@5"] == 5 / n
        assert summary["endpoints"]["recall@10"] == 10 / n
        expected_mrr = sum(1 / r for r in range(1, 11)) / n
        assert abs(summary["endpoints"]["mrr@10"] - expected_mrr) < 1e-12
        dist = summary["rank_distribution"]
        assert dist["rank1"] == 1
        assert dist["rank2_5"] == 4
        assert dist["rank6_10"] == 5
        assert dist["beyond10"] == 6, "ranks 11–15 plus the absent report"

        # a tampered manifest (two corpus ids swapped, text rows left in place)
        # breaks the namespace relation corpus_id == base + text_row and is
        # refused before any number is produced
        swapped = _rows(n)
        swapped[1]["corpus_id"], swapped[2]["corpus_id"] = (
            swapped[2]["corpus_id"],
            swapped[1]["corpus_id"],
        )
        exc = _expect(pairs_from_rows, swapped, plan=plan)
        assert "base" in str(exc)


def test_filename_bindings_catch_swapped_mappings() -> None:
    """With records + text-order bindings, a text-row swap is detectable."""
    plan = _plan()
    image_names = {i: f"data_{i:05d}.npz" for i in range(4)}
    text_names = {i: f"data_{i:05d}.npz" for i in range(4)}  # identity text order

    # clean rows pass with bindings
    pairs = pairs_from_rows(
        _rows(), plan=plan, image_filenames=image_names, text_filenames=text_names
    )
    assert len(pairs) == 4

    # swap text rows 1 and 2 (rows stay internally consistent: corpus_id = base + text_row)
    swapped = _rows()
    swapped[1]["text_row"], swapped[2]["text_row"] = 2, 1
    swapped[1]["corpus_id"], swapped[2]["corpus_id"] = 10_002, 10_001
    exc = _expect(
        pairs_from_rows,
        swapped,
        plan=plan,
        image_filenames=image_names,
        text_filenames=text_names,
    )
    assert "swapped or misjoined" in str(exc)

    # a filename that does not belong to the image row
    wrong_image = _rows()
    wrong_image[0]["filename"] = "intruder.npz"
    exc = _expect(
        pairs_from_rows,
        wrong_image,
        plan=plan,
        image_filenames=image_names,
        text_filenames=text_names,
    )
    assert "records entry" in str(exc)

    # a text row with no binding is refused rather than trusted
    exc = _expect(
        pairs_from_rows,
        _rows(),
        plan=plan,
        image_filenames=image_names,
        text_filenames={0: "data_00000.npz"},
    )
    assert "no annotation filename" in str(exc)


def test_manifest_fields_are_the_frozen_schema() -> None:
    assert MANIFEST_FIELDS == ("filename", "query_id", "image_row", "corpus_id", "text_row")
