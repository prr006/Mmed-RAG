"""The saved near-duplicate pairs and groups: complete, stable and unrounded.

GATE: G-MULTI. The pairs here are written by hand or come from drawn pictures. What real
groups look like is in the files that ``benchmark-duplicates --diagnostics`` writes.
"""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from pathlib import Path

from m1.multidomain import duplicate_report as D
from m1.multidomain.duplicates import connected, largest_group
from m1.multidomain.schema import MultiDomainError, read_json, read_jsonl
from m1.tests.test_duplicates import altered
from m1.tests.test_multidomain import needs, picture, project, refuses

GATE = "G-MULTI"
FILES = (D.PAIRS, D.IMAGES, D.REPORT)

#: a-b-c-d is a chain whose ends were never tied; e-f is apart; g and h are alone.
PAIRS = [("a", "b", 0.9), ("b", "c", 0.4000000059604645), ("c", "d", 0.7123456597328186),
         ("e", "f", 0.55)]
SPLIT = {"a": "train", "b": "test", "c": "train", "d": "train", "e": "val", "f": None,
         "g": "test", "h": "train"}


def images(names="abcdefgh"):
    return {n: {"image_path": f"Training/{n}.npz::scan", "split": SPLIT[n],
                "image_checksum": hashlib.sha256((n if n != "b" else "a").encode()).hexdigest()}
            for n in names}


def written(rows, pairs, **options):
    """The report, the lines of the two other files, and the bytes of all three."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "new"
        report = D.write_report(out, "d", rows, pairs, **options)
        assert report == read_json(out / D.REPORT)
        raw = {f: (out / f).read_bytes() for f in FILES}
        assert sorted(p.name for p in out.iterdir()) == sorted(FILES)
        assert report["files"] == {f: hashlib.sha256(raw[f]).hexdigest() for f in FILES[:2]}
        return report, read_jsonl(out / D.PAIRS), read_jsonl(out / D.IMAGES), raw


def test_groups_form_through_other_members_and_stay_apart_otherwise() -> None:
    assert connected("hgfedcba", PAIRS) == [["a", "b", "c", "d"], ["e", "f"], ["g"], ["h"]]
    assert largest_group(PAIRS) == 4 and largest_group([]) == 1
    # Two groups that a later pair joins, and a ring that joins nothing new.
    late = [("a", "b", 1.0), ("c", "d", 1.0), ("b", "c", 1.0), ("a", "d", 1.0)]
    assert connected((), late) == [["a", "b", "c", "d"]]


def test_every_image_gets_its_component_also_when_it_is_alone() -> None:
    report, _, rows, _ = written(images(), PAIRS)
    assert [r["source_id"] for r in rows] == list("abcdefgh")
    assert [r["component_size"] for r in rows] == [4, 4, 4, 4, 2, 2, 1, 1]
    assert [r["ties"] for r in rows] == [1, 2, 2, 1, 1, 1, 0, 0]
    ids = [r["component_id"] for r in rows]
    assert len(set(ids)) == 4 and len(set(ids[:4])) == len(set(ids[4:6])) == 1
    assert rows[0]["file"] == "Training/a.npz" and rows[0]["npz_member"] == "scan"
    assert (rows[0]["record_id"], rows[5]["split"]) == ("d/a", D.NO_SPLIT)
    assert (report["components"], report["components_of_two_or_more"],
            report["isolated_images"]) == (4, 2, 2)
    assert report["component_sizes"] == [{"size": 4, "components": 1},
                                         {"size": 2, "components": 1},
                                         {"size": 1, "components": 2}]


def test_component_ids_depend_on_the_members_and_on_nothing_else() -> None:
    first = written(images(), PAIRS)
    for seed in range(5):
        order = random.Random(seed)
        pairs = [(b, a, s) if order.random() < 0.5 else (a, b, s) for a, b, s in PAIRS]
        order.shuffle(pairs)
        names = list("abcdefgh")
        order.shuffle(names)
        assert written(images(names), pairs)[3] == first[3]            # the same bytes

    def ids(result):
        return {r["source_id"]: r["component_id"] for r in result[2]}

    # Other scores, another inner tie or fewer strangers leave a group's name alone.
    changed = [("a", "c", 0.5), *((a, b, 0.6) for a, b, _ in PAIRS)]
    fewer = ids(written(images("abcdef"), changed))
    assert fewer == {n: i for n, i in ids(first).items() if n in "abcdef"}
    # Another member changes it, and so does another dataset.
    grown = ids(written(images(), [*PAIRS, ("d", "g", 0.4)]))
    assert grown["a"] == grown["g"] != ids(first)["a"] and grown["e"] == ids(first)["e"]
    assert D.component_id("d", "ba") == D.component_id("d", "ab") != D.component_id("x", "ab")


def test_scores_are_kept_to_the_last_digit_and_summed_up_right() -> None:
    report, pairs, _, _ = written(images(), PAIRS, examples=2)
    assert [(p["image_a"], p["image_b"], p["likeness"]) for p in pairs] == PAIRS
    assert [p["identical_files"] for p in pairs] == [True, False, False, False]
    group = report["largest_components"][0]
    assert (group["rank"], group["size"], group["pairs"], group["possible_pairs"]) == (1, 4, 3, 6)
    assert group["splits"] == {"train": 3, "val": 0, "test": 1}
    assert group["pairs_by_split"] == {"test-train": 2, "train-train": 1}
    assert group["identical_file_pairs"] == 1
    assert [m["source_id"] for m in group["members"]] == list("abcd")
    assert [p["likeness"] for p in group["highest_pairs"]] == [0.9, 0.7123456597328186]
    assert [p["likeness"] for p in group["lowest_pairs"]] == [0.4000000059604645,
                                                              0.7123456597328186]
    spread = group["likeness"]
    assert (spread["min"], spread["median"], spread["max"]) \
        == (0.4000000059604645, 0.7123456597328186, 0.9)
    assert {b["from"]: b["pairs"] for b in spread["histogram"] if b["pairs"]} \
        == {0.4: 1, 0.7: 1, 0.9: 1}
    assert sum(b["pairs"] for b in report["likeness"]["histogram"]) == report["pairs"] == 4
    assert report["largest_components"][1]["splits"]["unpublished"] == 1
    # A likeness may exceed 1 by a rounding error; it belongs to the last bar.
    assert D.score_distribution([1.0000001])["histogram"][-1] == {"from": 0.95, "pairs": 1}
    assert len(written(images(), PAIRS, largest=1)[0]["largest_components"]) == 1


def test_no_images_and_no_pairs_still_give_valid_files() -> None:
    report, pairs, rows, raw = written({}, [])
    assert pairs == rows == [] and raw[D.PAIRS] == raw[D.IMAGES] == b""
    assert report["images"] == report["components"] == report["isolated_images"] == 0
    assert report["likeness"] is None and report["largest_components"] == []
    alone = written(images("gh"), [])[0]
    assert (alone["isolated_images"], alone["pairs"], alone["largest_components"]) == (2, 0, [])


def test_a_report_is_never_overwritten_and_strangers_are_refused() -> None:
    with tempfile.TemporaryDirectory() as folder:
        D.write_report(Path(folder), "d", images(), PAIRS)
        before = {f: (Path(folder) / f).read_bytes() for f in FILES}
        refuses(MultiDomainError, lambda: D.write_report(Path(folder), "d", {}, []), "already")
        assert before == {f: (Path(folder) / f).read_bytes() for f in FILES}
    refuses(MultiDomainError, lambda: written(images("ab"), [("a", "z", 1.0)]), "z")


@needs("numpy", "PIL", "faiss")
def test_benchmark_saves_diagnostics_only_when_asked_and_only_reads_the_store() -> None:
    import numpy

    from m1.multidomain.images import likeness, load_image, near_duplicates, outline

    with project(count=16, build=False) as made:
        name = "colours-pathology"
        root = made.root(name)
        for n in range(16, 20):                               # copies of pictures 0 to 3
            altered(picture("pathology", n - 16))["jpeg"].save(root / f"{n}.png")
        plain = made.benchmark_duplicates(name, [10, 20], seed=1, reference_up_to=20)
        assert not any("diagnostics" in s for s in plain["sizes"])
        assert [p.name for p in Path(plain["folder"]).iterdir()] == ["summary.json"]

        picture("pathology", 30).save(root / "20.png")        # not in the store yet
        store = made.home / "fingerprints" / "outlines.sqlite"
        kept = {p: (p.read_bytes(), p.stat().st_mtime_ns) for folder in ("fingerprints", "prepared")
                for p in (made.home / folder).rglob("*") if p.is_file()}
        runs = [made.benchmark_duplicates(name, [10, 21], seed=1, reference_up_to=21,
                                          diagnostics=True) for _ in range(2)]
        assert kept == {p: (p.read_bytes(), p.stat().st_mtime_ns)
                        for folder in ("fingerprints", "prepared")
                        for p in (made.home / folder).rglob("*") if p.is_file()}
        assert runs[0]["fingerprints_computed"] == 1 and store in kept
        assert all(s["reference"]["identical_result"] for s in runs[0]["sizes"])

        outs = [Path(r["folder"]) / r["sizes"][1]["diagnostics"]["folder"] for r in runs]
        assert outs[0] != outs[1] and outs[0].name == "components-21"
        assert all((outs[0] / f).read_bytes() == (outs[1] / f).read_bytes() for f in FILES)
        report, pairs = read_json(outs[0] / D.REPORT), read_jsonl(outs[0] / D.PAIRS)
        assert report["pairs"] == len(pairs) == runs[0]["sizes"][1]["found"] >= 4
        assert report["largest_components"][0]["size"] == runs[0]["sizes"][1]["largest_group"]
        shapes = {str(n): outline(load_image(root, f"{n}.png")).astype(numpy.complex64)
                  for n in range(21)}
        assert [[p["image_a"], p["image_b"], round(p["likeness"], 4)] for p in pairs] \
            == [list(p) for p in near_duplicates(shapes)]
        for p in pairs:                                       # not the rounded score
            assert abs(p["likeness"] - likeness(shapes[p["image_a"]], shapes[p["image_b"]])) < 1e-6
        assert any(p["likeness"] != round(p["likeness"], 4) for p in pairs)

        store.unlink()
        made.benchmark_duplicates(name, [10], seed=1, reference_up_to=0, diagnostics=True)
        assert not store.exists()                             # not created either
        store.write_bytes(b"not a database" * 100)
        refuses(MultiDomainError, lambda: made.benchmark_duplicates(
            name, [10], seed=1, reference_up_to=0, diagnostics=True), "not changed")
        assert json.loads((Path(plain["folder"]) / "summary.json").read_text())["sizes"]
