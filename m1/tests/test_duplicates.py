"""The fast duplicate search gives exactly the reference's pairs, within and between datasets.

GATE: G-MULTI. The pictures are drawn here: they show that no pair is lost by the shortcuts,
not how often real medical images resemble each other. docs/DUPLICATE_DETECTION.md has the
measurements on real images. Tests are left out, visibly, without NumPy and Pillow.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sqlite3
import tempfile
from pathlib import Path

from m1.multidomain.schema import DOMAINS, MultiDomainError
from m1.tests.test_multidomain import needs, picture, project, record, refuses, swapped

GATE = "G-MULTI"
FROM = 0.4


def fundus(n):
    """A bright disc on black with a few dark vessels: pictures that resemble each other."""
    import numpy
    from PIL import Image, ImageDraw, ImageFilter

    draw_from = numpy.random.default_rng(n)
    image = Image.new("RGB", (200, 200))
    pen = ImageDraw.Draw(image)
    pen.ellipse((6, 6, 194, 194), fill=(150, 80, 40))
    pen.ellipse((40, 85, 66, 111), fill=(240, 200, 130))
    for _ in range(4):
        x, y = 53.0, 98.0
        angle = draw_from.uniform(0, 6.3)
        for _ in range(30):
            angle += draw_from.normal(0, 0.25)
            a, b = x + 5 * numpy.cos(angle), y + 5 * numpy.sin(angle)
            pen.line((x, y, a, b), fill=(90, 25, 20), width=3)
            x, y = a, b
    return image.filter(ImageFilter.GaussianBlur(1))


def altered(image):
    """One picture in every way a copy may differ. The reference itself can miss a crop."""
    from PIL import Image, ImageEnhance

    width, height = image.size
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=75)
    return {
        "identical": image.copy(),
        "jpeg": Image.open(buffer).convert("RGB"),
        "darker": ImageEnhance.Brightness(image).enhance(0.75),
        "flatter": ImageEnhance.Contrast(image).enhance(0.6),
        "moved": image.transform(image.size, Image.AFFINE, (1, 0, 6, 0, 1, -5)),
        "smaller": image.resize((width * 2 // 3, height * 2 // 3), Image.BICUBIC),
        "turned": image.rotate(2, Image.BILINEAR),
        "cropped": image.crop((4, 4, width - 3, height - 5)),
    }


def collection():
    """Outlines of three pictures per kind with their altered copies, and some strangers."""
    from m1.multidomain.images import outline

    kinds = {**{d: (lambda n, d=d: picture(d, n)) for d in DOMAINS}, "fundus": fundus}
    out = {}
    for kind, make in kinds.items():
        for n in range(3):
            out |= {f"{kind}/{n}/{how}": outline(copy)
                    for how, copy in altered(make(n)).items()}
        out |= {f"{kind}/{n}/alone": outline(make(n)) for n in range(3, 15)}
    return out


def packed(outlines):
    import numpy

    from m1.multidomain.duplicates import pack

    names = sorted(outlines)
    return names, numpy.stack([pack(outlines[n]) for n in names])


def pair_with(rng, total_from, kind):
    """Two outlines whose likeness is ``total_from`` or slightly more, built wave by wave."""
    import numpy

    from m1.multidomain.duplicates import _band, _wave_size

    rows, columns = _band()
    down = numpy.where(rows > 83, rows - 166, rows)
    if kind == "scattered":                                # neighbours do not agree at all
        turn = numpy.where(rng.random(len(rows)) < 0.5, 1, -1) * numpy.arccos(total_from + 1e-4)
    elif kind == "alternating":
        turn = (-1.0) ** ((down // 3 + columns // 3) % 2) * numpy.arccos(total_from + 1e-4)
    else:                                                  # some waves equal, the rest random
        turn = numpy.where(rng.random(len(rows)) < total_from + 0.08, 0,
                           rng.uniform(-numpy.pi, numpy.pi, len(rows)))
    # Moving one picture turns every wave in proportion to its frequency.
    turn = turn + 2 * numpy.pi * (down * rng.integers(166) / 166
                                  + columns * rng.integers(128) / 128)
    one = rng.uniform(-numpy.pi, numpy.pi, len(rows))
    place = {(int(d), int(c)): i for i, (d, c) in enumerate(zip(down, columns))}
    for (d, c), i in place.items():
        if c == 0 and d < 0:                               # a real picture: mirrored waves
            one[i], turn[i] = -one[place[-d, 0]], -turn[place[-d, 0]]
    size = _wave_size()
    return ((numpy.exp(1j * one) * size).astype(numpy.complex64),
            (numpy.exp(1j * (one - turn)) * size).astype(numpy.complex64))


@needs("numpy", "PIL")
def test_fast_search_returns_exactly_the_references_pairs() -> None:
    from m1.multidomain.duplicates import find_duplicates
    from m1.multidomain.images import near_duplicates

    outlines = collection()
    wanted = near_duplicates(outlines)
    names, prints = packed(outlines)
    found, stats = find_duplicates(names, prints)
    assert found == wanted                                  # pairs, scores and their order
    assert stats["pairs"] == len(names) * (len(names) - 1) // 2 and stats["found"] == len(wanted)
    assert stats["after_row_test"] < stats["after_lag_test"] < stats["pairs"] / 2

    pairs = {p[:2] for p in found}
    for kind in (*DOMAINS, "fundus"):
        for how in ("jpeg", "darker", "flatter", "moved", "smaller", "turned"):
            assert tuple(sorted((f"{kind}/0/identical", f"{kind}/0/{how}"))) in pairs, (kind, how)
    assert not [p for p in pairs if p[0].split("/")[0] != p[1].split("/")[0]]


@needs("numpy", "PIL")
def test_result_does_not_depend_on_blocks_threads_or_input_order() -> None:
    from m1.multidomain.duplicates import find_duplicates

    names, prints = packed(collection())
    first, stats = find_duplicates(names, prints)
    for block, workers in ((7, 1), (64, 3), (1000, 2)):
        assert find_duplicates(names, prints, block=block, workers=workers) == (first, stats)
    back = find_duplicates(names[::-1], prints[::-1])[0]
    assert [p[:2] for p in back] == [p[:2] for p in first]
    assert all(abs(a[2] - b[2]) < 2e-4 for a, b in zip(back, first))


@needs("numpy", "PIL")
def test_lag_totals_are_what_the_floor_is_derived_for() -> None:
    import numpy

    from m1.multidomain.duplicates import _disc, _lag_totals, _lags, lag_floor, unpack

    rng = numpy.random.default_rng(1)
    pairs = [pair_with(rng, FROM, kind) for kind in ("scattered", "alternating", "mixed")]
    one, other = (numpy.stack([p[i] for p in pairs]) for i in (0, 1))
    totals = _lag_totals(one, other)
    disc = _disc()
    for a, b, fast in zip(one, other, numpy.diag(totals)):
        # Written out: all waves of the pair on a grid, moved by every lag.
        half = unpack(a) * unpack(b).conj()
        square = numpy.zeros((65, 65), complex)
        for down, across in zip(*numpy.nonzero(disc)):
            y, x = down - 32, across - 32
            square[down, across] = half[y, x] if x >= 0 else half[-y, -x].conj()
        square /= abs(square).max()
        big = numpy.pad(square, 32)
        slow = sum(w * abs((numpy.roll(big, (-u[0], -u[1]), (0, 1)).conj() * big).sum())
                   for u, w in _lags()[0].items()) / disc.sum()
        assert abs(slow - fast) < 1e-5

    # The floor again, by a dense solution. Cholesky fails unless the matrix is positive.
    weights, points = _lags()
    waves = numpy.argwhere(disc)
    index = {tuple(w): i for i, w in enumerate(waves)}
    matrix = numpy.zeros((len(waves), len(waves)))
    for (down, across), weight in weights.items():
        for (y, x), i in index.items():
            if (j := index.get((y + down, x + across))) is not None:
                matrix[i, j] = weight
    floors = []
    for factor in (1.1, 1.35, 1.75):
        mu = factor / (points - 1)
        shifted = matrix + mu * numpy.eye(len(waves))
        numpy.linalg.cholesky(shifted)
        inverse = numpy.linalg.solve(shifted, numpy.ones(len(waves))).sum()
        floors.append(FROM ** 2 * len(waves) / inverse - mu)
    assert 0 < max(floors) <= lag_floor(FROM) + 1e-9 < max(floors) + 0.002


@needs("numpy", "PIL")
def test_pairs_built_to_sit_on_the_threshold_are_not_lost() -> None:
    import numpy

    from m1.multidomain.duplicates import _SLACK, _lag_totals, _settle, find_duplicates, \
        lag_floor, unpack
    from m1.multidomain.images import near_duplicates

    rng = numpy.random.default_rng(2)
    for kind in ("scattered", "alternating", "mixed"):
        pairs = [pair_with(rng, FROM, kind) for _ in range(40)]
        one, other = (numpy.stack([p[i] for p in pairs]) for i in (0, 1))
        exact = numpy.array([numpy.fft.irfft2(unpack(a) * unpack(b).conj()).max()
                             for a, b in pairs])
        assert (exact >= FROM).all() and exact.min() < 0.55
        assert (numpy.diag(_lag_totals(one, other)) >= lag_floor(FROM) - _SLACK).all()
        assert (_settle(one, other, FROM)[0] == exact).all()
        stack = numpy.concatenate((one, other))
        names = [f"{i:03d}" for i in range(len(stack))]
        assert find_duplicates(names, stack)[0] \
            == near_duplicates(dict(zip(names, unpack(stack))))


@needs("numpy", "PIL")
def test_other_thresholds_and_odd_pictures_follow_the_reference() -> None:
    import numpy
    from PIL import Image

    from m1.multidomain.duplicates import find_duplicates, pack
    from m1.multidomain.images import near_duplicates, outline

    outlines = {k: v for k, v in collection().items() if k.startswith(("fundus", "path"))}
    names, prints = packed(outlines)
    for limit in (0.05, 0.25, 0.9):                         # 0.05: the lag test cannot help
        assert find_duplicates(names, prints, same_from=limit)[0] \
            == near_duplicates(outlines, limit)
    refuses(ValueError, lambda: find_duplicates(names, prints, same_from=0))
    refuses(ValueError, lambda: find_duplicates(["a", "a"], prints[:2]), "own name")

    dot = Image.new("L", (128, 166), 90)
    dot.putpixel((60, 80), 91)
    odd = {"grey": outline(Image.new("RGB", (50, 50), (9, 9, 9))),
           "grey too": outline(Image.new("RGB", (70, 50), (90, 90, 90))),
           "dot": outline(dot), "dot too": outline(dot)}
    weak = outline(picture("pathology", 1))                 # as if some waves were near zero
    weak = numpy.where(numpy.arange(65) % 2, weak, weak / 1000)
    odd |= {"weak": weak, "weak too": weak * 1.0, **outlines}
    names, prints = packed(odd)
    found, stats = find_duplicates(names, prints)
    assert found == near_duplicates(odd)
    assert ("weak", "weak too") in {p[:2] for p in found} and stats["irregular"] >= 2

    changed = outline(picture("pathology", 1))
    changed[0, 1] = 1                                       # outline() no longer as assumed
    refuses(ValueError, lambda: pack(changed), "outside its band")


@needs("numpy", "PIL")
def test_only_pairs_between_sources_are_compared_when_asked() -> None:
    from m1.multidomain.duplicates import find_duplicates
    from m1.multidomain.images import near_duplicates

    outlines = collection()
    names, prints = packed(outlines)
    sources = [("a", "b", "b", "c")[i % 4] for i in range(len(names))]
    of = dict(zip(names, sources))
    wanted = [p for p in near_duplicates(outlines) if of[p[0]] != of[p[1]]]
    for block in (5, 512):
        found, stats = find_duplicates(names, prints, sources=sources, block=block)
        assert found == wanted and wanted
        n = [sources.count(s) for s in "abc"]
        assert stats["pairs"] == n[0] * n[1] + n[0] * n[2] + n[1] * n[2]


@needs("numpy", "PIL")
def test_fingerprints_are_kept_checked_and_read_in_blocks() -> None:
    import numpy

    from m1.multidomain import duplicates as D
    from m1.multidomain.images import image_checksum, near_duplicates, outline

    with tempfile.TemporaryDirectory() as folder:
        root, path = Path(folder), Path(folder) / "store" / "f.sqlite"
        for n in range(12):
            picture("dermatology", n // 2).save(root / f"{n}.png")
        numpy.savez(root / "x.npz", left=numpy.asarray(picture("pathology", 1)),
                    right=numpy.asarray(picture("pathology", 2)))
        images = [*(f"{n}.png" for n in range(12)), "x.npz::left", "x.npz::right"]

        def keys(store):
            return [store.of(root, i, image_checksum(root, i)) for i in images]

        with D.FingerprintStore(path) as store:
            made = keys(store)
            assert (store.made, store.hits) == (8, 6)       # six pictures are saved twice
            assert made[-1] != made[-2]                     # one file, two pictures
        with swapped(D, load_image=lambda *_: 1 / 0), D.FingerprintStore(path) as store:
            assert keys(store) == made and store.made == 0  # nothing is decoded again
            rows = D.StoredFingerprints(store, made)
            asked = []

            class Watched:
                __len__ = rows.__len__

                def __getitem__(self, part):
                    asked.append(part.stop - part.start)
                    return rows[part]

            found = D.find_duplicates(images, Watched(), block=4)[0]
            assert max(asked) == 4                          # never the whole collection
            assert len([p for p in found if p[2] > 0.99]) == 6
        with contextlib.closing(sqlite3.connect(path)) as raw, raw:
            raw.execute("UPDATE fingerprints SET waves = zeroblob(length(waves)) WHERE key = ?",
                        (made[0],))
        with D.FingerprintStore(path) as store:
            refuses(MultiDomainError, lambda: D.StoredFingerprints(store, made)[0:4], "damaged")
            assert keys(store) == made and store.made == 1  # the damaged one, made again
        with swapped(D, FINGERPRINT="outline/next"), D.FingerprintStore(path) as store:
            assert not set(keys(store)) & set(made) and store.made == 8
        path.write_bytes(b"not a database" * 100)
        refuses(MultiDomainError, lambda: D.FingerprintStore(path), "move it away")


@needs("numpy", "PIL", "faiss")
def test_prepare_gives_the_same_split_with_store_without_and_exhaustively() -> None:
    from m1.multidomain.adapters import ADAPTERS
    from m1.multidomain.prepare import prepare

    with project(count=16, build=False) as made:
        name = "colours-pathology"
        root = made.root(name)
        for n in range(16, 24):                             # copies of pictures 0 to 7
            altered(picture("pathology", n - 16))["jpeg"].save(root / f"{n}.png")
        made.prepare(name, limit=100, seed=3)
        (made.prepared_dir(name) / "records.jsonl").rename(made.home / "kept")
        ways = {"plain": {}, "exhaustive": {"exhaustive": True}}
        results = []
        for way, options in ways.items():
            report = prepare(ADAPTERS[name], root, made.home / way, limit=100, seed=3,
                             say=lambda _: None, **options)
            results.append(((made.home / way / "records.jsonl").read_bytes(),
                            (made.home / way / "split_manifest.json").read_bytes()))
            assert report["near_duplicate_pairs"] >= 8 and report["largest_group"] >= 2
        stored = made.prepared_dir(name) / "split_manifest.json"
        assert results[0] == results[1] == ((made.home / "kept").read_bytes(), stored.read_bytes())
        assert made.prepare(name, limit=100, seed=3, exhaustive=True)["split_manifest_sha256"] \
            == json.loads(stored.read_text())["sha256"]


@needs("numpy", "PIL", "faiss")
def test_a_picture_held_out_by_one_dataset_is_not_searchable_through_another() -> None:
    from m1.multidomain.prepare import load_prepared

    with project(build=False) as made:
        def first(name, split):
            return next(r for r in load_prepared(made.prepared_dir(name))[0] if r.split == split)

        held, train = first("colours-pathology", "test"), first("colours-dermatology", "train")
        # The dermatology set gets a recompressed copy of a held-out pathology picture.
        altered(picture("pathology", int(held.source_id)))["jpeg"].save(
            made.root("colours-dermatology") / train.image_path)
        made.prepare("colours-dermatology", limit=100, seed=1)
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in made.home.rglob("*") if p.is_file() and "fingerprints" not in p.parts}

        found = made.duplicates()
        assert [p[:2] for p in found["pairs"]] == [[train.record_id, held.record_id]]
        assert "test" in found["set_aside"][train.record_id]
        assert held.record_id not in found["set_aside"]
        after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before}
        assert after == before                              # reads the datasets, changes nothing

        made.embed(batch_size=5)
        with swapped(made, say=(said := []).append):
            indexes = made.index()["indexes"]
        assert any("another dataset" in s for s in said)
        unified = {r["record_id"] for r in made.domain_index("all").rows}
        own = {r["record_id"] for r in made.domain_index("dermatology").rows}
        assert train.record_id not in unified and train.record_id in own
        assert indexes["all"]["across_datasets"] == {
            "checked": True, "pairs": 1, "left_out": sorted(found["set_aside"])}
        assert indexes["dermatology"]["across_datasets"] is None
        assert made.duplicates()["created"] == found["created"]      # same records: used again


@needs("numpy", "PIL")
def test_ties_between_datasets_follow_groups_and_identical_files() -> None:
    from PIL import Image

    from m1.multidomain import splits as S
    from m1.multidomain.duplicates import FingerprintStore, across_datasets
    from m1.multidomain.images import image_checksum

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        pictures = {1: picture("pathology", 1), 2: picture("pathology", 2),
                    3: picture("pathology", 3), 4: Image.new("RGB", (40, 40)),
                    5: altered(picture("pathology", 1))["jpeg"], 6: Image.new("RGB", (40, 40))}
        for n, image in pictures.items():
            image.save(root / f"{n}.png")

        def made(n, dataset, **changes):
            return record(n, record_id=f"{dataset}/{n}", dataset=dataset, source_id=str(n),
                          image_path=f"{n}.png", image_checksum=image_checksum(root, f"{n}.png"),
                          **changes)

        parts = {}
        for dataset, rows in {
            "a": [made(1, "a", patient_id="p"), made(2, "a", patient_id="p"), made(3, "a"),
                  made(4, "a")],
            "b": [made(5, "b", split="test"), made(6, "b", split="val")],
        }.items():
            parts[dataset] = (root, rows, S.split_manifest(
                dataset, rows, S.group_records(rows), method="m", seed=1))
        with FingerprintStore(root / "f.sqlite") as store:
            found = across_datasets(parts, store)
            assert [p[:2] for p in found["pairs"]] == [["a/1", "b/5"]]
            # a/2 is another picture of the same patient; a/4 is the same blank file as b/6.
            assert set(found["set_aside"]) == {"a/1", "a/2", "a/4"}
            assert found["identical_files"] == 1
        picture("pathology", 9).save(root / "3.png")
        with FingerprintStore(root / "g.sqlite") as store:
            refuses(MultiDomainError, lambda: across_datasets(parts, store), "a/3", "changed")


@needs("numpy", "PIL", "faiss")
def test_benchmark_compares_with_the_reference_and_prepares_nothing() -> None:
    from m1.multidomain.duplicates import largest_group

    with project(build=False) as made:
        prepared = sorted(p.stat().st_mtime_ns for p in (made.home / "prepared").rglob("*"))
        result = made.benchmark_duplicates("colours-pathology", [10, 20, 500], seed=1,
                                           reference_up_to=20)
        assert [s["images"] for s in result["sizes"]] == [10, 20, 24]
        assert [s["reference"] and s["reference"]["identical_result"]
                for s in result["sizes"]] == [True, True, None]
        assert result["sizes"][-1]["largest_group"] == 1
        assert largest_group([("a", "b", 1), ("c", "d", 1), ("e", "d", 1), ("d", "b", 1)]) == 5
        assert all(s["seconds"] >= 0 and s["peak_mib"] > 0 for s in result["sizes"])
        assert (Path(result["folder"]) / "summary.json").is_file()
        assert prepared == sorted(p.stat().st_mtime_ns
                                  for p in (made.home / "prepared").rglob("*"))
