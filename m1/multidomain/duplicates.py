"""Near-duplicate search over many images, with the same result as comparing every pair.

:func:`m1.multidomain.images.near_duplicates` is the reference: it correlates every pair,
one inverse FFT each. This module returns the same pairs and scores but gives most pairs a
cheaper test first. Both tests are upper bounds, so neither can drop a pair that the
reference would report:

1. *Lag test.* Every wave of an outline has the same size, so a likeness ``s`` is the mean of
   ``K`` unit numbers ``c(k)``. If their mean is large, neighbouring ones must agree, so the
   products ``c(k) * conj(c(k + u))`` add up to something large for small steps ``u``.
   Moving a picture changes only the phase of such a sum, not its size: no search over
   positions is needed and whole blocks of pairs become matrix products. :func:`lag_floor`
   derives the smallest total that a pair with likeness ``s`` can have.
2. *Row test.* An FFT along one axis only. The absolute values in a row add up to at least
   the largest correlation in that row.
3. The reference's own correlation decides about every pair that is left.

An outline whose waves are not all of the same size (an almost blank picture) breaks the
premise of the first test and therefore skips it.
"""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from m1.multidomain.images import SAME_PICTURE, ImageError, load_image, outline
from m1.multidomain.schema import MultiDomainError

METHOD = "lag-and-row-bounds/1"
#: Part of every stored fingerprint's key. Raise it whenever ``images.outline`` changes.
FINGERPRINT = "outline/1"

HEIGHT, WIDTH, LOW, HIGH = 166, 128, 3, 32           # as in images.outline
_ROW_GRID = 180          # positions tried by the row test; 166 = 2 * 83 is a slow FFT length
_BLOCK, _BATCH = 1024, 64
_SLACK = 1e-4            # far above the rounding error of the sums, which is about 1e-6

Pair = tuple[str, str, float]


# ------------------------------------------------------------------ fingerprints
@lru_cache(maxsize=1)
def _band() -> tuple[Any, Any]:
    """Row and column of every wave that ``outline`` keeps."""
    import numpy

    down = numpy.rint(numpy.fft.fftfreq(HEIGHT, 1 / HEIGHT))
    periods = numpy.hypot(down[:, None], numpy.arange(WIDTH // 2 + 1))
    return numpy.nonzero((periods > LOW) & (periods <= HIGH))


def pack(pattern: Any) -> Any:
    """An outline without its zeros: 1,619 complex64 values, 13 KB instead of 173 KB."""
    import numpy

    if pattern.shape != (HEIGHT, WIDTH // 2 + 1):
        raise ValueError(f"not an outline: shape {pattern.shape}")
    packed = pattern[_band()].astype(numpy.complex64)
    if numpy.count_nonzero(pattern) != numpy.count_nonzero(packed):
        raise ValueError("the outline has waves outside its band; duplicates.py must follow "
                         "images.outline")
    return packed


def unpack(packed: Any) -> Any:
    import numpy

    rows, columns = _band()
    out = numpy.zeros((*packed.shape[:-1], HEIGHT, WIDTH // 2 + 1), numpy.complex64)
    out[..., rows, columns] = packed
    return out


class FingerprintStore:
    """Fingerprints of all datasets in one SQLite file, found by the image's own checksum.

    The key also names the fingerprint version and the libraries that made it, so an update
    computes new values instead of mixing old and new. A damaged row counts as missing.

    With ``read_only`` the file is never written, nor created. Fingerprints that it lacks are
    computed into a temporary table on disk, which SQLite deletes on closing.
    """

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        import numpy
        import PIL

        self.path = Path(path)
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._made_by = f"{FINGERPRINT} numpy-{numpy.__version__} pillow-{PIL.__version__}"
        self._write_to, self._tables = "fingerprints", ["fingerprints"]
        columns = ("(key TEXT PRIMARY KEY, digest BLOB NOT NULL, waves BLOB NOT NULL) "
                   "WITHOUT ROWID")
        if read_only and self.path.is_file():
            self._db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True,
                                       timeout=60)
            self._write_to, self._tables = "temp.computed", ["temp.computed", "fingerprints"]
        else:                                          # "" is a temporary database on disk
            self._db = sqlite3.connect("" if read_only else self.path, timeout=60)
        try:
            if len(self._tables) == 2:
                self._db.execute("SELECT key, digest, waves FROM fingerprints LIMIT 1")
                self._db.execute("PRAGMA temp_store = FILE")
            self._db.execute(f"CREATE TABLE IF NOT EXISTS {self._write_to} {columns}")
        except sqlite3.DatabaseError as exc:
            self._db.close()
            if read_only:
                raise MultiDomainError(
                    f"{self.path} cannot be read ({exc}); it was not changed") from None
            raise MultiDomainError(
                f"{self.path} is not a usable fingerprint store ({exc}). It only saves time: "
                "move it away and it is made again") from None
        self.hits = self.made = 0

    def __enter__(self) -> "FingerprintStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.commit()
        self._db.close()

    def key(self, checksum: str, image_path: str) -> str:
        # The members of an NPZ file share the file's checksum.
        return f"{checksum}:{image_path.partition('::')[2]}:{self._made_by}"

    def get(self, key: str) -> Any | None:
        import numpy

        for table in self._tables:
            row = self._db.execute(f"SELECT digest, waves FROM {table} WHERE key = ?",
                                   (key,)).fetchone()
            if row is not None and hashlib.sha256(row[1]).digest() == row[0] \
                    and len(row[1]) == len(_band()[0]) * 8:
                return numpy.frombuffer(row[1], numpy.complex64)
        return None

    def put(self, key: str, packed: Any) -> None:
        waves = packed.tobytes()
        self._db.execute(f"INSERT OR REPLACE INTO {self._write_to} VALUES (?, ?, ?)",
                         (key, hashlib.sha256(waves).digest(), waves))
        if self.made % 256 == 0:                       # an interrupted run keeps its work
            self._db.commit()

    def of(self, root: Path, image_path: str, checksum: str) -> str:
        """The key of the image's fingerprint, which is computed if it is not stored yet."""
        key = self.key(checksum, image_path)
        if self.get(key) is not None:
            self.hits += 1
        else:
            self.made += 1
            self.put(key, pack(outline(load_image(root, image_path))))
        return key


class StoredFingerprints:
    """Rows of a store in a given order, read block by block and never all at once."""

    def __init__(self, store: FingerprintStore, keys: Sequence[str]) -> None:
        self.store, self.keys = store, list(keys)

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, rows: slice) -> Any:
        import numpy

        out = []
        for key in self.keys[rows]:
            if (waves := self.store.get(key)) is None:
                raise MultiDomainError(f"{self.store.path}: a fingerprint is missing or damaged; "
                                       "run the command again to compute it")
            out.append(waves)
        return numpy.stack(out)


# --------------------------------------------------------------------- lag test
@lru_cache(maxsize=1)
def _disc() -> Any:
    """All waves on a square grid centred on zero; an outline stores one of each +/- pair."""
    import numpy

    down, across = numpy.mgrid[-HIGH:HIGH + 1, -HIGH:HIGH + 1]
    periods = numpy.hypot(down, across)
    return (periods > LOW) & (periods <= HIGH)


def _wave_size() -> Any:
    """The absolute value that ``outline`` gives to every wave of its band."""
    import numpy

    return numpy.float32(math.sqrt(HEIGHT * WIDTH / int(_disc().sum())))


@lru_cache(maxsize=1)
def _lags() -> tuple[dict[tuple[int, int], float], int]:
    """Steps ``u`` with their weights, and the number of points they come from.

    They are the differences between the 21 points of a disc with spacing 3. Differences of a
    point set make the weights' spectrum ``(|P|^2 - n) / (n^2 - n)``, never below
    ``-1 / (n - 1)``; :func:`lag_floor` rests on that. Of 80 sets tried, this one cost least.
    """
    points = sorted(((3 * a, 3 * b) for a in range(-4, 5) for b in range(-4, 5)),
                    key=lambda p: (p[0] ** 2 + p[1] ** 2, p))[:21]
    steps = Counter((a[0] - b[0], a[1] - b[1]) for a in points for b in points if a != b)
    total = sum(steps.values())
    return {u: n / total for u, n in sorted(steps.items())}, len(points)


@lru_cache(maxsize=8)
def lag_floor(same_from: float) -> float:
    """The smallest lag total of any pair whose likeness is at least ``same_from``.

    With ``A(k, k + u) = weight(u)`` the total is at least ``c^H A c / K``. For a ``mu`` that
    makes ``B = A + mu`` positive definite, Cauchy-Schwarz gives, over all ``c`` with ``|c| = 1``
    and mean ``s``: ``c^H A c / K >= s^2 K / (1^T B^-1 1) - mu``. Conjugate gradients supply
    ``B^-1 1``; what they leave over is bounded by the smallest eigenvalue and added, so an
    unfinished solution would lower the floor, never raise it.
    """
    import numpy

    disc = _disc()
    count, side, grid = int(disc.sum()), disc.shape[0], 96
    weights, points = _lags()
    kernel = numpy.zeros((grid, grid))
    for (down, across), weight in weights.items():
        kernel[down % grid, across % grid] = weight
    spectrum = numpy.fft.fft2(kernel).real

    def apply(values: Any, mu: float) -> Any:
        square = numpy.zeros((grid, grid))
        square[:side, :side][disc] = values
        return numpy.fft.ifft2(numpy.fft.fft2(square) * spectrum).real[:side, :side][disc] \
            + mu * values

    best = -math.inf
    for factor in (1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0):
        mu = factor / (points - 1)
        x, rest = numpy.zeros(count), numpy.ones(count)
        step, size = rest.copy(), float(count)
        for _ in range(400):
            image = apply(step, mu)
            length = size / float(step @ image)
            x += length * step
            rest -= length * image
            size, before = float(rest @ rest), size
            if size < 1e-18 * count:
                break
            step = rest + size / before * step
        rest = 1 - apply(x, mu)
        most = 2 * float(x.sum()) - float(x @ apply(x, mu)) \
            + float(rest @ rest) / (mu - 1 / (points - 1))
        best = max(best, same_from ** 2 * count / most - mu)
    return best


@lru_cache(maxsize=1)
def _lag_terms() -> list[tuple[Any, Any, Any]]:
    """Per lag: which stored waves to multiply, and the factor of each product.

    The lags ``u`` and ``-u`` give the same size, and so do a product and its mirror image;
    each is computed once and counted twice. The mirror image of a wave is its conjugate.
    """
    import numpy

    disc, terms = _disc(), []
    rows, columns = _band()
    stored = {(int(r) - HEIGHT * (r > HEIGHT // 2), int(c)): i
              for i, (r, c) in enumerate(zip(rows, columns))}
    count = int(disc.sum())

    def place(wave: tuple[int, int]) -> int:
        """Row in the doubled table: the stored waves, then their conjugates."""
        return stored[wave] if wave in stored else len(stored) + stored[(-wave[0], -wave[1])]

    waves = [(int(a) - HIGH, int(b) - HIGH) for a, b in zip(*numpy.nonzero(disc))]
    inside = set(waves)
    for lag, weight in _lags()[0].items():
        if lag < (0, 0):
            continue
        first, second, factor = [], [], []
        for a in waves:
            b = (a[0] + lag[0], a[1] + lag[1])
            mirror = (-b[0], -b[1])
            if b in inside and a >= mirror:
                first.append(place(a))
                second.append(place(b))
                factor.append(math.sqrt(2 * weight * (1 if a == mirror else 2) / count))
        terms.append((numpy.array(first), numpy.array(second),
                      numpy.array(factor, numpy.float32)))
    return terms


def _lag_totals(one: Any, other: Any) -> Any:
    """The lag total of every row of ``one`` with every row of ``other``."""
    import numpy

    tables = [numpy.concatenate((x, x.conj()), axis=1) / _wave_size() for x in (one, other)]
    total = numpy.zeros((len(one), len(other)), numpy.float32)
    for first, second, factor in _lag_terms():
        a, b = (t[:, first] * t[:, second].conj() * factor for t in tables)
        products = a @ b.conj().T
        total += numpy.sqrt(products.real ** 2 + products.imag ** 2)
    return total


# ------------------------------------------------------------ row test and decision
def _row_limits(one: Any, other: Any) -> Any:
    """Per pair, a number that its correlation cannot exceed by more than the grid factor."""
    import numpy

    rows, columns = _band()
    waves = numpy.zeros((len(one), (HIGH + 1) * _ROW_GRID), numpy.complex64)
    down = numpy.where(rows > HEIGHT // 2, rows.astype(int) - HEIGHT, rows) % _ROW_GRID
    waves[:, columns * _ROW_GRID + down] = one * other.conj()
    sums = numpy.abs(numpy.fft.ifft(waves.reshape(-1, HIGH + 1, _ROW_GRID), axis=2))
    twice = 2 * sums.sum(axis=1) - sums[:, 0]          # column 0 has no mirror image
    return twice.max(axis=1) * (_ROW_GRID / (HEIGHT * WIDTH))


def _settle(one: Any, other: Any, same_from: float) -> tuple[Any, int]:
    """The reference's score where it can reach ``same_from``, else -1; and how many ran."""
    import numpy

    # Between grid points a sum of waves up to 32 periods falls by no more than this factor.
    limit = same_from * math.cos(math.pi * HIGH / _ROW_GRID) - _SLACK
    scores = numpy.full(len(one), -1.0, numpy.float32)
    left = numpy.nonzero(_row_limits(one, other) >= limit)[0]
    if len(left):
        scores[left] = numpy.fft.irfft2(
            unpack(one[left]) * unpack(other[left]).conj()).max(axis=(1, 2))
    return scores, len(left)


# ------------------------------------------------------------------------ search
def _tiles(count: int, block: int) -> Iterator[tuple[slice, slice]]:
    starts = range(0, count, block)
    for a in starts:
        for b in starts[a // block:]:
            yield slice(a, min(a + block, count)), slice(b, min(b + block, count))


def find_duplicates(
    names: Sequence[str], prints: Any, *, same_from: float = SAME_PICTURE,
    sources: Sequence[str] | None = None, workers: int | None = None, block: int = _BLOCK,
    say: Callable[[str], None] | None = None, digits: int | None = 4,
) -> tuple[list[Pair], dict[str, Any]]:
    """Every pair with likeness ``same_from`` or more, and what the search did.

    ``prints[a:b]`` must give packed outlines in the order of ``names``. The pairs are those
    of ``near_duplicates``, in its order. With ``sources``, one per image, only pairs from
    different sources are compared. Scores are rounded as in the reference unless ``digits``
    is None; rounding comes after the decision and changes no pair.
    """
    import numpy

    if len(names) != len(prints) or len(set(names)) != len(names):
        raise ValueError("every fingerprint needs its own name")
    if not same_from > 0:
        raise ValueError("same_from must be above 0")
    if sources is not None and len(sources) != len(names):
        raise ValueError("every image needs a source")
    kinds = None if sources is None else numpy.unique(list(sources), return_inverse=True)[1]
    floor = lag_floor(same_from - 1e-5) - _SLACK
    size = _wave_size()
    found: list[Pair] = []
    stats = {"method": METHOD, "images": len(names), "pairs": 0, "after_lag_test": 0,
             "after_row_test": 0, "found": 0, "irregular": 0, "blank": 0}
    total = len(names) * (len(names) - 1) // 2
    seen, reported, counted = 0, 0, set()

    def read(rows: slice) -> tuple[Any, Any, Any]:
        part = prints[rows]
        blank = ~part.any(axis=1)
        # "Not smaller" also catches NaN.
        irregular = ~(numpy.abs(numpy.abs(part) / size - 1).max(axis=1) < 1e-5) & ~blank
        if rows.start not in counted:
            counted.add(rows.start)
            stats["blank"] += int(blank.sum())
            stats["irregular"] += int(irregular.sum())
        return part, irregular, blank

    with ThreadPoolExecutor(workers or os.cpu_count() or 1) as pool:
        held, one = None, None
        for across, along in _tiles(len(names), block):
            pairs = (across.stop - across.start) * (along.stop - along.start)
            if across == along:
                pairs = (across.stop - across.start) * (across.stop - across.start - 1) // 2
            seen += pairs
            wanted = None
            if kinds is not None:
                wanted = kinds[across][:, None] != kinds[along][None, :]
                if not wanted.any():
                    continue
            if held != across:
                held, one = across, read(across)
            other = one if across == along else read(along)
            passed = _lag_totals(one[0], other[0]) >= floor
            passed |= one[1][:, None] | other[1][None, :]
            passed &= ~(one[2][:, None] | other[2][None, :])    # a blank outline scores 0
            if across == along:
                passed = numpy.triu(passed, 1)
            if wanted is not None:
                passed &= wanted
                pairs = int((numpy.triu(wanted, 1) if across == along else wanted).sum())
            stats["pairs"] += pairs
            i, j = numpy.nonzero(passed)
            stats["after_lag_test"] += len(i)

            def settle(at: int) -> tuple[Any, int]:
                rows = slice(at, at + _BATCH)
                return _settle(one[0][i[rows]], other[0][j[rows]], same_from)

            for at, (scores, ran) in zip(range(0, len(i), _BATCH),
                                         pool.map(settle, range(0, len(i), _BATCH))):
                stats["after_row_test"] += ran
                for k in numpy.nonzero(scores >= same_from)[0]:
                    pair = sorted((names[across.start + i[at + k]], names[along.start + j[at + k]]))
                    score = float(scores[k])
                    found.append((*pair, score if digits is None else round(score, digits)))
            if say and total > 1_000_000 and seen * 10 // total > reported:
                reported = seen * 10 // total
                say(f"  duplicate check: {seen / total:.0%} of {total:,} pairs")
    found.sort()
    stats["found"] = len(found)
    return found, stats


# --------------------------------------------------------------- between datasets
def across_datasets(
    parts: Mapping[str, tuple[Path, Sequence[Any], Mapping[str, Any]]],
    store: FingerprintStore, *, say: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Pictures that occur in more than one prepared dataset, and what follows from them.

    ``parts`` maps a dataset to its image folder, records and split manifest; none of them is
    changed. ``set_aside`` names, with the reason, the records that must not be used together
    with the other datasets. It is the rule for published splits: the held-out side stays.
    """
    from m1.multidomain.images import image_checksum
    from m1.multidomain.splits import group_records, quarantine

    records, keys, sources, linked = [], [], [], []
    for dataset, (root, rows, manifest) in sorted(parts.items()):
        first_of: dict[str, str] = {}
        for record in rows:
            key = store.key(record.image_checksum, record.image_path)
            if store.get(key) is None:
                if image_checksum(root, record.image_path) != record.image_checksum:
                    raise ImageError(f"{record.record_id}: the image file changed after it "
                                     "was prepared")
            keys.append(store.of(root, record.image_path, record.image_checksum))
            records.append(record)
            sources.append(dataset)
            # What the dataset already holds together stays together, also through a
            # record that is no longer there.
            group = manifest["assignments"][record.record_id]["group"]
            linked.append((first_of.setdefault(group, record.record_id), record.record_id, 1.0))
    order = sorted(range(len(records)), key=lambda i: records[i].record_id)
    records, keys, sources = ([x[i] for i in order] for x in (records, keys, sources))
    pairs, stats = find_duplicates([r.record_id for r in records],
                                   StoredFingerprints(store, keys), sources=sources, say=say)
    # Identical files are tied through their checksum, blank pictures included.
    groups = group_records(records, [*linked, *pairs])
    reason = "tied to a {} record of another dataset"
    split_of = {r.record_id: r.split for r in records}
    kept: dict[str, str] = {}
    for name, group in groups.items():
        kept[group] = min(kept.get(group, "train"), split_of[name],
                          key=("test", "val", "train").index)
    set_aside = {name: reason.format(kept[groups[name]]) for name in quarantine(records, groups)}
    by_checksum: dict[str, set[str]] = {}
    for record in records:
        by_checksum.setdefault(record.image_checksum, set()).add(record.dataset)
    return {
        "pairs": [list(p) for p in pairs],
        "identical_files": sum(len(d) > 1 for d in by_checksum.values()),
        "set_aside": dict(sorted(set_aside.items())), "search": stats,
        "fingerprints": {"stored": store.hits, "computed": store.made},
    }


# --------------------------------------------------------------------- benchmark
def connected(names: Iterable[str], pairs: Iterable[Pair]) -> list[list[str]]:
    """The groups that the pairs connect, directly or through others.

    Names without a pair are groups of one. Largest first, then by first name; names sorted.
    """
    group: dict[str, list[str]] = {name: [name] for name in names}
    for one, other, _ in pairs:
        a, b = group.setdefault(one, [one]), group.setdefault(other, [other])
        if a is not b:
            a, b = sorted((a, b), key=len, reverse=True)
            a += b
            group.update(dict.fromkeys(b, a))
    groups = {id(members): members for members in group.values()}
    return sorted(map(sorted, groups.values()), key=lambda g: (-len(g), g))


def largest_group(pairs: Sequence[Pair]) -> int:
    """Size of the largest group that the pairs connect."""
    return max(map(len, connected((), pairs)), default=1)


def compare_methods(
    rows: Sequence[Mapping[str, Any]], root: Path, store: FingerprintStore,
    sizes: Sequence[int], *, reference_up_to: int, say: Callable[[str], None] = print,
    keep: Callable[[dict[str, str], list[Pair]], Any] | None = None,
) -> dict[str, Any]:
    """Both searches on growing samples: time, memory, candidates and disagreement.

    Memory is what NumPy and Python allocate during the search, without the libraries' own.
    ``keep`` receives each sample's image checksums and pairs with unrounded scores; what it
    returns is stored as ``diagnostics``.
    """
    import time
    import tracemalloc

    from m1.multidomain.images import image_checksum, near_duplicates

    clock, keys, checksums, unreadable = time.perf_counter(), {}, {}, 0
    for row in rows:
        try:
            checksum = image_checksum(root, row["image_path"])
            keys[row["source_id"]] = store.of(root, row["image_path"], checksum)
            checksums[row["source_id"]] = checksum
        except ImageError:
            unreadable += 1
    out: dict[str, Any] = {
        "images": len(keys), "unreadable": unreadable, "fingerprints_computed": store.made,
        "fingerprint_seconds": round(time.perf_counter() - clock, 2), "sizes": []}

    def measured(work: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
        clock = time.perf_counter()
        result = work()
        seconds = time.perf_counter() - clock
        tracemalloc.start()                      # a second run: tracing slows the first one
        try:
            work()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return result, {"seconds": round(seconds, 3), "peak_mib": round(peak / 2**20, 1)}

    for size in sorted({min(s, len(keys)) for s in sizes}):
        if size < 2:
            continue
        names = sorted(list(keys)[:size])
        prints = StoredFingerprints(store, [keys[n] for n in names])
        (exact, stats), spent = measured(lambda: find_duplicates(names, prints, digits=None))
        pairs = [(one, other, round(score, 4)) for one, other, score in exact]
        entry = {**stats, **spent, "share_correlated": stats["after_row_test"] / stats["pairs"],
                 "largest_group": largest_group(pairs), "reference": None}
        if size <= reference_up_to:
            outlines = dict(zip(names, unpack(prints[:])))
            wanted, spent = measured(lambda: near_duplicates(outlines))
            entry["reference"] = {
                **spent, "found": len(wanted), "identical_result": wanted == pairs,
                "missed": len({p[:2] for p in wanted} - {p[:2] for p in pairs}),
                "invented": len({p[:2] for p in pairs} - {p[:2] for p in wanted})}
        out["sizes"].append(entry)
        say(f"{size:,} images: {entry['seconds']} s, {len(pairs):,} pairs, "
            f"largest group {entry['largest_group']:,}"
            + (f"; reference {entry['reference']['seconds']} s, "
               f"{entry['reference']['missed']} missed, {entry['reference']['invented']} invented"
               if entry["reference"] else ""))
        if keep:
            entry["diagnostics"] = keep({n: checksums[n] for n in names}, exact)
    return out
