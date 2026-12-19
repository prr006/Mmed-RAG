"""Generate a synthetic FairVLMed-shaped dataset for S1 load testing. **Synthetic only.**

What this is for
----------------
The real archive cannot be reached from every machine that runs this code, and the audit's own
tests use three-file trees. Neither tells you whether the audit survives 10,000 files, whether
its report is byte-identical across runs at that size, or how long an honest full pass takes.
This tool builds a tree with the *structural* characteristics the operator verified on the real
release and no clinical substance whatsoever.

What it reproduces (from operator-verified evidence, not from inspection here)
-----------------------------------------------------------------------------
* 10,000 ``.npz`` files: Training 7,000 / Validation 1,000 / Test 2,000.
* eight array members, image ``slo_fundus.npy`` of shape ``(664, 512)`` dtype ``|u1``.
* ``age.npy`` as ``<U2`` in 9,998 records and ``<U1`` in two — the release's real width variation
  (age is Unicode decimal text, verified on the operator's machine 2026-12-19), which the audit
  must accept for that member only and report.
* a ``glaucoma.npy`` 0/1 label agreeing with a ``yes``/``no`` CSV column, ~50/50 split.
* an 11-column ``data_summary.csv`` with a free-text note column containing commas, apostrophes,
  doubled quotes, embedded newlines and non-ASCII characters; UTF-8 with BOM and CRLF endings.

What it does **not** reproduce
------------------------------
* Image *pixels*: the payload is real size for a small sample (``--image-bytes-sample``) and
  empty for the rest, so the fixture costs megabytes rather than 3.4 GB. This does not weaken the
  audit, which reads headers and small arrays, never the image payload — a property asserted in
  ``test_the_image_payload_is_never_decoded``.
* Clinical meaning: notes are generated lorem-like text. No patient data, real or derived.
* Member names other than ``slo_fundus``/``age``/``glaucoma`` are placeholders.

Usage
-----
    python tools/synthetic_dataset.py --dest /tmp/synthetic-fairvlmed --records 10000
    python tools/audit_dataset.py --dataset-root /tmp/synthetic-fairvlmed/extracted \
        --annotations /tmp/synthetic-fairvlmed/annotations/data_summary.csv \
        --image-shape 664x512 --members 8 --expect-counts training=7000,validation=1000,test=2000

Never point the audit at this fixture and call the dataset verified: it proves the instrument
scales, not that the downloaded archive is correct.
"""

from __future__ import annotations

import argparse
import csv
import random
import struct
import sys
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMAGE_SHAPE = (664, 512)
HEADER_COLUMNS = [
    "filename", "note", "use", "glaucoma", "race", "gender", "ethnicity", "dataset",
    "age", "height", "split_files",
]
SPLITS = ("Training", "Validation", "Test")
#: Split sizes from the operator-verified release (FairCLIP README: 7,000 / 1,000 / 2,000).
DEFAULT_SIZES = {"Training": 7000, "Validation": 1000, "Test": 2000}

NOTE_FRAGMENTS = [
    "Mild non-proliferative changes noted, no oedema.",
    "Disc appears healthy; cup-to-disc ratio 0.4.",
    "Follow-up recommended in 6 months, stable.",
    'Patient reports "flashes" occasionally, no detachment seen.',
    "Suspicious temporal rim thinning — correlate clinically.",
    "Macula flat, foveal reflex present.",
    "No diabetic retinopathy; grade 0.",
    "Optic nerve head: 0.6 C/D, ISNT rule respected.",
]
UNICODE_FRAGMENT = "Note rédigée en français — contrôle annuel."     # UTF-8 round-trip check


def npy(descr: str, shape: tuple[int, ...], payload: bytes = b"") -> bytes:
    """A v1 ``.npy`` stream with the payload starting on a 64-byte boundary."""
    spec = repr({"descr": descr, "fortran_order": False, "shape": shape})
    encoded = spec.encode("latin1")
    pad = (64 - (10 + len(encoded) + 1) % 64) % 64
    header = encoded + b" " * pad + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload


def make_note(rng: random.Random, *, multiline: bool, unicode_line: bool) -> str:
    note = rng.choice(NOTE_FRAGMENTS)
    if unicode_line:
        note += " " + UNICODE_FRAGMENT
    if multiline:
        note += "\nAdditional free-text line, with a comma and a colon: stable."
    return note


def write_record(path: Path, *, label: int, age_small: bool, image_bytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = npy("|u1", IMAGE_SHAPE, bytes(image_bytes))
    age = (npy("<U1", (1,), "9".encode("utf-32-le")) if age_small
           else npy("<U2", (1,), "60".encode("utf-32-le")))
    members = {
        "slo_fundus.npy": image,
        "age.npy": age,
        "glaucoma.npy": npy("|u1", (1,), bytes([label])),
        "race.npy": npy("|u1", (1,), b"\x01"),
        "gender.npy": npy("|u1", (1,), b"\x01"),
        "ethnicity.npy": npy("|u1", (1,), b"\x00"),
        "dataset.npy": npy("|u1", (1,), b"\x01"),
        "height.npy": npy("<i8", (1,), struct.pack("<q", 664)),
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def build(dest: Path, *, records: int, seed: int, image_bytes_sample: int) -> dict:
    rng = random.Random(seed)
    root = dest / "extracted"
    annotations = dest / "annotations"
    annotations.mkdir(parents=True, exist_ok=True)

    sizes = dict(DEFAULT_SIZES)
    total = sum(sizes.values())
    if records != total:                       # scale proportionally, largest-remainder
        sizes = {split: round(size * records / total) for split, size in sizes.items()}
        while sum(sizes.values()) < records:
            sizes["Training"] += 1
        while sum(sizes.values()) > records:
            sizes["Validation"] -= 1

    started = time.perf_counter()
    rows: list[dict] = []
    index = 0
    small_age_slots = {17, 8_341}              # two legitimate single-digit U1 records
    for split in SPLITS:
        for _ in range(sizes[split]):
            index += 1
            name = f"data_{index:05d}.npz"
            label = index % 2
            small = index in small_age_slots
            write_record(
                root / split / name,
                label=label,
                age_small=small,
                image_bytes=IMAGE_SHAPE[0] * IMAGE_SHAPE[1] if index <= image_bytes_sample else 0,
            )
            rows.append({
                "filename": name,
                "note": make_note(rng, multiline=index % 97 == 0, unicode_line=index % 31 == 0),
                "use": split,
                "glaucoma": "yes" if label else "no",
                "race": rng.choice(["asian", "black", "white", "other"]),
                "gender": rng.choice(["female", "male"]),
                "ethnicity": rng.choice(["hispanic", "non-hispanic"]),
                "dataset": "harvard",
                "age": "9" if small else str(rng.randint(18, 90)),
                "height": "664",
                "split_files": split.lower(),
            })

    csv_path = annotations / "data_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER_COLUMNS, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)

    return {
        "root": str(root),
        "annotations": str(csv_path),
        "records": index,
        "splits": sizes,
        "seconds": round(time.perf_counter() - started, 2),
        "csv_bytes": csv_path.stat().st_size,
        "tree_megabytes": round(sum(p.stat().st_size for p in root.rglob("*.npz")) / 2**20, 1),
        "multiline_notes": sum(1 for row in rows if "\n" in row["note"]),
        "small_age_records": len(small_age_slots & set(range(1, index + 1))),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a synthetic FairVLMed-shaped S1 fixture.")
    parser.add_argument("--dest", required=True, help="output directory (outside the repository)")
    parser.add_argument("--records", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20251219)
    parser.add_argument("--image-bytes-sample", type=int, default=50,
                        help="how many files carry a full-size image payload")
    args = parser.parse_args(argv)
    summary = build(Path(args.dest).expanduser(), records=args.records,
                    seed=args.seed, image_bytes_sample=args.image_bytes_sample)
    print(f"synthetic fixture: {summary['records']} records in {summary['seconds']}s")
    print(f"  tree        {summary['root']}  ({summary['tree_megabytes']} MB)")
    print(f"  annotations {summary['annotations']}  ({summary['csv_bytes']} bytes)")
    print(f"  splits      {summary['splits']}")
    print(f"  notes       {summary['multiline_notes']} with embedded newlines; "
          f"{summary['small_age_records']} narrow <U1 age records")
    print("  reminder    synthetic structure only — not evidence about the real archive")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
