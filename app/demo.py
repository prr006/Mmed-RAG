"""Build a synthetic FairVLMed-shaped fixture for tests and the local demo.

The real dataset (D:\\data\\FairVLMed) never leaves the operator's machine —
this module creates a small, clearly-marked stand-in with the exact same
layout: NPZ records (``slo_fundus`` 664×512 uint8 + demographics +
glaucoma), ``records.json``, P2 ``rankings.jsonl`` / ``summary.json`` /
labels / report, and provenance. Everything is deterministic for a given
seed, and every artifact carries ``"fixture": true`` so the UI can banner it.

Nothing here touches frozen experiment outputs; the fixture is written to
whatever destination directory the caller gives (default: outside the repo).

Usage::

    python -m app.demo --dest .demo --records 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import zipfile
from pathlib import Path
from typing import Any

WIDTH, HEIGHT = 664, 512
K_NEIGHBOURS = 15
SPLIT_DIRS = {"train": "Training", "validation": "Validation", "test": "Test"}


# ----------------------------------------------------------------- npy/NPZ
def _npy_bytes(descr: str, shape: tuple[int, ...], payload: bytes) -> bytes:
    """Minimal .npy v1 writer (C-order, little-endian descr)."""
    header = (
        "{'descr': " + repr(descr) + ", 'shape': " + repr(shape)
        + ", 'fortran_order': False}"
    )
    prefix = 10  # magic(6) + version(2) + uint16(2)
    pad = (64 - (prefix + len(header) + 1) % 64) % 64
    header_bytes = (header + " " * pad + "\n").encode("latin1")
    return (
        b"\x93NUMPY\x01\x00"
        + struct.pack("<H", len(header_bytes))
        + header_bytes
        + payload
    )


def _u1_image(seed_index: int) -> bytes:
    """A recognisable 664×512 grayscale pattern unique per record.

    Built by tiling a short per-row period (O(period) per row instead of a
    per-pixel Python loop), then stamping a bright index marker.
    """
    base = (seed_index * 37) % 160
    row_step = 3 + (seed_index % 5)
    col_step = 5 + (seed_index % 7)
    period = 160 // math.gcd(col_step, 160)
    row_pattern = bytes((c * col_step) % 160 for c in range(period))
    reps = (WIDTH + period - 1) // period
    pixels = bytearray()
    for r in range(HEIGHT):
        offset = (base + r * row_step) % 160
        row = bytes((v + offset) % 160 for v in row_pattern)
        pixels += (row * reps)[:WIDTH]
    # bright index marker so images are visually distinguishable
    mark_r = 40 + (seed_index * 17) % (HEIGHT - 90)
    mark_c = 40 + (seed_index * 29) % (WIDTH - 90)
    marker = bytes([235] * 48)
    for r in range(mark_r, min(mark_r + 48, HEIGHT)):
        start = r * WIDTH + mark_c
        pixels[start:start + 48] = marker
    return bytes(pixels)


def _write_npz(path: Path, *, index: int, label: int, split_seed: int) -> None:
    age = 40 + (index * 7 + split_seed) % 45
    gender = ("Female", "Male", "Other")[index % 3]
    race = ("Asian", "Black", "White", "Other")[index % 4]
    ethnicity = ("Hispanic or Latino", "Not Hispanic or Latino")[index % 2]
    language = ("English", "Spanish", "Other")[index % 3]
    marital = ("Married", "Single", "Divorced", "Widowed")[index % 4]
    members = {
        "slo_fundus.npy": _npy_bytes("|u1", (HEIGHT, WIDTH), _u1_image(index)),
        "age.npy": _npy_bytes("<i8", (), struct.pack("<q", age)),
        "glaucoma.npy": _npy_bytes("<i8", (), struct.pack("<q", label)),
        "gender.npy": _npy_bytes("<U8", (), gender.encode("utf-32-le").ljust(32, b"\x00")),
        "race.npy": _npy_bytes("<U16", (), race.encode("utf-32-le").ljust(64, b"\x00")),
        "ethnicity.npy": _npy_bytes(
            "<U32", (), ethnicity.encode("utf-32-le").ljust(128, b"\x00")
        ),
        "language.npy": _npy_bytes("<U16", (), language.encode("utf-32-le").ljust(64, b"\x00")),
        "marital_status.npy": _npy_bytes(
            "<U16", (), marital.encode("utf-32-le").ljust(64, b"\x00")
        ),
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)


# ------------------------------------------------------------------- auroc
def _auroc(scores: list[float], labels: list[int]) -> float:
    from m1.eval.metrics import auroc

    return auroc(scores, labels)


def _noise(q: int, r: int, seed: int) -> float:
    """SplitMix64-style integer hash → uniform in [0, 1), uncorrelated with r."""
    mask = 0xFFFFFFFFFFFFFFFF
    x = (q * 0x9E3779B97F4A7C15 + r * 0xBF58476D1CE4E5B9 + seed * 0x94D049BB133111EB) & mask
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & mask
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & mask
    x ^= x >> 31
    return (x >> 11) / float(1 << 53)


def _score(query_label: int, corpus_label: int, q: int, r: int, seed: int) -> float:
    """Deterministic pseudo-similarity in (0, 1], mildly label-correlated.

    The label term is deliberately weaker than the noise term so the fixture
    AUROC lands in a plausible mid range instead of a suspicious perfect 1.0.
    """
    noise = _noise(q, r, seed)
    match = 0.02 if query_label == corpus_label else 0.0
    return round(0.30 + 0.50 * noise + match, 15)


# ------------------------------------------------------------------ builder
def build_fixture(dest: Path, *, records: int = 100, seed: int = 20251220) -> dict[str, Any]:
    """Create the full fixture tree under ``dest``; returns a summary dict."""
    if records < 25:
        raise ValueError("need at least 25 records so the train split holds 15 neighbours")
    n_train = int(round(0.7 * records))
    n_val = int(round(0.1 * records))
    n_test = records - n_train - n_val
    if n_test < 2 or n_train < K_NEIGHBOURS:
        raise ValueError(f"degenerate split train={n_train} val={n_val} test={n_test}")

    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"destination {dest} exists and is not empty")
    dest.mkdir(parents=True, exist_ok=True)

    # Deterministic split assignment: first n_train rows are training, etc.
    splits: list[str] = (
        ["train"] * n_train + ["validation"] * n_val + ["test"] * n_test
    )
    labels: list[int] = [(i // 2) % 2 for i in range(records)]
    entries: list[dict[str, str]] = []
    for i, split in enumerate(splits):
        filename = f"data_{i:05d}.npz"
        rel_dir = SPLIT_DIRS[split]
        out = dest / rel_dir / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_npz(out, index=i, label=labels[i], split_seed=seed)
        entries.append(
            {"split": rel_dir, "filename": filename, "path": f"{rel_dir}/{filename}"}
        )
    records_path = dest / "records.json"
    records_path.write_text(json.dumps(entries, indent=1), encoding="utf-8")

    train_rows = [i for i, s in enumerate(splits) if s == "train"]
    test_rows = [i for i, s in enumerate(splits) if s == "test"]

    # P2 run directory (sibling of the dataset root, mirroring the layout).
    run_dir = dest / "p2-run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ranking_lines: list[str] = []
    fractions: dict[int, float] = {}
    for q in test_rows:
        # Rank all training rows by the pseudo-similarity; keep top-15 stored,
        # and score the AUROC@5 fraction exactly like the pipeline does
        # (m1.eval.retrieval.glaucoma_fraction with config.PRIMARY_K = 5).
        ordered = sorted(
            train_rows,
            key=lambda r: (-_score(labels[q], labels[r], q, r, seed), r),
        )[:K_NEIGHBOURS]
        for r in ordered:
            score = _score(labels[q], labels[r], q, r, seed)
            ranking_lines.append(
                json.dumps({"q": q, "r": r, "score": repr(score)})
            )
        fractions[q] = sum(labels[r] for r in ordered[:5]) / 5.0
    rankings_path = run_dir / "rankings.jsonl"
    rankings_path.write_text("\n".join(ranking_lines) + "\n", encoding="utf-8")

    corpus_labels = {
        entries[i]["filename"]: labels[i] for i in train_rows
    }
    test_labels = {entries[i]["filename"]: labels[i] for i in test_rows}
    (run_dir / "corpus_labels.json").write_text(
        json.dumps(corpus_labels, indent=1, sort_keys=True), encoding="utf-8"
    )
    (run_dir / "test_labels.json").write_text(
        json.dumps(test_labels, indent=1, sort_keys=True), encoding="utf-8"
    )

    # AUROC over the fixture itself (real number for this synthetic data).
    ordered_q = sorted(test_rows)
    auroc_value = _auroc(
        [fractions[q] for q in ordered_q],
        [labels[q] for q in ordered_q],
    )
    rankings_sha = hashlib.sha256(rankings_path.read_bytes()).hexdigest()
    records_sha = hashlib.sha256(records_path.read_bytes()).hexdigest()
    plan_digest = hashlib.sha256(
        f"fixture-plan:{seed}:{records}".encode()
    ).hexdigest()

    summary = {
        "schema": "m1.s4.summary/2",
        "track": "P2",
        "fixture": True,
        "auroc": auroc_value,
        "n_queries": len(test_rows),
        "rankings_backend": "numpy",
        "plan_digest": plan_digest,
        "rankings_sha256": rankings_sha,
        "frozen_ranking_digest": rankings_sha,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8"
    )
    (run_dir / "report.md").write_text(
        "\n".join(
            [
                "# P2 report (SYNTHETIC FIXTURE — not a real experiment)",
                "",
                "| field | value |",
                "| --- | --- |",
                f"| AUROC | {auroc_value:.6f} |",
                f"| queries | {len(test_rows)} |",
                f"| corpus | {n_train} |",
                "| backend | numpy |",
                "",
                "This file was generated by `python -m app.demo`. It exists so the",
                "application's report view can be exercised without the frozen",
                "experiment outputs.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    prov_dir = dest.parent / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "fixture": True,
        "schema": "m1.provenance/1",
        "note": "synthetic fixture — not a frozen experiment provenance",
        "digests": {
            "records_sha256": records_sha,
            "rankings_sha256": rankings_sha,
            "plan_digest": plan_digest,
        },
        "counts": {"records": records, "train": n_train,
                   "validation": n_val, "test": n_test},
    }
    prov_path = prov_dir / "p2_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=1, sort_keys=True), encoding="utf-8")

    return {
        "dest": str(dest),
        "records": records,
        "splits": {"train": n_train, "validation": n_val, "test": n_test},
        "auroc": auroc_value,
        "p2_run": str(run_dir),
        "provenance": str(prov_path),
        "records_path": str(records_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.demo",
        description="Build a synthetic FairVLMed-shaped fixture for tests/demo.",
    )
    parser.add_argument("--dest", required=True, help="empty destination directory")
    parser.add_argument("--records", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20251220)
    args = parser.parse_args(argv)
    info = build_fixture(Path(str(args.dest)), records=args.records, seed=args.seed)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
