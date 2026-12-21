"""Private local IU-Xray ingestion: download, preserve, audit (WP-gamma).

Official source only: the NLM Open-i chest X-ray collection
(``NLMCXR_png.tgz``). License posture (NLM FAQ + spec research notes):
CC BY-NC-ND 4.0 for the IU hospital-network images, NLM requests no
sharing outside the research group plus attribution/citation
(Demner-Fushman et al., PMID 26133894). Keep everything local and
private; never redistribute, never commit data to git.

Layout under ``--data-root`` (default ``/home/user/iu-xray-data``,
deliberately OUTSIDE the repository):

* ``archive/NLMCXR_png.tgz`` — downloaded archive, preserved byte-for-byte
  (sha256 recorded; never modified after download);
* ``extracted/`` — untouched extraction of the archive;
* ``images/<CXR…>/<0|1>.png`` — derived per-study tree matching the
  annotation ``image_path`` references, built only where the mapping is
  unambiguous (native candidate count == annotation ref count, sorted
  order) and flagged otherwise — the ``0.png``/``1.png`` correspondence
  to native files is *unverified* and no view semantics are assigned;
* ``manifest.json`` / ``audit.txt`` — machine-readable + human audit.

Audit covers: archive integrity (size/sha256), native counts vs the
FAQ's 7,470 images / 3,955 reports, decode-check of every native PNG
(with Pillow when available, IHDR-structure-only otherwise), dimensions
and modes, per-study ref resolution, and split membership (from the
annotation adapter). Exit 2 on any refusal (unreachable source,
unsafe archive members, missing annotations); audit findings are data,
reported in the manifest whether or not they are clean.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ARCHIVE_URL = "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz"
EXPECTED_NATIVE_IMAGES = 7470   # NLM FAQ: IU subset image count
EXPECTED_NATIVE_REPORTS = 3955  # NLM FAQ: IU subset report count


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(url: str, dest: Path, *, force: bool = False) -> dict:
    """Stream the archive to ``dest`` (skipped if present unless forced)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return {"url": url, "path": str(dest), "bytes": dest.stat().st_size,
                "sha256": _sha256_file(dest), "downloaded": False}
    tmp = dest.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "mmed-rag-iu-ingest/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
    except (urllib.error.URLError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"download failed from {url}: {exc}\n"
            "Run this on a machine with unrestricted egress to openi.nlm.nih.gov "
            "(sandbox allowlists may block it), or place the archive at the "
            f"destination manually: {dest}"
        ) from None
    tmp.replace(dest)   # atomic: a partial download never masquerades as the archive
    return {"url": url, "path": str(dest), "bytes": dest.stat().st_size,
            "sha256": _sha256_file(dest), "downloaded": True}


def safe_extract(archive: Path, dest: Path) -> list[str]:
    """Extract a tar.gz refusing any member that would escape ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    extracted: list[str] = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if not target.is_relative_to(root):
                raise SystemExit(
                    f"refusing archive member {member.name!r}: resolves outside {dest} "
                    "(path traversal in upstream archive)"
                )
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise SystemExit(f"refusing non-file archive member {member.name!r} ({member.type!r})")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise SystemExit(f"cannot read archive member {member.name!r}")
            with source, target.open("wb") as out:
                while chunk := source.read(1 << 20):
                    out.write(chunk)
            extracted.append(target.relative_to(root).as_posix())
    return extracted


def _native_files(extracted: Path) -> list[Path]:
    return sorted(p for p in extracted.rglob("*") if p.is_file())


def _decode_check(path: Path, *, has_pil: bool) -> dict:
    """Full decode when Pillow exists; IHDR structure check otherwise."""
    if has_pil:
        from app.png_image import PngReadError, read_png_rgb

        try:
            decoded = read_png_rgb(path)
            return {"status": "ok", "width": decoded.width, "height": decoded.height,
                    "source_mode": decoded.source_mode}
        except PngReadError as exc:
            return {"status": "corrupt", "error": str(exc)}
    from app.png import decode_png_size

    try:
        # IHDR lives in the first 24 bytes; decode_png_size only reads those.
        width, height = decode_png_size(path.read_bytes()[:64])
        return {"status": "skipped-no-pillow", "width": width, "height": height}
    except Exception as exc:  # unreadable header: report, don't crash the audit
        return {"status": "corrupt", "error": f"IHDR parse failed ({exc})"}


def audit(extracted: Path, annotations_root: Path, derived_images: Path,
          archive_info: dict) -> dict:
    """Build the ingestion manifest (also writes the derived image tree)."""
    from m1.dataset import IUxrayAdapter

    adapter = IUxrayAdapter()
    records = adapter.load_canonical_records(Path(annotations_root))
    splits = Counter(r.split for r in records)

    has_pil = importlib.util.find_spec("PIL") is not None
    files = _native_files(Path(extracted))
    pngs = [p for p in files if p.suffix.lower() == ".png"]
    width_counter: Counter = Counter()
    mode_counter: Counter = Counter()
    decoded_ok = 0
    failures: list[dict] = []
    by_uid: dict[str, list[Path]] = {}
    for path in pngs:
        result = _decode_check(path, has_pil=has_pil)
        if result["status"] == "ok":
            decoded_ok += 1
            width_counter[(result["width"], result["height"])] += 1
            mode_counter[result["source_mode"]] += 1
        elif result["status"] == "corrupt":
            failures.append({"file": path.name, "error": result["error"]})
        else:  # skipped-no-pillow still yields dimensions for the histogram
            width_counter[(result.get("width"), result.get("height"))] += 1
        by_uid.setdefault(path.stem.split("_")[0], []).append(path)

    studies = []
    counts = Counter()
    for record in records:
        refs = [r for r in record.texts.get("images", "").split("\n") if r]
        uid = record.metadata["report_uid"].value
        candidates = sorted(by_uid.get(uid, []), key=lambda p: p.name)
        derived_sha: dict[str, str] = {}
        if candidates and len(candidates) == len(refs):
            mapping = "mapped-sorted-native-order (view correspondence unverified)"
            for ref, native in zip(refs, candidates):
                target = derived_images / ref
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(native.read_bytes())
                derived_sha[ref] = _sha256_file(target)
            counts["mapped"] += 1
        elif candidates:
            mapping = f"ambiguous: {len(candidates)} native files vs {len(refs)} refs"
            counts["ambiguous"] += 1
        else:
            mapping = "missing: no native files for report_uid"
            counts["missing"] += 1
        studies.append({
            "study_id": record.record_id,
            "report_uid": uid,
            "split": record.split,
            "refs": refs,
            "native_files": [p.name for p in candidates],
            "mapping": mapping,
            "derived_sha256": derived_sha,
        })

    return {
        "source": {
            "archive_url": ARCHIVE_URL,
            "license": "CC BY-NC-ND 4.0 (NLM FAQ, IU collection); NLM requests: "
                       "no sharing outside the research group; attribute NLM/NIH; "
                       "cite Demner-Fushman et al., JAMIA 2016 (PMID 26133894)",
            "archive": archive_info,
        },
        "extracted": {
            "n_files": len(files),
            "n_png": len(pngs),
            "n_other": len(files) - len(pngs),
            "expected_native_images": EXPECTED_NATIVE_IMAGES,
            "count_matches_faq": len(pngs) == EXPECTED_NATIVE_IMAGES,
        },
        "decode": {
            "pillow_available": has_pil,
            "checked": len(pngs),
            "ok": decoded_ok,
            "failures": failures,
            "dimension_histogram_top10": [
                {"width": w, "height": h, "count": n}
                for (w, h), n in width_counter.most_common(10)
            ],
            "source_mode_histogram": dict(sorted(mode_counter.items())),
        },
        "annotations": {
            "n_studies": len(records),
            "splits": dict(sorted(splits.items())),
        },
        "studies": {
            "n_mapped": counts["mapped"],
            "n_ambiguous": counts["ambiguous"],
            "n_missing": counts["missing"],
            "per_study": studies,
        },
    }


def _audit_text(manifest: dict) -> str:
    ex, dec, st = manifest["extracted"], manifest["decode"], manifest["studies"]
    lines = [
        "IU-Xray ingestion audit (private local copy; do not redistribute)",
        f"source: {manifest['source']['archive_url']}",
        f"archive: {manifest['source']['archive']['path']} "
        f"({manifest['source']['archive']['bytes']} bytes, sha256 "
        f"{manifest['source']['archive']['sha256'][:16]}...)",
        f"native PNGs: {ex['n_png']} (FAQ expects {ex['expected_native_images']}; "
        f"match={ex['count_matches_faq']}), other files: {ex['n_other']}",
        f"decode: checked={dec['checked']} ok={dec['ok']} "
        f"failures={len(dec['failures'])} pillow={dec['pillow_available']}",
    ]
    for failure in dec["failures"][:20]:
        lines.append(f"  DECODE FAILURE {failure['file']}: {failure['error']}")
    if dec["failures"]:
        lines.append(f"  ... ({len(dec['failures'])} failures total; see manifest.json)")
    lines += [
        f"annotations: {manifest['annotations']['n_studies']} studies, "
        f"splits={manifest['annotations']['splits']}",
        f"study mapping: mapped={st['n_mapped']} ambiguous={st['n_ambiguous']} "
        f"missing={st['n_missing']} (0.png/1.png correspondence unverified; "
        "no view semantics assigned)",
        "license: CC BY-NC-ND 4.0 (NLM FAQ); no sharing outside the research "
        "group; cite Demner-Fushman et al. 2016 (PMID 26133894).",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=Path("/home/user/iu-xray-data"),
                        help="private data root OUTSIDE the git repository")
    parser.add_argument("--annotations-root", type=Path, required=True,
                        help="upstream MMed-RAG data/ tree (radiology annotation files)")
    parser.add_argument("--url", default=ARCHIVE_URL)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--skip-download", action="store_true",
                        help="audit an archive already placed at the destination")
    args = parser.parse_args(argv)

    archive_path = args.data_root / "archive" / "NLMCXR_png.tgz"
    if args.skip_download and not archive_path.is_file():
        print(f"archive not found at {archive_path}: download it there first "
              "(or omit --skip-download)", file=sys.stderr)
        return 2
    archive_info = download_archive(args.url, archive_path, force=args.force_download)
    extracted_dir = args.data_root / "extracted"
    safe_extract(archive_path, extracted_dir)
    manifest = audit(extracted_dir, args.annotations_root,
                     args.data_root / "images", archive_info)
    (args.data_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.data_root / "audit.txt").write_text(_audit_text(manifest), encoding="utf-8")
    print(_audit_text(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
