"""Dataset adapters: from each source's own files to rows of the unified schema.

IU-Xray and FairVLMed go through the project's existing adapters. PMC-OA pathology and
HAM10000 are new. The three ``*-substitute`` datasets are small public sets that can be
fetched without an account; they exist to run the pipeline end to end and are never
reported as the four main datasets.

``m1.dataset.REGISTRY`` is unchanged: it describes datasets bound to stored RN50 vectors,
and these are not.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Iterator, Mapping, Protocol

from m1.multidomain.schema import MultiDomainError, read_json, read_jsonl


class AdapterError(MultiDomainError):
    """A dataset's files are absent or not in the expected layout."""


#: One source row: the schema's fields without record_id, dataset, domain and checksum.
Row = dict[str, Any]


class Adapter(Protocol):
    dataset: str
    domain: str
    #: ``published`` splits are kept; ``grouped`` ones are made here by patient or article.
    splits: str
    substitute: bool
    max_per_group: int | None

    def rows(self, root: Path) -> Iterator[Row]: ...


def _need(path: Path, hint: str) -> Path:
    if not path.exists():
        raise AdapterError(f"not found: {path} ({hint})")
    return path


def _csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class IUXray:
    """Open-i chest X-rays with their original reports, from ``tools/iu_ingest.py``."""

    dataset, domain, splits = "iu-xray", "radiology", "published"
    substitute, max_per_group = False, None

    def __init__(self, annotations: str | Path | None = None) -> None:
        self.annotations = Path(annotations) if annotations else None

    def rows(self, root: Path) -> Iterator[Row]:
        from m1.dataset import IUxrayAdapter

        if self.annotations is None:
            raise AdapterError("iu-xray needs annotations = the upstream data/ folder")
        manifest = read_json(_need(Path(root) / "manifest.json", "run tools/iu_ingest.py"))
        mapped = {s["study_id"] for s in manifest["studies"]["per_study"]
                  if s["mapping"].startswith("mapped")}
        license_name = IUxrayAdapter.spec.license.name
        for record in IUxrayAdapter().load_canonical_records(self.annotations):
            if record.record_id not in mapped or record.image_ref is None:
                continue
            uid = str(record.metadata_value("report_uid"))
            yield {
                "source_id": record.record_id, "image_path": f"images/{record.image_ref}",
                "original_text": record.texts["report"], "text_type": "clinical_report",
                "labels": (), "patient_id": uid, "study_id": record.record_id,
                "split": {"validation": "val"}.get(record.split, record.split),
                "license": license_name,
                "metadata_provenance": {
                    "text": "Open-i report as released by MMed-RAG",
                    "patient_id": "report uid; one study per patient by the collection's "
                                  "design, not a patient number",
                    "image": "first image of the study; its view is not known",
                },
            }


class FairVLMed:
    """SLO fundus images with GPT-4 summaries of the clinical notes.

    The summary is what the paper and this project's earlier experiments search. It is a
    ``generated_description`` and never a reference answer; the glaucoma label is. The
    published validation split stays untouched (decision D03), so ``val`` is cut out of the
    published training split.
    """

    dataset, domain, splits = "fairvlmed", "ophthalmology", "published-train-divided"
    substitute, max_per_group = False, None

    def __init__(self, text_field: str = "gpt4_summary") -> None:
        if text_field not in ("gpt4_summary", "note"):
            raise AdapterError("fairvlmed text_field must be gpt4_summary or note")
        self.text_field = text_field

    def rows(self, root: Path) -> Iterator[Row]:
        from m1.dataset import FAIRVLMED, FairVLMedAdapter

        root = _need(Path(root), "the FairVLMed folder")
        files: dict[str, Path] = {}
        for path in sorted(root.rglob("*.npz")):
            if path.name in files:
                raise AdapterError(f"{path.name} exists twice under {root}")
            files[path.name] = path
        generated = self.text_field == "gpt4_summary"
        # The reader sees the reserved validation rows; they are dropped here, unused.
        records = [r for r in FairVLMedAdapter().load_records(root, allow_val=True)
                   if r.split != "validation"]
        texts = self._texts(Path(records[0].source_file)) if records else {}
        for record in records:
            name = Path(str(record.raw_id)).name
            name = name if name.endswith(".npz") else name + ".npz"
            text = texts.get(name, "")
            if name not in files or not text:
                continue
            label = {0: "no glaucoma", 1: "glaucoma"}.get(record.glaucoma)
            yield {
                "source_id": name,
                "image_path": f"{files[name].relative_to(root).as_posix()}::"
                              f"{FAIRVLMED.image.member}",
                "original_text": text,
                "text_type": "generated_description" if generated else "clinical_note",
                "labels": (label,) if label else (), "diagnosis": label,
                "study_id": Path(name).stem,
                "split": {"training": "train"}.get(record.split, record.split),
                "license": FAIRVLMED.license.name,
                "metadata_provenance": {
                    "text": "GPT-4 summary of the clinical note" if generated
                            else "de-identified clinical note",
                    "diagnosis": "glaucoma label recorded in the dataset",
                    "patient_id": "none published; the paper says one record per patient",
                },
            }

    def _texts(self, table: Path) -> dict[str, str]:
        rows = _csv(table)
        if missing := {"filename", self.text_field} - set(rows[0] if rows else ()):
            raise AdapterError(f"{table} has no column {', '.join(sorted(missing))}")
        return {r["filename"].strip(): (r[self.text_field] or "").strip() for r in rows}


class PmcOaPathology:
    """Histology figures and captions, selected from PMC-OA by ``acquire``."""

    dataset, domain, splits = "pmc-oa-pathology", "pathology", "grouped"
    substitute, max_per_group = False, None

    def rows(self, root: Path) -> Iterator[Row]:
        for row in read_jsonl(_need(Path(root) / "subset.jsonl", "run acquire pmc-oa")):
            article, figure = pmc_ids(row["image"])
            yield {
                "source_id": row["image"], "image_path": f"images/{row['image']}",
                "original_text": row["caption"], "text_type": "image_caption",
                "labels": (), "study_id": f"{article}_{figure}", "article_id": article,
                "license": row["license"],
                "metadata_provenance": {
                    "text": "figure caption; PMC-OA divided compound captions with ChatGPT",
                    "study_id": "article and figure number, from the file name",
                    "license": row.get("license_source", "unknown"),
                    "selection": row.get("selected_by", "unknown"),
                },
            }


_PMC_NAME = re.compile(r"(PMC\d+)_(.+?)(?:_\d+)?\.(?:jpe?g|png)", re.I)


def pmc_ids(name: str) -> tuple[str, str]:
    """``PMC212319_Fig3_4.jpg`` -> article ``PMC212319``, figure ``Fig3``."""
    match = _PMC_NAME.fullmatch(name)
    if match is None:
        raise AdapterError(f"{name!r} does not name a PMC article")
    return match[1].upper(), match[2]


#: HAM10000's seven codes, as its data descriptor defines them.
HAM_CLASSES = {
    "akiec": "actinic keratosis or intraepithelial carcinoma",
    "bcc": "basal cell carcinoma",
    "bkl": "benign keratosis-like lesion",
    "df": "dermatofibroma",
    "mel": "melanoma",
    "nv": "melanocytic nevus",
    "vasc": "vascular lesion",
}


class HAM10000:
    """Dermatoscopic images with a diagnosis and no text: the diagnosis is all there is."""

    dataset, domain, splits = "ham10000", "dermatology", "grouped"
    substitute, max_per_group = False, 1

    def rows(self, root: Path) -> Iterator[Row]:
        root = _need(Path(root), "run acquire ham10000")
        files = {p.stem: p.relative_to(root).as_posix() for p in sorted(root.rglob("ISIC_*.jpg"))}
        table = next((p for p in (root / "HAM10000_metadata.csv", root / "HAM10000_metadata")
                      if p.is_file()), None)
        if table is not None:
            for row in _csv(table):
                if row["image_id"] not in files:
                    continue
                if row["dx"] not in HAM_CLASSES:
                    raise AdapterError(f"{row['image_id']}: unknown class {row['dx']!r}")
                yield self._row(row["image_id"], files, HAM_CLASSES[row["dx"]],
                                row["lesion_id"], "CC BY-NC 4.0",
                                f"HAM10000 metadata; confirmed by {row['dx_type']}")
            return
        listing = _need(root / "isic_metadata.jsonl", "or HAM10000_metadata.csv")
        for item in read_jsonl(listing):
            clinical = item["metadata"]["clinical"]
            label = isic_diagnosis(clinical)
            if item["isic_id"] in files and label and clinical.get("lesion_id"):
                yield self._row(
                    item["isic_id"], files, label, clinical["lesion_id"],
                    item["copyright_license"],
                    f"ISIC Archive; confirmed by {clinical.get('diagnosis_confirm_type')}")

    def _row(self, name: str, files: Mapping[str, str], label: str, lesion: str,
             license_name: str, source: str) -> Row:
        return {
            "source_id": name, "image_path": files[name], "original_text": label,
            "text_type": "diagnostic_label", "labels": (label,), "diagnosis": label,
            "study_id": lesion, "license": license_name,
            "metadata_provenance": {
                "diagnosis": source, "text": "no text is published; this is the class label",
                "study_id": "lesion id", "patient_id": "not published",
            },
        }


def isic_diagnosis(clinical: Mapping[str, Any]) -> str | None:
    """The most specific diagnosis ISIC records, in lower case."""
    for level in ("diagnosis_3", "diagnosis_2"):
        if value := clinical.get(level):
            return str(value).strip().lower()
    return None


class CovidCxr:
    """Substitute for IU-Xray: published case images with their clinical notes."""

    dataset, domain, splits = "covid-cxr-substitute", "radiology", "grouped"
    substitute, max_per_group = True, 2

    def rows(self, root: Path) -> Iterator[Row]:
        for row in _csv(_need(Path(root) / "metadata.csv", "run acquire covid-cxr")):
            if not usable_covid(row) or not (Path(root) / "images" / row["filename"]).is_file():
                continue
            finding = row["finding"].strip()
            label = finding.split("/")[-1].strip().lower()
            named = label not in ("", "todo", "unknown")
            yield {
                "source_id": row["filename"], "image_path": f"images/{row['filename']}",
                "original_text": row["clinical_notes"].strip(), "text_type": "clinical_note",
                "labels": (label,) if named else (), "diagnosis": label if named else None,
                "patient_id": row["patientid"].strip() or None,
                "article_id": (row["doi"] or row["url"]).strip() or None,
                "license": row["license"].strip(),
                "metadata_provenance": {
                    "text": "clinical notes column; may mention history and other scans",
                    "diagnosis": f"finding column: {finding}",
                    "source": row["url"].strip() or "unknown",
                },
            }


def usable_covid(row: Mapping[str, str]) -> bool:
    return (row["modality"] == "X-ray" and row["folder"] == "images"
            and row["license"].strip().upper().startswith("CC")
            and len(row["clinical_notes"].split()) >= 5)


class HeiMed:
    """Substitute for FairVLMed: fundus photographs with an expert's exudate marking."""

    dataset, domain, splits = "hei-med-substitute", "ophthalmology", "grouped"
    substitute, max_per_group = True, None

    def rows(self, root: Path) -> Iterator[Row]:
        folder = _need(Path(root) / "DMED", "run acquire hei-med")
        for picture in sorted(folder.glob("*.jpg")):
            marking = picture.with_suffix(".GND")
            if not marking.is_file():
                continue
            label = "exudates marked" if gnd_has_exudates(marking) else "no exudates marked"
            yield {
                "source_id": picture.name, "image_path": f"DMED/{picture.name}",
                "original_text": label, "text_type": "diagnostic_label", "labels": (label,),
                "diagnosis": label,
                "patient_id": picture.stem.split("_(")[0],
                "license": "non-commercial research use (HEI-MED README)",
                "metadata_provenance": {
                    "diagnosis": "whether the expert's .GND file marks an exudate region",
                    "text": "no text is published; this is the marking, put into words",
                    "patient_id": "number at the start of the file name",
                },
            }


def gnd_has_exudates(path: Path) -> bool:
    """Whether a HEI-MED marking lists an ``Exudate`` region (other lesions do not count)."""
    lines = path.read_text(encoding="latin-1").splitlines()
    return any(re.fullmatch(r"Exudate \d+", line.strip()) for line in lines)


class MelanocyticHE:
    """Substitute for PMC-OA: H&E panels from ten open-access articles."""

    dataset, domain, splits = "melanocytic-he-substitute", "pathology", "grouped"
    substitute, max_per_group = True, None

    def rows(self, root: Path) -> Iterator[Row]:
        base = _need(Path(root) / "data" / "pubmed_fulltexts", "run acquire melanocytic-he")
        for listing in sorted(base.glob("PMC*/extracted_subfigures/selected_he/*_captions.json")):
            article = listing.parents[2].name
            license_name = nxml_license(base / article)
            if license_name is None:
                continue
            for name, entry in sorted(read_json(listing).items()):
                caption = str(entry.get("caption") or "").strip()
                if not caption or not (listing.parent / name).is_file():
                    continue
                yield {
                    "source_id": f"{article}/{name}",
                    "image_path": (listing.parent / name).relative_to(root).as_posix(),
                    "original_text": caption, "text_type": "image_caption", "labels": (),
                    "study_id": f"{article}_{Path(name).stem.rsplit('_', 1)[0]}",
                    "article_id": article, "license": license_name,
                    "metadata_provenance": {
                        "text": "original caption; the repository's enriched_caption is "
                                "generated and is not used",
                        "license": "license link in the article's XML",
                        "study_id": "figure; its panels share one caption",
                    },
                }


def nxml_license(folder: Path) -> str | None:
    """The Creative Commons licence an article's XML links to."""
    for path in sorted(folder.rglob("*.nxml")):
        found = re.search(r"creativecommons\.org/(licenses|publicdomain)/([a-z-]+)/([\d.]+)",
                          path.read_text(encoding="utf-8", errors="replace"))
        if found:
            return ("CC0 " if found[1] == "publicdomain" else f"CC {found[2].upper()} ") + found[3]
    return None


ADAPTERS: dict[str, type] = {
    a.dataset: a for a in (
        IUXray, FairVLMed, PmcOaPathology, HAM10000, CovidCxr, HeiMed, MelanocyticHE)
}


def build(dataset: str, options: Mapping[str, Any] | None = None) -> Adapter:
    if dataset not in ADAPTERS:
        raise AdapterError(f"unknown dataset {dataset!r}; known: {', '.join(sorted(ADAPTERS))}")
    try:
        return ADAPTERS[dataset](**(options or {}))
    except TypeError as exc:
        raise AdapterError(f"{dataset}: {exc}") from None
