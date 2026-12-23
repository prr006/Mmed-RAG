#!/usr/bin/env python3
"""Answer a clinical question about a held-out image, entirely on this machine.

    python tools/run_workflow.py check       find and test every input, show what is retrieved
    python tools/run_workflow.py download    MedGemma 2 E4B (6.2 GB) and llama.cpp (31 MB)
    python tools/run_workflow.py run         two published test questions
    python tools/run_workflow.py run --image FILE --question "..."

``--dataset`` is ``fairvlmed`` or ``iu-xray``; without it ``M1_APP_DATASET`` decides, as in
the viewer. FairVLMed is the first engineering slice, not the proposed radiology system.
IU-Xray is the radiology path: ``tools/iu_ingest.py`` prepares its images, the ``index``
command its vectors. Nobody has run it on real images yet.

Use the Python that has torch, i.e. ``.venv-s3`` on the project PC. Nothing is installed
into it. Records go to ``runs/workflow/`` (not in Git).
Exit codes: 0 done, 1 a case failed, 2 something is missing or does not fit.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import http.client
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.explorer import ExplorerError, ExplorerService  # noqa: E402
from app.npz_image import ImageReadError  # noqa: E402
from app.png_image import PngReadError, read_png_rgb  # noqa: E402
from app.settings import SettingsError, load_settings  # noqa: E402
from m1 import config  # noqa: E402
from m1.data.schema import M1Error  # noqa: E402
from m1.dataset import REGISTRY, build_adapter  # noqa: E402
from m1.embedding import rn50  # noqa: E402
from m1.embedding.alignment import build_alignment, parse_records  # noqa: E402
from m1.embedding.artifacts import ArtifactSpec, inspect, sha256_file  # noqa: E402
from m1.experiment.iu_paired import _code_revision  # noqa: E402
from m1.inference import medgemma  # noqa: E402
from m1.inference.answer_case import (  # noqa: E402
    DISCLAIMER,
    Case,
    ReportIndex,
    WorkflowError,
    plain,
    retrieve,
    run_cases,
)
from m1.inference.telemetry import NO_WINDOW, gpu, ram_mib  # noqa: E402
from m1.retrieval.context_selection import DEFAULT_GAMMA  # noqa: E402
from tools import iu_embed  # noqa: E402
from tools.s4_extract_text import read_train_texts  # noqa: E402
from tools.s4_prepare_p1 import (  # noqa: E402
    APPROVED_IMAGE_PAYLOAD_SHA256,
    APPROVED_RECORDS_SHA256,
    TEXT_MANIFEST_SCHEMA,
    read_annotation_rows,
    read_manifest,
    read_records_json,
)

#: Upstream's published FairVLMed test questions, at the commit in ``vendor/PIN``.
QUESTIONS = medgemma.PinnedFile(
    "harvard_test.jsonl",
    "https://raw.githubusercontent.com/richard-peng-xia/MMed-RAG/"
    "45ceed33eef4c443e5af3313da391f5edf6c16db/data/test/vqa/harvard_test.jsonl",
    1_750_461,
    "afb37fefbc50d2ed009d4e6312785551512cf86440c5730d82af74731b2c1031",
)

#: Fixed before any model ran: the first row of the file (published answer: yes), and the
#: first "Does the patient have glaucoma?" row whose published answer is no.
DEFAULT_QUESTIONS = (1, 1804)

RN50_FILE = medgemma.PinnedFile(
    rn50.CHECKPOINT_NAME, rn50.CHECKPOINT_URL, rn50.CHECKPOINT_BYTES, rn50.CHECKPOINT_SHA256
)

#: The version upstream copied into its repository, but without the tokenizer's word list,
#: so upstream's copy cannot be imported unless that file was added by hand.
OPEN_CLIP = medgemma.PinnedFile(
    "open_clip_torch-2.24.0-py3-none-any.whl",
    "https://files.pythonhosted.org/packages/d9/d2/6ae2ee32d0d2ea9982774920e0ef96d439ee332f"
    "459f6d8a941149b1b4ad/open_clip_torch-2.24.0-py3-none-any.whl",
    1_497_056,
    "2537dbe76c8008caa46652bc97cb32bceeae56baff6289e7b4eb22539a80c801",
)
OPEN_CLIP_WORDS = "bpe_simple_vocab_16e6.txt.gz"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# --------------------------------------------------------------------- inputs
def _strings(node: Any) -> Iterable[str]:
    """Every string value inside parsed JSON."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, (dict, list)):
        for value in node.values() if isinstance(node, dict) else node:
            yield from _strings(value)


class Inputs:
    """Where every file is, or where it was looked for."""

    def __init__(self, args: argparse.Namespace) -> None:
        settings = load_settings()
        self.spec = REGISTRY.get(args.dataset or settings.dataset_id)
        if self.spec.dataset_id not in DATASETS:
            raise WorkflowError(f"{self.spec.dataset_id} has no question workflow yet")
        self.settings = dataclasses.replace(settings, dataset_id=self.spec.dataset_id)
        self.project = args.project.resolve()
        self.models = args.models
        self.missing: list[str] = []
        #: Manifests that may say where the RN50 file was.
        self.noted_in: list[Path] = []
        if self.spec.dataset_id == "fairvlmed":
            self._find_fairvlmed(args)
        else:
            self._find_iu_xray(args)

        self.rn50 = self._one("RN50 weights", args.rn50, self._rn50_candidates())
        installed = importlib.util.find_spec("open_clip")
        folders = [
            self.project / "vendor/upstream/train/open_clip/src",
            *([Path(installed.origin).parents[1]] if installed and installed.origin else []),
            self.models / Path(OPEN_CLIP.name).stem,
        ]
        self.open_clip_src = self._one("OpenCLIP code", None, [
            folder / "open_clip" / OPEN_CLIP_WORDS for folder in folders]).parents[1]
        self.missing_data = tuple(self.missing)

        model_dir = self.models / medgemma.MODEL_DIR
        runtime = self.models / medgemma.RUNTIME_DIR
        exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        self.model = self._one("MedGemma model", None, [model_dir / medgemma.MODEL_FILE.name])
        self.projector = self._one(
            "MedGemma image part", None, [model_dir / medgemma.PROJECTOR_FILE.name])
        self.server = self._one("llama.cpp server", args.server, [
            *sorted(runtime.rglob(exe)), runtime / exe])

    def _find_fairvlmed(self, args: argparse.Namespace) -> None:
        files = self.settings.explorer_files()
        root, records = Path(files["dataset_root"]), Path(files["records_path"])
        self.annotations = self._one("report texts", args.annotations, [
            root / "annotations" / "data_summary.csv", root / "data_summary.csv"])
        self.records = self._one("image list", None, [records])
        self.image_vectors = self._one("image vectors", None, [Path(files["embeddings_path"])])
        self.report_vectors = self._one("report vectors", args.report_vectors, [
            *self._made_earlier("text_embeddings.npy"),
            records.parent / "text_embeddings.npy",
            self.project / "runs/emb/p1_text/*/text_embeddings.npy"])
        self.questions = self._one("test questions", None, [
            self.project / "vendor/upstream/data/test/vqa" / QUESTIONS.name,
            self.models / QUESTIONS.name])
        self.noted_in = [path.with_name("manifest.json")
                         for path in (self.image_vectors, self.report_vectors)]

    def _find_iu_xray(self, args: argparse.Namespace) -> None:
        self.annotations = self._one("annotations folder", args.annotations, [
            self.project / "vendor/upstream/data"])
        root = args.data_root.resolve()
        self.manifest = self._one("image manifest", None, [root / "manifest.json"])
        self.images = self._one("images folder", None, [root / "images"])
        self.report_vectors = self._one("report vectors", args.report_vectors, [
            *self._made_earlier("iu_text_vectors.json"),
            self.project / "runs/emb/iu-xray/*/iu_text_vectors.json"])

    def _made_earlier(self, name: str) -> list[Path]:
        return sorted((self.project / "runs").rglob(name), reverse=True)

    def _rn50_candidates(self) -> list[Path]:
        """Where earlier embedding runs recorded the file, then the usual folders."""
        folders = [self.models, Path.home() / ".cache" / "huggingface"]
        if os.environ.get("HF_HOME"):
            folders.insert(0, Path(os.environ["HF_HOME"]))
        noted = []
        for path in self.noted_in:
            try:
                manifest = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            noted += [self.project / text for text in _strings(manifest)
                      if text.endswith(rn50.CHECKPOINT_NAME)]
        stored = [path for folder in folders for path in sorted(folder.rglob(rn50.CHECKPOINT_NAME))]
        same = [p for p in noted + stored
                if p.is_file() and p.stat().st_size == rn50.CHECKPOINT_BYTES]
        return same or noted + [folder / "**" / rn50.CHECKPOINT_NAME for folder in folders]

    def _one(self, what: str, given: Path | None, places: Iterable[Path]) -> Path:
        places = [given] if given is not None else list(places)
        for place in places:
            if place.exists():
                print(f"found    {what:<20} {place}")
                return place
        print(f"MISSING  {what:<20} looked for {'; '.join(str(p) for p in places)}")
        self.missing.append(what)
        return places[0]

    def require(self, names: Iterable[str]) -> None:
        if names := list(names):
            raise WorkflowError("missing: " + ", ".join(names))


# ------------------------------------------------------------------- the data
class FairVLMed:
    """The ophthalmology slice, from the files that the P1 and P2 experiments use."""

    label = ("Initial ophthalmology vertical slice on FairVLMed. "
             "Not the proposed radiology system.")
    image_kind = "grayscale scanning laser ophthalmoscopy (SLO) fundus image"
    own_image_kind = "fundus image"

    def __init__(self, inputs: Inputs) -> None:
        import numpy

        self.inputs, declared = inputs, inputs.spec.embedding
        if sha256_file(inputs.records) != APPROVED_RECORDS_SHA256:
            raise WorkflowError(f"{inputs.records} is not the approved image list")
        entries = parse_records(read_records_json(inputs.records))
        build_alignment(read_annotation_rows(inputs.annotations), entries)
        self.image_vectors = numpy.load(inspect(ArtifactSpec(
            inputs.image_vectors, (entries.count, declared.dim), APPROVED_IMAGE_PAYLOAD_SHA256,
        )).path, mmap_mode="r")
        self.explorer = ExplorerService(inputs.settings)
        self.records = {name: self.explorer.record(row)
                        for row, name in enumerate(entries.filenames())}

        # The same reader that ordered the rows when the report vectors were made.
        reports = read_train_texts(inputs.annotations, limit=None)
        made = read_manifest(inputs.report_vectors.with_name("manifest.json"), "text",
                             expected_schema=TEXT_MANIFEST_SCHEMA)
        vectors = inspect(ArtifactSpec(
            inputs.report_vectors, (len(reports), declared.dim), made.payload_sha256, role="text"))
        self.index = ReportIndex(
            spec=inputs.spec,
            report_ids=[name for name, _ in reports],
            texts=[text for _, text in reports],
            vectors=numpy.load(vectors.path),
            vectors_sha256=vectors.file_sha256,
            source={
                "split": inputs.spec.splits.train,
                "text_note": "GPT-4 summary of the clinical note",
                "text_file": str(inputs.annotations),
                "text_file_sha256": sha256_file(inputs.annotations),
                "vectors_file": str(inputs.report_vectors),
            },
        )
        self.summary = f"{entries.count:,} images, {len(reports):,} training reports"

    def known(self, image: Path) -> str | None:
        """The image's name in the dataset, or ``None`` if it is not one of its images."""
        if image.name in self.records:
            return image.name
        if image.suffix.lower() == ".npz":
            raise WorkflowError(f"{image.name} is not in the FairVLMed image list")
        return None

    def held_out_case(self, name: str, image: str, question: str, source: dict) -> Case:
        """A test-split image with its question. Any other split is refused."""
        record = self.records.get(image)
        if record is None:
            raise WorkflowError(f"{image} is not in the FairVLMed image list")
        if record.split != "test":
            raise WorkflowError(f"{image} is a {record.split} image; only test images are held out")
        from PIL import Image

        adapter = self.explorer.adapter
        width, height, pixels = adapter.image_provider().load(record.path).payload
        label = adapter.read_label(record.path)
        return Case(
            name=name,
            image=Image.frombytes("L", (width, height), pixels),
            question=question,
            image_kind=self.image_kind,
            source={
                "image_file": str(record.path), "split": "test", "held_out": True,
                "image_file_sha256": sha256_file(record.path),
                "dataset_label": None if label is None else dataclasses.asdict(label), **source,
            },
            stored_vector=[float(x) for x in self.image_vectors[record.row]],
        )

    def default_cases(self) -> list[Case]:
        return [self.published_case(question_id) for question_id in DEFAULT_QUESTIONS]

    def spot_checks(self) -> list[Case]:
        """Every 500th test image, to compare the encoder with the stored vectors."""
        names = [name for name, record in self.records.items() if record.split == "test"]
        return [self.held_out_case(name, name, "-", {}) for name in names[::500]]

    def published_case(self, question_id: int) -> Case:
        """One of upstream's published test questions, with the image it belongs to."""
        path = self.inputs.questions
        raw = path.read_bytes().replace(b"\r\n", b"\n")  # Git on Windows adds \r
        if hashlib.sha256(raw).hexdigest() != QUESTIONS.sha256:
            raise WorkflowError(f"{path} is not upstream's published question file")
        for line in raw.decode("utf-8").splitlines():
            row = json.loads(line)
            if row["question_id"] == question_id:
                number = re.fullmatch(r"slo_fundus_(\d{5})\.jpg", row["image"])
                if number is None:
                    raise WorkflowError(f"unexpected image name {row['image']!r}")
                return self.held_out_case(
                    f"question-{question_id}", f"data_{number.group(1)}.npz",
                    row["question"],
                    {"question_from": f"MMed-RAG published test set, {QUESTIONS.name}",
                     "question_id": question_id, "published_answer": row["answer"]},
                )
        raise WorkflowError(f"no question {question_id} in {path}")


class IUXray:
    """The radiology path: IU-Xray through its adapter and the ingestion manifest."""

    label = ("IU-Xray radiology path, not verified yet: "
             "which view each image shows is not confirmed.")
    image_kind = own_image_kind = "chest X-ray image"

    def __init__(self, inputs: Inputs, *, with_vectors: bool = True) -> None:
        self.inputs, spec = inputs, inputs.spec
        self.adapter = build_adapter(spec.dataset_id, file_decoder=read_png_rgb)
        self.images = self.adapter.image_provider(inputs.images)
        # The loader refuses a patient who appears in two splits.
        studies = self.adapter.load_canonical_records(inputs.annotations)
        self.train = [s for s in studies if s.split == spec.splits.train]
        self.study_of = {ref: s for s in studies for ref in s.texts["images"].split("\n") if ref}
        ingested = json.loads(inputs.manifest.read_text(encoding="utf-8"))
        self.ingested = {s["study_id"]: s for s in ingested["studies"]["per_study"]}
        test = [s for s in studies if s.split == spec.splits.test]
        self.usable = [s for s in test if self._problem(s.record_id) is None]
        self.summary = (f"{len(self.train):,} training reports, {len(self.usable):,} of "
                        f"{len(test):,} test studies with usable images")
        if with_vectors:
            self._load_vectors()

    def _load_vectors(self) -> None:
        import numpy

        path, spec = self.inputs.report_vectors, self.inputs.spec
        vectors = json.loads(path.read_text(encoding="utf-8"))
        if set(vectors) != {s.record_id for s in self.train}:
            raise WorkflowError(f"{path} does not hold one vector per training report")
        try:
            self.image_vectors = json.loads(
                path.with_name("iu_image_vectors.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.image_vectors = {}
        self.index = ReportIndex(
            spec=spec,
            report_ids=[s.record_id for s in self.train],
            texts=[s.texts[spec.embedding.text_field] for s in self.train],
            vectors=numpy.asarray([vectors[s.record_id] for s in self.train], numpy.float32),
            vectors_sha256=sha256_file(path),
            source={"split": spec.splits.train, "text_folder": str(self.inputs.annotations),
                    "vectors_file": str(path)},
        )

    def _problem(self, study: str) -> str | None:
        """Why a study's images cannot be used, or ``None``."""
        mapping = self.ingested.get(study, {}).get("mapping", "not in the image manifest")
        return None if mapping.startswith("mapped") else mapping

    def known(self, image: Path) -> str | None:
        """The image's reference (``study/0.png``), or ``None`` if it is not one of them.

        A file of the original archive counts as well: a training image must not pass as
        an unknown one because of its other name.
        """
        ref = "/".join(image.resolve().parts[-2:])
        if ref in self.study_of:
            return ref
        for study in self.ingested.values():
            if image.name in study["native_files"]:
                same = dict(zip(study["native_files"], study["refs"]))
                return same.get(image.name, study["refs"][0])
        return None

    def held_out_case(self, name: str, image: str, question: str, source: dict) -> Case:
        """A test image that ingestion matched to its report. Anything else is refused."""
        study = self.study_of.get(image)
        if study is None:
            raise WorkflowError(f"{image} is not an IU-Xray image")
        if study.split != self.inputs.spec.splits.test:
            raise WorkflowError(f"{image} is a {study.split} image; only test images are held out")
        if problem := self._problem(study.record_id):
            raise WorkflowError(f"{image} may belong to another report ({problem})")
        from PIL import Image

        decoded = self.images.load(image).payload
        path = self.images.root / image
        entry, digest = self.ingested[study.record_id], sha256_file(path)
        if digest != entry["derived_sha256"].get(image):
            raise WorkflowError(f"{path} changed after ingestion")
        return Case(
            name=name,
            image=Image.frombytes("RGB", (decoded.width, decoded.height), decoded.data),
            question=question,
            image_kind=self.image_kind,
            source={
                "image_file": str(path), "split": study.split, "held_out": True,
                "image_file_sha256": digest, "study": study.record_id,
                "image_to_report": entry["mapping"], "native_files": entry["native_files"],
                **source,
            },
            stored_vector=self.image_vectors.get(image),
        )

    def default_cases(self) -> list[Case]:
        """By a fixed rule, among studies with usable images: the first published question
        answered yes, and the first one answered no about another study."""
        usable = {s.record_id for s in self.usable}
        rows = [q for q in self.adapter.load_vqa(self.inputs.annotations)[0]
                if q.study_key in usable]
        yes = next((q for q in rows if q.answer_bucket == "yes"), None)
        no = next((q for q in rows if q.answer_bucket == "no"
                   and yes is not None and q.study_key != yes.study_key), None)
        if yes is None or no is None:
            raise WorkflowError("too few published questions have a usable image")
        return [self.held_out_case(
            f"question-{q.question_id}", q.image_ref, q.question,
            {"question_from": "MMed-RAG published test set, iuxray_test.jsonl",
             "question_id": q.question_id, "published_answer": q.answer_raw},
        ) for q in (yes, no)]

    def spot_checks(self) -> list[Case]:
        """Every 60th usable test study, to compare the encoder with the stored vectors."""
        return [self.held_out_case(s.record_id, s.image_ref, "-", {}) for s in self.usable[::60]]


DATASETS: dict[str, type] = {"fairvlmed": FairVLMed, "iu-xray": IUXray}


def own_case(data: Any, image: Path, question: str) -> Case:
    """The user's own image and question. A dataset's image must still be held out."""
    source = {"question_from": "typed by the user"}
    if (name := data.known(image)) is not None:
        return data.held_out_case(re.sub(r"\W+", "-", Path(name).with_suffix("").as_posix()),
                                  name, question, source)
    from PIL import Image, ImageOps

    try:
        with Image.open(image) as opened:
            picture = ImageOps.exif_transpose(opened).convert("RGB")
    except OSError as exc:
        raise WorkflowError(f"cannot read {image}: {exc}") from exc
    return Case(
        name=image.stem, image=picture, question=question, image_kind=data.own_image_kind,
        source={"image_file": str(image), "image_file_sha256": sha256_file(image),
                "held_out": f"unknown: no file name of {data.inputs.spec.display_name}", **source},
    )


def encoder_loader(inputs: Inputs) -> Callable[[], rn50.RN50Encoder]:
    """Not a lambda: ``run_cases`` calls it in another process."""
    return functools.partial(rn50.RN50Encoder, inputs.rn50, inputs.spec.embedding,
                             open_clip_src=inputs.open_clip_src)


# ---------------------------------------------------------------------- check
def explain_mismatch(encoder: rn50.RN50Encoder, case: Case) -> None:
    """The stored vectors were made some other way: show which transform is closest."""
    from open_clip.transform import image_transform

    default = encoder._preprocess
    for resize in ("shortest", "longest", "squash"):
        for method in ("bicubic", "bilinear"):
            encoder._preprocess = image_transform(
                224, is_train=False, resize_mode=resize, interpolation=method)
            same = rn50.agreement(encoder.encode_image(case.image), case.stored_vector or ())
            print(f"         resize {resize:<9} {method:<9} agreement {same:.6f}")
    encoder._preprocess = default


def cmd_check(args: argparse.Namespace) -> int:
    memory, card = ram_mib(), gpu()
    print(f"Python {sys.version.split()[0]}   RAM free {memory['available']} of "
          f"{memory['total']} MiB")
    print(f"GPU {card['name']}, driver {card['driver']}, {card['used_mib']} of "
          f"{card['total_mib']} MiB in use\n" if card else "GPU: no NVIDIA card reported\n")
    inputs = Inputs(args)
    if inputs.missing_data == ("report vectors",):
        print(f"\nThis makes the report vectors, once:\n{index_command(inputs)}")
    inputs.require(inputs.missing_data)

    data = DATASETS[inputs.spec.dataset_id](inputs)
    print(f"\nok       {data.summary}")
    encoder = encoder_loader(inputs)()
    print("ok       RN50 weights verified")
    questions = data.default_cases()
    cases = [c for c in questions + data.spot_checks() if c.stored_vector is not None]
    if cases:
        matches = [rn50.agreement(encoder.encode_image(c.image), c.stored_vector) for c in cases]
        ok = min(matches) >= rn50.MIN_AGREEMENT
        print(f"{'ok' if ok else 'FAILED':<9}RN50 reproduces the stored vectors of {len(cases)} "
              f"held-out images: lowest agreement {min(matches):.6f}")
        if not ok:
            explain_mismatch(encoder, cases[matches.index(min(matches))])
            return 2
    else:
        print("note     no stored vectors of held-out images to compare RN50 with")
    rows = range(0, len(data.index.texts), max(1, len(data.index.texts) // 8))
    fresh = encoder.encode_texts([data.index.texts[r] for r in rows])
    matches = [rn50.agreement(v, data.index.vectors[r]) for v, r in zip(fresh, rows)]
    ok = min(matches) >= rn50.MIN_AGREEMENT
    print(f"{'ok' if ok else 'FAILED':<9}report vectors match the report texts of "
          f"{len(matches)} rows: lowest agreement {min(matches):.6f}")
    if not ok:
        print(f"\nThe report vectors came from other texts or other weights. To make them "
              f"again:\n{index_command(inputs)}")
        return 2

    print("\nWhat the search finds for the default questions. No answer is generated here.")
    for case in questions:
        show_evidence(case.name, case.source["image_file"], plain(case.question),
                      retrieve(case, encoder, data.index, gamma=args.gamma))

    if inputs.missing:
        print("\nStill missing: " + ", ".join(inputs.missing) + ". Next: the download command.")
        return 2
    print("\nEverything is here. Next: the run command.")
    return 0


# ---------------------------------------------------------------------- index
def index_command(inputs: Inputs) -> str:
    """The command that makes a dataset's report vectors."""
    if inputs.spec.dataset_id == "fairvlmed":  # the existing tool, so P1 can use them too
        out = inputs.project / "runs" / "emb" / "p1_text" / utc_stamp()
        return (f'$env:PYTHONPATH="{inputs.open_clip_src}"; & "{sys.executable}" '
                f'"{ROOT / "tools" / "s4_extract_text.py"}" full '
                f'--annotations "{inputs.annotations}" --checkpoint "{inputs.rn50}" --out "{out}"')
    return (f'& "{sys.executable}" "{ROOT / "tools" / "run_workflow.py"}" index '
            f'--dataset {inputs.spec.dataset_id} --project "{inputs.project}" '
            f'--data-root "{inputs.manifest.parent}"')


def cmd_index(args: argparse.Namespace) -> int:
    """IU-Xray's vectors, made and stored the way ``tools/iu_embed.py`` does it.

    Two things differ. The weights are the verified RN50 file: the ``cc12m`` tag that tool
    asks OpenCLIP for is another checkpoint. And test studies without usable images are left
    out, where that tool stops at the first one. ``tools/iu_paired.py`` reads the result too.
    """
    inputs = Inputs(args)
    if inputs.spec.dataset_id != "iu-xray":
        raise WorkflowError("index is for iu-xray; for fairvlmed, check prints the command")
    inputs.require(name for name in inputs.missing_data if name != "report vectors")
    data = IUXray(inputs, with_vectors=False)
    print(f"\n{data.summary}\nEncoding them; on the CPU this takes several minutes")
    encoder = encoder_loader(inputs)()
    parts = iu_embed.build_encoder(pretrained_tag=None, factory=lambda *_: encoder.parts())
    texts, images = iu_embed.extract_vectors(
        data.train + data.usable, data.images.root, encoder=parts)
    out = inputs.project / "runs" / "emb" / "iu-xray" / utc_stamp()
    out.mkdir(parents=True)
    sidecar = {
        "encoder_id": f"{rn50.MODEL_ID}, {rn50.CHECKPOINT_NAME} sha256 {encoder.sha256}",
        "model_name": iu_embed.DEFAULT_MODEL, "pretrained_tag": None,
        "weights_sha256": parts["weights_sha256"], "checkpoint_sha256": encoder.sha256,
        "dim": inputs.spec.embedding.dim, "device": encoder.device,
        "n_train_text_vectors": len(texts), "n_test_image_vectors": len(images),
        "versions": encoder.versions, "code": _code_revision(None, repo_root=ROOT),
    }
    for name, content in (("iu_image_vectors.json", images), ("iu_embedding_sidecar.json", sidecar),
                          ("iu_text_vectors.json", texts)):  # last: its presence means complete
        (out / name).write_text(json.dumps(content, sort_keys=True) + "\n", encoding="utf-8")
    print(f"saved    {out}: {len(texts):,} report vectors, {len(images):,} image vectors")
    return 0


# ------------------------------------------------------------------- download
def verified_sha256(path: Path, pinned: medgemma.PinnedFile) -> str:
    """Hash a pinned file once, then trust the note until its size or date changes."""
    stat = path.stat()
    note = path.with_name(path.name + ".verified.json")
    state = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": pinned.sha256}
    try:
        if json.loads(note.read_text(encoding="utf-8")) == state:
            return pinned.sha256
    except (OSError, ValueError):
        pass
    if stat.st_size != pinned.size:
        raise WorkflowError(f"{path} has {stat.st_size:,} bytes, expected {pinned.size:,}")
    print(f"checking {path.name}")
    actual = sha256_file(path)
    if actual != pinned.sha256:
        raise WorkflowError(f"{path} is damaged or a different file (sha256 {actual[:12]})")
    note.write_text(json.dumps(state), encoding="utf-8")
    return actual


def fetch(pinned: medgemma.PinnedFile, folder: Path, *, attempts: int = 20) -> Path:
    """Download one pinned file. Run again after any interruption; it resumes."""
    folder.mkdir(parents=True, exist_ok=True)
    target, part = folder / pinned.name, folder / (pinned.name + ".part")
    if target.is_file():
        verified_sha256(target, pinned)
        print(f"have     {target}")
        return target
    have = part.stat().st_size if part.is_file() else 0
    if shutil.disk_usage(folder).free < pinned.size - have + 1024**3:
        raise WorkflowError(f"not enough free space in {folder} for {pinned.name}")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.is_file() else 0
        if have >= pinned.size:
            break
        try:
            request = urllib.request.Request(pinned.url, headers={
                "User-Agent": "mmed-rag", **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(request, timeout=60) as reply:
                resumed = have and reply.status == 206
                done, shown = (have if resumed else 0), 0.0
                with open(part, "ab" if resumed else "wb") as out:
                    while chunk := reply.read(1 << 20):
                        out.write(chunk)
                        done += len(chunk)
                        if time.monotonic() - shown > 2:
                            shown = time.monotonic()
                            print(f"\r{pinned.name}  {done / 1e6:,.0f} of "
                                  f"{pinned.size / 1e6:,.0f} MB", end="", flush=True)
            print()
        except (OSError, http.client.HTTPException) as exc:
            print(f"\ninterrupted ({exc}); continuing, attempt {attempt} of {attempts}")
            time.sleep(min(30, 2 * attempt))
    if not part.is_file() or part.stat().st_size != pinned.size:
        size = part.stat().st_size if part.is_file() else 0
        if size > pinned.size:
            part.unlink()
        raise WorkflowError(f"{pinned.name} is incomplete ({size:,} bytes). Run download again.")
    part.replace(target)
    try:
        verified_sha256(target, pinned)
    except WorkflowError:
        target.unlink()  # a wrong file must not look finished
        raise
    print(f"saved    {target}")
    return target


def unpack(archive: Path, folder: Path) -> None:
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(folder)
    print(f"unpacked {folder}")


def cmd_download(args: argparse.Namespace) -> int:
    inputs = Inputs(args)
    print(f"\nMedGemma 2 E4B is under Google's Health AI Developer Foundations terms, which "
          f"downloading accepts:\n  {medgemma.MODEL_TERMS}\n")
    if "test questions" in inputs.missing:  # FairVLMed only
        fetch(QUESTIONS, inputs.models)
    if "OpenCLIP code" in inputs.missing:
        unpack(fetch(OPEN_CLIP, inputs.models), inputs.models / Path(OPEN_CLIP.name).stem)
    if "RN50 weights" in inputs.missing:
        fetch(RN50_FILE, inputs.models / "cc12m-rn50")
    if "llama.cpp server" in inputs.missing:
        if sys.platform != "win32":
            raise WorkflowError("this runtime is for Windows; elsewhere give --server PATH")
        folder = inputs.models / medgemma.RUNTIME_DIR
        unpack(fetch(medgemma.RUNTIME_ZIP, folder), folder)
    for pinned in (medgemma.PROJECTOR_FILE, medgemma.MODEL_FILE):
        fetch(pinned, inputs.models / medgemma.MODEL_DIR)
    print("\nEvery download is in place and verified. Checking everything together.\n")
    return cmd_check(args)


# ------------------------------------------------------------------------ run
def server_version(server: Path) -> str:
    try:
        done = subprocess.run([str(server), "--version"], capture_output=True, text=True,
                              errors="replace", timeout=60, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as exc:
        raise WorkflowError(f"cannot start {server}: {exc}") from exc
    lines = [line.strip() for line in (done.stdout + done.stderr).splitlines()]
    version = [line for line in lines if line.startswith(("version", "built with"))]
    if done.returncode != 0 or not version:
        raise WorkflowError(f"{server} does not run (exit code {done.returncode}): {lines[-3:]}")
    return "; ".join(version)


def show_evidence(name: str, image: Any, question: str, found: dict[str, Any] | None) -> None:
    print("\n" + "=" * 78)
    print(f"{name}   {image}")
    print(f"Question: {question}")
    if found is None:
        return
    pick, match = found["selection"], found["stored_vector_match"]
    print(f"Encoder check: {'no stored vector' if match is None else f'{match:.6f}'}")
    print(f"Kept {pick['kept']} of {len(found['candidates'])} reports "
          f"(scale {pick['scale']:.2f}, gamma {pick['gamma']:g})")
    for c in found["candidates"]:
        mark = f"[{c['shown_as']}]" if c["shown_as"] else "same" if c["same_text_as"] else ""
        words = " ".join(c["text"].split())
        print(f"  {mark:<5}{c['score']:.4f}  {c['report_id']}  "
              f"{words[:90]}{'...' if len(words) > 90 else ''}")


def show(record: dict[str, Any], path: Path) -> None:
    case, made = record["case"], record["generation"]
    show_evidence(case["name"], case["source"].get("image_file"), case["question"],
                  record["retrieval"])
    if record["status"] != "answered":
        print(f"NO ANSWER. {record['stage']} failed: {record['error']['message']}")
    else:
        t = made["timings"] or {}
        print(f"\n{made['model']} answered:\n{made['text']}\n")
        if case["source"].get("published_answer"):
            print("Published answer (never sent to the model): "
                  f"{case['source']['published_answer']}")
        if made["finish_reason"] != "stop":
            print(f"The answer was cut off after {made['answer_tokens']} tokens.")
        if made["citations_to_missing_reports"]:
            print(f"Cites reports it was not given: {made['citations_to_missing_reports']}")
        speed = t.get("predicted_per_second")
        print(f"Time: model load {made['model_load_s']:.0f} s, answer {made['answer_s']:.0f} s"
              + (f", {speed:.1f} tokens/s" if speed else ""))
    m, card = record["memory_mib"], record["memory_mib"]["gpu"]
    print(f"Memory MiB: retrieval {m['retrieval_process_peak']}, then model "
          f"{m['model_server_peak']} and this program {m['workflow_process_peak']}, "
          f"lowest free RAM {m['ram_lowest_available']} of {m['ram_total']}, "
          + (f"GPU {m['gpu_used_peak']} of {card['total_mib']}" if card else "no GPU"))
    print(f"Record: {path}")


def cmd_run(args: argparse.Namespace) -> int:
    if (args.image is None) != (args.question is None):
        raise WorkflowError("--image and --question go together")
    inputs = Inputs(args)
    inputs.require(inputs.missing)
    identity = {
        "model": medgemma.MODEL_ID, "model_source": medgemma.MODEL_REPO,
        "model_revision": medgemma.MODEL_REVISION, "model_terms": medgemma.MODEL_TERMS,
        "model_files": [
            {"name": pinned.name, "bytes": pinned.size, "sha256": verified_sha256(path, pinned)}
            for path, pinned in ((inputs.model, medgemma.MODEL_FILE),
                                 (inputs.projector, medgemma.PROJECTOR_FILE))
        ],
        "runtime": {"file": str(inputs.server), "sha256": sha256_file(inputs.server),
                    "version": server_version(inputs.server)},
    }
    data = DATASETS[inputs.spec.dataset_id](inputs)
    cases = ([own_case(data, args.image, args.question)] if args.image is not None
             else data.default_cases())
    out_dir = inputs.project / "runs" / "workflow" / utc_stamp()
    print(f"\n{data.label} {DISCLAIMER}\n")
    records = run_cases(
        cases,
        load_encoder=encoder_loader(inputs),
        index=data.index,
        server=medgemma.LlamaServer(
            inputs.server, inputs.model, inputs.projector, out_dir / "llama-server.log",
            identity=identity, cpu_only=args.cpu),
        out_dir=out_dir,
        label=data.label,
        environment={"code": _code_revision(None, repo_root=ROOT)},
        gamma=args.gamma,
    )
    for record in records:
        show(record, out_dir / f"{record['case']['name']}.json")
    answered = sum(r["status"] == "answered" for r in records)
    placement = next((r["generation"]["placement"] for r in records if r["generation"]), [])
    if placement:
        print("\nWhere the model ran:")
    for line in placement:
        print(f"  {line}")
    print(f"\n{answered} of {len(records)} questions answered.")
    return 0 if answered == len(records) else 1


COMMANDS = {"check": cmd_check, "download": cmd_download, "index": cmd_index, "run": cmd_run}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=tuple(COMMANDS))
    parser.add_argument("--dataset", choices=tuple(DATASETS))
    parser.add_argument("--image", type=Path, help="an image of the dataset, or a PNG or JPEG")
    parser.add_argument("--question")
    parser.add_argument("--cpu", action="store_true", help="do not use the GPU")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--project", type=Path, default=ROOT,
                        help="folder that holds vendor/ and runs/")
    parser.add_argument("--models", type=Path, default=Path(
        os.environ.get("M1_MODELS")
        or (r"D:\models" if sys.platform == "win32" else Path.home() / "models")))
    parser.add_argument("--data-root", type=Path, help="the --data-root of tools/iu_ingest.py",
                        default=Path(r"D:\data\IU-Xray" if sys.platform == "win32"
                                     else "/home/user/iu-xray-data"))
    parser.add_argument("--annotations", type=Path,
                        help="data_summary.csv; for iu-xray, upstream's data folder")
    parser.add_argument("--report-vectors", type=Path,
                        help="text_embeddings.npy; for iu-xray, iu_text_vectors.json")
    parser.add_argument("--rn50", type=Path, help=rn50.CHECKPOINT_NAME)
    parser.add_argument("--server", type=Path, help="llama-server executable")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # type: ignore[union-attr]
    try:
        return COMMANDS[args.command](args)
    except (M1Error, ExplorerError, ImageReadError, PngReadError, SettingsError,
            iu_embed.EmbedRefusal, config.ConfigError, OSError) as exc:
        print(f"\nSTOPPED: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(f"\nSTOPPED: {exc}. Use the Python that has torch (.venv-s3).", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
