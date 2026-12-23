#!/usr/bin/env python3
"""Answer a clinical question about a held-out image, entirely on this machine.

    python tools/run_workflow.py check       leaks, encoder, report vectors, search: no model
    python tools/run_workflow.py download    MedGemma 2 E4B (6.2 GB) and llama.cpp (31 MB)
    python tools/run_workflow.py run         two published test questions
    python tools/run_workflow.py run --no-rag    the same two without any reports, as a control
    python tools/run_workflow.py run --image FILE --question "..."

``--no-rag`` works for FairVLMed. The model gets the image and the question; nothing is
encoded or searched, so neither RN50 nor any vectors are needed.

``--dataset`` is ``fairvlmed`` or ``iu-xray``; without it ``M1_APP_DATASET`` decides, as in
the viewer. FairVLMed is the first engineering slice, not the proposed radiology system.
IU-Xray is the radiology path: ``tools/iu_ingest.py`` prepares its images, the ``index``
command its vectors. Nobody has run it on real images yet.

Use the Python that has torch, i.e. ``.venv-s3`` on the project PC. Nothing is installed
into it. ``check`` and ``run`` leave a record in ``runs/workflow/`` beside this code (not in
Git), never in the project given with ``--project``.
Exit codes: 0 done, 1 a case failed, 2 something is missing or does not fit. A ``check``
that passes returns 0 without the model: it needs none.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import dataclasses
import difflib
import faulthandler
import functools
import hashlib
import http.client
import importlib.util
import io
import itertools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import textwrap
import time
import traceback
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RECORDS = ROOT / "runs" / "workflow"

from app.explorer import ExplorerError, ExplorerService  # noqa: E402
from app.npz_image import ImageReadError  # noqa: E402
from app.png_image import PngReadError, read_png_rgb  # noqa: E402
from app.settings import SettingsError, load_settings  # noqa: E402
from m1 import config  # noqa: E402
from m1.data.schema import M1Error  # noqa: E402
from m1.dataset import REGISTRY, build_adapter, describe_binding  # noqa: E402
from m1.embedding import rn50  # noqa: E402
from m1.embedding.alignment import build_alignment, parse_records  # noqa: E402
from m1.embedding.artifacts import ArtifactSpec, inspect, sha256_file  # noqa: E402
from m1.experiment.iu_paired import _code_revision  # noqa: E402
from m1.inference import medgemma  # noqa: E402
from m1.inference.answer_case import (  # noqa: E402
    DISCLAIMER,
    Case,
    ReportIndex,
    SearchInput,
    WorkflowError,
    exact_backend,
    plain,
    retrieve,
    run_cases,
)
from m1.inference.harness import NO_RAG, RAG  # noqa: E402
from m1.inference.telemetry import NO_WINDOW, gpu, process_peak_mib, ram_mib  # noqa: E402
from m1.retrieval.context_selection import DEFAULT_GAMMA  # noqa: E402
from m1.retrieval.numpy_backend import search_auto  # noqa: E402
from tools import iu_embed  # noqa: E402
from tools.s4_extract_text import read_train_texts  # noqa: E402
from tools.s4_prepare_p1 import (  # noqa: E402
    APPROVED_IMAGE_PAYLOAD_SHA256,
    APPROVED_RECORDS_SHA256,
    TEXT_MANIFEST_SCHEMA,
    PrepareError,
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
        #: False with ``--no-rag``: then no encoder and no vectors are looked for, let alone read.
        self.retrieval = not args.no_rag
        if not self.retrieval:
            if self.spec.dataset_id != "fairvlmed":
                raise WorkflowError(f"--no-rag works with fairvlmed only, not with "
                                    f"{self.spec.dataset_id}")
            # The viewer opens the image vectors to count them, unless the path is empty.
            settings = dataclasses.replace(settings, embeddings_path="")
        self.settings = dataclasses.replace(settings, dataset_id=self.spec.dataset_id)
        self.project = args.project.resolve()
        self.models = args.models
        self.missing: list[str] = []
        self.found: dict[str, str] = {}
        #: Manifests that may say where the RN50 file was.
        self.noted_in: list[Path] = []
        if self.spec.dataset_id == "fairvlmed":
            self._find_fairvlmed(args)
        else:
            self._find_iu_xray(args)

        if self.retrieval:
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
        self.annotations = self._one(
            "report texts" if self.retrieval else "annotations", args.annotations, [
                root / "annotations" / "data_summary.csv", root / "data_summary.csv"])
        self.records = self._one("image list", None, [records])
        if self.retrieval:
            self.image_vectors = self._one("image vectors", None, [Path(files["embeddings_path"])])
            self.report_vectors = self._one("report vectors", args.report_vectors, [
                *self._made_earlier("text_embeddings.npy"),
                records.parent / "text_embeddings.npy",
                self.project / "runs/emb/p1_text/*/text_embeddings.npy"])
            self.noted_in = [path.with_name("manifest.json")
                             for path in (self.image_vectors, self.report_vectors)]
        self.questions = self._one("test questions", None, [
            self.project / "vendor/upstream/data/test/vqa" / QUESTIONS.name,
            self.models / QUESTIONS.name])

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
                self.found[what] = str(place)
                return place
        print(f"MISSING  {what:<20} looked for {'; '.join(str(p) for p in places)}")
        self.missing.append(what)
        return places[0]

    def require(self, names: Iterable[str]) -> None:
        if names := list(names):
            raise WorkflowError("missing: " + ", ".join(names))


# --------------------------------------------------- overlap with the training data
#: How two texts can overlap, the strongest first.
IDENTICAL, INSIDE, NEAR = "identical text", "one text inside the other", "near-identical text"
#: A near-identical text repeats at least this share of the shorter one's words, in order.
NEAR_SHARE = 0.8
#: Shorter texts count only if they are identical: a few words agree by chance.
MIN_WORDS = 8

#: From this likeness on, two pictures count as the same one. Tried on other retina pictures
#: (DRIVE, HEI-MED, FIRE, laser scans of one patient): 23,572 pairs of different eyes had 0.28
#: at most. Copies saved as JPEG, brighter, noisier, moved by 3 % or turned by 2 degrees had
#: at least 0.49, and the 28 second photos of the same eye at least 0.63.
SAME_PICTURE = 0.4

#: What happens with a training record that overlaps with a test patient.
EXCLUDED, REPORTED, UNUSABLE = "excluded", "reported only", "question not usable"


def words(text: str | None) -> list[str]:
    """The words of a text, without capitals, punctuation and spacing."""
    return re.findall(r"\w+", (text or "").lower())


def text_overlap(own: Sequence[str], other: Sequence[str]) -> tuple[str, float] | None:
    """The kind of overlap and the share of the shorter text's words found in the longer
    one in the same order, or ``None`` if that is not enough to report."""
    if not own or not other:
        return None
    if own == other:
        return IDENTICAL, 1.0
    short, long = sorted((own, other), key=len)
    common = collections.Counter(short) & collections.Counter(long)
    if len(short) < MIN_WORDS or sum(common.values()) < NEAR_SHARE * len(short):
        return None  # the second test only saves time: in order, fewer words agree, not more
    blocks = difflib.SequenceMatcher(None, long, short, autojunk=False).get_matching_blocks()
    if max(block.size for block in blocks) == len(short):
        return INSIDE, 1.0
    share = sum(block.size for block in blocks) / len(short)
    return (NEAR, share) if share >= NEAR_SHARE else None


def outline(picture: Any) -> Any:
    """A picture's pattern (vessels, optic disc) without its brightness and contrast: the
    phases of its waves with 3 to 32 periods, scaled so that an equal outline gives 1."""
    import numpy
    from PIL import Image

    width, height = 128, 166  # a quarter of FairVLMed's 512 x 664
    small = numpy.asarray(picture.convert("L").resize((width, height), Image.BOX), float)
    window = numpy.outer(numpy.hanning(height), numpy.hanning(width))
    waves = numpy.fft.rfft2((small - small.mean()) * window)
    periods = numpy.hypot(numpy.fft.fftfreq(height, 1 / height)[:, None],
                          numpy.arange(waves.shape[1]))
    waves[(periods <= 3) | (periods > 32)] = 0
    phases = waves / numpy.maximum(abs(waves), 1e-9)
    return phases / (numpy.sqrt(numpy.fft.irfft2(abs(phases) ** 2, small.shape)[0, 0]) or 1)


def likeness(one: Any, other: Any) -> float:
    """1 for the same outline, also if it was moved; about 0.1 for different eyes."""
    import numpy

    return float(numpy.fft.irfft2(one * other.conj()).max())


def altered(picture: Any) -> Any:
    """A copy as it could turn up under another name: cut, brighter and saved as JPEG."""
    from PIL import Image

    width, height = picture.size
    copy, file = picture.convert("L").crop((width // 50, height // 50, width, height)), io.BytesIO()
    copy.point(lambda value: min(255, int(1.2 * value))).save(file, "JPEG", quality=50)
    return Image.open(file)


def compare_pictures(
    own: Sequence[Any], others: Iterable[tuple[str, Any]]
) -> list[dict[str, Any]]:
    """Each picture against all the others by content, whatever their names are."""
    mine = [(picture.size, picture.tobytes(), outline(picture)) for picture in own]
    found: list[dict[str, Any]] = [
        {"compared_with": 0, "identical": [], "same_from": SAME_PICTURE,
         "altered_copy_of_itself": likeness(shape, outline(altered(picture)))}
        for picture, (_, _, shape) in zip(own, mine)]
    alike: list[dict[str, float]] = [{} for _ in own]
    for name, other in others:
        size, pixels, shape = other.size, other.tobytes(), outline(other)
        for (own_size, own_pixels, own_shape), seen, values in zip(mine, found, alike):
            seen["compared_with"] += 1
            if (size, pixels) == (own_size, own_pixels):
                seen["identical"].append(name)
            values[name] = likeness(own_shape, shape)
    for seen, values in zip(found, alike):
        closest = sorted(values, key=values.__getitem__, reverse=True)
        seen["near_identical"] = [name for name in closest if values[name] >= SAME_PICTURE
                                  and name not in seen["identical"]]
        seen["most_alike"] = {name: values[name] for name in closest[:5]}
    return found


# ------------------------------------------------------------------- the data
def read_table(path: Path, needed: Iterable[str]) -> dict[str, dict[str, str]]:
    """The dataset's table by file name. Without a needed column, overlaps would stay unseen."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if absent := sorted(set(needed) - set(rows.fieldnames or ())):
            raise WorkflowError(f"{path} has no column {', '.join(absent)}, so the texts of test "
                                "and training patients cannot be compared")
        return {row["filename"].strip(): row for row in rows}


def report_vectors_sha256(path: Path) -> tuple[str, str | None]:
    """The digest these vectors must have, and a note if no manifest declares one.

    The extractor writes ``manifest.json`` next to its vectors. In the planned place
    (``docs/S4_RETRIEVAL_PLAN.md`` section 7) that name belongs to the image vectors, and a
    copied file can come without any. The vectors are then judged by their content: ``check``
    encodes report texts again, and every search does so for each report it returns.
    """
    try:
        made = read_manifest(path.with_name("manifest.json"), "text",
                             expected_schema=TEXT_MANIFEST_SCHEMA)
    except PrepareError as exc:
        return sha256_file(path), ("the report vectors have no manifest of the text extractor, so "
                                   f"only their content can show that they fit: {exc}")
    return str(made.payload_sha256), None


class FairVLMed:
    """The ophthalmology slice, from the files that the P1 and P2 experiments use."""

    label = ("Initial ophthalmology vertical slice on FairVLMed. "
             "Not the proposed radiology system.")
    image_kind = "grayscale scanning laser ophthalmoscopy (SLO) fundus image"
    own_image_kind = "fundus image"
    #: The two texts of a patient in the table: the original and the summary searched here.
    text_columns = {"note": "clinical note", "gpt4_summary": "report"}
    #: What a standard sentence in them says about the patient, besides the diagnosis.
    fact_columns = ("age", "gender", "race", "ethnicity")
    leak_rule = (
        "Both texts of the test patient are compared with both texts of every training record. "
        f"A training record is {EXCLUDED} from the question's search if a text is identical, if "
        "one text lies inside the other, or if it is near-identical (at least "
        f"{NEAR_SHARE:.0%} of the shorter text's words in the same order) and the two patients "
        "have the same age in years, sex, race and ethnicity. Another near-identical text is "
        f"{REPORTED}: it is taken for a standard sentence about somebody else. A picture that is, "
        "or looks like, a training picture makes the check fail.")
    leak_limits = (
        "Leaving records out removes the overlaps found here. It does not prove that nothing "
        "else leaks.",
        "Texts are compared by their words. A text about the same patient in other words is not "
        f"noticed, nor is a similar text of fewer than {MIN_WORDS} words.",
        "The table has no patient number. Whether one person has two records cannot be checked; "
        "the dataset's paper says that every record is another person.",
        f"The likeness of {SAME_PICTURE} that counts as the same picture was chosen with other "
        "retina pictures, not with FairVLMed's. In those tests, copies that were mirrored, turned "
        "by 5 degrees or zoomed by 10 % were mostly missed, and only 35 % of an eye's scans from "
        "another visit were found.",
        "The reports that stay in the search are, as far as the table shows, about other patients. "
        "They often name that patient's diagnosis, also the near-identical ones. The method works "
        "that way.",
        "The test patient's own note and report, which state the diagnosis, decide which records "
        "are left out. The other reports keep their scores and their order. A fair evaluation has "
        "to use the same rule for every test question.",
        "Whether MedGemma saw these public questions or pictures when it was trained is unknown.",
    )
    #: False in a run without retrieval: then there are no vectors, no report texts, no index.
    with_vectors = True

    def __init__(self, inputs: Inputs, *, with_vectors: bool = True) -> None:
        if with_vectors:
            import numpy

        self.with_vectors = with_vectors
        self.inputs, declared = inputs, inputs.spec.embedding
        if sha256_file(inputs.records) != APPROVED_RECORDS_SHA256:
            raise WorkflowError(f"{inputs.records} is not the approved image list")
        entries = parse_records(read_records_json(inputs.records))
        build_alignment(read_annotation_rows(inputs.annotations), entries)
        if with_vectors:
            self.image_vectors = numpy.load(inspect(ArtifactSpec(
                inputs.image_vectors, (entries.count, declared.dim), APPROVED_IMAGE_PAYLOAD_SHA256,
            )).path, mmap_mode="r")
        self.explorer = ExplorerService(inputs.settings)
        self.records = {name: self.explorer.record(row)
                        for row, name in enumerate(entries.filenames())}
        sizes = collections.Counter(record.split for record in self.records.values())
        self.summary = (f"{sizes['train']:,} training, {sizes['validation']:,} validation and "
                        f"{sizes['test']:,} test records. Each is in one split only, and the "
                        f"image list and the report table agree on it")
        if not with_vectors:
            return

        self.table = read_table(inputs.annotations, (*self.text_columns, *self.fact_columns))

        # The same reader that ordered the rows when the report vectors were made.
        reports = read_train_texts(inputs.annotations, limit=None)
        digest, note = report_vectors_sha256(inputs.report_vectors)
        self.notes = [note] if note else []
        vectors = inspect(ArtifactSpec(
            inputs.report_vectors, (len(reports), declared.dim), digest, role="text"))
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
                "vectors_note": note,
            },
        )

    def known(self, image: Path) -> str | None:
        """The image's name in the dataset, or ``None`` if it is not one of its images."""
        if image.name in self.records:
            return image.name
        if image.suffix.lower() == ".npz":
            raise WorkflowError(f"{image.name} is not in the FairVLMed image list")
        return None

    def held_out_case(
        self, name: str, image: str, question: str, source: dict, *, searched: bool = True
    ) -> Case:
        """A test-split image with its question. Any other split is refused."""
        record = self.records.get(image)
        if record is None:
            raise WorkflowError(f"{image} is not in the FairVLMed image list")
        if record.split != "test":
            raise WorkflowError(f"{image} is a {record.split} image; only test images are held out")
        label = self.explorer.adapter.read_label(record.path)
        searched = searched and self.with_vectors
        return Case(
            name=name,
            image=self.picture(record),
            question=question,
            image_kind=self.image_kind,
            source={
                "image_file": str(record.path), "split": "test", "held_out": True,
                "image_file_sha256": sha256_file(record.path),
                "dataset_label": None if label is None else dataclasses.asdict(label), **source,
            },
            stored_vector=([float(x) for x in self.image_vectors[record.row]]
                           if self.with_vectors else None),
            leave_out={found["record"]: f"{found['overlap']}: {found['reason']}"
                       for found in (self.text_overlaps(image) if searched else ())
                       if found["decision"] == EXCLUDED},
        )

    def picture(self, record: Any) -> Any:
        from PIL import Image

        width, height, pixels = (
            self.explorer.adapter.image_provider().load(record.path).payload)
        return Image.frombytes("L", (width, height), pixels)

    @functools.cached_property
    def training(self) -> list[str]:
        """The names of all training records."""
        return [name for name, record in self.records.items() if record.split == "train"]

    def _facts(self, name: str) -> tuple[str, ...]:
        age, *rest = ((self.table[name][key] or "").strip().lower() for key in self.fact_columns)
        return (age.partition(".")[0], *rest)

    def text_overlaps(self, name: str) -> list[dict[str, Any]]:
        """The training records whose note or report repeats this patient's note or report,
        the strongest overlap first, each with its decision by ``leak_rule``.

        The reports are in here because the search could have returned them. A clinical note
        is only compared: it does not belong in an output or a record.
        """
        own, facts, found = self.table[name], self._facts(name), []
        mine = {what: words(own[column]) for column, what in self.text_columns.items()}
        kinds = (IDENTICAL, INSIDE, NEAR)
        for other in self.training:
            row, hits = self.table[other], []
            for column, theirs in self.text_columns.items():
                text = words(row[column])
                hits += [(kinds.index(hit[0]), -hit[1], what, theirs)
                         for what, words_of_mine in mine.items()
                         if (hit := text_overlap(words_of_mine, text)) is not None]
            if not hits:
                continue
            number, share, what, theirs = min(hits)
            kind, same_facts = kinds[number], self._facts(other) == facts
            reason = f"its {theirs} against the test patient's {what}"
            if kind == NEAR:
                reason += (", same age in years, sex, race and ethnicity" if same_facts else
                           ", but another age, sex, race or ethnicity")
            found.append({
                "record": other, "overlap": kind,
                "decision": EXCLUDED if kind != NEAR or same_facts else REPORTED,
                "reason": reason, "shared_words": round(-share, 3),
                "differs_in": [key for key, value in row.items()
                               if key not in ("filename", "use", *self.text_columns)
                               and value != own.get(key)],
                "report": row["gpt4_summary"],
            })
        return sorted(found, key=lambda x: (x["decision"], kinds.index(x["overlap"]),
                                            -x["shared_words"], x["record"]))

    def leakage(self, cases: Sequence[Case]) -> list[dict[str, Any]]:
        """What each case shares with the training data: name, picture, note and report."""
        print(f"         comparing {len(cases)} pictures with {len(self.training):,} training "
              "pictures: this opens every file and can take minutes")
        rows = {self.records[name].row: name for name in self.training}
        closest = search_auto(
            list(rows), [self.image_vectors[row] for row in rows],
            [case.stored_vector for case in cases], min(5, len(rows)),
            metric=self.inputs.spec.retrieval.metric, backend=exact_backend()).results
        pictures = compare_pictures(
            [case.image for case in cases],
            ((name, self.picture(self.records[name])) for name in self.training))
        found = []
        for case, seen, near in zip(cases, pictures, closest):
            name = Path(case.source["image_file"]).name
            found.append({
                "case": case.name, "record": name,
                "among_the_searched_reports": name in self.index.report_ids,
                "pictures": {**seen, "closest_by_stored_vector": {
                    rows[r.item_id]: r.score for r in near}},
                "texts": {
                    "compared_with": {what: sum(bool(words(self.table[other][column]))
                                                for other in self.training)
                                      for column, what in self.text_columns.items()},
                    "empty": [what for column, what in self.text_columns.items()
                              if not words(self.table[name][column])],
                    "training_patients_of_same_age_sex_race_ethnicity": sum(
                        self._facts(other) == self._facts(name) for other in self.training)},
                "affected_records": [
                    *({"record": other, "overlap": what, "decision": UNUSABLE,
                       "reason": "the test picture is not held out"}
                      for what, key in (("identical picture", "identical"),
                                        ("near-identical picture", "near_identical"))
                      for other in seen[key]),
                    *self.text_overlaps(name)],
            })
        return found

    def default_cases(self) -> list[Case]:
        return [self.published_case(question_id) for question_id in DEFAULT_QUESTIONS]

    def spot_checks(self) -> list[Case]:
        """Every 40th test image, to compare the encoder with the stored vectors."""
        names = [name for name, record in self.records.items() if record.split == "test"]
        return [self.held_out_case(name, name, "-", {}, searched=False) for name in names[::40]]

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
    notes: Sequence[str] = ()
    leak_rule = ("A test picture whose file is also a training picture makes the check fail. "
                 "Reports are not compared yet, so no report is left out of a search.")
    leak_limits = (
        "A clean result here does not prove that nothing leaks.",
        "Pictures are compared as files, after ingestion. A changed copy is not noticed.",
        "Reports are not compared. Many normal examinations have the same text.",
        "Whether MedGemma saw these public questions or pictures when it was trained is unknown.",
    )

    def __init__(self, inputs: Inputs, *, with_vectors: bool = True) -> None:
        self.inputs, spec = inputs, inputs.spec
        self.adapter = build_adapter(spec.dataset_id, file_decoder=read_png_rgb)
        self.images = self.adapter.image_provider(inputs.images)
        # The loader refuses an examination that appears in two splits.
        studies = self.adapter.load_canonical_records(inputs.annotations)
        self.train = [s for s in studies if s.split == spec.splits.train]
        self.study_of = {ref: s for s in studies for ref in s.texts["images"].split("\n") if ref}
        ingested = json.loads(inputs.manifest.read_text(encoding="utf-8"))
        self.ingested = {s["study_id"]: s for s in ingested["studies"]["per_study"]}
        test = [s for s in studies if s.split == spec.splits.test]
        self.usable = [s for s in test if self._problem(s.record_id) is None]
        self.summary = (f"{len(self.train):,} training reports, {len(self.usable):,} of "
                        f"{len(test):,} test studies with usable images; no examination is "
                        f"in two splits, and the source has one per patient")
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
        """Every 12th usable test study, to compare the encoder with the stored vectors."""
        return [self.held_out_case(s.record_id, s.image_ref, "-", {}) for s in self.usable[::12]]

    def leakage(self, cases: Sequence[Case]) -> list[dict[str, Any]]:
        """What the training data shares with each case. Pictures are compared as files."""
        train = {ref: digest for study in self.train for ref, digest in
                 self.ingested.get(study.record_id, {}).get("derived_sha256", {}).items()}
        return [{
            "case": case.name, "record": case.source["study"],
            "among_the_searched_reports": case.source["study"] in self.index.report_ids,
            "pictures": {"compared_with": len(train)},
            "affected_records": [
                {"record": ref, "overlap": "identical picture", "decision": UNUSABLE,
                 "reason": "the test picture is not held out"}
                for ref, digest in train.items() if digest == case.source["image_file_sha256"]],
        } for case in cases]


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
class Check:
    """Prints each finding, measures each step, and leaves a record whatever happens."""

    def __init__(self, path: Path, args: argparse.Namespace) -> None:
        self.path, self.start = path, time.perf_counter()
        self.record: dict[str, Any] = {
            "schema": "m1.workflow.check/1", "status": "stopped", "error": None,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "arguments": {key: str(value) for key, value in vars(args).items()},
            "environment": {"python": sys.version.split()[0], "os": platform.platform(),
                            "code": _code_revision(None, repo_root=ROOT)},
            "ram_mib": ram_mib(), "gpu": gpu(), "missing": [], "findings": [], "steps": [],
        }

    def say(self, state: str, text: str) -> None:
        print(textwrap.fill(text, 100, initial_indent=f"{state:<9}", subsequent_indent=" " * 9,
                            break_long_words=False, break_on_hyphens=False))
        self.record["findings"].append({"state": state, "text": text})

    def verdict(self, ok: bool, text: str) -> bool:
        self.say("ok" if ok else "FAILED", text)
        return ok

    @contextlib.contextmanager
    def step(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record["steps"].append({
                "step": name, "seconds": round(time.perf_counter() - start, 3),
                "peak_memory_mib_so_far": process_peak_mib()})

    def close(self) -> None:
        record = self.record
        failed = sum(finding["state"] == "FAILED" for finding in record["findings"])
        record["status"] = "stopped" if record["error"] else "failed" if failed else "passed"
        whole = {"step": "whole check", "seconds": round(time.perf_counter() - self.start, 3),
                 "peak_memory_mib_so_far": process_peak_mib()}
        record["seconds"] = whole["seconds"]
        record["peak_memory_mib"] = whole["peak_memory_mib_so_far"]
        print(f"\n{'step':<30}{'seconds':>9}{'peak memory so far (MiB)':>27}")
        for step in [*record["steps"], whole]:
            print(f"{step['step']:<30}{step['seconds']:>9.1f}"
                  f"{step['peak_memory_mib_so_far'] or 'not measured':>27}")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
            print(f"\nRecord: {self.path}")
        except OSError as exc:  # must not hide why the check stopped
            print(f"\nThe record could not be saved: {exc}")
        if failed:
            print(f"FAILED: {failed} finding(s) marked above")
        elif record["status"] == "passed":
            print("PASSED, with the limits listed above. No answer was generated: that is the run "
                  "command, which needs the model")
            if record["missing"]:
                print(f"Not there, and not needed for this: {', '.join(record['missing'])}")


def other_transforms(encoder: rn50.RN50Encoder, case: Case) -> dict[str, float]:
    """How well one image matches its stored vector when it is resized in other ways."""
    from open_clip.transform import image_transform

    default, tried = encoder._preprocess, {}
    for resize in ("shortest", "longest", "squash"):
        for method in ("bicubic", "bilinear"):
            if (resize, method) != ("shortest", "bicubic"):  # RN50's own
                encoder._preprocess = image_transform(
                    224, is_train=False, resize_mode=resize, interpolation=method)
                tried[f"resize {resize}, {method}"] = rn50.agreement(
                    encoder.encode_image(case.image), case.stored_vector or ())
    encoder._preprocess = default
    return tried


def check_leaks(
    check: Check, data: Any, questions: Sequence[Case]
) -> list[dict[str, Any]]:
    """Prints and records every overlap with its decision, and what this cannot show."""
    found = data.leakage(questions)
    check.record["leakage"] = {
        "rule": data.leak_rule,
        "questions": found,
        "given_to_the_search": [field.name for field in dataclasses.fields(SearchInput)],
        "not_given_to_the_search": ["question", "published answer", "diagnosis label", (
            "the test patient's own note and report: they only decide what is left out")],
        "limitations": list(data.leak_limits),
    }
    for leak in found:
        name, searched = leak["case"], leak["among_the_searched_reports"]
        check.verdict(not searched, f"{name}: {leak['record']} is a test record and "
                                    f"{'ALSO' if searched else 'not'} among the "
                                    f"{len(data.index.texts):,} searched reports")
        check_pictures(check, leak)
        if "texts" in leak:
            check_texts(check, leak)
    for limit in data.leak_limits:
        check.say("limit", limit)
    return found


def check_pictures(check: Check, leak: dict[str, Any]) -> None:
    seen = leak["pictures"]
    same = [f"{x['record']} ({x['overlap']})" for x in leak["affected_records"]
            if x["decision"] == UNUSABLE]
    noticed, text = True, (
        f"{leak['case']}: its picture was compared with {seen['compared_with']:,} training "
        f"pictures, whatever their names. "
        + (f"It is also a training picture: {', '.join(same)}" if same else "It is none of them"))
    if "most_alike" in seen:
        closest, value = next(iter(seen["most_alike"].items()))
        limit, itself = seen["same_from"], seen["altered_copy_of_itself"]
        noticed = itself >= limit
        text += (f". Highest likeness {value:.2f} ({closest}); from {limit} on it counts as the "
                 f"same picture. An altered copy of this one has {itself:.2f}, so it would "
                 f"{'' if noticed else 'NOT '}be noticed")
    check.verdict(noticed and not same, text)


def check_texts(check: Check, leak: dict[str, Any]) -> None:
    name, texts = leak["case"], leak["texts"]
    for what in texts["empty"]:
        check.verdict(False, f"{name}: the table has no {what} of this patient to compare")
    left_out, others = ([x for x in leak["affected_records"] if x["decision"] == decision]
                        for decision in (EXCLUDED, REPORTED))
    sizes = [f"{n:,} training {what}s" for what, n in texts["compared_with"].items()]
    check.say("note", f"{name}: its {' and '.join(texts['compared_with'])} were compared with "
                      f"{' and '.join(sizes)}. Records {EXCLUDED} from its search: "
                      f"{len(left_out)}. Records {REPORTED}: {len(others)}")
    for x in left_out:
        check.say(EXCLUDED, f"{name}: {x['record']}, {x['overlap']}: {x['reason']}. Differs in "
                            f"{', '.join(x['differs_in']) or 'no other column'}. Its report says: "
                            f"{' '.join(x['report'].split())}")
    if others:
        check.say("reported", f"{name}: a {NEAR} about a patient of another age, sex, race or "
                              f"ethnicity is in {len(others)} records, such as "
                              f"{others[0]['record']}. They stay in the search. The record file "
                              "names all of them")


def check_search(check: Check, leak: dict[str, Any], found: dict[str, Any]) -> list[str]:
    """Holds the search's result against the decisions: nothing excluded may be in it, and
    records that were only reported are named, and returned, if they were found."""
    name, shown = leak["case"], {c["report_id"]: c["shown_as"] for c in found["candidates"]}
    excluded, others = ([x["record"] for x in leak["affected_records"] if x["decision"] == decision]
                        for decision in (EXCLUDED, REPORTED))
    if excluded:
        back = [record for record in excluded if record in shown]
        check.verdict(not back, f"{name}: " + (
            f"excluded, but found by the search: {', '.join(back)}" if back else
            f"none of its {len(excluded)} excluded records is among the {len(shown)} reports "
            "found"))
    else:
        check.say("note", f"{name}: no record was excluded from its search")
    near = [record for record in others if record in shown]
    if others:
        places = [f"{record} ({f'kept as {shown[record]}' if shown[record] else 'not kept'})"
                  for record in near]
        check.say("reported", f"{name}: {len(near)} of its {len(others)} records with a {NEAR} are "
                              f"among the reports found{': ' if near else ''}{', '.join(places)}")
    return near


def check_images(check: Check, encoder: rn50.RN50Encoder, cases: Sequence[Case]) -> bool:
    """Does the encoder reproduce the stored vectors? A wrong image and a wrong resize are
    measured too: the agreement means something only if these stay below it."""
    if not cases:
        check.say("note", "no stored vectors of held-out images to compare the encoder with")
        return True
    names = [c.source.get("study") or Path(c.source["image_file"]).name for c in cases]
    match = [rn50.agreement(encoder.encode_image(c.image), c.stored_vector or ()) for c in cases]
    other_image = max((rn50.agreement(a.stored_vector or (), b.stored_vector or ())
                       for a, b in itertools.combinations(cases, 2)), default=None)
    found = check.record["encoder_on_images"] = {
        "needed": rn50.MIN_AGREEMENT, "agreement": dict(zip(names, match)),
        "highest_between_two_different_images": other_image}
    worst = min(range(len(cases)), key=match.__getitem__)
    good = sum(value >= rn50.MIN_AGREEMENT for value in match)
    ok = check.verdict(good == len(cases), (
        f"RN50 reproduces the stored vectors of {good} of {len(cases)} held-out images. Lowest "
        f"agreement {match[worst]:.6f} ({names[worst]}), needed {rn50.MIN_AGREEMENT}"
        + (f"; two different images reach {other_image:.6f} at most" if other_image else "")))
    for case, name, value in zip(cases, names, match):
        if "question_id" in case.source:
            print(f"         {case.name:<16}{name:<18}{value:.6f}")
    resized = other_transforms(encoder, cases[worst])
    found["image_resized_otherwise"] = {"image": names[worst], "agreement": resized}
    print(f"         {names[worst]} resized another way:")
    for how, value in resized.items():
        print(f"         {how:<34}{value:.6f}")
    return ok


def check_reports(check: Check, encoder: rn50.RN50Encoder, index: ReportIndex) -> bool:
    """Do the stored report vectors belong to these texts, in this order?"""
    rows = range(0, len(index.texts), max(1, len(index.texts) // 100))
    fresh = encoder.encode_texts([index.texts[row] for row in rows])
    match = {index.report_ids[row]: rn50.agreement(vector, index.vectors[row])
             for vector, row in zip(fresh, rows)}
    check.record["encoder_on_reports"] = {"needed": rn50.MIN_AGREEMENT, "agreement": match}
    worst = min(match, key=match.__getitem__)
    good = sum(value >= rn50.MIN_AGREEMENT for value in match.values())
    return check.verdict(
        good == len(match),
        f"{good} of {len(match)} report texts, spread over all {len(index.texts):,}, reproduce "
        f"their stored vectors. Lowest agreement {match[worst]:.6f} ({worst})")


def run_checks(args: argparse.Namespace, check: Check) -> int:
    record = check.record
    memory, card = record["ram_mib"], record["gpu"]
    print(f"Code {record['environment']['code']}\nPython {sys.version.split()[0]}   "
          f"RAM free {memory['available']} of {memory['total']} MiB")
    print(f"GPU {card['name']}, driver {card['driver']}, {card['used_mib']} of "
          f"{card['total_mib']} MiB in use. This check does not use it\n" if card
          else "GPU: no NVIDIA card reported\n")
    with check.step("find the files"):
        inputs = Inputs(args)
    record["dataset"] = describe_binding(inputs.spec)
    record["files"], record["missing"] = inputs.found, inputs.missing
    if inputs.missing_data == ("report vectors",):
        print(f"\nThis makes the report vectors, once:\n{index_command(inputs)}")
    inputs.require(inputs.missing_data)

    print()
    with check.step("load the data"):
        data = DATASETS[inputs.spec.dataset_id](inputs)
        questions = data.default_cases()
        compared = list({case.source["image_file"]: case  # a question's image counts once
                         for case in data.spot_checks() + questions
                         if case.stored_vector is not None}.values())
    record["label"] = f"{data.label} {DISCLAIMER}"
    check.say("ok", data.summary)
    for note in data.notes:
        check.say("note", note)
    with check.step("look for leaks"):
        leaks = check_leaks(check, data, questions)

    with check.step("load RN50"):
        encoder = encoder_loader(inputs)()
    check.say("ok", f"RN50 weights verified: sha256 {encoder.sha256}")
    record["environment"].update(encoder.versions, encoder_ran_on=encoder.device)
    with check.step(f"compare {len(compared)} images"):
        images_match = check_images(check, encoder, compared)
    if not images_match:
        return 2
    with check.step("compare report texts"):
        reports_match = check_reports(check, encoder, data.index)
    if not reports_match:
        print(f"\nThe report vectors came from other texts or other weights. This makes them "
              f"again:\n{index_command(inputs)}")
        return 2

    record["retrieval"] = []
    with check.step(f"search for {len(questions)} questions"):
        for case, leak in zip(questions, leaks):
            found = retrieve(case.for_search(), encoder, data.index, gamma=args.gamma)
            record["retrieval"].append({
                "case": case.name, "question": plain(case.question), "source": case.source,
                "found_though_near_identical": check_search(check, leak, found), **found})
    for found in record["retrieval"]:
        show_evidence(found["case"], found["source"]["image_file"], found["question"], found)

    return 2 if any(finding["state"] == "FAILED" for finding in record["findings"]) else 0


def cmd_check(args: argparse.Namespace) -> int:
    """Everything before the model. A stop is recorded with its reason and what came first."""
    check = Check(RECORDS / utc_stamp() / "check.json", args)
    try:
        return run_checks(args, check)
    except BaseException as exc:
        check.record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        check.close()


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
    print("\n" + "=" * 100)
    print(f"{name}   {image}")
    print(f"Question: {question}")
    if found is None:
        return
    pick, match, times = found["selection"], found["stored_vector_match"], found["timings_s"]
    print(f"Encoder check: {'no stored vector' if match is None else f'{match:.6f}'}   "
          f"Seconds: image {times['encode_image']:.2f}, search {times['search']:.2f}, "
          f"encoding the reports again {times['check_reports']:.2f}")
    why = (f"the next one is further behind than gamma {pick['gamma']:g} allows"
           if pick["stopped_early"] else
           f"no gap is above gamma {pick['gamma']:g}, and {pick['k_max']} is the most allowed")
    print(f"Kept {pick['kept']} of {len(found['candidates'])}: {why}. "
          f"A gap is the score difference to the next report times {pick['scale']:.2f}")
    for skipped in found["left_out"]:
        rank = skipped["would_have_ranked"]
        print(f"Left out: {skipped['report_id']}, score {skipped['score']:.4f}, "
              + (f"would have been number {rank}" if rank else "too far away to be found anyway"))
    gaps = iter(pick["gaps"])
    for c in found["candidates"]:
        gap = None if c["same_text_as"] else next(gaps, None)
        print(f"{c['rank']:>4}  {c['score']:.4f}  {c['report_id']}  "
              + (f"kept as [{c['shown_as']}]" if c["shown_as"] else
                 f"same text as {c['same_text_as']}" if c["same_text_as"] else "not kept")
              + (f", gap {gap:.3f}" if gap is not None else ""))
        print(textwrap.fill(" ".join(c["text"].split()), 100, initial_indent=" " * 14,
                            subsequent_indent=" " * 14))


def show(record: dict[str, Any], path: Path) -> None:
    case, made = record["case"], record["generation"]
    show_evidence(case["name"], case["source"].get("image_file"), case["question"],
                  record["retrieval"])
    if record["condition"] == NO_RAG:
        print("Without retrieval: the model got the image and the question, and no reports")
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
    before = ("" if record["condition"] == NO_RAG else
              f"retrieval {m['retrieval_process_peak']}, then ")
    print(f"Memory MiB: {before}model "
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
    data = DATASETS[inputs.spec.dataset_id](inputs, with_vectors=inputs.retrieval)
    cases = ([own_case(data, args.image, args.question)] if args.image is not None
             else data.default_cases())
    out_dir = RECORDS / utc_stamp()
    print(f"\n{data.label} {DISCLAIMER}\n")
    records = run_cases(
        cases,
        load_encoder=encoder_loader(inputs) if inputs.retrieval else None,
        index=data.index if inputs.retrieval else None,
        server=medgemma.LlamaServer(
            inputs.server, inputs.model, inputs.projector, out_dir / "llama-server.log",
            identity=identity, cpu_only=args.cpu),
        out_dir=out_dir,
        label=data.label,
        environment={"code": _code_revision(None, repo_root=ROOT)},
        gamma=args.gamma,
        condition=RAG if inputs.retrieval else NO_RAG,
        spec=inputs.spec,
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
    parser.add_argument("--no-rag", action="store_true",
                        help="for run: no retrieval and no reports, only the image and the "
                             "question. --gamma, --rn50 and --report-vectors have no effect")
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
        stream.reconfigure(errors="replace", line_buffering=True)  # type: ignore[union-attr]
    faulthandler.enable()
    # Reasons go to the normal output: a saved or copied output must not lack them.
    try:
        if args.no_rag and args.command != "run":
            raise WorkflowError(f"--no-rag goes with run, not with {args.command}")
        return COMMANDS[args.command](args)
    except (M1Error, ExplorerError, ImageReadError, PngReadError, SettingsError,
            iu_embed.EmbedRefusal, config.ConfigError, OSError) as exc:
        print(f"\nSTOPPED: {exc}")
        return 2
    except ImportError as exc:
        print(f"\nSTOPPED: {exc}. Use the Python that has torch (.venv-s3).")
        return 2
    except Exception:  # noqa: BLE001 - a fault in this tool: show all of it
        print(f"\nSTOPPED by an unexpected error:\n{traceback.format_exc()}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
