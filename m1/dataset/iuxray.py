"""IU-Xray (Indiana University chest X-rays, Open-i NLMCXR) — annotation-only
adapter (WP-α2).

Scope discipline: this module integrates the *released annotations* and
the image *seam*. It never downloads images, never decodes image files
itself (a PNG decoder is injected at the app/tool layer — WP-β1 wired
``app.png_image.read_png_rgb``), never generates embeddings, and never
runs retrieval. The paired-retrieval task in the spec is declared
*descriptively* and deferred on the generic runner: IU paired scoring
lives in the dedicated evaluator (``m1.experiment.iu_paired``), and no IU
retrieval number is claimed anywhere until real vectors exist.

Identifier semantics (WP-α1/WP-α1b evidence): annotation ``id`` values look
like ``CXR3030_IM-1405``. ``CXR<n>`` is the Open-i report/examination uid
(the ``<uId>`` of the report XML); the remainder is image-group material
from the Open-i ``parentImage`` identifier. Demner-Fushman et al. (JAMIA
2016) built the source collection with exactly one study per patient, so
``report_uid`` disjointness across our splits is patient-level
disjointness — inferred from that construction plus the uid mapping, NOT
from any patient identifier in the annotation files (there is none; HIPAA
de-identification removed them).

Split honesty: splits come from annotation *file membership*, never from
the raw ``split`` field — in the pinned release every IU row of
``radiology_val.json`` carries ``split='train'``. The adapter refuses
duplicate ids and cross-split ``report_uid`` overlap at load time.

Licensing posture is recorded in the spec's ``license.terms`` and
``research_notes``: NLM's FAQ states CC BY-NC-ND 4.0 for the IU collection
while also pointing at per-image license information on Open-i detail
pages; we do not encode the collection statement as settled per-image law.
NLM's no-sharing-outside-the-research-group request and attribution/
citation duties are recorded separately from license terms, and project
policy stays conservative (private gated storage, no redistribution of
originals or derived per-sample artifacts, aggregates only in public).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from m1.data.schema import ImageRecord
from m1.dataset.adapter import (
    CAPABILITY_FILE_IMAGES,
    CAPABILITY_JSON_ANNOTATIONS,
    CAPABILITY_PAIRED_IMAGE_TEXT,
    CAPABILITY_SPLIT_FILES,
    AnnotationContract,
    Discovery,
    LabelValue,
    SplitResolution,
    validate_capabilities,
)
from m1.dataset.images import FileImageDecoder, FileImageProvider, ImageProvider
from m1.dataset.records import CanonicalRecord, canonicalize_rows
from m1.dataset.registry import DatasetError
from m1.dataset.spec import (
    ArtifactLayout,
    DatasetSpec,
    EmbeddingSpec,
    EvalEndpoints,
    ImageSpec,
    LabelSpec,
    LicenseSpec,
    MetadataField,
    MetadataSchema,
    RetrievalConfig,
    SplitSpec,
    TaskSpec,
)

#: Rows belonging to IU-Xray inside the mixed radiology files are selected
#: by this ``image_root`` suffix (the authors' machine path in the pinned
#: release: ``/home/wenhao/Datasets/med/rad/iu_xray/images``). A filter that
#: matches nothing refuses loudly rather than loading MIMIC rows as IU.
_IU_IMAGE_ROOT_SUFFIX = "iu_xray/images"

#: Upstream ``data/`` layout under the operator root (WP-α1 inventory).
_TRAIN_REL = Path("training/retriever/radiology/radiology_train.json")
_VAL_REL = Path("training/retriever/radiology/radiology_val.json")
_TEST_REPORT_REL = Path("test/report/iuxray_test.json")
_TEST_VQA_REL = Path("test/vqa/iuxray_test.jsonl")
_ALIGN_VQA_REL = Path("training/alignment/radiology/radiology_vqa.json")
_ALIGN_REPORT_REL = Path("training/alignment/radiology/radiology_report.json")

#: WP-β1 claims ``CAPABILITY_FILE_IMAGES``: the PIL decoder seam exists
#: (``app.png_image.read_png_rgb``, injected at the app/tool layer) and
#: ``FileImageProvider`` confines loads to the image root. The source audit
#: therefore probes the declared ``path_pattern`` for real files; an
#: annotation-only tree reports the container absent, never present.
IU_XRAY_CAPABILITIES: frozenset[str] = validate_capabilities(
    {
        CAPABILITY_FILE_IMAGES,
        CAPABILITY_JSON_ANNOTATIONS,
        CAPABILITY_SPLIT_FILES,
        CAPABILITY_PAIRED_IMAGE_TEXT,
    }
)

IU_XRAY: DatasetSpec = DatasetSpec(
    dataset_id="iu-xray",
    display_name="IU-Xray (Open-i NLMCXR)",
    modality="chest radiograph (radiology)",
    license=LicenseSpec(
        name=(
            "CC BY-NC-ND 4.0 (NLM FAQ, IU collection; per-image license "
            "via Open-i detail pages)"
        ),
        url="https://openi.nlm.nih.gov/faq",
        terms=(
            "NLM Open-i FAQ: 'Images from the Indiana University hospital "
            "network are distributed under the terms of the Creative "
            "Commons Attribution-NonCommercial-NoDerivatives 4.0 "
            "International License.' Open-i also states a license link "
            "appears below each image on its detail page, so the "
            "collection-level statement is recorded as the FAQ's statement, "
            "not as settled per-image terms. Separate NLM requests (not "
            "license terms): do not share the datasets outside the "
            "research group; attribute NLM/NIH and cite Demner-Fushman "
            "et al., JAMIA 2016 (PMID 26133894) in publications. Project "
            "policy is conservative: private gated storage only; no "
            "redistribution of originals or of derived per-sample "
            "artifacts (embeddings, indexes, crops, splits with text); "
            "no sharing of trained weights; aggregate metrics only."
        ),
    ),
    splits=SplitSpec(
        train="train",
        validation="validation",
        test="test",
        aliases={"val": "validation"},
        reserved=frozenset(),
    ),
    image=ImageSpec(
        member="image-file",
        dtype="uint8",
        shape=None,  # stored PNG dimensions vary by source image
        description=(
            "Chest radiograph PNG as stored under the operator image "
            "root (authors' per-study layout: '<annotation_id>/0.png' "
            "and '1.png'; view identity of the two files is opaque and "
            "never labelled). Stored PNGs are 8-bit grayscale; the "
            "*decoded* payload contract is deterministic RGB (PIL "
            "convert('RGB') semantics — the authors' own convention), "
            "hence channels=3/channel_order='HWC' below. Variable "
            "spatial dimensions."
        ),
        container="file-images",
        decoder="png-file",
        path_pattern="CXR*/*.png",
        channels=3,
        channel_order="HWC",
    ),
    metadata=MetadataSchema(
        fields=(
            MetadataField(
                name="report_uid",
                members=("report_uid",),
                kind="text",
                value_type="text",
                display_label="Report UID (CXR<n>)",
                required=True,
            ),
            MetadataField(
                name="image_count",
                members=("image_count",),
                kind="text",
                value_type="number",
                display_label="Images per study",
                required=True,
            ),
        ),
        # Explicit N/A (WP-α1b): IU annotations carry no age field and no
        # coded metadata, so bounds/source are None — never fabricated.
        age_min=None,
        age_max=None,
        codebook_source=None,
    ),
    labels=(),
    embedding=EmbeddingSpec(
        # Forward-declared for the WP-β zero-shot (A0) arm only; no IU
        # embeddings exist yet. Mirrors the FairVLMed RN50-CC12M binding;
        # text_count = train corpus (paper A.1.2: retrieval source is the
        # training set). The train+val corpus variant is not bound here.
        model_id="RN50-CC12M",
        display_name="RN50-CC12M (OpenCLIP)",
        tokenizer_id="open_clip:RN50",
        dim=1024,
        dtype="float32",
        precision="FP32",
        tol=1e-5,
        context_len=77,
        text_count=1034,
        normalization="l2",
        text_field="report",
    ),
    retrieval=RetrievalConfig(
        similarity="cosine",
        metric="cosine",
        k_store=15,
        tie_break="score_desc,id_asc",
    ),
    eval=EvalEndpoints(
        p1=(
            "Paired image → report retrieval (deferred/descriptive: the "
            "generic runner does not score paired-text relevance; "
            "legacy-path scoring only)"
        ),
        p2=(
            "No label-transfer endpoint: IU annotations carry no labels; "
            "VQA answers are generative-evaluation targets, not retrieval "
            "labels"
        ),
        subset_endpoints=(),
        subgroup_keys=(),
        expected_counts={
            "train": 1034,
            "validation": 1035,
            "test": 590,
            "vqa_rows": 2573,
            "vqa_studies": 587,
            "alignment_studies": 936,
        },
        tasks=(
            TaskSpec(
                task_id="IU-PAIRED",
                kind="paired_image_text",
                description=(
                    "Descriptive only (deferred): the authors' protocol "
                    "retrieves reports for downstream Med-LVLM evaluation; "
                    "paired-text scoring stays on the legacy path, never "
                    "the generic runner."
                ),
                query_split="test",
                corpus_split="train",
                metrics=("R@1", "R@5", "R@10", "MRR@10"),
                claim_scope="paired_retrieval_descriptive_only",
                deferred=True,
            ),
        ),
    ),
    artifact_hints=ArtifactLayout(
        records="records.json",
        rankings="rankings.jsonl",
        summary="summary.json",
        test_labels="iuxray_vqa_test.jsonl",
    ),
    research_notes=(
        "Split trap: in the pinned release every IU row of "
        "radiology_val.json carries split='train'. This adapter assigns "
        "splits by annotation file membership and never trusts the raw "
        "split field for IU rows.",
        "report_uid is the Open-i per-report uid (CXR<n>, the XML <uId>). "
        "The source collection was built with one study per patient "
        "(Demner-Fushman et al., JAMIA 2016), so report_uid disjointness "
        "across splits is patient-level disjointness — inferred from that "
        "construction plus the uid mapping, not from a patient identifier "
        "in the annotation files (none exists).",
        "Verbatim short-report twins: 274/590 test reports (all ≤50 words, "
        "templated normal studies) also appear word-for-word in the "
        "train∪val corpus. Any IU retrieval number must disclose this "
        "corpus property.",
        "Answer-normalization limitation: 314/2573 VQA answers are "
        "free-text and 1 is empty; they bucket as 'unknown' with the raw "
        "answer preserved verbatim. Three test studies have no VQA rows.",
        "Alignment (DPO preference) pool: the authors' radiology "
        "alignment files cover 936 IU studies, all inside the validation "
        "split and none in train/test. load_alignment_pool exposes it as "
        "a separately identified resource; it is never merged into "
        "canonical train/test records.",
        "License posture: see license.terms — NLM's collection-level "
        "CC BY-NC-ND 4.0 statement is not encoded as settled per-image "
        "law (Open-i shows per-image license info); NLM's no-sharing "
        "request and attribution/citation duties are recorded separately "
        "from license terms; project policy stays conservative (private "
        "gated storage, aggregates only).",
        "The generic runner does not score paired-text relevance "
        "(legacy P1 path only); IU-PAIRED is declared deferred and "
        "descriptive. This adapter claims no IU retrieval score.",
        "Embedding binding is forward-declared for WP-β's zero-shot (A0) "
        "arm only; no IU embeddings exist. '0.png' view identity is "
        "unverified from pinned evidence and stays opaque (no view-"
        "anatomy name is ever assigned). WP-β1 claims the file-images "
        "decoder is injected (app.png_image.read_png_rgb) under root "
        "containment, with deterministic RGB conversion of the stored "
        "grayscale PNGs.",
    ),
)


# --------------------------------------------------------------------------- #
# VQA / alignment-pool record types (WP-α2, annotation-only)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class IUxrayVqaRecord:
    """One loaded VQA row: raw answer preserved, bucket explicit."""

    question_id: str
    study_key: str       # annotation id (directory part of the image ref)
    report_uid: str      # CXR<n> (first '_' token of study_key)
    image_ref: str
    question: str
    text: str
    report: str
    answer_raw: str
    answer_bucket: str   # 'yes' | 'no' | 'unknown' (see classify_answer)


@dataclass(frozen=True, slots=True)
class IUxrayAlignmentRecord:
    """One IU row of the authors' alignment (preference) pool."""

    study_key: str
    report_uid: str
    image_ref: str
    source_file: str
    raw_id: Any          # alignment 'id' preserved verbatim (ints upstream)


def classify_answer(raw: Any) -> str:
    """Bucket one raw VQA answer as ``'yes' | 'no' | 'unknown'``.

    Only clean forms bucket: optional leading ``-``, then yes/no with an
    optional trailing period, case-insensitive. Everything else —
    free-text, hedged, multi-sentence, empty, missing — is ``'unknown'``.
    Callers always preserve the raw answer; this never rewrites it.
    """
    text = "" if raw is None else str(raw)
    text = text.strip()
    if text.startswith("-"):
        text = text[1:].strip()
    lowered = text.lower()
    if lowered in ("yes", "yes."):
        return "yes"
    if lowered in ("no", "no."):
        return "no"
    return "unknown"


def _norm_text(text: str) -> str:
    """Whitespace-normalised text for exact-join validation (WP-α1 method)."""
    return " ".join(text.split())


class IUxrayAdapter:
    """``DatasetAdapter`` for IU-Xray (WP-α2 annotations; WP-β1 images).

    Delegation map — nothing existing is modified:

    * canonical records → :func:`m1.dataset.records.canonicalize_rows`
      over rows this adapter builds with file-assigned splits;
    * image decode → an *injected* ``path -> payload`` callable (D21: m1
      never imports ``app``), unwired in this work package — image loads
      refuse by name until WP-β wires a decoder;
    * VQA + alignment pool → typed loaders below, kept separate from
      canonical records on purpose.

    Instances are stateless apart from the injected decoder.
    """

    spec: DatasetSpec = IU_XRAY
    capabilities: frozenset[str] = IU_XRAY_CAPABILITIES

    def __init__(
        self,
        *,
        read_image: Any = None,
        decode_metadata: Any = None,
        file_decoder: FileImageDecoder | None = None,
    ) -> None:
        if read_image is not None or decode_metadata is not None:
            raise DatasetError(
                "IUxrayAdapter: NPZ seams (read_image=/decode_metadata=) "
                "do not apply to a file-images dataset — wire "
                "file_decoder= (path -> payload) instead"
            )
        self._file_decoder = file_decoder

    # ---------------------------------------------------------- discovery
    def _root(self, root: Path) -> Path:
        path = Path(root)
        if not path.is_dir():
            raise DatasetError(f"dataset root {str(path)!r} is not a directory")
        return path

    def discover(self, root: Path) -> Discovery:
        path = self._root(root)
        split_dirs = tuple(sorted(p.name for p in path.iterdir() if p.is_dir()))
        return Discovery(
            root=path,
            split_dirs=split_dirs,
            csv_files=(),
            npz_count=0,
        )

    def _require(self, root: Path, rel: Path) -> Path:
        target = root / rel
        if not target.is_file():
            raise DatasetError(
                f"iu-xray: required annotation file {rel.as_posix()!r} not "
                f"found under {str(root)!r} (expected upstream data/ layout)"
            )
        return target

    # ------------------------------------------------------------- splits
    def resolve_splits(self, root: Path) -> SplitResolution:
        """Split evidence = annotation file membership (never the raw field).

        Counts are IU-filtered row counts. The pinned release mislabels
        every IU val row ``split='train'`` in ``radiology_val.json``; the
        files themselves are authoritative.
        """
        path = self._root(root)
        counts = {
            self.spec.splits.train: len(self._iu_entries(self._require(path, _TRAIN_REL))),
            self.spec.splits.validation: len(
                self._iu_entries(self._require(path, _VAL_REL))
            ),
            self.spec.splits.test: len(
                self._load_json(self._require(path, _TEST_REPORT_REL))
            ),
        }
        return SplitResolution(
            source="split_files",
            detail=(
                "annotation file membership under the upstream data/ "
                "layout (raw split field ignored: IU val rows are "
                "mislabelled 'train' in the pinned release)"
            ),
            counts=counts,
            join_column="id",
        )

    def annotation_columns(self) -> AnnotationContract:
        """Column contract over the adapter-built canonical rows."""
        return AnnotationContract(
            id_columns=("id",),
            split_columns=("split",),
            join_columns=("image_ref",),
            label_columns=(),
            text_columns=("report", "images"),
            demographic_columns=(),
        )

    # ------------------------------------------------------------ loading
    @staticmethod
    def _load_json(path: Path) -> list[Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DatasetError(f"{path.name}: unreadable JSON ({exc})") from None
        if not isinstance(payload, list):
            raise DatasetError(
                f"{path.name}: expected a JSON list of records, got "
                f"{type(payload).__name__}"
            )
        return payload

    def _iu_entries(self, path: Path) -> list[dict[str, Any]]:
        """IU-Xray rows of a mixed radiology file (MIMIC rows filtered out)."""
        entries = self._load_json(path)
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise DatasetError(
                    f"{path.name}: row {index} is not a JSON object"
                )
        selected = [
            entry
            for entry in entries
            if str(entry.get("image_root") or "").endswith(_IU_IMAGE_ROOT_SUFFIX)
        ]
        if not selected:
            raise DatasetError(
                f"{path.name}: no IU-Xray rows (image_root ending "
                f"{_IU_IMAGE_ROOT_SUFFIX!r}) — refusing: wrong file or "
                "upstream layout change"
            )
        return selected

    @staticmethod
    def _canonical_rows(
        entries: list[dict[str, Any]], *, split_name: str, source_name: str
    ) -> list[dict[str, Any]]:
        """Validate raw entries and tag them with the file's canonical split.

        The raw ``split`` field is deliberately never read (WP-α1 trap).
        Raw ids and the full image list (original order) are preserved;
        ``image_ref`` is the first image, mirroring the authors' own
        ``0.png`` training/VQA convention.
        """
        rows: list[dict[str, Any]] = []
        for index, entry in enumerate(entries):
            where = f"{source_name}: row {index}"
            rid = entry.get("id")
            if not isinstance(rid, str) or not rid.strip():
                raise DatasetError(
                    f"{where}: missing/non-string 'id' — refusing to "
                    "invent one"
                )
            images = entry.get("image_path")
            if (
                not isinstance(images, list)
                or not images
                or any(not isinstance(p, str) or not p for p in images)
            ):
                raise DatasetError(
                    f"{where} (id {rid!r}): 'image_path' must be a "
                    "non-empty list of path strings"
                )
            report = entry.get("report")
            if not isinstance(report, str) or not report.strip():
                raise DatasetError(
                    f"{where} (id {rid!r}): missing/empty 'report'"
                )
            rows.append(
                {
                    "id": rid,
                    "split": split_name,
                    "report_uid": rid.split("_")[0],
                    "image_count": len(images),
                    "image_ref": images[0],
                    "report": report,
                    "images": "\n".join(images),
                }
            )
        return rows

    def load_records(self, root: Path, *, allow_val: bool = True) -> list[ImageRecord]:
        """Legacy FairVLMed-shaped view — refused by name for IU-Xray.

        ``ImageRecord`` carries FairVLMed-specific structure (integer item
        ids, a glaucoma label, demographics) that IU annotations do not
        have; fabricating it would silently corrupt joins. Use
        :meth:`load_canonical_records` (WP2 canonical view).
        """
        raise DatasetError(
            "IUxrayAdapter.load_records: legacy ImageRecord view not "
            "supported for iu-xray (no integer item ids, labels, or "
            "demographics exist in IU annotations) — use "
            "load_canonical_records"
        )

    def load_canonical_records(
        self, root: Path, *, allow_val: bool = True
    ) -> list[CanonicalRecord]:
        """WP2 canonical records from the three annotation files.

        Splits are assigned by file membership (train / validation / test);
        duplicate ids and cross-split ``report_uid`` overlap refuse loudly
        (the latter guards the patient-level separation documented in the
        spec's research notes). ``allow_val=False`` skips the validation
        file entirely, mirroring FairVLMed's D03 semantics.
        """
        path = self._root(root)
        grouped: list[tuple[str, list[dict[str, Any]]]] = [
            (
                self.spec.splits.train,
                self._canonical_rows(
                    self._iu_entries(self._require(path, _TRAIN_REL)),
                    split_name=self.spec.splits.train,
                    source_name=_TRAIN_REL.name,
                ),
            )
        ]
        if allow_val:
            grouped.append(
                (
                    self.spec.splits.validation,
                    self._canonical_rows(
                        self._iu_entries(self._require(path, _VAL_REL)),
                        split_name=self.spec.splits.validation,
                        source_name=_VAL_REL.name,
                    ),
                )
            )
        grouped.append(
            (
                self.spec.splits.test,
                self._canonical_rows(
                    self._load_json(self._require(path, _TEST_REPORT_REL)),
                    split_name=self.spec.splits.test,
                    source_name=_TEST_REPORT_REL.name,
                ),
            )
        )

        seen_ids: dict[str, str] = {}
        uid_owner: dict[str, str] = {}
        for split_name, rows in grouped:
            for row in rows:
                rid = row["id"]
                if rid in seen_ids:
                    raise DatasetError(
                        f"duplicate annotation id {rid!r} in splits "
                        f"{seen_ids[rid]!r} and {split_name!r} — refusing "
                        "ambiguous record identity"
                    )
                seen_ids[rid] = split_name
                uid = row["report_uid"]
                owner = uid_owner.setdefault(uid, split_name)
                if owner != split_name:
                    raise DatasetError(
                        f"report_uid {uid!r} spans splits {owner!r} and "
                        f"{split_name!r} — refusing: cross-split studies "
                        "would break patient-level separation"
                    )
        all_rows = [row for _, rows in grouped for row in rows]
        return canonicalize_rows(self.spec, all_rows, self.annotation_columns())

    # ----------------------------------------------------- VQA (separate)
    def load_vqa(self, root: Path) -> tuple[list[IUxrayVqaRecord], dict[str, Any]]:
        """Load + validate the VQA annotations as their own resource.

        Raw answers are preserved verbatim; ``answer_bucket`` exposes the
        explicit yes/no/unknown accounting (free-text and empty answers
        bucket as ``unknown`` — never discarded, never rewritten). Joins
        are validated loudly: every VQA study must exist in the report-test
        file, its image must be listed there, and its report text must
        match (whitespace-normalised). Returns ``(records, accounting)``
        where accounting names the test studies without any QA rows.
        """
        path = self._root(root)
        test_rows = self._canonical_rows(
            self._load_json(self._require(path, _TEST_REPORT_REL)),
            split_name=self.spec.splits.test,
            source_name=_TEST_REPORT_REL.name,
        )
        test_by_id = {
            row["id"]: {
                "report_norm": _norm_text(row["report"]),
                "images": row["images"].split("\n"),
            }
            for row in test_rows
        }

        vqa_path = self._require(path, _TEST_VQA_REL)
        try:
            lines = vqa_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise DatasetError(f"{vqa_path.name}: unreadable ({exc})") from None

        records: list[IUxrayVqaRecord] = []
        seen_qids: set[str] = set()
        studied: set[str] = set()
        for line_no, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            where = f"{vqa_path.name}:{line_no}"
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{where}: invalid JSON ({exc})") from None
            if not isinstance(entry, dict):
                raise DatasetError(f"{where}: row is not a JSON object")

            qid_raw = entry.get("question_id")
            if qid_raw is None or (isinstance(qid_raw, str) and not qid_raw.strip()):
                raise DatasetError(f"{where}: missing 'question_id'")
            qid = qid_raw if isinstance(qid_raw, str) else str(qid_raw)
            if qid in seen_qids:
                raise DatasetError(f"{where}: duplicate question_id {qid!r}")
            seen_qids.add(qid)

            image = entry.get("image")
            if not isinstance(image, str) or not image.strip():
                raise DatasetError(f"{where} (question_id {qid!r}): missing 'image'")
            question = entry.get("question")
            if not isinstance(question, str) or not question.strip():
                raise DatasetError(
                    f"{where} (question_id {qid!r}): missing 'question'"
                )
            report = entry.get("report")
            if not isinstance(report, str) or not report.strip():
                raise DatasetError(f"{where} (question_id {qid!r}): missing 'report'")

            study_key = image.split("/")[0]
            test_entry = test_by_id.get(study_key)
            if test_entry is None:
                raise DatasetError(
                    f"{where} (question_id {qid!r}): VQA study "
                    f"{study_key!r} has no report-test record — refusing "
                    "orphaned join"
                )
            if image not in test_entry["images"]:
                raise DatasetError(
                    f"{where} (question_id {qid!r}): image {image!r} is "
                    f"not among report-test images for {study_key!r}"
                )
            if _norm_text(report) != test_entry["report_norm"]:
                raise DatasetError(
                    f"{where} (question_id {qid!r}): VQA report text "
                    f"differs from report-test record {study_key!r}"
                )

            text_raw = entry.get("text")
            text = text_raw if isinstance(text_raw, str) else (
                "" if text_raw is None else str(text_raw)
            )
            answer_raw = entry.get("answer")
            answer = answer_raw if isinstance(answer_raw, str) else (
                "" if answer_raw is None else str(answer_raw)
            )
            studied.add(study_key)
            records.append(
                IUxrayVqaRecord(
                    question_id=qid,
                    study_key=study_key,
                    report_uid=study_key.split("_")[0],
                    image_ref=image,
                    question=question,
                    text=text,
                    report=report,
                    answer_raw=answer,
                    answer_bucket=classify_answer(answer),
                )
            )

        buckets = Counter(record.answer_bucket for record in records)
        accounting: dict[str, Any] = {
            "rows": len(records),
            "studies": len(studied),
            "yes": buckets.get("yes", 0),
            "no": buckets.get("no", 0),
            "unknown": buckets.get("unknown", 0),
            "empty_answers": sum(
                1 for record in records if not record.answer_raw.strip()
            ),
            "test_studies_without_vqa": sorted(set(test_by_id) - studied),
        }
        return records, accounting

    # ---------------------------------------------- alignment pool (separate)
    def load_alignment_pool(
        self, root: Path
    ) -> tuple[list[IUxrayAlignmentRecord], dict[str, Any]]:
        """Load the authors' IU alignment (preference) pool — kept separate.

        These are the DPO-pair derivation studies (936 on the pinned
        release, all inside the validation split). The pool is exposed as
        its own resource with provenance and is *never* merged into
        canonical train/test records. Studies outside validation, or any
        study touching test, refuse loudly.
        """
        path = self._root(root)
        val_rows = self._canonical_rows(
            self._iu_entries(self._require(path, _VAL_REL)),
            split_name=self.spec.splits.validation,
            source_name=_VAL_REL.name,
        )
        val_ids = {row["id"] for row in val_rows}
        test_rows = self._canonical_rows(
            self._load_json(self._require(path, _TEST_REPORT_REL)),
            split_name=self.spec.splits.test,
            source_name=_TEST_REPORT_REL.name,
        )
        test_ids = {row["id"] for row in test_rows}

        records: list[IUxrayAlignmentRecord] = []
        for rel in (_ALIGN_VQA_REL, _ALIGN_REPORT_REL):
            entries = self._iu_entries(self._require(path, rel))
            for index, entry in enumerate(entries):
                image = entry.get("image")
                if not isinstance(image, str) or not image.strip():
                    raise DatasetError(
                        f"{rel.name}: row {index}: missing 'image'"
                    )
                study_key = image.split("/")[0]
                records.append(
                    IUxrayAlignmentRecord(
                        study_key=study_key,
                        report_uid=study_key.split("_")[0],
                        image_ref=image,
                        source_file=rel.name,
                        raw_id=entry.get("id"),
                    )
                )

        studies = {record.study_key for record in records}
        outside = sorted(studies - val_ids)
        if outside:
            raise DatasetError(
                f"alignment pool studies outside the validation split: "
                f"{outside[:5]}" + (f" (+{len(outside) - 5} more)" if len(outside) > 5 else "")
                + " — refusing: pool provenance is validation-derived"
            )
        leaked = sorted(studies & test_ids)
        if leaked:
            raise DatasetError(
                f"alignment pool studies intersect the test split: "
                f"{leaked[:5]}" + (f" (+{len(leaked) - 5} more)" if len(leaked) > 5 else "")
                + " — refusing: test separation must hold"
            )
        accounting: dict[str, Any] = {
            "records": len(records),
            "studies": len(studies),
            "by_source": dict(Counter(r.source_file for r in records)),
        }
        return records, accounting

    # -------------------------------------------------- injected decodes
    def image_provider(self, root: Path | None = None) -> ImageProvider:
        """WP4 provider view: file-images under ``root``, decoder injected.

        Additive concrete method (protocol unchanged). Calls refuse by
        name until a PNG decoder (path -> payload) is injected at
        construction and the image root is supplied here.
        """
        if self._file_decoder is None:
            raise DatasetError(
                "IUxrayAdapter: no file decoder wired — this adapter never "
                "decodes images itself; wire file_decoder= (path -> "
                "payload, e.g. app.png_image.read_png_rgb) at "
                "construction (D21: m1 never imports app)"
            )
        if root is None:
            raise DatasetError(
                "IUxrayAdapter.image_provider: root= the image tree is "
                "required (spec declares container 'file-images' with a "
                "path_pattern; refs are root-relative)"
            )
        return FileImageProvider(self.spec, root, self._file_decoder)

    def read_image(self, path: Path) -> object:
        if self._file_decoder is None:
            raise DatasetError(
                "IUxrayAdapter: no file decoder wired — this adapter never "
                "decodes images itself; wire file_decoder= (path -> "
                "payload, e.g. app.png_image.read_png_rgb) at "
                "construction (D21: m1 never imports app)"
            )
        target = Path(path)
        if not target.is_file():
            raise DatasetError(f"image record {target} does not exist")
        return self._file_decoder(target)

    def read_metadata(self, path: Path) -> object:
        raise DatasetError(
            "IUxrayAdapter.read_metadata: iu-xray metadata lives in the "
            "annotation files, not per-image containers — use "
            "load_canonical_records"
        )

    # ------------------------------------------------------------- labels
    def _label_spec(self, label: str | None) -> LabelSpec:
        labels = self.spec.labels
        if not labels:
            raise DatasetError(
                f"dataset {self.spec.dataset_id} defines no labels to read"
            )
        if label is None:
            return labels[0]
        for item in labels:
            if item.name == label:
                return item
        raise DatasetError(
            f"dataset {self.spec.dataset_id} has no label {label!r}; "
            f"known: {[item.name for item in labels]}"
        )

    def read_label(self, path: Path, label: str | None = None) -> LabelValue | None:
        """IU-Xray annotations carry no labels — refuses by name (mirrors
        FairVLMed's empty-labels path via :meth:`_label_spec`)."""
        self._label_spec(label)
        return None  # unreachable: _label_spec always raises for iu-xray

    def read_sidecar_labels(
        self, path: Path, *, label: str | None = None
    ) -> dict[str, LabelValue]:
        """No label sidecars exist for iu-xray — refuses by name."""
        self._label_spec(label)
        return {}  # unreachable: _label_spec always raises for iu-xray
