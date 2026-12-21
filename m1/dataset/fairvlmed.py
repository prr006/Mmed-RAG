"""Harvard-FairVLMed — the first (and only production) dataset spec.

Every constant here was moved verbatim from its previous home
(:mod:`m1/config.py` for protocol-adjacent dataset facts, ``app/explorer.py``
for the metadata code tables and research notes) under decision D34. The
values did not change; the *ownership* did: this module is now the single
home, and ``m1.config`` re-exports from it so existing imports keep working.

Stage 2 adds :class:`FairVLMedAdapter` — the ``DatasetAdapter`` implementation
for this spec. It delegates every read to existing, untouched readers and
receives the two application-layer decode seams (image, metadata) by
injection, so ``m1`` stays application-independent (D21).

Code tables are verified against the dataset maintainers' authoritative data
dictionary: Harvard-Ophthalmology-AI-Lab/FairCLIP (CVPR 2024,
arXiv:2403.19949) README, section "Each NPZ file has the following fields".
Codes NOT listed here are NEVER guessed: they are preserved as raw integers
and shown verbatim (the explorer's decode contract, unchanged).

FairVLMed remains the only registered production dataset (Phase 2 boundary):
adding another dataset is a reviewed change, never a runtime default.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

from m1.data.schema import ImageRecord
from m1.dataset.adapter import (
    CAPABILITY_CSV_ANNOTATIONS,
    CAPABILITY_IN_NPZ_LABELS,
    CAPABILITY_NPZ,
    CAPABILITY_SIDECAR_LABELS,
    CAPABILITY_SPLIT_DIRS,
    CAPABILITY_SPLIT_FILES,
    AnnotationContract,
    Discovery,
    ImageReader,
    LabelValue,
    MetadataDecoder,
    SplitResolution,
)
from m1.dataset.images import ImageProvider, NpzMemberImageProvider
from m1.dataset.records import CanonicalRecord, canonicalize_record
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

#: Verified code tables (FairCLIP README data dictionary). Keys are the
#: stable API/JSON names the explorer has always used.
_GENDER = {0: "Female", 1: "Male"}
_RACE = {0: "Asian", 1: "Black", 2: "White"}
_ETHNICITY = {0: "non-Hispanic", 1: "Hispanic", -1: "Unknown"}
_LANGUAGE = {0: "English", 1: "Spanish", 2: "Other", -1: "Unknown"}
_MARITAL = {
    0: "Marriage or Partnered",
    1: "Single",
    2: "Divorced",
    3: "Widowed",
    4: "Legally Separated",
    -1: "Unknown",
}
#: The recorded dataset label — framed as the dataset's own label, never a
#: diagnosis (same wording discipline as the app's disclaimer).
_GLAUCOMA = {0: "Non-Glaucoma", 1: "Glaucoma"}

_CODEBOOK_SOURCE = (
    "Harvard-Ophthalmology-AI-Lab/FairCLIP README (CVPR 2024, "
    "arXiv:2403.19949), section \"Each NPZ file has the following fields\""
)

FAIRVLMED: DatasetSpec = DatasetSpec(
    dataset_id="fairvlmed",
    display_name="Harvard-FairVLMed",
    modality="Slo fundus photograph",
    license=LicenseSpec(
        name="CC BY-NC-ND 4.0",
        url="https://creativecommons.org/licenses/by-nc-nd/4.0/",
        terms=(
            "Non-commercial research only; never clinical use; "
            "local research use only, no redistribution."
        ),
    ),
    splits=SplitSpec(
        train="training",
        validation="validation",
        test="test",
        aliases={
            "training": "training",
            "train": "training",
            "validation": "validation",
            "val": "validation",
            "test": "test",
        },
        reserved=frozenset({"validation"}),   # D03 / K11
    ),
    image=ImageSpec(
        member="slo_fundus",
        dtype="uint8",
        shape=(664, 512),
        description="Slo fundus photograph, uint8 grayscale, exactly as stored.",
        # WP1 descriptors (the defaults already said this; stated explicitly
        # so the baseline dataset is a complete v2 example).
        container="npz",
        decoder="npz-member",
        channels=1,
        channel_order="gray",
    ),
    metadata=MetadataSchema(
        fields=(
            MetadataField(
                name="age", members=("age",), kind="age",
                value_type="integer", display_label="Age",
            ),
            MetadataField(
                name="gender", members=("gender",), kind="code",
                codebook=dict(_GENDER),
                value_type="category", display_label="Gender", subgroup=True,
            ),
            MetadataField(
                name="race", members=("race",), kind="code",
                codebook=dict(_RACE),
                value_type="category", display_label="Race", subgroup=True,
            ),
            MetadataField(
                name="ethnicity", members=("ethnicity",), kind="code",
                codebook=dict(_ETHNICITY),
                value_type="category", display_label="Ethnicity", subgroup=True,
            ),
            MetadataField(
                name="language", members=("language",), kind="code",
                codebook=dict(_LANGUAGE),
                value_type="category", display_label="Language", subgroup=True,
            ),
            # The real Harvard-FairVLMed layout stores the marital field as
            # ``maritalstatus`` (no underscore); the demo fixture writes
            # ``marital_status`` — both are supported, in this order.
            MetadataField(
                name="marital_status",
                members=("maritalstatus", "marital_status"),
                kind="code",
                codebook=dict(_MARITAL),
                value_type="category", display_label="Marital status",
            ),
        ),
        age_min=0,
        age_max=120,
        codebook_source=_CODEBOOK_SOURCE,
    ),
    labels=(
        LabelSpec(
            name="glaucoma",
            sources=(
                "NPZ member 'glaucoma'",
                "test_labels.json for test-split rows (P2 run artifact)",
            ),
            codebook=dict(_GLAUCOMA),
            role=(
                "label-transfer target for the P2 kNN endpoint (D17); "
                "a recorded dataset label, never a diagnosis"
            ),
            # WP1 descriptors: the codebook above has always been read as
            # binary 0/1; stated explicitly now, values unchanged.
            kind="binary",
            display_name="Glaucoma",
            positive_codes=(1,),
            negative_codes=(0,),
            applicable_metrics=("AUROC",),
        ),
    ),
    embedding=EmbeddingSpec(
        model_id="RN50-CC12M",
        display_name="RN50-CC12M (OpenCLIP)",
        tokenizer_id="open_clip:RN50",
        dim=1024,               # [V] both towers of RN50-CC12M
        dtype="float32",        # image and text must agree (K16)
        precision="FP32",
        tol=1e-5,               # |‖v‖ − 1| tolerance at load (spec S4)
        context_len=77,         # CLIP context window (S4.3a)
        text_count=7000,        # P1 corpus = gpt4_summary of the train split
        # WP1 descriptors (defaults already said the first; text_field names
        # the annotation column the P1 corpus has always been built from).
        normalization="l2",
        text_field="gpt4_summary",
    ),
    retrieval=RetrievalConfig(
        similarity="cosine",
        metric="cosine",
        k_store=15,             # deepest approved consumer (rank_run.K_STORE)
        tie_break="score_desc,id_asc",
    ),
    eval=EvalEndpoints(
        p1=(
            "Image → paired report text retrieval: "
            "R@1, R@5, R@10 and MRR@10"
        ),
        p2="Glaucoma label-transfer kNN AUROC — confirmatory endpoint (D17)",
        subset_endpoints=("report_bridge_713",),   # D18 secondary key (U9)
        subgroup_keys=("race", "gender", "ethnicity", "language"),
        expected_counts={
            "train_images": 7000,
            "val_images": 1000,
            "test_images": 713,          # 713-subset; full test is 2000 (D01)
            "test_images_full": 2000,
            "glaucoma_test_pos": 358,
            "glaucoma_test_neg": 355,
            "vqa_items": 4285,
            "vqa_images": 711,
            "vqa_yes": 3685,
            "vqa_no": 577,
            "vqa_noncanonical": 23,
            "pairs_total": 2281,
            "pairs_images": 909,
        },
        # WP1 structured descriptors of the existing P1/P2 constructions.
        # Descriptive only in WP1 — engines still use the legacy fields.
        tasks=(
            TaskSpec(
                task_id="P1",
                kind="paired_image_text",
                query_split="training",
                corpus_split="training",
                metrics=("R@1", "R@5", "R@10", "MRR@10"),
                claim_scope="frozen_alignment",
            ),
            TaskSpec(
                task_id="P2",
                kind="label_transfer",
                query_split="test",
                corpus_split="training",
                label_name="glaucoma",
                metrics=("AUROC",),
                claim_scope="knn_confirmatory",
            ),
        ),
    ),
    artifact_hints=ArtifactLayout(
        records="records.json",
        rankings="rankings.jsonl",
        summary="summary.json",
        test_labels="test_labels.json",
    ),
    # Verbatim copy of app/explorer.py LIMITATIONS (stage 3 will read the
    # spec instead; a G-DATASET test pins the two copies equal).
    research_notes=(
        "Label-transfer kNN ranking is a research proxy, not a clinical "
        "diagnosis: neighbour glaucoma labels describe the corpus, never "
        "the patient.",
        "The reported AUROC (P2) measures how well frozen neighbour labels "
        "rank glaucoma status — it is not diagnostic accuracy and no "
        "clinical claim is made from it.",
        "The retriever is the frozen pretrained OpenCLIP RN50-CC12M "
        "baseline with precomputed embeddings: no fine-tuning, no clinical "
        "validation, no reader study, no external dataset.",
        "Single dataset (FairVLMed), single imaging modality (Slo fundus "
        "photographs); validation-split results are unlabelled in this "
        "release.",
        "Precomputed rankings are served as recorded — the application "
        "never reruns retrieval, so it adds no new experimental results.",
    ),
)

#: Format/support declarations for this adapter — what it can serve today.
FAIRVLMED_CAPABILITIES: frozenset[str] = frozenset(
    {
        CAPABILITY_NPZ,                  # record container (image + members)
        CAPABILITY_CSV_ANNOTATIONS,      # data_summary.csv is the annotation of record
        CAPABILITY_SPLIT_DIRS,           # Training/Validation/Test directory evidence
        CAPABILITY_SPLIT_FILES,          # split_files.csv evidence
        CAPABILITY_IN_NPZ_LABELS,        # glaucoma member inside the record NPZ
        CAPABILITY_SIDECAR_LABELS,       # test_labels.json-style filename→code files
    }
)

#: Annotation file the adapter loads records from, in priority order.
ANNOTATION_FILES: tuple[str, ...] = ("data_summary.csv",)

#: Split-evidence file consulted when the directory layout is incomplete.
SPLIT_FILE_NAME = "split_files.csv"


def canonical_record_from_image_record(
    record: ImageRecord, *, spec: DatasetSpec = FAIRVLMED
) -> CanonicalRecord:
    """Bridge one legacy :class:`~m1.data.schema.ImageRecord` to its WP2 canonical form.

    Mapping (FairVLMed-specific knowledge, kept here): the ``glaucoma``
    attribute is the declared label; ``gender``/``race``/``ethnicity``/
    ``language`` attributes are the subgroup metadata (already the verbatim
    annotation strings — the spec's integer codebooks apply at NPZ decode
    time, not to these strings, and undocumented values pass through
    unchanged). ``age``/``marital_status`` are not retained by the legacy
    loader, so they decode as missing — stated, not hidden. ``image_ref``
    is None because :meth:`FairVLMedAdapter.load_records`' reader does not
    retain the per-record filename (the annotation path is its
    ``source_file``).
    """
    return canonicalize_record(
        spec,
        record_id=record.item_id,
        split=record.split,
        image_ref=None,
        metadata={
            "gender": record.gender,
            "race": record.race,
            "ethnicity": record.ethnicity,
            "language": record.language,
        },
        labels={"glaucoma": record.glaucoma},
        label_source="annotation:data_summary.csv",
    )


class FairVLMedAdapter:
    """``DatasetAdapter`` for Harvard-FairVLMed (Phase 2, Stage 2).

    Delegation map — nothing existing is modified:

    * split/join evidence → :func:`m1.data.source.resolve_split` /
      :func:`m1.data.source.resolve_join_column` (D28/U4 rules);
    * records → :func:`m1.data.annotations.load_images` (the canonical S2
      reader; see :meth:`load_records` for the CSV bridge);
    * label scalars → :func:`m1.data.npz.read_npz` / ``read_small_array``;
    * image + metadata decode → **injected callables** (D21: m1 never
      imports ``app``).

    Instances are stateless apart from their injected readers.
    """

    spec: DatasetSpec = FAIRVLMED
    capabilities: frozenset[str] = FAIRVLMED_CAPABILITIES

    def __init__(
        self,
        *,
        read_image: ImageReader | None = None,
        decode_metadata: MetadataDecoder | None = None,
    ) -> None:
        self._read_image = read_image
        self._decode_metadata = decode_metadata

    # ---------------------------------------------------------- discovery
    def discover(self, root: Path) -> Discovery:
        path = self._root(root)
        split_dirs = tuple(sorted(p.name for p in path.iterdir() if p.is_dir()))
        csv_files = tuple(sorted(p for p in path.rglob("*.csv")))
        npz_count = sum(1 for _ in path.rglob("*.npz"))
        return Discovery(
            root=path,
            split_dirs=split_dirs,
            csv_files=csv_files,
            npz_count=npz_count,
        )

    def _root(self, root: Path) -> Path:
        path = Path(root)
        if not path.is_dir():
            raise DatasetError(f"dataset root {str(path)!r} is not a directory")
        return path

    @staticmethod
    def _find_named(root: Path, name: str) -> Path | None:
        matches = sorted(root.rglob(name))
        return matches[0] if matches else None

    def _locate_annotation(self, root: Path) -> Path | None:
        for name in ANNOTATION_FILES:
            found = self._find_named(root, name)
            if found is not None:
                return found
        return None

    @staticmethod
    def _annotation_header(path: Path) -> list[str] | None:
        """First CSV row, stripped — quoting- and BOM-aware (utf-8-sig)."""
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            row = next(csv.reader(handle), None)
        if row is None:
            return None
        return [cell.strip() for cell in row]

    # ------------------------------------------------------------- splits
    def resolve_splits(self, root: Path) -> SplitResolution:
        """D28 precedence: complete directories → split_files.csv → CSV column.

        The join column (U4) is resolved from the annotation header when one
        exists; a header without an authoritative join key raises
        ``m1.data.source.JoinUnresolved`` rather than guessing.
        """
        from m1.data import source  # lazy: source imports m1.config (D21/cycles)

        path = self._root(root)
        directory_names = [p.name for p in path.iterdir() if p.is_dir()]

        split_file_rows: int | None = None
        split_file = self._find_named(path, SPLIT_FILE_NAME)
        if split_file is not None:
            with split_file.open("r", encoding="utf-8-sig", newline="") as handle:
                total = sum(1 for _ in csv.reader(handle))
            data_rows = max(total - 1, 0)     # row 1 is the header
            split_file_rows = data_rows or None

        annotation = self._locate_annotation(path)
        header = self._annotation_header(annotation) if annotation is not None else None

        evidence = source.resolve_split(
            directory_names=directory_names,
            split_file_rows=split_file_rows,
            csv_header=header,
        )
        join_column = source.resolve_join_column(header) if header else None
        return SplitResolution(
            source=evidence.source,
            detail=evidence.detail,
            counts=dict(evidence.counts),
            join_column=join_column,
        )

    def annotation_columns(self) -> AnnotationContract:
        """Column contract: candidates come from the existing readers."""
        from m1.data import source  # lazy: source imports m1.config

        return AnnotationContract(
            id_columns=("id", "image_id", "img_id"),   # annotations.load_images order
            split_columns=("use", "split"),             # annotations.load_images order
            join_columns=source.JOIN_COLUMN_CANDIDATES,
            label_columns=("glaucoma",),
            text_columns=("report", "gpt4_summary"),
            demographic_columns=tuple(self.spec.eval.subgroup_keys),
        )

    # ------------------------------------------------------------ records
    def load_records(self, root: Path, *, allow_val: bool = True) -> list[ImageRecord]:
        """Load canonical records from ``data_summary.csv``.

        The canonical S2 reader (:func:`m1.data.annotations.load_images`)
        accepts JSON layouts only, while the FairVLMed release ships
        ``data_summary.csv``. The bridge therefore parses the CSV with
        :mod:`csv` (quoting-aware, ``utf-8-sig`` — the ``note`` column holds
        embedded newlines), maps label tokens through the verified
        :data:`m1.data.audit.LABEL_TOKENS` table (undocumented tokens are
        refused, never guessed), seeds ``id`` from the authoritative join
        column when the CSV has no id column, and hands a *temporary* JSON
        document to ``load_images`` — so id normalisation, split
        canonicalisation, reserved-split refusal and report/summary pairing
        keep exactly one implementation. The temp file is removed in
        ``finally``; nothing is ever written inside the dataset tree.

        ``allow_val=False`` loads train/test rows only (D03 callers); the
        default True is the read-only full-tree load the viewer performs —
        consumers that *use* a split are still bound by
        :func:`m1.config.guard_split`.
        """
        from m1.data import annotations  # lazy: annotations imports m1.config
        from m1.data import audit        # lazy: audit imports m1.config
        from m1.data import source       # lazy: source imports m1.config

        path = self._root(root)
        annotation = self._locate_annotation(path)
        if annotation is None:
            found = sorted(p.name for p in path.rglob("*.csv"))
            raise DatasetError(
                f"no annotation file {list(ANNOTATION_FILES)} under {path}; "
                f"CSVs found: {found or 'none'}"
            )

        header = self._annotation_header(annotation)
        if header is None:
            raise DatasetError(f"{annotation.name}: annotation CSV is empty")
        join_column = source.resolve_join_column(header)   # U4, refuses to guess
        label_columns = [
            cell for cell in header
            if cell.lower() in audit.LABEL_COLUMN_CANDIDATES
        ]

        rows: list[dict[str, object]] = []
        with annotation.open("r", encoding="utf-8-sig", newline="") as handle:
            for line_no, raw in enumerate(csv.DictReader(handle), start=2):
                if None in raw:
                    raise DatasetError(
                        f"{annotation.name}: line {line_no}: more cells than "
                        "the header — refusing to guess column alignment"
                    )
                row: dict[str, object] = dict(raw)
                join_value = str(row.get(join_column) or "").strip()
                if not join_value:
                    raise DatasetError(
                        f"{annotation.name}: line {line_no}: empty "
                        f"{join_column!r} value — refusing to invent an id"
                    )
                if not any(
                    str(row.get(key) or "").strip()
                    for key in ("id", "image_id", "img_id")
                ):
                    row["id"] = join_value
                for column in label_columns:
                    token = str(row.get(column) or "").strip()
                    if not token:
                        continue
                    mapped = audit.LABEL_TOKENS.get(token.lower())
                    if mapped is None:
                        raise DatasetError(
                            f"{annotation.name}: line {line_no}: undocumented "
                            f"{column!r} token {token!r} — refusing to guess"
                        )
                    row[column] = mapped
                rows.append(row)

        fd, temp_path = tempfile.mkstemp(prefix="m1-adapter-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(rows, handle, ensure_ascii=True)
            records = annotations.load_images(temp_path, allow_val=allow_val)
        finally:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:  # pragma: no cover - defensive
                pass
        # Provenance names the real dataset file, not the bridge's temp doc.
        return [replace(r, source_file=str(annotation)) for r in records]

    def load_canonical_records(
        self, root: Path, *, allow_val: bool = True
    ) -> list[CanonicalRecord]:
        """WP2 canonical view of :meth:`load_records` — same rows, spec vocabulary.

        Additive convenience on the concrete adapter (the protocol is
        unchanged): each legacy record is bridged by
        :func:`canonical_record_from_image_record`.
        """
        return [
            canonical_record_from_image_record(record, spec=self.spec)
            for record in self.load_records(root, allow_val=allow_val)
        ]

    def image_provider(self) -> ImageProvider:
        """WP4 provider view of this adapter: NPZ member ``slo_fundus``, spec-driven.

        Additive concrete method (protocol unchanged). The injected reader
        is the same one :meth:`read_image` uses; with none wired, the
        provider's ``load`` refuses naming the injection, exactly as
        ``read_image`` does.
        """
        return NpzMemberImageProvider(self.spec, self._read_image)

    # -------------------------------------------------- injected decodes
    def read_image(self, path: Path) -> object:
        if self._read_image is None:
            raise DatasetError(
                "FairVLMedAdapter: no image reader injected — wire "
                "app.npz_image.read_image_member at construction "
                "(D21: m1 never imports app)"
            )
        target = Path(path)
        if not target.is_file():
            raise DatasetError(f"image record {target} does not exist")
        return self._read_image(target, self.spec.image.member)

    def read_metadata(self, path: Path) -> object:
        if self._decode_metadata is None:
            raise DatasetError(
                "FairVLMedAdapter: no metadata decoder injected — wire "
                "app.explorer.decode_record_metadata at construction "
                "(D21: m1 never imports app)"
            )
        target = Path(path)
        if not target.is_file():
            raise DatasetError(f"record {target} does not exist")
        return self._decode_metadata(target)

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
        """Read the recorded label from a record's NPZ container.

        FairVLMed convention (documented in the spec's ``sources``): the
        label name equals its NPZ member name (``glaucoma``). A missing
        member means "not labelled in this release" → ``None``; a code
        without a verified table keeps ``meaning=None`` — never guessed.
        """
        from m1.data import npz as npz_mod  # lazy: keeps import graph flat

        spec_label = self._label_spec(label)
        target = Path(path)
        structure = npz_mod.read_npz(target)          # raises NpzError on bad ZIP
        member = spec_label.name
        # Container members carry the ``.npy`` suffix (read_npz names); the
        # spec's label name does not — resolve whichever form is present.
        container_name = (
            member if member in structure.names else f"{member}.npy"
        )
        if container_name not in structure.names:
            return None                               # not labelled in this release
        values = npz_mod.read_small_array(target, container_name)
        if len(values) != 1:
            raise DatasetError(
                f"{target.name}:{member} holds {len(values)} values; a "
                "record label must be a scalar"
            )
        code = values[0]
        return LabelValue(
            name=spec_label.name,
            code=code,
            meaning=spec_label.codebook.get(code),
            source=f"npz:{member}",
        )

    def read_sidecar_labels(
        self, path: Path, *, label: str | None = None
    ) -> dict[str, LabelValue]:
        """Read a ``{filename: code}`` JSON sidecar (e.g. ``test_labels.json``)."""
        spec_label = self._label_spec(label)
        target = Path(path)
        if not target.is_file():
            raise DatasetError(f"label sidecar {target} does not exist")
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DatasetError(
                f"{target.name}: unreadable label sidecar ({exc})"
            ) from None
        if not isinstance(data, dict) or not data:
            raise DatasetError(
                f"{target.name}: label sidecar must be a non-empty object"
            )
        out: dict[str, LabelValue] = {}
        for key, value in data.items():
            if not isinstance(key, str):
                raise DatasetError(f"{target.name}: non-string key {key!r}")
            if isinstance(value, bool) or not isinstance(value, int):
                raise DatasetError(
                    f"{target.name}: label for {key!r} must be an integer "
                    f"code, got {value!r}"
                )
            out[key] = LabelValue(
                name=spec_label.name,
                code=value,
                meaning=spec_label.codebook.get(value),
                source=f"sidecar:{target.name}",
            )
        return out
