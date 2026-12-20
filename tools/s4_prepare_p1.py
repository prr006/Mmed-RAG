#!/usr/bin/env python3
"""Prepare a validated P1 frozen-alignment bundle — preparation only (S4.1 input side).

P1 as approved (``docs/S4_RETRIEVAL_PLAN.md`` §5.2) is **image→report retrieval**: the 7,000
training image embeddings are the queries, the 7,000 training text embeddings of
``gpt4_summary`` are the corpus, relevance is paired-only and joined strictly by ``filename``,
scoring is cosine with score-desc/id-asc, and the stored depth is ``RETR_KMAX = 10``. Nothing
is fitted, so nothing is held out; this is a frozen pretrained-alignment diagnostic, not
cross-validation and not a generalization estimate. Validation and test rows are never
selected.

This tool ranks nothing. It validates the artefacts, reconciles the annotations by filename,
builds the two disjoint id namespaces, constructs the ``RankingPlan`` and writes the plan, the
pairs and a preparation report. Ranking is a separate, authorised run.

Namespaces (disjoint by construction)
    query id  = the P1 image's row index in ``embeddings.npy`` (``0 … image_count-1``);
    corpus id = ``image_count + text row`` — shifted above the image rows so an id is never
                ambiguous between the two artefacts;
    a pair    = ``query_id`` (image) → ``corpus_id`` (its paired text document).

Text row order (resolved, not assumed)
    ``tools/s4_extract_text.py`` writes one row per training annotation row, in CSV file order
    (:func:`read_train_texts`: ``csv.DictReader`` iteration, training rows only, no sort). The
    annotation CSV is therefore the authoritative text-row map, and the adapter treats it as
    such. It is trusted only when three things hold: the schema id names the extractor,
    ``payload.file_sha256`` binds the payload to the manifest, and ``provenance.code_sha`` is
    *verified* — that value is ``git rev-parse HEAD`` at extraction time, not a content digest,
    so the adapter proves the commit exists, is an ancestor of ``HEAD``, and that
    ``EXTRACTOR_FILES`` are byte-identical between that commit and ``HEAD``
    (:func:`verify_extraction_provenance`). A missing or unverifiable identity is refused;
    there is no acceptance flag. Image rows are reconciled by filename, so a ``records.json``
    in another order changes nothing; the difference is detected and explained in the report
    rather than tolerated or turned into an error.

Schema sources (no invented aliases)
    text manifest  — :func:`m1.embedding.text_extract.build_manifest`, schema
                     ``m1.s4.text_emb/1``: ``payload{path, file_sha256, shape, dtype, count}``,
                     ``model{identifier, checkpoint_sha256, tokenizer_context_length,
                     expected_context_length}``, ``tokens{n, n_truncated, max_tokens,
                     histogram}``, ``provenance{code_sha, wall_clock_s}``;
    image manifest — three shapes are recognised, none schema-tagged in the frozen artefact:
                     the ``payload``+``model`` blocks (``build_manifest`` /
                     ``tools/s4_benchmark.py``), the ``image_emb``+``checkpoint`` blocks
                     (:meth:`m1.embedding.bundle.Bundle.provenance`), and the **extraction log**
                     actually shipped (``config{model, checkpoint_sha256, precision,
                     embedding_dimension, total_images, splits}`` + ``records_sha256`` +
                     ``processed_count`` + ``status``). The log declares no payload digest, so
                     ``embeddings.npy`` is hashed independently and must equal the §8.2 approved
                     digest, and every log claim is checked against the payload, the records and
                     the alignment (:func:`validate_extraction_log`);
    token sidecar  — key names follow :func:`m1.embedding.text_extract.token_stats` plus the
                     manifests' ``file_sha256`` convention; no producer exists, so the schema
                     is reported as adapter-defined.

Approved digests (§8.2) are enforced in production: image payload, records file, checkpoint.
The plan records no approved digest for the text payload, so that one is validated against its
own manifest and the gap is reported.

Fail-closed by construction: every refusal raises :class:`PrepareError` (or the underlying
``M1Error``), the CLI turns it into exit code 2, and nothing is written unless every check
passed. All seven inputs are re-hashed after preparation and must be unchanged.

Usage
-----
    python tools/s4_prepare_p1.py \\
        --images D:/data/FairVLMed/derived/RN50_CC12M_FP32/embeddings.npy \\
        --records D:/data/FairVLMed/derived/RN50_CC12M_FP32/records.json \\
        --image-manifest D:/data/FairVLMed/derived/RN50_CC12M_FP32/manifest.json \\
        --annotations D:/data/FairVLMed/annotations/data_summary.csv \\
        --text-embeddings D:/Projects/MMed-RAG/runs/emb/p1_text/<stamp>/text_embeddings.npy \\
        --text-manifest D:/Projects/MMed-RAG/runs/emb/p1_text/<stamp>/manifest.json \\
        --token-stats D:/Projects/MMed-RAG/runs/emb/p1_text/<stamp>/token_stats.correction.json \\
        --checkpoint-sha256 3c35fde8157cb414d4c6d04be39c69d16077b4ba8c604d1549f1f7511df16972 \\
        --out runs/prepare/p1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m1 import config  # noqa: E402
from m1.data.schema import M1Error  # noqa: E402
from m1.embedding.alignment import (  # noqa: E402
    Alignment,
    Records,
    build_alignment,
    forbidden_and_present,
    parse_records,
)
from m1.embedding.artifacts import (  # noqa: E402
    ArtifactInfo,
    ArtifactSpec,
    inspect,
    sha256_file,
)
from m1.embedding.text_extract import TEXT_SCHEMA as TEXT_MANIFEST_SCHEMA  # noqa: E402
from m1.eval.retrieval import Pair  # noqa: E402
from m1.experiment.s4_driver import config_digest  # noqa: E402
from m1.retrieval.rank_run import K_STORE, RankingPlan, plan_fingerprint  # noqa: E402

PREPARE_SCHEMA = "m1.s4.p1_prepare/1"
PLAN_SCHEMA = "m1.s4.p1_plan/1"

#: Approved digests, ``docs/S4_RETRIEVAL_PLAN.md`` §8.2 (verified image payload block).
APPROVED_IMAGE_PAYLOAD_SHA256 = (
    "F0BC7F10427EF73B6FCDB30E7A5594A7D3ADA46E3712781829C585F2407E4C0D"
)
APPROVED_RECORDS_SHA256 = "84be486b2b919331e10b5578f84b7fe17e1e76955c74d56e694f62a7ff6f2b12"
APPROVED_CHECKPOINT_SHA256 = (
    "3c35fde8157cb414d4c6d04be39c69d16077b4ba8c604d1549f1f7511df16972"
)

#: Payload block names, each traced to a producer: ``payload`` —
#: :func:`m1.embedding.text_extract.build_manifest` and ``tools/s4_benchmark.py``;
#: ``image_emb`` / ``text_emb`` — :meth:`m1.embedding.bundle.Bundle.provenance`.
PAYLOAD_BLOCKS = {"image": ("payload", "image_emb"), "text": ("payload", "text_emb")}
#: Checkpoint block names: ``model`` — ``build_manifest``; ``checkpoint`` — ``Bundle.provenance``.
CHECKPOINT_BLOCKS = ("model", "checkpoint")
#: Payload digests: ``file_sha256`` — ``build_manifest`` and ``Bundle.provenance``;
#: ``sha256`` — ``tools/s4_benchmark``'s payload block.
PAYLOAD_DIGEST_KEYS = ("file_sha256", "sha256")
#: Checkpoint digests: ``checkpoint_sha256`` — ``build_manifest``; ``sha256`` — ``Bundle.provenance``.
CHECKPOINT_DIGEST_KEYS = ("checkpoint_sha256", "sha256")

#: Reserved canonical name for a digest over the embedded text order. The current extractor
#: does not write it; when a manifest does carry it, it is verified.
TEXT_ORDER_DIGEST_KEY = "texts_sha256"

#: The image-side extraction log records the encoder it ran; P1 is pinned to this pair.
EXPECTED_IMAGE_MODEL = "RN50"
EXPECTED_IMAGE_PRECISION = "FP32"

#: The files whose content defines the extraction: the order of the text rows and the encode
#: call that produced them. ``provenance.code_sha`` must leave these unchanged since the commit
#: it names, or it describes code that no longer exists in this tree.
EXTRACTOR_FILES = ("tools/s4_extract_text.py", "m1/embedding/text_extract.py")

#: Why the annotation CSV order is authoritative for text rows, and the extractor that made it so.
TEXT_ORDER_AUTHORITY = (
    "tools/s4_extract_text.py::read_train_texts — one text row per training annotation row, "
    "in CSV file order"
)

#: The §7 planned location of the text payload; noted when the run lives elsewhere.
PLANNED_TEXT_PATH = "derived/RN50_CC12M_FP32/text_embeddings.npy"


class PrepareError(M1Error):
    """The P1 bundle cannot be prepared as asked. Always a refusal, never a warning."""


# --------------------------------------------------------------------------- #
# Manifest access — fail closed, never guess
# --------------------------------------------------------------------------- #
def _load_json(path: str | Path, role: str) -> object:
    target = Path(path)
    if not target.is_file():
        raise PrepareError(f"{role} not found: {target}")
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PrepareError(f"{role} is not valid JSON ({target}): {exc}") from None


def _block(manifest: Mapping[str, object], key: str, role: str) -> Mapping[str, object]:
    value = manifest.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise PrepareError(f"{role} field {key!r} is not an object")
    return value


def _first_block(
    manifest: Mapping[str, object], keys: Sequence[str], *, role: str, what: str
) -> tuple[str, Mapping[str, object]]:
    for key in keys:
        block = _block(manifest, key, role)
        if block:
            return key, block
    raise PrepareError(
        f"{role} manifest has no {what} block; this adapter reads {list(keys)} "
        "(the structures this codebase writes) and refuses to guess"
    )


def _need(block: Mapping[str, object], keys: Sequence[str], *, role: str, what: str) -> object:
    for key in keys:
        value = block.get(key)
        if value not in (None, ""):
            return value
    raise PrepareError(
        f"{role} manifest carries no {what}; accepted keys are {list(keys)} "
        "(see the module docstring for the producer behind each) — refusing to guess"
    )


def _require_int(block: Mapping[str, object], key: str, *, role: str, where: str) -> int:
    value = block.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise PrepareError(f"{role} manifest {where}{key!r} is missing or not an integer")
    return value


def _require_str(block: Mapping[str, object], key: str, *, role: str, where: str) -> str:
    value = block.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PrepareError(f"{role} manifest {where}{key!r} is missing or not a non-empty string")
    return value


@dataclass(frozen=True, slots=True)
class ExtractionLog:
    """The image extraction log's own record of what it did — the production manifest shape.

    Recognised by structure, not by a schema id: the frozen image manifest carries no ``schema``
    field and no payload digest block at all, so its payload is bound by the approved §8.2
    digest instead (see :func:`prepare_p1`).
    """

    model: str
    precision: str
    embedding_dimension: int
    total_images: int
    splits: Mapping[str, int]
    checkpoint_sha256: str
    records_sha256: str
    processed_count: int
    status: str

    def report(self) -> dict:
        return {
            "model": self.model,
            "precision": self.precision,
            "embedding_dimension": self.embedding_dimension,
            "total_images": self.total_images,
            "splits": dict(self.splits),
            "checkpoint_sha256": self.checkpoint_sha256,
            "records_sha256": self.records_sha256,
            "processed_count": self.processed_count,
            "status": self.status,
        }


def _looks_like_extraction_log(document: Mapping[str, object]) -> bool:
    """The image extraction log: a ``config`` block plus its completion record."""
    if not isinstance(document.get("config"), Mapping):
        return False
    return any(key in document for key in ("records_sha256", "processed_count", "status"))


def parse_extraction_log(document: Mapping[str, object], role: str) -> ExtractionLog:
    """Parse the image extraction log, refusing anything missing or mistyped."""
    config = _block(document, "config", role)
    if not config:
        raise PrepareError(f"{role} manifest has no 'config' block to describe its extraction")
    splits_raw = config.get("splits")
    if not isinstance(splits_raw, Mapping) or not splits_raw:
        raise PrepareError(f"{role} manifest config field 'splits' is missing or not an object")
    splits: dict[str, int] = {}
    for key, value in splits_raw.items():
        if not isinstance(key, str):
            raise PrepareError(f"{role} manifest config.splits has a non-string key")
        if isinstance(value, bool) or not isinstance(value, int):
            raise PrepareError(
                f"{role} manifest config.splits[{key!r}] is not an integer"
            )
        splits[key] = value
    return ExtractionLog(
        model=_require_str(config, "model", role=role, where="config."),
        precision=_require_str(config, "precision", role=role, where="config."),
        embedding_dimension=_require_int(config, "embedding_dimension", role=role, where="config."),
        total_images=_require_int(config, "total_images", role=role, where="config."),
        splits=splits,
        checkpoint_sha256=_require_str(config, "checkpoint_sha256", role=role, where="config."),
        records_sha256=_require_str(document, "records_sha256", role=role, where=""),
        processed_count=_require_int(document, "processed_count", role=role, where=""),
        status=_require_str(document, "status", role=role, where=""),
    )


@dataclass(frozen=True, slots=True)
class ManifestFacts:
    """The parts of an artefact manifest this preparation depends on."""

    doc: Mapping[str, object]
    style: str
    payload_block: str
    payload: Mapping[str, object]
    payload_sha256: str | None
    checkpoint_block: str
    checkpoint_sha256: str
    identifier: str | None
    schema: str | None
    code_sha: str | None
    extraction_log: ExtractionLog | None = None


def read_manifest(
    path: str | Path,
    role: str,
    *,
    expected_schema: str | None = None,
    require_code_sha: bool = False,
    require_identifier: bool = False,
) -> ManifestFacts:
    """Read one artefact manifest, refusing anything this codebase does not produce.

    ``expected_schema`` — when given, the manifest must declare exactly that schema id.
    ``require_code_sha`` — when true, ``provenance.code_sha`` must be present (the extractor
    records it; without it the row order it wrote cannot be attributed).
    """
    document = _load_json(path, role)
    if not isinstance(document, Mapping):
        raise PrepareError(f"{role} must be a JSON object")
    schema = document.get("schema")
    if expected_schema is not None:
        if not isinstance(schema, str) or not schema:
            raise PrepareError(
                f"{role} carries no schema id; expected {expected_schema!r} from its producer — "
                "without it the payload's provenance is ambiguous"
            )
        if schema != expected_schema:
            raise PrepareError(
                f"{role} schema {schema!r} != {expected_schema!r}; this adapter reads only the "
                "schema its own producer writes"
            )
    elif not isinstance(schema, str) or not schema:
        schema = None

    payload_key: str | None = None
    payload: Mapping[str, object] = {}
    try:
        payload_key, payload = _first_block(
            document, PAYLOAD_BLOCKS[role], role=role, what="payload"
        )
    except PrepareError as exc:
        if role != "image" or not _looks_like_extraction_log(document):
            if role == "image":
                raise PrepareError(
                    f"{exc}; it is also not the extraction-log shape the frozen manifest uses "
                    "(config + records_sha256 + processed_count + status)"
                ) from None
            raise
    if payload_key is None:
        # The frozen image manifest: an extraction log, no payload digest block at all.
        log = parse_extraction_log(document, role)
        return ManifestFacts(
            doc=document,
            style="extraction_log",
            payload_block="",
            payload={},
            payload_sha256=None,
            checkpoint_block="config",
            checkpoint_sha256=log.checkpoint_sha256,
            identifier=log.model,
            schema=schema if isinstance(schema, str) else None,
            code_sha=None,
            extraction_log=log,
        )
    checkpoint_key, checkpoint = _first_block(
        document, CHECKPOINT_BLOCKS, role=role, what="checkpoint"
    )
    identifier = checkpoint.get("identifier")
    if require_identifier and not (isinstance(identifier, str) and identifier):
        raise PrepareError(f"{role} manifest carries no checkpoint identifier")

    code_sha = _block(document, "provenance", role).get("code_sha")
    if require_code_sha and not (isinstance(code_sha, str) and code_sha.strip()):
        raise PrepareError(
            f"{role} records no provenance.code_sha; the text-row order it wrote is defined by "
            "the extractor, so an unattributed manifest cannot be trusted to define it"
        )

    # A manifest may also carry the extraction log beside a payload block: validate it too.
    log = (
        parse_extraction_log(document, role)
        if role == "image" and _looks_like_extraction_log(document)
        else None
    )
    return ManifestFacts(
        doc=document,
        style="payload_block",
        payload_block=payload_key,
        payload=payload,
        payload_sha256=str(_need(payload, PAYLOAD_DIGEST_KEYS, role=role, what="payload digest")),
        checkpoint_block=checkpoint_key,
        checkpoint_sha256=str(
            _need(checkpoint, CHECKPOINT_DIGEST_KEYS, role=role, what="checkpoint digest")
        ),
        identifier=identifier if isinstance(identifier, str) else None,
        schema=schema if isinstance(schema, str) else None,
        code_sha=code_sha if isinstance(code_sha, str) else None,
        extraction_log=log,
    )


def _check_declared_payload(block: Mapping[str, object], info: ArtifactInfo, *, role: str) -> None:
    """A manifest that declares a fact about the payload must not disagree with it."""
    declared = block.get("shape")
    if isinstance(declared, (list, tuple)) and len(declared) == 2:
        try:
            shape = (int(declared[0]), int(declared[1]))
        except (TypeError, ValueError):
            raise PrepareError(f"{role} manifest declares a non-numeric shape {declared!r}") from None
        if shape != tuple(info.shape):
            raise PrepareError(
                f"{role} manifest declares shape {shape} but the payload is {tuple(info.shape)}"
            )
    declared_count = block.get("count")
    if isinstance(declared_count, int) and declared_count != info.shape[0]:
        raise PrepareError(
            f"{role} manifest declares {declared_count} rows but the payload has {info.shape[0]}"
        )
    declared_dtype = block.get("dtype")
    if isinstance(declared_dtype, str) and declared_dtype != info.dtype:
        raise PrepareError(
            f"{role} manifest declares dtype {declared_dtype!r} but the payload is {info.dtype!r}"
        )
    # Bundle.provenance records both; a manifest that declares them must not lie
    declared_array = block.get("array_sha256")
    if isinstance(declared_array, str) and declared_array.lower() != info.array_sha256.lower():
        raise PrepareError(
            f"{role} manifest array_sha256 {declared_array[:12]}… != the payload's "
            f"{info.array_sha256[:12]}… (§8.3: over the raw C-order buffer)"
        )
    declared_bytes = block.get("nbytes")
    if isinstance(declared_bytes, int) and declared_bytes != info.nbytes:
        raise PrepareError(
            f"{role} manifest declares {declared_bytes} data bytes but the payload has {info.nbytes}"
        )


def _check_payload_path(
    block: Mapping[str, object], actual: Path, *, role: str, notes: list[str]
) -> None:
    """The manifest's ``payload.path`` must at least name the file being validated."""
    declared = block.get("path")
    if not isinstance(declared, str) or not declared:
        return
    if Path(declared).name != actual.name:
        raise PrepareError(
            f"{role} manifest points at {declared!r} but the payload being validated is "
            f"{actual.name!r} — a manifest from a different run"
        )
    if Path(declared).parent != actual.parent:
        notes.append(
            f"{role} payload is recorded at {declared!r} but read from {str(actual)!r}; the name "
            "matches, the directory does not"
        )
    if role == "text" and not declared.replace("\\", "/").endswith(PLANNED_TEXT_PATH):
        notes.append(
            f"text payload location differs from plan §7 ({PLANNED_TEXT_PATH}): {declared!r}"
        )


def validate_extraction_log(
    log: ExtractionLog,
    *,
    image_info: ArtifactInfo,
    counts: Mapping[str, int],
    image_count: int,
    records_digest: str,
) -> None:
    """Every claim the image extraction log makes must hold against the artefacts on disk."""
    if log.model.strip().upper() != EXPECTED_IMAGE_MODEL:
        raise PrepareError(
            f"image manifest config.model {log.model!r} != {EXPECTED_IMAGE_MODEL!r} — P1 is "
            "pinned to the approved encoder pair"
        )
    if log.precision.strip().upper() != EXPECTED_IMAGE_PRECISION:
        raise PrepareError(
            f"image manifest config.precision {log.precision!r} != {EXPECTED_IMAGE_PRECISION!r} "
            "— mixed precision is refused (K16)"
        )
    if log.embedding_dimension != config.EMBED_DIM:
        raise PrepareError(
            f"image manifest config.embedding_dimension {log.embedding_dimension} != "
            f"{config.EMBED_DIM} (K16)"
        )
    if log.total_images != image_count or log.total_images != image_info.count:
        raise PrepareError(
            f"image manifest config.total_images {log.total_images} != {image_count} expected / "
            f"{image_info.count} rows in the payload"
        )
    normalized: dict[str, int] = {}
    for key, value in log.splits.items():
        try:
            normalized[config.resolve_split(key)] = value
        except config.ConfigError:
            raise PrepareError(
                f"image manifest config.splits names unknown split {key!r}"
            ) from None
    expected_splits = {split: count for split, count in counts.items()}
    if dict(normalized) != expected_splits:
        raise PrepareError(
            f"image manifest config.splits {dict(normalized)} != the records' {expected_splits}"
        )
    if log.records_sha256.lower() != records_digest.lower():
        raise PrepareError(
            f"image manifest records_sha256 {log.records_sha256[:12]}… != the records file's "
            f"{records_digest[:12]}… — the log describes a different records file"
        )
    if log.processed_count != log.total_images or log.processed_count != image_info.count:
        raise PrepareError(
            f"image manifest processed_count {log.processed_count} != total_images "
            f"{log.total_images} / {image_info.count} payload rows"
        )
    if log.status.strip().upper() != "COMPLETE":
        raise PrepareError(
            f"image manifest status {log.status!r} != 'COMPLETE' — an unfinished extraction "
            "cannot be prepared"
        )


# --------------------------------------------------------------------------- #
# Extraction provenance — what `provenance.code_sha` can and cannot prove
# --------------------------------------------------------------------------- #
def _git(*args: str) -> str | None:
    """Run git in this repository; ``None`` when git is missing or the command fails."""
    try:
        completed = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


@dataclass(frozen=True, slots=True)
class ExtractionProvenance:
    """What the recorded extraction code identity was verified to be."""

    recorded: str
    head: str
    changed_files: tuple[str, ...]

    def report(self) -> dict:
        return {
            "recorded": self.recorded,
            "head": self.head,
            "extractor_files": list(EXTRACTOR_FILES),
            "extractor_files_unchanged": not self.changed_files,
            "changed_files": list(self.changed_files),
            "method": (
                "commit exists, is an ancestor of HEAD, and EXTRACTOR_FILES are byte-identical "
                "between that commit and HEAD"
            ),
            "config_facts": (
                "dtype, context length and dimension are pinned by the manifest fields and by "
                "K16, not by the file list"
            ),
        }


def verify_extraction_provenance(recorded: str) -> ExtractionProvenance:
    """Prove that ``provenance.code_sha`` names code identical to this tree's extractor.

    ``code_sha()`` in ``tools/s4_extract_text.py`` is ``git rev-parse HEAD`` — a commit id, or
    the literal ``"unknown"`` when git is unavailable — **not** a digest of the extraction code.
    A manifest therefore proves nothing by carrying the field: this function establishes that
    the commit exists, is an ancestor of ``HEAD``, and that ``EXTRACTOR_FILES`` are unchanged
    between that commit and ``HEAD``. Any other outcome is a refusal.
    """
    value = (recorded or "").strip()
    if len(value) != 40 or any(ch not in "0123456789abcdefABCDEF" for ch in value):
        raise PrepareError(
            f"provenance.code_sha={recorded!r} is not a full commit id; tools/s4_extract_text.py"
            "::code_sha returns `git rev-parse HEAD` (or 'unknown' when git is unavailable), so "
            "anything else proves nothing about the code that produced the payload"
        )
    head = _git("rev-parse", "HEAD")
    if head is None:
        raise PrepareError(
            "cannot verify provenance.code_sha: git is unavailable here, so the recorded commit "
            "cannot be shown to describe this tree's extractor"
        )
    if _git("cat-file", "-e", f"{value}^{{commit}}") is None:
        raise PrepareError(
            f"provenance.code_sha={value[:12]}… is not a commit in this repository; the "
            "extraction's code identity cannot be established"
        )
    if _git("merge-base", "--is-ancestor", value, "HEAD") is None:
        raise PrepareError(
            f"provenance.code_sha={value[:12]}… is not an ancestor of HEAD ({head[:12]}…); the "
            "extraction did not run on this history"
        )
    changed = _git("diff", "--name-only", value, "HEAD", "--", *EXTRACTOR_FILES)
    if changed is None:
        raise PrepareError(
            f"cannot compare the extractor between {value[:12]}… and HEAD ({head[:12]}…)"
        )
    changed_files = tuple(line.strip() for line in changed.splitlines() if line.strip())
    if changed_files:
        raise PrepareError(
            f"the extraction code has changed since {value[:12]}… ({', '.join(changed_files)}); "
            "the recorded code identity no longer describes the extractor in this tree, so the "
            "text-row order cannot be attributed to it — re-extract under the current code, or "
            "check out the recorded commit and prepare from there"
        )
    return ExtractionProvenance(recorded=value, head=head, changed_files=changed_files)


# --------------------------------------------------------------------------- #
# Annotations, records and the text-row order
# --------------------------------------------------------------------------- #
def read_annotation_rows(
    path: str | Path, *, filename_key: str = "filename", use_key: str = "use"
) -> list[dict]:
    """Read the annotation CSV in file order, with ``filename`` and ``use`` normalised.

    Order is the whole point: the extraction embedded one text per training row *in this
    order*, so the reader must not sort, deduplicate or filter. Structural problems are left
    to :func:`build_alignment`, which owns those refusals.
    """
    target = Path(path)
    if not target.is_file():
        raise PrepareError(f"annotations not found: {target}")
    rows: list[dict] = []
    with target.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise PrepareError("annotations CSV has no header")
        missing = [key for key in (filename_key, use_key) if key not in reader.fieldnames]
        if missing:
            raise PrepareError(
                f"annotations CSV is missing column(s) {missing}; header is {reader.fieldnames}"
            )
        for record in reader:
            filename = (record.get(filename_key) or "").strip()
            use = (record.get(use_key) or "").strip()
            if not filename and not use:
                continue  # a blank trailing line, not a record
            rows.append({"filename": filename, "use": use})
    if not rows:
        raise PrepareError("annotations CSV contains no data rows")
    return rows


def read_records_json(path: str | Path) -> list[dict]:
    """Read ``records.json`` — the embedding row order, as a list of mappings."""
    payload = _load_json(path, "records file")
    if not isinstance(payload, list):
        raise PrepareError("records file must be a JSON list of {filename, split} objects")
    rows: list[dict] = []
    for position, entry in enumerate(payload):
        if not isinstance(entry, Mapping):
            raise PrepareError(f"records entry {position} is not an object")
        rows.append(dict(entry))
    if not rows:
        raise PrepareError("records file is empty")
    return rows


def text_order_digest(filenames: Sequence[str]) -> str:
    """Canonical digest of the training-text order.

    Defined as SHA-256 over ``{"n": N, "order": [filename, ...]}`` serialised with
    ``sort_keys=True`` and ``separators=(",", ":")``, so an operator can recompute it
    independently of this tool.
    """
    payload = {"n": len(filenames), "order": list(filenames)}
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def training_order(
    csv_rows: Sequence[Mapping[str, object]], *, use_key: str = "use"
) -> tuple[str, ...]:
    """Training filenames in annotation order — the order the text rows were encoded in."""
    order: list[str] = []
    for row in csv_rows:
        use = row.get(use_key)
        filename = row.get("filename")
        if not isinstance(filename, str) or not isinstance(use, str):
            continue
        try:
            split = config.resolve_split(use)
        except config.ConfigError:
            continue  # an unknown use is build_alignment's refusal to make, not ours
        if split == config.TRAIN:
            order.append(filename)
    return tuple(order)


# --------------------------------------------------------------------------- #
# Expectations and result
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class P1Expectations:
    """What this preparation insists the artefacts are — production values by default."""

    text_count: int = config.TEXT_COUNT
    image_count: int = 10_000
    dim: int = config.EMBED_DIM
    check_values: bool = True
    check_approved_digests: bool = True
    #: Test-only: expected image payload digest for manifests that declare none (the frozen
    #: extraction log carries no payload digest). Production resolves it to the §8.2 constant.
    image_payload_sha256: str | None = None
    #: Test-only hook: force the corpus namespace base so an overlap can be demonstrated.
    corpus_id_base: int | None = None

    def is_production(self) -> bool:
        return (
            self.text_count == config.TEXT_COUNT
            and self.image_count == 10_000
            and self.dim == config.EMBED_DIM
            and self.corpus_id_base is None
        )

    @classmethod
    def synthetic(
        cls, *, text_count: int, image_count: int, **overrides: object
    ) -> "P1Expectations":
        """Expectations for a toy artefact pair (tests only; never reachable from the CLI)."""
        kwargs: dict[str, object] = {
            "text_count": text_count,
            "image_count": image_count,
            "dim": config.EMBED_DIM,
            "check_approved_digests": False,
        }
        kwargs.update(overrides)
        return cls(**kwargs)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class P1Preparation:
    """A validated P1 preparation: artefacts, alignment, namespaces, plan and evidence."""

    image: ArtifactInfo
    text: ArtifactInfo
    records: Records
    alignment: Alignment
    query_ids: tuple[int, ...]
    corpus_ids: tuple[int, ...]
    pairs: tuple[Pair, ...]
    plan: RankingPlan
    text_order: tuple[str, ...]
    text_order_digest: str
    text_order_pinned: bool
    extraction_provenance: "ExtractionProvenance"
    token_stats: Mapping[str, object]
    token_stats_digest: str
    checkpoint_identifier: str
    checkpoint_sha256: str
    expectations: P1Expectations
    deviations: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
    report: Mapping[str, object] = field(default_factory=dict)

    # ------------------------------------------------------------------ views
    @property
    def query_count(self) -> int:
        """Number of image queries (= the 7,000 training images)."""
        return len(self.query_ids)

    @property
    def corpus_count(self) -> int:
        """Number of text documents (= the 7,000 training reports)."""
        return len(self.corpus_ids)

    @property
    def corpus_id_base(self) -> int:
        """First corpus id; corpus ids are ``base + text row``."""
        override = self.expectations.corpus_id_base
        return self.expectations.image_count if override is None else int(override)

    def image_row_of(self, query_id: int) -> int:
        """Resolve an image query id to its row in ``embeddings.npy``."""
        if not 0 <= query_id < self.image.shape[0]:
            raise PrepareError(f"{query_id} is not an image row in 0..{self.image.shape[0] - 1}")
        return query_id

    def text_row_of(self, corpus_id: int) -> int:
        """Resolve a text corpus id to its row in ``text_embeddings.npy``."""
        row = corpus_id - self.corpus_id_base
        if not 0 <= row < self.text.shape[0]:
            raise PrepareError(
                f"{corpus_id} is not a text row (base {self.corpus_id_base}, "
                f"{self.text.shape[0]} rows)"
            )
        return row

    def query_filename(self, query_id: int) -> str:
        """The annotation filename of an image query — the join key for its document."""
        return self.records.entries[self.image_row_of(query_id)].filename

    def document_filename(self, corpus_id: int) -> str:
        """The annotation filename whose report is the text row behind a corpus id."""
        return self.text_order[self.text_row_of(corpus_id)]

    def pair_rows(self) -> list[dict]:
        """One row per query: image query id, its row, its paired text document and row."""
        rows = []
        for query_id, pair in zip(self.query_ids, self.pairs):
            corpus_id = int(pair.document)
            rows.append(
                {
                    "filename": self.query_filename(query_id),
                    "query_id": int(query_id),
                    "image_row": int(query_id),
                    "corpus_id": corpus_id,
                    "text_row": self.text_row_of(corpus_id),
                }
            )
        return rows


# --------------------------------------------------------------------------- #
# Preparation
# --------------------------------------------------------------------------- #
def prepare_p1(
    *,
    images: str | Path,
    records_path: str | Path,
    image_manifest: str | Path,
    annotations: str | Path,
    text_embeddings: str | Path,
    text_manifest: str | Path,
    token_stats: str | Path,
    checkpoint_sha256: str,
    checkpoint_identifier: str = "RN50-CC12M",
    expectations: P1Expectations | None = None,
) -> P1Preparation:
    """Validate every input and build the P1 plan. Raises on any deviation.

    Orientation is fixed and not a parameter: **images are the queries, texts are the corpus**
    (``docs/S4_RETRIEVAL_PLAN.md`` §5.2).
    """
    exp = expectations or P1Expectations()
    if not checkpoint_sha256:
        raise PrepareError("no approved checkpoint digest supplied — K15 requires one")

    paths = {
        "images": Path(images),
        "records": Path(records_path),
        "image_manifest": Path(image_manifest),
        "annotations": Path(annotations),
        "text_embeddings": Path(text_embeddings),
        "text_manifest": Path(text_manifest),
        "token_stats": Path(token_stats),
    }
    for role, path in paths.items():
        if not path.is_file():
            raise PrepareError(f"{role} not found: {path}")

    notes: list[str] = []  # unexplained-by-schema facts, reported not swallowed
    deviations: list[str] = []

    # ---- 1. manifests: what each payload claims to be
    image_facts = read_manifest(
        paths["image_manifest"], "image", require_identifier=True
    )
    text_facts = read_manifest(
        paths["text_manifest"],
        "text",
        expected_schema=TEXT_MANIFEST_SCHEMA,
        require_code_sha=True,
    )
    if image_facts.schema is None:
        recognised = (
            "the frozen extraction log (config + records_sha256 + processed_count + status), "
            "whose every stated fact is checked against the payload, the records and the "
            "alignment, with the payload bound by the §8.2 approved digest"
            if image_facts.style == "extraction_log"
            else f"the `{image_facts.payload_block}` + `{image_facts.checkpoint_block}` blocks "
            "this repository writes"
        )
        notes.append("image manifest declares no schema id; it was matched by shape: " + recognised)

    # ---- 2. the text tower must share the image encoder's 77-token window (§7.1)
    for source, holder in (
        ("model", _block(text_facts.doc, "model", "text manifest")),
        ("tokenizer", _block(text_facts.doc, "tokenizer", "text manifest")),
    ):
        for key in ("tokenizer_context_length", "context_length", "expected_context_length"):
            declared = holder.get(key)
            if isinstance(declared, int) and declared != config.TEXT_CONTEXT_LEN:
                raise PrepareError(
                    f"text manifest {source}.{key}={declared} but the image encoder's window is "
                    f"{config.TEXT_CONTEXT_LEN} (§7.1 aborts on mismatch)"
                )

    # ---- 3. checkpoint identity: one encoder pair, and the approved one
    if text_facts.checkpoint_sha256.lower() != image_facts.checkpoint_sha256.lower():
        raise PrepareError(
            "image and text manifests name different checkpoints "
            f"({image_facts.checkpoint_sha256[:12]}… vs {text_facts.checkpoint_sha256[:12]}…); "
            "the text tower must be the pair of the encoder that produced the image payload"
        )
    if image_facts.checkpoint_sha256.lower() != checkpoint_sha256.lower():
        raise PrepareError(
            f"manifest checkpoint {image_facts.checkpoint_sha256[:12]}… != approved "
            f"{checkpoint_sha256[:12]}… (K15: refusing the run)"
        )
    if exp.check_approved_digests and (
        image_facts.checkpoint_sha256.lower() != APPROVED_CHECKPOINT_SHA256.lower()
    ):
        raise PrepareError(
            f"manifest checkpoint {image_facts.checkpoint_sha256[:12]}… != the §8.2 approved "
            f"{APPROVED_CHECKPOINT_SHA256[:12]}…"
        )

    # ---- 4. artefacts: header, dtype, length, digest (K15/K16), and declared facts
    # The extraction-log manifest declares no payload digest, so the payload is bound by the
    # §8.2 approved digest, hashed independently here (never taken on trust from a manifest).
    image_digest = image_facts.payload_sha256
    if image_digest is None:
        image_digest = exp.image_payload_sha256 or (
            APPROVED_IMAGE_PAYLOAD_SHA256 if exp.check_approved_digests else None
        )
    if image_digest is None:
        raise PrepareError(
            "the image manifest declares no payload digest and none was supplied; an "
            "extraction-log manifest must be validated against a known digest"
        )
    text_digest = text_facts.payload_sha256
    if text_digest is None:
        raise PrepareError("text manifest declares no payload digest")
    image_info = inspect(
        ArtifactSpec(
            path=paths["images"],
            expected_shape=(exp.image_count, exp.dim),
            file_sha256=image_digest,
            role="image",
        ),
        check_values=exp.check_values,
    )
    text_info = inspect(
        ArtifactSpec(
            path=paths["text_embeddings"],
            expected_shape=(exp.text_count, exp.dim),
            file_sha256=text_digest,
            role="text",
        ),
        check_values=exp.check_values,
    )
    if image_facts.payload:
        _check_declared_payload(image_facts.payload, image_info, role="image")
        _check_payload_path(image_facts.payload, paths["images"], role="image", notes=notes)
    _check_declared_payload(text_facts.payload, text_info, role="text")
    _check_payload_path(text_facts.payload, paths["text_embeddings"], role="text", notes=notes)
    if exp.check_approved_digests and (
        image_info.file_sha256.lower() != APPROVED_IMAGE_PAYLOAD_SHA256.lower()
    ):
        raise PrepareError(
            f"image payload digest {image_info.file_sha256[:12]}… != the §8.2 verified "
            f"{APPROVED_IMAGE_PAYLOAD_SHA256[:12]}…"
        )

    # ---- 5. records and annotations, reconciled by filename only
    records = parse_records(read_records_json(paths["records"]))
    csv_rows = read_annotation_rows(paths["annotations"])
    alignment = build_alignment(csv_rows, records)
    if image_info.count != records.count:
        raise PrepareError(
            f"image payload has {image_info.count} rows but the records describe "
            f"{records.count} filenames"
        )
    if text_info.count != exp.text_count:
        raise PrepareError(f"text payload has {text_info.count} rows; P1 requires {exp.text_count}")
    records_digest = sha256_file(paths["records"])
    if image_facts.extraction_log is not None:
        validate_extraction_log(
            image_facts.extraction_log,
            image_info=image_info,
            counts=alignment.counts(),
            image_count=exp.image_count,
            records_digest=records_digest,
        )
    if exp.check_approved_digests and records_digest.lower() != APPROVED_RECORDS_SHA256.lower():
        raise PrepareError(
            f"records digest {records_digest[:12]}… != the §8.2 verified "
            f"{APPROVED_RECORDS_SHA256[:12]}…"
        )

    # ---- 6. text-row order: the CSV is authoritative, proven by the extraction manifest
    order = training_order(csv_rows)
    if len(order) != exp.text_count:
        raise PrepareError(
            f"annotations have {len(order)} training rows but the text payload has "
            f"{exp.text_count} rows — the extraction did not embed one text per training row"
        )
    digest = text_order_digest(order)
    pinned = _verify_reserved_order_digest(text_facts.doc, digest)
    provenance = verify_extraction_provenance(text_facts.code_sha or "")
    records_order = tuple(entry.filename for entry in records.of_split(config.TRAIN))
    records_agree = records_order == order
    if not records_agree:
        first = next(
            (index for index, (a, b) in enumerate(zip(records_order, order)) if a != b),
            min(len(records_order), len(order)),
        )
        notes.append(
            "records.json and the annotation CSV order the training rows differently "
            f"(first divergence at index {first}); the text rows follow the CSV because "
            f"{TEXT_ORDER_AUTHORITY}, and image rows are joined by filename, never by position"
        )
    for filename in order:
        if alignment.split_of(filename) != config.TRAIN:
            raise PrepareError(
                f"{filename!r} is in the training-text order but the alignment says "
                f"{alignment.split_of(filename)!r}"
            )

    # ---- 7. corrected token statistics (read-only; never rewrites the manifest)
    token_doc, token_digest = _validate_token_stats(
        paths["token_stats"],
        payload_sha256=text_info.file_sha256,
        expected_count=text_info.count,
        manifest_tokens=(
            _block(text_facts.doc, "tokens", "text manifest")
            or _block(text_facts.doc, "token_stats", "text manifest")
        ),
    )

    # ---- 8. namespaces in the approved orientation, then the plan
    base = exp.image_count if exp.corpus_id_base is None else int(exp.corpus_id_base)
    query_ids = tuple(records.row_of(filename) for filename in order)  # images
    corpus_ids = tuple(base + index for index in range(len(order)))  # texts
    if set(query_ids) & set(corpus_ids):
        raise PrepareError("image query ids and text corpus ids overlap")
    pairs = tuple(
        Pair(query=str(query_id), document=str(corpus_id))
        for query_id, corpus_id in zip(query_ids, corpus_ids)
    )
    plan = RankingPlan(
        track="P1",
        corpus_ids=corpus_ids,
        query_ids=query_ids,
        corpus_artifact_sha256=text_info.file_sha256,  # the corpus is the text payload
        corpus_fingerprint=plan_fingerprint(corpus_ids),
        query_fingerprint=plan_fingerprint(query_ids),
        config_digest=config_digest(),
        k_store=K_STORE,
        chunk_queries=config.CHUNK_ROWS,
    )

    forbidden = forbidden_and_present(records)
    if forbidden:
        deviations.append(
            "reserved split present in the records and excluded from P1: "
            + ", ".join(f"{split}={count}" for split, count in sorted(forbidden.items()))
        )

    # ---- 9. post-conditions: the inputs must be exactly as they were
    expected = {
        "images": image_info.file_sha256,
        "text_embeddings": text_info.file_sha256,
        "image_manifest": sha256_file(paths["image_manifest"]),
        "text_manifest": sha256_file(paths["text_manifest"]),
        "records": records_digest,
        "annotations": sha256_file(paths["annotations"]),
        "token_stats": token_digest,
    }
    after = {role: sha256_file(path) for role, path in paths.items()}
    for role, digest_after in after.items():
        if digest_after != expected[role]:
            raise PrepareError(f"{role} changed during preparation — an input was rewritten")

    unresolved = _unresolved_items(image_facts, records_agree, pinned)
    report = {
        "schema": PREPARE_SCHEMA,
        "track": "P1",
        "claim_scope": "frozen_alignment",
        "ranking_executed": False,
        "writes_to_inputs": False,
        "orientation": {
            "query": "image embeddings — rows of embeddings.npy (the 7,000 training images)",
            "corpus": "text embeddings — rows of text_embeddings.npy (the 7,000 gpt4_summary texts)",
            "spec": "docs/S4_RETRIEVAL_PLAN.md §5.2 (image→report retrieval)",
        },
        "inputs": _inputs_report(paths, image_info, text_info, records, csv_rows, records_digest,
                                 token_digest, after),
        "checkpoint": {
            "identifier": checkpoint_identifier,
            "sha256": checkpoint_sha256,
            "manifest_identifier": image_facts.identifier,
            "matches_approved_digest": True,
            "matches_plan_8_2": checkpoint_sha256.lower() == APPROVED_CHECKPOINT_SHA256.lower(),
        },
        "schemas": _schemas_report(image_facts, text_facts, exp),
        "counts": {
            "image_rows": image_info.count,
            "text_rows": text_info.count,
            "records": records.count,
            "annotation_rows": len(csv_rows),
            "split_counts": alignment.counts(),
            "forbidden_present": forbidden,
            "queries": len(query_ids),
            "corpus": len(corpus_ids),
        },
        "namespaces": {
            "query": "image record row index (row of embeddings.npy)",
            "corpus": f"image_count + text row index (row of text_embeddings.npy; base {base})",
            "corpus_id_base": base,
            "disjoint": not (set(query_ids) & set(corpus_ids)),
            "pairs": "image query id -> its paired text corpus id, joined by filename",
        },
        "text_order": {
            "source": "annotation CSV, training rows, file order",
            "authority": TEXT_ORDER_AUTHORITY,
            "digest": digest,
            "n": len(order),
            "extraction_code_sha": text_facts.code_sha,
            "code_sha_verified": True,
            "provenance": provenance.report(),
            "payload_binding": "manifest.payload.file_sha256 verified against the payload",
            "pinned_by_manifest": pinned,
            "records_order_agrees": records_agree,
        },
        "token_stats": {
            "path": str(paths["token_stats"]),
            "sha256": token_digest,
            "corrected": token_doc,
            "manifest_tokens": dict(_block(text_facts.doc, "tokens", "text manifest")),
        },
        "plan": {
            "digest": plan.digest,
            "track": plan.track,
            "k_store": plan.k_store,
            "chunk_queries": plan.chunk_queries,
            "metric": plan.metric,
            "tie_break": plan.tie_break,
            "corpus_fingerprint": plan.corpus_fingerprint,
            "query_fingerprint": plan.query_fingerprint,
            "config_digest": plan.config_digest,
            "corpus_artifact_sha256": plan.corpus_artifact_sha256,
        },
        "notes": notes,
        "deviations": deviations,
        "unresolved": list(unresolved),
        "expectations": {
            "production": exp.is_production(),
            "text_count": exp.text_count,
            "image_count": exp.image_count,
            "dim": exp.dim,
            "check_values": exp.check_values,
        },
    }
    return P1Preparation(
        image=image_info,
        text=text_info,
        records=records,
        alignment=alignment,
        query_ids=query_ids,
        corpus_ids=corpus_ids,
        pairs=pairs,
        plan=plan,
        text_order=order,
        text_order_digest=digest,
        text_order_pinned=pinned,
        extraction_provenance=provenance,
        token_stats=token_doc,
        token_stats_digest=token_digest,
        checkpoint_identifier=checkpoint_identifier,
        checkpoint_sha256=checkpoint_sha256,
        expectations=exp,
        deviations=tuple(deviations),
        unresolved=tuple(unresolved),
        report=report,
    )


# --------------------------------------------------------------------------- #
# Report pieces
# --------------------------------------------------------------------------- #
def _inputs_report(
    paths: Mapping[str, Path],
    image_info: ArtifactInfo,
    text_info: ArtifactInfo,
    records: Records,
    csv_rows: Sequence[Mapping[str, object]],
    records_digest: str,
    token_digest: str,
    after: Mapping[str, str],
) -> dict:
    def payload(info: ArtifactInfo) -> dict:
        return {
            "path": str(info.path),
            "sha256": info.file_sha256,
            "array_sha256": info.array_sha256,
            "shape": list(info.shape),
            "dtype": info.dtype,
            "nbytes": info.nbytes,
        }

    return {
        "images": payload(image_info),
        "text_embeddings": payload(text_info),
        "records": {"path": str(paths["records"]), "sha256": records_digest,
                    "count": records.count},
        "annotations": {"path": str(paths["annotations"]), "sha256": after["annotations"],
                        "rows": len(csv_rows)},
        "image_manifest": {"path": str(paths["image_manifest"]),
                           "sha256": after["image_manifest"]},
        "text_manifest": {"path": str(paths["text_manifest"]), "sha256": after["text_manifest"]},
        "token_stats": {"path": str(paths["token_stats"]), "sha256": token_digest},
    }


def _schemas_report(
    image_facts: ManifestFacts, text_facts: ManifestFacts, exp: P1Expectations
) -> dict:
    return {
        "text_manifest": {
            "schema": text_facts.schema,
            "expected": TEXT_MANIFEST_SCHEMA,
            "payload_block": text_facts.payload_block,
            "checkpoint_block": text_facts.checkpoint_block,
            "code_sha": text_facts.code_sha,
            "producer": "m1.embedding.text_extract.build_manifest",
        },
        "image_manifest": {
            "schema": image_facts.schema,
            "style": image_facts.style,
            "payload_block": image_facts.payload_block,
            "checkpoint_block": image_facts.checkpoint_block,
            "extraction_log": (
                image_facts.extraction_log.report()
                if image_facts.extraction_log is not None
                else None
            ),
            "producer": None,
            "verified": False,
        },
        "approved_digests_checked": exp.check_approved_digests,
        "approved_image_payload_sha256": APPROVED_IMAGE_PAYLOAD_SHA256,
        "approved_records_sha256": APPROVED_RECORDS_SHA256,
        "approved_checkpoint_sha256": APPROVED_CHECKPOINT_SHA256,
    }


def _unresolved_items(
    image_facts: ManifestFacts, records_agree: bool, pinned: bool
) -> list[str]:
    """Open schema questions, stated once each, so no gap hides behind a green run."""
    items: list[str] = []
    if image_facts.schema is None:
        items.append(
            "image manifest identity (shape: "
            f"{image_facts.style}): the frozen artefact declares no schema id, so its producer "
            "cannot be verified from the file — every fact it states is instead checked against "
            "the payload, the records and the alignment"
        )
    items.append(
        "text payload digest: the approved plan records none (§8.2 pins only the image payload, "
        "the records file and the checkpoint), so the text payload is validated against its own "
        "manifest alone"
    )
    items.append(
        "token-statistics sidecar: no producer exists in the repository; the adapter's schema "
        "(file_sha256, n, n_truncated, histogram, reason) is documented here but unverified "
        "against an upstream writer"
    )
    if not pinned:
        items.append(
            f"text-order commitment: {TEXT_ORDER_DIGEST_KEY!r} is reserved but not written by "
            "m1.embedding.text_extract.build_manifest, so the order is attributed through the "
            "verified extraction commit and the payload digest rather than a digest of the "
            "filenames themselves"
        )
    if not records_agree:
        items.append(
            "row-order documentation: plan §7/§8.1 name the records file as the row-order source "
            "while tools/s4_extract_text.read_train_texts uses CSV order; this run follows the "
            "extractor (recorded in text_order.records_order_agrees=false)"
        )
    return items


# --------------------------------------------------------------------------- #
# Text order and token statistics
# --------------------------------------------------------------------------- #
def _verify_reserved_order_digest(text_doc: Mapping[str, object], digest: str) -> bool:
    """Whether the manifest pins the embedded text order via the reserved key."""
    value = text_doc.get(TEXT_ORDER_DIGEST_KEY)
    if value in (None, ""):
        return False
    if not isinstance(value, str):
        raise PrepareError(f"text manifest {TEXT_ORDER_DIGEST_KEY} is not a string")
    if value.lower() != digest.lower():
        raise PrepareError(
            f"text manifest {TEXT_ORDER_DIGEST_KEY}={value[:12]}… does not match the order "
            f"derived from the annotations ({digest[:12]}…) — the text rows are not in CSV order"
        )
    return True


def _validate_token_stats(
    path: Path,
    *,
    payload_sha256: str,
    expected_count: int,
    manifest_tokens: Mapping[str, object],
) -> tuple[dict, str]:
    """Validate the corrected token statistics without touching payload or manifest.

    Key names follow :func:`m1.embedding.text_extract.token_stats` (``n``, ``n_truncated``,
    ``histogram``) with the manifests' ``file_sha256`` convention for the payload reference.
    """
    document = _load_json(path, "token-statistics sidecar")
    if not isinstance(document, Mapping):
        raise PrepareError("token-statistics sidecar must be a JSON object")
    body = dict(document)

    referenced = str(
        _need(
            body,
            ("file_sha256", "payload_sha256"),
            role="token statistics",
            what="payload digest",
        )
    )
    if referenced.lower() != payload_sha256.lower():
        raise PrepareError(
            "token statistics reference payload "
            f"{referenced[:12]}… but the text payload is {payload_sha256[:12]}… — "
            "a correction for a different payload is refused"
        )

    count = int(_need(body, ("n", "count"), role="token statistics", what="token count"))
    if count != expected_count:
        raise PrepareError(
            f"token statistics declare {count} texts but the payload has {expected_count} rows"
        )

    truncated = int(
        _need(body, ("n_truncated",), role="token statistics", what="truncation count")
    )
    if not 0 <= truncated <= count:
        raise PrepareError(f"n_truncated={truncated} is outside 0..{count}")

    histogram = body.get("histogram")
    if histogram is not None:
        if not isinstance(histogram, Mapping):
            raise PrepareError("token statistics histogram must be an object")
        total = 0
        for key, value in histogram.items():
            try:
                bucket, occurrences = int(key), int(value)
            except (TypeError, ValueError):
                raise PrepareError(
                    "token statistics histogram must map token length to count"
                ) from None
            if bucket < 0 or occurrences < 0:
                raise PrepareError("token statistics histogram has a negative entry")
            total += occurrences
        if total != count:
            raise PrepareError(f"token statistics histogram sums to {total}, not {count}")

    manifest_truncated = manifest_tokens.get("n_truncated")
    if isinstance(manifest_truncated, int) and manifest_truncated != truncated:
        reason = body.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise PrepareError(
                f"token statistics say {truncated} truncated texts but the manifest says "
                f"{manifest_truncated}; a silent divergence is refused — record why in 'reason' "
                "(the corrected rule counts only lengths beyond the window, and measures the "
                "real token length rather than the padded shape)"
            )

    return body, sha256_file(path)


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def _assert_output_is_separate(out: Path, inputs: Mapping[str, object]) -> None:
    resolved_out = out.resolve()
    for role, path in inputs.items():
        if not isinstance(path, (str, Path)):
            continue
        target = Path(path).resolve()
        if resolved_out == target or resolved_out in target.parents:
            raise PrepareError(
                f"--out {out} overlaps the {role} input {path}; refusing to write anywhere "
                "that could touch a frozen artefact"
            )


def write_preparation(
    prep: P1Preparation, out: str | Path, *, inputs: Mapping[str, object]
) -> dict:
    """Write ``p1_plan.json``, ``p1_pairs.jsonl`` and ``p1_prepare_report.json``."""
    target = Path(out)
    _assert_output_is_separate(target, inputs)
    target.mkdir(parents=True, exist_ok=True)

    plan_doc = {
        "schema": PLAN_SCHEMA,
        "plan_digest": prep.plan.digest,
        "plan": prep.plan.to_dict(),
        "pairs": len(prep.pairs),
        "orientation": prep.report["orientation"],
        "namespaces": prep.report["namespaces"],
    }
    plan_path = target / "p1_plan.json"
    plan_path.write_bytes((json.dumps(plan_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    pairs_path = target / "p1_pairs.jsonl"
    lines = [json.dumps(row, sort_keys=True, separators=(",", ":")) for row in prep.pair_rows()]
    body = ("\n".join(lines) + "\n").encode("utf-8")
    pairs_path.write_bytes(body)

    report = dict(prep.report)
    report["outputs"] = {
        "p1_plan.json": sha256_file(plan_path),
        "p1_pairs.jsonl": sha256_file(pairs_path),
        "pairs_sha256": hashlib.sha256(body).hexdigest(),
    }
    report_path = target / "p1_prepare_report.json"
    report_path.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return {
        "plan": plan_path,
        "pairs": pairs_path,
        "report": report_path,
        "plan_digest": prep.plan.digest,
        "report_digest": sha256_file(report_path),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--image-manifest", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--text-embeddings", required=True, type=Path)
    parser.add_argument("--text-manifest", required=True, type=Path)
    parser.add_argument("--token-stats", required=True, type=Path)
    parser.add_argument(
        "--checkpoint-sha256",
        required=True,
        help="the approved checkpoint digest (K15); the manifests must agree with it",
    )
    parser.add_argument("--checkpoint-identifier", default="RN50-CC12M")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        prep = prepare_p1(
            images=args.images,
            records_path=args.records,
            image_manifest=args.image_manifest,
            annotations=args.annotations,
            text_embeddings=args.text_embeddings,
            text_manifest=args.text_manifest,
            token_stats=args.token_stats,
            checkpoint_sha256=args.checkpoint_sha256,
            checkpoint_identifier=args.checkpoint_identifier,
        )
        inputs = {
            "images": args.images,
            "records": args.records,
            "image_manifest": args.image_manifest,
            "annotations": args.annotations,
            "text_embeddings": args.text_embeddings,
            "text_manifest": args.text_manifest,
            "token_stats": args.token_stats,
        }
        written = write_preparation(prep, args.out, inputs=inputs)
    except M1Error as exc:
        # every integrity failure is a refusal: PrepareError, ArtifactError,
        # AlignmentError and RankRunError all descend from M1Error
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    print(
        f"P1 prepared: {prep.query_count} image queries, {prep.corpus_count} text documents, "
        f"{len(prep.pairs)} pairs"
    )
    print(f"namespace: image row = query id; {prep.corpus_id_base} + text row = corpus id")
    print(f"text order {prep.text_order_digest[:12]}… from the annotation CSV, per the extractor")
    print(f"plan digest {prep.plan.digest}")
    for note in prep.report["notes"]:
        print(f"  note: {note}")
    for deviation in prep.deviations:
        print(f"  deviation: {deviation}")
    for item in prep.unresolved:
        print(f"  unresolved: {item}")
    for label, path in written.items():
        if isinstance(path, Path):
            print(f"written: {path}")
    print("ranking NOT executed: this is preparation only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
