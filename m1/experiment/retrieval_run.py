"""Retrieval run record and a separate ledger (S4.0, D33).

Nothing here touches the training contracts: ``RunManifest``, ``validate_manifest``
and ``RunLedger.record`` are imported and *read*, never modified or subclassed into
a relaxed variant. A retrieval run gets its own record type, its own validator and
its own append-only ledger, and the retrieval ledger may look at the training
freeze digest without ever writing to the training ledger.

``claim_scope`` is enforced by a closed allowlist (``CLAIM_SCOPES``), not by prose.
A forbidden-word scan exists as a secondary lint that returns *warnings*; it can
never be the reason a record passes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Mapping, Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.dataset.fairvlmed import FAIRVLMED

#: The only claim scopes a retrieval record may carry (D33).
CLAIM_SCOPES: tuple[str, ...] = ("frozen_alignment", "knn_confirmatory")

#: D16 arms. Stable labels: A paper equation, B1 released literal, B2 released on S+,
#: C fixed-K, D no adaptive retrieval.
ARMS: tuple[str, ...] = ("A", "B1", "B2", "C", "D")

TRACKS: tuple[str, ...] = ("P1", "P2")

#: Total rows the records file must reconcile — derived from the spec's
#: expected image counts (FairVLMed: 7,000 + 1,000 + 2,000 = 10,000; D01).
RECORD_TOTAL: int = sum(
    FAIRVLMED.eval.expected_counts[k]
    for k in ("train_images", "val_images", "test_images_full")
)

#: Words that must never appear in a P1 claim; a *warning*, never a pass criterion.
_FORBIDDEN_CLAIM_WORDS: tuple[str, ...] = (
    "cross-validation",
    "cross validation",
    "held-out",
    "generalization",
    "generalisation",
)


class RetrievalRecordError(M1Error):
    """A retrieval record violates the schema or the approved protocol."""

    def __init__(self, violations: Sequence[str], *, context: str = "retrieval record") -> None:
        self.violations = tuple(violations)
        super().__init__(f"{context}: " + "; ".join(self.violations))


@dataclass(frozen=True, slots=True)
class PayloadRef:
    """One artefact as the manifest records it."""

    path: str
    file_sha256: str
    count: int
    shape: tuple[int, int]
    dtype: str
    nbytes: int
    array_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class RecordsRef:
    """The embedding-records file."""

    path: str
    file_sha256: str
    count: int
    unique_filenames: int


@dataclass(frozen=True, slots=True)
class CheckpointRef:
    """The encoder checkpoint; ``verified`` is false when the file is not on this machine."""

    identifier: str
    sha256: str
    verified: bool


@dataclass(frozen=True, slots=True)
class TokenizerRef:
    """The tokenizer, with the context length asserted against the config constant."""

    identifier: str
    context_length: int
    expected_context_length: int
    vocab_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class CodeRef:
    sha: str
    dirty: bool = False


@dataclass(frozen=True, slots=True)
class OutputsRef:
    per_query_jsonl: str
    summary_json: str
    per_query_sha256: str
    summary_sha256: str


@dataclass(frozen=True, slots=True)
class RetrievalRunRecord:
    """Schema ``m1.s4.run/1`` (plan §12.1, D33)."""

    run_id: str
    track: str
    arm: str
    claim_scope: str
    image_emb: PayloadRef
    records: RecordsRef
    checkpoint: CheckpointRef
    code: CodeRef
    outputs: OutputsRef
    query_count: int
    corpus_count: int
    query_split: str
    corpus_split: str = config.TRAIN
    schema: str = config.RETRIEVAL_SCHEMA
    design: str = "A"
    stage: str = "retrieval"
    fold: int | None = None
    subset: str | None = None
    k_max: int = config.RETR_KMAX
    k_grid: tuple[int, ...] = config.K_GRID
    tau: float = config.TAU
    gamma: float | None = None
    transform: str = "splus"
    metric: str = "cosine"
    tie_break: str = "score_desc,id_asc"
    chunk_rows: int = config.CHUNK_ROWS
    threads: int = config.RETR_THREADS
    text_emb: PayloadRef | None = None
    tokenizer: TokenizerRef | None = None
    config_digest: str = ""
    boundary_tie_count: int = 0
    duplicate_summary_collisions: Mapping[str, object] | None = None
    wall_clock_s: float = 0.0
    peak_rss_mb: float = 0.0
    #: WP7: dataset identity recorded with the run. Defaulted so payloads
    #: written before WP7 (which lack the key) still parse via ``from_dict``.
    dataset_id: str = FAIRVLMED.dataset_id

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "RetrievalRunRecord":
        data = dict(payload)
        for key in ("image_emb", "records", "checkpoint", "code", "outputs", "text_emb", "tokenizer"):
            value = data.get(key)
            if isinstance(value, Mapping):
                target = {
                    "image_emb": PayloadRef,
                    "text_emb": PayloadRef,
                    "records": RecordsRef,
                    "checkpoint": CheckpointRef,
                    "code": CodeRef,
                    "outputs": OutputsRef,
                    "tokenizer": TokenizerRef,
                }[key]
                if target is PayloadRef:
                    data[key] = PayloadRef(
                        path=str(value["path"]),
                        file_sha256=str(value["file_sha256"]),
                        count=int(value["count"]),
                        shape=tuple(value["shape"]),  # type: ignore[arg-type]
                        dtype=str(value["dtype"]),
                        nbytes=int(value["nbytes"]),
                        array_sha256=value.get("array_sha256"),  # type: ignore[arg-type]
                    )
                else:
                    data[key] = target(**value)  # type: ignore[arg-type]
        if isinstance(data.get("k_grid"), list):
            data["k_grid"] = tuple(int(x) for x in data["k_grid"])
        # WP7: payloads written before dataset identity was recorded have no
        # dataset_id key; default to the FairVLMed identity they were made
        # under rather than refusing every historical record. All other
        # fields keep the strict missing-field refusal below.
        data.setdefault("dataset_id", FAIRVLMED.dataset_id)
        known = {f.name for f in fields(cls)}
        missing = sorted(known - set(data))
        if missing:
            raise RetrievalRecordError([f"missing field(s): {missing}"])
        return cls(**{k: v for k, v in data.items() if k in known})  # type: ignore[arg-type]


def _check_payload(label: str, payload: PayloadRef | None, *, required: bool) -> list[str]:
    if payload is None:
        return [] if not required else [f"{label}: required payload is absent (K15)"]
    out: list[str] = []
    if not payload.file_sha256:
        out.append(f"{label}: no file digest — K15 requires one (no override)")
    if payload.dtype != config.EMBED_DTYPE:
        out.append(f"{label}: dtype {payload.dtype!r} != {config.EMBED_DTYPE!r} (K16)")
    if tuple(payload.shape) != (int(payload.count), config.EMBED_DIM):
        out.append(
            f"{label}: shape {tuple(payload.shape)} != (count={payload.count}, dim={config.EMBED_DIM}) "
            "(K16/A1)"
        )
    expected_bytes = int(payload.count) * config.EMBED_DIM * 4
    if int(payload.nbytes) != expected_bytes:
        out.append(f"{label}: {payload.nbytes} bytes != {expected_bytes} declared (A5)")
    return out


def validate_retrieval_record(record: RetrievalRunRecord) -> list[str]:
    """Every violation of the schema and the approved protocol. Empty means valid."""
    v: list[str] = []

    if record.schema != config.RETRIEVAL_SCHEMA:
        v.append(f"schema {record.schema!r} != {config.RETRIEVAL_SCHEMA!r}")
    if not isinstance(record.dataset_id, str) or not record.dataset_id.strip():
        v.append(f"dataset_id {record.dataset_id!r} must be a non-empty string (WP7)")
    if record.track not in TRACKS:
        v.append(f"track {record.track!r} not in {TRACKS}")
    if record.arm not in ARMS:
        v.append(f"arm {record.arm!r} not in {ARMS} (D16 labels are stable)")
    if record.claim_scope not in CLAIM_SCOPES:
        v.append(
            f"claim_scope {record.claim_scope!r} not in the closed allowlist {CLAIM_SCOPES} (D33)"
        )
    if record.corpus_split != config.TRAIN:
        v.append(f"corpus_split {record.corpus_split!r} must be {config.TRAIN!r}")
    if record.subset is not None:
        v.append(
            "subset must be None: the 713 endpoint is deferred (plan §17) and may not be recorded "
            "as run"
        )
    if record.k_max != config.RETR_KMAX:
        v.append(f"k_max {record.k_max} != RETR_KMAX {config.RETR_KMAX} (D18 needs R@10/MRR@10)")
    if record.chunk_rows < 1:
        v.append("chunk_rows must be >= 1")
    if record.threads < 1:
        v.append("threads must be >= 1")
    if record.metric not in ("cosine", "ip"):
        v.append(f"metric {record.metric!r} unknown")
    if record.tie_break != "score_desc,id_asc":
        v.append(f"tie_break {record.tie_break!r} != 'score_desc,id_asc'")
    if record.query_count < 1 or record.corpus_count < 1:
        v.append("query_count and corpus_count must both be positive")

    v.extend(_check_payload("image_emb", record.image_emb, required=True))
    if not record.records.file_sha256:
        v.append("records: no digest — K15 requires one")
    if record.records.count != RECORD_TOTAL:
        v.append(f"records: {record.records.count} rows != {RECORD_TOTAL} expected")
    if record.records.unique_filenames != record.records.count:
        v.append("records: duplicate filenames (unique_filenames != count)")
    if not record.checkpoint.identifier:
        v.append("checkpoint: identifier missing")
    if not record.checkpoint.sha256:
        v.append("checkpoint: sha256 missing — K15 requires one")
    if not record.code.sha:
        v.append("code: git sha missing")
    if not record.outputs.per_query_sha256 or not record.outputs.summary_sha256:
        v.append("outputs: digests missing (K15)")

    if record.track == "P1":
        if record.claim_scope != "frozen_alignment":
            v.append(
                "P1 claim_scope must be 'frozen_alignment' — P1 is a frozen alignment "
                "evaluation, never cross-validation or a generalization estimate"
            )
        if record.query_split != config.TRAIN:
            v.append(f"P1 query_split {record.query_split!r} must be {config.TRAIN!r} (U2)")
        v.extend(_check_payload("text_emb", record.text_emb, required=True))
        if record.text_emb is not None and record.text_emb.count != config.TEXT_COUNT:
            v.append(f"text_emb: {record.text_emb.count} rows != TEXT_COUNT {config.TEXT_COUNT}")
        if record.corpus_count != config.TEXT_COUNT:
            v.append(f"P1 corpus_count {record.corpus_count} != TEXT_COUNT {config.TEXT_COUNT}")
        if record.tokenizer is None:
            v.append("P1 requires a tokenizer reference (context length is asserted)")
        else:
            if record.tokenizer.context_length != config.TEXT_CONTEXT_LEN:
                v.append(
                    f"tokenizer context {record.tokenizer.context_length} != TEXT_CONTEXT_LEN "
                    f"{config.TEXT_CONTEXT_LEN} — abort, never pad or truncate to fit"
                )
            if record.tokenizer.expected_context_length != config.TEXT_CONTEXT_LEN:
                v.append("tokenizer expected_context_length != TEXT_CONTEXT_LEN")
    else:
        if record.claim_scope != "knn_confirmatory":
            v.append("P2 claim_scope must be 'knn_confirmatory'")
        if record.query_split != config.TEST:
            v.append(f"P2 query_split {record.query_split!r} must be {config.TEST!r}")
        if record.text_emb is not None:
            v.append("P2 must not carry a text payload")

    return v


def warnings_for_record(record: RetrievalRunRecord) -> list[str]:
    """Secondary lint: forbidden claim wording. Warnings never substitute for the enum."""
    out: list[str] = []
    blob = f"{record.claim_scope} {record.stage} {record.design}".lower()
    for word in _FORBIDDEN_CLAIM_WORDS:
        if word in blob:
            out.append(f"claim wording contains {word!r}; P1 is a frozen alignment evaluation")
    if record.checkpoint.verified is False:
        out.append(
            "checkpoint digest was not recomputed on this machine; propagated value, not verified"
        )
    return out


@dataclass
class RetrievalLedger:
    """Append-only record of retrieval runs. Never writes to the training ledger."""

    entries: list[RetrievalRunRecord] = field(default_factory=list)

    def append(self, record: RetrievalRunRecord) -> RetrievalRunRecord:
        violations = validate_retrieval_record(record)
        if violations:
            raise RetrievalRecordError(violations, context=f"refusing to record {record.run_id}")
        self.entries.append(record)
        return record

    def records(self) -> tuple[RetrievalRunRecord, ...]:
        return tuple(self.entries)

    def by_track(self, track: str) -> tuple[RetrievalRunRecord, ...]:
        return tuple(e for e in self.entries if e.track == track)

    def freeze_digest(self, training_ledger: object) -> str | None:
        """Read the training freeze digest without mutating the training ledger."""
        freeze = getattr(training_ledger, "freeze", None)
        return getattr(freeze, "digest", None) if freeze is not None else None

    def __len__(self) -> int:
        return len(self.entries)
