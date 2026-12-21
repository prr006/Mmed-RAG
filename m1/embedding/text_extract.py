"""Text-embedding extraction logic with the model injected (S4.3a/b).

The tool that runs on the operator's machine is a thin shell around this module: the
checkpoint loading and ``encode_text`` call live there, everything that can be
*wrong* lives here and is tested without torch.

The order of checks is the point. Before a single token is encoded:

1. the tokenizer must expose a context length (an absent attribute is not a default);
2. it must equal the spec's ``embedding.context_len`` (77 for FairVLMed,
   re-exported as ``TEXT_CONTEXT_LEN``) — abort on mismatch, never pad or
   truncate to fit;
3. it must equal the value the image-side run recorded, because a tokenizer that is
   not the pair of the encoder makes every cosine meaningless;
4. every produced row must be ``FAIRVLMED.embedding.dim``-d (1024 for the
   current spec) and unit-norm within its embedding tolerance (``EMBED_TOL``).

Preflight writes a report and **no final artefact**: the decision to produce
``text_embeddings.npy`` is a separate, authorised act.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from m1.data.schema import M1Error
from m1.dataset.fairvlmed import FAIRVLMED

TEXT_SCHEMA = "m1.s4.text_emb/1"

EncodeFn = Callable[[Sequence[str]], Sequence[Sequence[float]]]


class TextExtractError(M1Error):
    """Text extraction cannot proceed, or produced something unacceptable."""


def assert_context_length(
    tokenizer: object,
    *,
    expected: int | None = None,
    image_run_context: int | None = None,
) -> int:
    """The three-part context assertion of plan §7.1. Returns the observed length."""
    want = FAIRVLMED.embedding.context_len if expected is None else int(expected)
    observed = getattr(tokenizer, "context_length", None)
    if observed is None:
        raise TextExtractError(
            "tokenizer exposes no context_length; refusing to guess the window size"
        )
    observed = int(observed)
    if observed != want:
        raise TextExtractError(
            f"tokenizer context length {observed} != TEXT_CONTEXT_LEN {want}; aborting — "
            "padding or truncating to fit would change the text representation"
        )
    if image_run_context is not None and int(image_run_context) != observed:
        raise TextExtractError(
            f"tokenizer context {observed} != the image run's recorded {image_run_context}; "
            "the tokenizer is not the pair of the encoder that produced the image payload"
        )
    return observed


def plan_batches(count: int, batch: int) -> list[tuple[int, int]]:
    """Half-open index ranges for ``count`` texts at ``batch`` per step."""
    if batch < 1:
        raise TextExtractError(f"batch must be >= 1, got {batch}")
    if count < 0:
        raise TextExtractError(f"count must be >= 0, got {count}")
    return [(start, min(start + batch, count)) for start in range(0, count, batch)]


def token_stats(token_lengths: Sequence[int], *, context: int = FAIRVLMED.embedding.context_len) -> dict:
    """Truncation count, maximum length and the histogram a manifest carries."""
    lengths = [int(n) for n in token_lengths]
    if not lengths:
        return {"n": 0, "n_truncated": 0, "max_tokens": 0, "mean_tokens": 0.0, "histogram": {}}
    histogram: dict[int, int] = {}
    for length in lengths:
        histogram[length] = histogram.get(length, 0) + 1
    truncated = sum(1 for length in lengths if length > context)
    return {
        "n": len(lengths),
        "n_truncated": truncated,
        "max_tokens": max(lengths),
        "mean_tokens": sum(lengths) / len(lengths),
        "histogram": dict(sorted(histogram.items())),
    }


def check_rows(
    rows: Sequence[Sequence[float]], *, tol: float | None = None, dim: int | None = None
) -> float:
    """Every row dim-d (spec default), finite and unit-norm; worst deviation returned."""
    want_dim = FAIRVLMED.embedding.dim if dim is None else int(dim)
    want_tol = FAIRVLMED.embedding.tol if tol is None else float(tol)
    worst = 0.0
    for index, row in enumerate(rows):
        if len(row) != want_dim:
            raise TextExtractError(
                f"row {index} has dim {len(row)}, expected EMBED_DIM {want_dim} (K16)"
            )
        values = [float(x) for x in row]
        if any(not math.isfinite(v) for v in values):
            raise TextExtractError(f"row {index} contains NaN or Inf")
        norm = math.sqrt(math.fsum(v * v for v in values))
        deviation = abs(norm - 1.0)
        worst = max(worst, deviation)
        if deviation > want_tol:
            raise TextExtractError(
                f"row {index}: |‖v‖ − 1| = {deviation:.3e} exceeds EMBED_TOL {want_tol:.0e}; "
                "encode_text(normalize=True) was not applied"
            )
    return worst


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """What an extraction produced, before anything is written."""

    rows: tuple[tuple[float, ...], ...]
    token_stats: dict
    batches: int
    worst_norm_deviation: float


def extract(
    texts: Sequence[str],
    encode: EncodeFn,
    *,
    batch: int = 64,
    token_lengths: Sequence[int] | None = None,
    context: int = FAIRVLMED.embedding.context_len,
    dim: int | None = None,
) -> ExtractionResult:
    """Encode texts batch by batch, validating shape and norm as it goes."""
    if not texts:
        raise TextExtractError("no texts to encode")
    rows: list[tuple[float, ...]] = []
    ranges = plan_batches(len(texts), batch)
    for start, stop in ranges:
        chunk = encode(texts[start:stop])
        expected = stop - start
        if len(chunk) != expected:
            raise TextExtractError(
                f"encoder returned {len(chunk)} rows for {expected} texts in batch {start}:{stop}"
            )
        rows.extend(tuple(float(x) for x in row) for row in chunk)
    worst = check_rows(rows, dim=dim)
    stats = token_stats(token_lengths if token_lengths is not None else [0] * len(texts), context=context)
    return ExtractionResult(rows=tuple(rows), token_stats=stats, batches=len(ranges), worst_norm_deviation=worst)


def file_sha256(path: str | Path, *, max_bytes: int | None = None) -> str:
    digest = hashlib.sha256()
    remaining = max_bytes
    with open(path, "rb") as handle:
        while True:
            size = 1 << 20 if remaining is None else min(1 << 20, remaining)
            if size == 0:
                break
            block = handle.read(size)
            if not block:
                break
            digest.update(block)
            if remaining is not None:
                remaining -= len(block)
    return digest.hexdigest()


def build_manifest(
    *,
    payload_path: str | Path,
    result: ExtractionResult,
    checkpoint_sha256: str,
    checkpoint_identifier: str,
    tokenizer_identifier: str,
    tokenizer_context: int,
    token_count: int,
    batch: int,
    seed: int,
    code_sha: str,
    wall_clock_s: float,
    image_run_context: int | None = None,
) -> dict:
    """The manifest a text payload must ship with (plan §7)."""
    if not checkpoint_sha256:
        raise TextExtractError("checkpoint digest absent — K15 requires one")
    if not code_sha:
        raise TextExtractError("extraction code SHA absent")
    if token_count != len(result.rows):
        raise TextExtractError(
            f"manifest says {token_count} rows but extraction produced {len(result.rows)}"
        )
    payload = Path(payload_path)
    if not payload.is_file():
        raise TextExtractError(f"payload {payload} was not written")
    return {
        "schema": TEXT_SCHEMA,
        "payload": {
            "path": str(payload),
            "file_sha256": file_sha256(payload),
            "shape": [len(result.rows), len(result.rows[0]) if result.rows else 0],
            "dtype": FAIRVLMED.embedding.dtype,
            "count": len(result.rows),
        },
        "model": {
            "identifier": checkpoint_identifier,
            "checkpoint_sha256": checkpoint_sha256,
            "tokenizer": tokenizer_identifier,
            "tokenizer_context_length": tokenizer_context,
            "expected_context_length": FAIRVLMED.embedding.context_len,
            "image_run_context_length": image_run_context,
        },
        "encoding": {
            "function": "model.encode_text(tokens, normalize=True)",
            "batch": batch,
            "batches": result.batches,
            "seed": seed,
            "worst_norm_deviation": result.worst_norm_deviation,
            "embed_tol": FAIRVLMED.embedding.tol,
        },
        "tokens": result.token_stats,
        "provenance": {"code_sha": code_sha, "wall_clock_s": wall_clock_s},
    }


def summary_line(manifest: Mapping[str, object]) -> str:
    """One-line human summary, for the console and the report."""
    payload = manifest["payload"]  # type: ignore[index]
    tokens = manifest["tokens"]  # type: ignore[index]
    return (
        f"{payload['count']}×{payload['shape'][1]} {payload['dtype']} · "
        f"sha256 {str(payload['file_sha256'])[:12]}… · "
        f"truncated {tokens['n_truncated']}/{tokens['n']} at "
        f"{manifest['model']['tokenizer_context_length']} tokens"  # type: ignore[index]
    )
