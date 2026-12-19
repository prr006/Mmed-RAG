"""G-RETR — text extraction guards (S4.1 input side).

The extraction itself is operator-side and has not been run. What can be verified here
is everything that decides whether a payload is *admissible*: the three-part context
check, coverage of every text exactly once, normalisation and shape, truncation
accounting, and a manifest that refuses to exist without its digests.
"""

from __future__ import annotations

import hashlib
import math
import struct
import tempfile
from pathlib import Path

from m1 import config
from m1.embedding import text_extract as te
from m1.embedding.writer import write_npy_f32
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


class _Tok:
    def __init__(self, context: object) -> None:
        if context is not None:
            self.context_length = context


def _unit(dim: int = config.EMBED_DIM) -> list[float]:
    row = [0.0] * dim
    row[0] = 1.0
    return row


def test_context_length_is_asserted_not_guessed() -> None:
    """77 passes; 76, 78, a missing attribute and a mismatched image run all abort."""
    assert te.assert_context_length(_Tok(77)) == 77
    for bad in (76, 78, 512):
        try:
            te.assert_context_length(_Tok(bad))
        except te.TextExtractError as exc:
            assert "context length" in str(exc)
        else:
            raise AssertionError(f"context length {bad} was accepted")
    try:
        te.assert_context_length(_Tok(None))
    except te.TextExtractError as exc:
        assert "refusing to guess" in str(exc)
    else:
        raise AssertionError("a tokenizer with no context length was accepted")
    try:
        te.assert_context_length(_Tok(77), image_run_context=64)
    except te.TextExtractError as exc:
        assert "not the pair of the encoder" in str(exc)
    else:
        raise AssertionError("a tokenizer from a different run was accepted")


def test_batches_cover_every_text_once() -> None:
    """Half-open ranges tile the input exactly, including a short final batch."""
    ranges = te.plan_batches(7_000, 64)
    assert len(ranges) == math.ceil(7_000 / 64)
    assert ranges[0] == (0, 64)
    assert ranges[-1][1] == 7_000
    covered = [i for start, stop in ranges for i in range(start, stop)]
    assert covered == list(range(7_000)), "every text must be encoded exactly once"
    assert te.plan_batches(0, 64) == []
    try:
        te.plan_batches(10, 0)
    except te.TextExtractError:
        pass
    else:
        raise AssertionError("a zero batch size was accepted")


def test_extraction_rejects_unnormalised_or_short_rows() -> None:
    """A row that is not unit-norm, or not 1024-d, stops the extraction."""
    texts = ["a", "b", "c"]
    te.extract(texts, lambda chunk: [_unit() for _ in chunk], batch=2)

    try:
        te.extract(texts, lambda chunk: [[2.0] + [0.0] * (config.EMBED_DIM - 1) for _ in chunk], batch=2)
    except te.TextExtractError as exc:
        assert "EMBED_TOL" in str(exc)
    else:
        raise AssertionError("a norm-2 row was accepted")

    try:
        te.extract(texts, lambda chunk: [[1.0] + [0.0] * 99 for _ in chunk], batch=2)
    except te.TextExtractError as exc:
        assert "EMBED_DIM" in str(exc) and "K16" in str(exc)
    else:
        raise AssertionError("a 100-d row was accepted")

    try:
        te.extract(texts, lambda chunk: [_unit() for _ in chunk][:-1], batch=2)
    except te.TextExtractError as exc:
        assert "rows for" in str(exc)
    else:
        raise AssertionError("a short batch was accepted")


def test_token_stats_count_truncation_at_the_window() -> None:
    """Lengths at or beyond the window are counted as truncated, and the histogram is complete."""
    stats = te.token_stats([3, 77, 78, 77], context=config.TEXT_CONTEXT_LEN)
    assert stats["n"] == 4
    assert stats["n_truncated"] == 3
    assert stats["max_tokens"] == 78
    assert stats["histogram"][77] == 2


def test_manifest_requires_digests_and_a_written_payload() -> None:
    """The manifest computes the payload digest itself and refuses missing evidence."""
    result = te.extract(["a", "b"], lambda chunk: [_unit() for _ in chunk], batch=2)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "text_embeddings.npy"
        write_npy_f32(target, result.rows)

        manifest = te.build_manifest(
            payload_path=target,
            result=result,
            checkpoint_sha256="3" * 64,
            checkpoint_identifier="RN50-CC12M",
            tokenizer_identifier="hf-hub:thaottn/OpenCLIP-resnet50-CC12M",
            tokenizer_context=config.TEXT_CONTEXT_LEN,
            token_count=2,
            batch=2,
            seed=0,
            code_sha="4" * 40,
            wall_clock_s=0.5,
            image_run_context=config.TEXT_CONTEXT_LEN,
        )
        assert manifest["payload"]["file_sha256"] == te.file_sha256(target)
        assert manifest["payload"]["shape"] == [2, config.EMBED_DIM]
        assert manifest["model"]["expected_context_length"] == config.TEXT_CONTEXT_LEN
        assert "normalize=True" in manifest["encoding"]["function"]
        assert "2×1024" in te.summary_line(manifest)

        base = {
            "payload_path": target,
            "result": result,
            "checkpoint_sha256": "3" * 64,
            "checkpoint_identifier": "RN50-CC12M",
            "tokenizer_identifier": "tok",
            "tokenizer_context": config.TEXT_CONTEXT_LEN,
            "token_count": 2,
            "batch": 2,
            "seed": 0,
            "code_sha": "4" * 40,
            "wall_clock_s": 0.5,
        }
        for override, expected in (
            ({"checkpoint_sha256": ""}, "K15"),
            ({"code_sha": ""}, "code SHA"),
            ({"token_count": 5}, "produced"),
        ):
            try:
                te.build_manifest(**{**base, **override})
            except te.TextExtractError as exc:
                assert expected in str(exc)
            else:
                raise AssertionError(f"a manifest was built with {kwargs}")

        try:
            te.build_manifest(
                payload_path=Path(tmp) / "absent.npy",
                result=result,
                checkpoint_sha256="3" * 64,
                checkpoint_identifier="RN50-CC12M",
                tokenizer_identifier="tok",
                tokenizer_context=config.TEXT_CONTEXT_LEN,
                token_count=2,
                batch=2,
                seed=0,
                code_sha="4" * 40,
                wall_clock_s=0.5,
            )
        except te.TextExtractError as exc:
            assert "was not written" in str(exc)
        else:
            raise AssertionError("a manifest cited a payload that does not exist")


def test_npy_writer_round_trips_header_and_bytes() -> None:
    """The numpy-free writer emits a v1.0 <f4 C-order header that matches the payload."""
    rows = fx.unit_rows(3, 4)
    with tempfile.TemporaryDirectory() as tmp:
        target = write_npy_f32(Path(tmp) / "x.npy", rows)
        raw = target.read_bytes()
        assert raw[:6] == b"\x93NUMPY"
        header_len = int.from_bytes(raw[8:10], "little")
        header = raw[10 : 10 + header_len].decode("latin1")
        assert "'<f4'" in header and "'fortran_order': False" in header
        assert "shape" in header and "(3, 4)" in header
        body = raw[10 + header_len :]
        assert len(body) == 3 * 4 * 4, "float32 payload size"
        first_row = struct.unpack("<4f", body[:16])
        assert all(abs(a - b) < 1e-6 for a, b in zip(first_row, rows[0]))
        assert fx.sha(target) == hashlib.sha256(raw).hexdigest()
