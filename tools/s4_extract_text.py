#!/usr/bin/env python3
"""Extract the 7,000 P1 text embeddings from ``gpt4_summary`` (S4.3a / S4.3b).

Run this **on the operator machine**; it needs the checkpoint, the tokenizer files and
the annotation CSV. It is not run by the gate suite and it installs nothing.

Two modes, and they are deliberately different commands:

    # preflight — 8 texts, writes a report, writes NO final artefact
    python tools/s4_extract_text.py preflight \
        --annotations D:/data/FairVLMed/data_summary.csv \
        --checkpoint <path/to/open_clip_model.bin> \
        --out runs/emb/p1_text/preflight

    # full — only after the preflight report has been reviewed and approved
    python tools/s4_extract_text.py full \
        --annotations D:/data/FairVLMed/data_summary.csv \
        --checkpoint <path/to/open_clip_model.bin> \
        --out runs/emb/p1_text/2026-12-19T12-00-00Z \
        --image-run-context 77

Nothing here decides a scientific value: the context window, dimension, tolerance and
batch default come from ``m1.config``, and a mismatch aborts rather than adapting.

Exit codes: 0 success, 2 refused (a check failed), 1 unexpected error.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m1 import config  # noqa: E402
from m1.embedding.text_extract import (  # noqa: E402
    TextExtractError,
    assert_context_length,
    build_manifest,
    extract,
    summary_line,
)
from m1.embedding.writer import write_npy_f32  # noqa: E402

SUMMARY_FIELD = "gpt4_summary"
FILENAME_FIELD = "filename"
USE_FIELD = "use"


def read_train_texts(csv_path: Path, *, limit: int | None) -> list[tuple[str, str]]:
    """Return ``(filename, gpt4_summary)`` for training rows, in file order."""
    rows: list[tuple[str, str]] = []
    with open(csv_path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [f for f in (FILENAME_FIELD, SUMMARY_FIELD, USE_FIELD)
                   if f not in (reader.fieldnames or [])]
        if missing:
            raise TextExtractError(f"annotations lack required column(s): {missing}")
        for line_no, row in enumerate(reader, start=2):
            use = (row.get(USE_FIELD) or "").strip()
            if use.lower() not in ("training", "train"):
                continue
            filename = (row.get(FILENAME_FIELD) or "").strip()
            text = row.get(SUMMARY_FIELD) or ""
            if not filename:
                raise TextExtractError(f"line {line_no}: empty filename")
            rows.append((filename, text))
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise TextExtractError("no training rows found — wrong file or wrong `use` values")
    return rows


def load_encoder(checkpoint: Path, *, device: str):
    """Load the RN50-CC12M checkpoint's text tower. Imports live here, not at module scope."""
    import torch  # noqa: PLC0415

    import open_clip  # noqa: PLC0415

    model, _, _ = open_clip.create_model_and_transforms(
        "RN50", pretrained=str(checkpoint), device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer("RN50")

    def encode(texts):
        with torch.no_grad():
            tokens = tokenizer(list(texts))
            feats = model.encode_text(tokens.to(device), normalize=True)
            return [row.tolist() for row in feats.float().cpu()]

    return model, tokenizer, encode


def token_lengths(tokenizer, texts) -> list[int]:
    lengths = []
    for text in texts:
        ids = tokenizer([text])
        try:
            lengths.append(int(ids.shape[1] if hasattr(ids, "shape") else len(ids[0])))
        except Exception:  # noqa: BLE001 - never guess a length
            lengths.append(config.TEXT_CONTEXT_LEN)
    return lengths


def code_sha() -> str:
    import subprocess  # noqa: PLC0415

    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("preflight", "full"))
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="cpu", help="cpu (safe, 4 GB VRAM) or cuda")
    parser.add_argument("--image-run-context", type=int, default=None,
                        help="context length recorded by the image extraction")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=config.PARTITION_SEED)
    args = parser.parse_args(argv)

    limit = 8 if args.mode == "preflight" else args.limit
    if args.mode == "full" and limit is not None and limit < config.TEXT_COUNT:
        print(f"refusing: --limit {limit} < TEXT_COUNT {config.TEXT_COUNT} in full mode", file=sys.stderr)
        return 2

    started = time.perf_counter()
    try:
        if not args.checkpoint.is_file():
            raise TextExtractError(f"checkpoint not found: {args.checkpoint}")
        pairs = read_train_texts(args.annotations, limit=limit)
        print(f"read {len(pairs)} training texts from {args.annotations.name}")

        model, tokenizer, encode = load_encoder(args.checkpoint, device=args.device)
        context = assert_context_length(
            tokenizer,
            expected=config.TEXT_CONTEXT_LEN,
            image_run_context=args.image_run_context,
        )
        print(f"tokenizer context length asserted: {context} == TEXT_CONTEXT_LEN")

        texts = [text for _, text in pairs]
        lengths = token_lengths(tokenizer, texts)
        result = extract(texts, encode, batch=args.batch, token_lengths=lengths, context=context)
        print(f"encoded {len(result.rows)}×{config.EMBED_DIM} in {result.batches} batches; "
              f"worst |‖v‖−1| = {result.worst_norm_deviation:.2e}")

        args.out.mkdir(parents=True, exist_ok=True)
        checkpoint_sha = __import__("hashlib").sha256(args.checkpoint.read_bytes()).hexdigest()

        if args.mode == "preflight":
            report = {
                "schema": "m1.s4.text_preflight/1",
                "texts": len(pairs),
                "dim": config.EMBED_DIM,
                "dtype": config.EMBED_DTYPE,
                "tokenizer_context_length": context,
                "expected_context_length": config.TEXT_CONTEXT_LEN,
                "worst_norm_deviation": result.worst_norm_deviation,
                "token_stats": result.token_stats,
                "checkpoint_identifier": str(args.checkpoint),
                "checkpoint_sha256": checkpoint_sha,
                "batch": args.batch,
                "device": args.device,
                "wall_clock_s": time.perf_counter() - started,
                "projected_full_wall_clock_s":
                    (time.perf_counter() - started) * config.TEXT_COUNT / max(1, len(pairs)),
                "writes_final_artifact": False,
            }
            (args.out / "preflight.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(f"preflight report written to {args.out / 'preflight.json'}")
            print("NO final artefact written: extraction is a separate, authorised run.")
            return 0

        payload = write_npy_f32(args.out / "text_embeddings.npy", result.rows)
        manifest = build_manifest(
            payload_path=payload,
            result=result,
            checkpoint_sha256=checkpoint_sha,
            checkpoint_identifier=str(args.checkpoint),
            tokenizer_identifier="open_clip:RN50",
            tokenizer_context=context,
            token_count=len(pairs),
            batch=args.batch,
            seed=args.seed,
            code_sha=code_sha(),
            wall_clock_s=time.perf_counter() - started,
            image_run_context=args.image_run_context,
        )
        (args.out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (args.out / "token_stats.json").write_text(
            json.dumps(result.token_stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(summary_line(manifest))
        print(f"written: {payload.name}, manifest.json, token_stats.json in {args.out}")
        return 0
    except TextExtractError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted; nothing final was written", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
