"""Image and text vectors of one prepared dataset, in batches, continuing after a stop."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from m1.inference.telemetry import gpu, process_peak_mib, ram_mib
from m1.multidomain.encoders import SharedEncoder
from m1.multidomain.images import image_checksum, load_image
from m1.multidomain.prepare import file_sha256, utc_now
from m1.multidomain.schema import (
    MultiDomainError, UnifiedRecord, embedding_text, keep_old, read_json, write_json,
)

META = "embeddings.json"
SIDES = ("images", "texts")
#: Stop before Windows starts swapping: below this much free memory a batch is not started.
LOW_MEMORY_MIB = 700


class MemoryPressure(MultiDomainError):
    """Too little memory is free to go on safely."""


def _batch(encode: Callable[[list[Any]], Any], items: list[Any]) -> Any:
    """Encode a batch; halve it when the GPU runs out of memory."""
    import numpy

    try:
        return encode(items)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() or len(items) == 1:
            raise
        with contextlib.suppress(ImportError):
            import torch

            torch.cuda.empty_cache()
    middle = len(items) // 2
    return numpy.concatenate([_batch(encode, items[:middle]), _batch(encode, items[middle:])])


def embed(
    records: Sequence[UnifiedRecord], root: Path, encoder: SharedEncoder, out: Path, *,
    records_sha256: str, split_manifest_sha256: str, batch_size: int = 16,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Write ``images.npy`` and ``texts.npy``, row for row with the records file."""
    import numpy

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state = {"records_sha256": records_sha256, "encoder": encoder.info.fingerprint,
             "rows": len(records), "dim": encoder.info.dim}
    if (out / META).is_file():
        meta = read_json(out / META)
        if meta["state"] == state and all(
                file_sha256(out / f"{s}.npy") == meta[f"{s}_sha256"] for s in SIDES):
            say(f"have  {out}")
            return meta
        for name in (META, "images.npy", "texts.npy"):
            keep_old(out / name)

    texts = [embedding_text(r) for r in records]

    def read_images(rows: Sequence[int]) -> list[Any]:
        for row in rows:
            if image_checksum(root, records[row].image_path) != records[row].image_checksum:
                raise MultiDomainError(f"{records[row].record_id}: the image changed")
        return [load_image(root, records[row].image_path) for row in rows]

    seconds = {}
    for side in SIDES:
        part, mark = out / f"{side}.partial.npy", out / f"{side}.progress.json"
        done = 0
        if part.is_file() and mark.is_file():
            progress = read_json(mark)
            done = progress["done"] if progress["state"] == state else 0
        shape = (len(records), encoder.info.dim)
        rows = numpy.lib.format.open_memmap(
            part, mode="r+" if done else "w+", dtype=numpy.float32,
            **({} if done else {"shape": shape}))
        if done:
            say(f"continue {side} at {done} of {len(records)}")
        clock = time.perf_counter()
        encode = encoder.encode_images if side == "images" else encoder.encode_texts
        for start in range(done, len(records), batch_size):
            free = ram_mib()["available"]
            if free is not None and free < LOW_MEMORY_MIB:
                raise MemoryPressure(f"only {free} MB of memory are free; close programs and "
                                     "run the command again, it continues here")
            chunk = range(start, min(start + batch_size, len(records)))
            items = read_images(chunk) if side == "images" else [texts[i] for i in chunk]
            rows[start:chunk.stop] = _batch(encode, items)
            rows.flush()
            write_mark = mark.with_suffix(".new")
            write_json(write_mark, {"state": state, "done": chunk.stop})
            write_mark.replace(mark)
        seconds[side] = round(time.perf_counter() - clock, 2)
        del rows
        part.replace(out / f"{side}.npy")
        mark.unlink(missing_ok=True)
    card = gpu()
    meta = {
        "schema": "mmed.embeddings/1", "state": state, "encoder": encoder.info.to_dict(),
        "split_manifest_sha256": split_manifest_sha256, "created": utc_now(),
        "images_sha256": file_sha256(out / "images.npy"),
        "texts_sha256": file_sha256(out / "texts.npy"),
        "texts_cut": encoder.count_cut(texts), "seconds_this_run": seconds,
        "batch_size": batch_size, "peak_ram_mib": process_peak_mib(),
        "gpu_used_mib_at_end": card["used_mib"] if card else None,
    }
    write_json(out / META, meta)
    return meta


def load_embeddings(out: Path, records_sha256: str) -> tuple[Any, Any, dict[str, Any]]:
    """The two arrays, memory-mapped, after checking that they belong to these records."""
    import numpy

    out = Path(out)
    meta: Mapping[str, Any] = read_json(out / META)
    if meta["state"]["records_sha256"] != records_sha256:
        raise MultiDomainError(f"{out} was made from other records; run embed again")
    for side in SIDES:
        if file_sha256(out / f"{side}.npy") != meta[f"{side}_sha256"]:
            raise MultiDomainError(f"{out / side}.npy changed after it was written")
    images, texts = (numpy.load(out / f"{s}.npy", mmap_mode="r") for s in SIDES)
    return images, texts, dict(meta)
