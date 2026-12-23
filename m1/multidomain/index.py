"""FAISS indexes on the CPU: one pair per domain, and optionally one over all domains.

A pair is an image index and a text index over the same rows, so a query of either kind can
search either side. Only training records are ever added, and that is checked again here.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from m1.multidomain.encoders import require_same_encoder
from m1.multidomain.prepare import file_sha256, utc_now
from m1.multidomain.schema import (
    EMBEDDING_TEXT_VERSION, MultiDomainError, UnifiedRecord, keep_old, read_json, read_jsonl,
    write_json, write_jsonl,
)
from m1.multidomain.splits import LeakageError, leakage

META, ROWS = "index.json", "rows.jsonl"
UNIFIED = "all"
INDEX_VERSION = "mmed.index/1"


class IndexProblem(MultiDomainError):
    """An index is missing, damaged or belongs to something else."""


@dataclass(frozen=True)
class Part:
    """One prepared dataset with its vectors, as handed to :func:`build`."""

    records: Sequence[UnifiedRecord]
    images: Any
    texts: Any
    embeddings: Mapping[str, Any]
    split_manifest: Mapping[str, Any]
    records_sha256: str
    substitute: bool
    root: str


def _faiss() -> Any:
    try:
        import faiss
    except ImportError:
        raise IndexProblem("faiss is not installed: pip install faiss-cpu") from None
    return faiss


def _write(faiss: Any, index: Any, path: Path) -> None:
    # Python writes the file: FAISS itself cannot open a path with non-ASCII characters.
    keep_old(path)
    path.write_bytes(faiss.serialize_index(index).tobytes())


def _read(faiss: Any, path: Path) -> Any:
    import numpy

    return faiss.deserialize_index(numpy.frombuffer(path.read_bytes(), numpy.uint8))


def build(name: str, parts: Sequence[Part], out: Path, *,
          across: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write the two indexes, their row list and their metadata.

    ``across`` is the report of the check between datasets. An index over several datasets
    leaves out the training records it sets aside, because one of the other datasets holds
    the same picture back for validation or testing.
    """
    import numpy

    faiss, out = _faiss(), Path(out)
    if not parts:
        raise IndexProblem(f"nothing to index for {name}")
    encoder = parts[0].embeddings["encoder"]
    several = len({part.records[0].dataset for part in parts}) > 1
    tied = across["set_aside"] if several and across else {}
    left_out: list[str] = []
    images, texts, rows = [], [], []
    for part in parts:
        require_same_encoder(part.embeddings["encoder"], encoder)
        if part.embeddings["split_manifest_sha256"] != part.split_manifest["sha256"]:
            raise IndexProblem("the vectors were made with another split")
        if found := leakage(part.records, part.split_manifest):
            raise LeakageError("; ".join(found[:5]))
        train = [i for i, r in enumerate(part.records) if r.split == "train"]
        chosen = [i for i in train if part.records[i].record_id not in tied]
        left_out += [n for i in train if (n := part.records[i].record_id) in tied]
        images.append(numpy.asarray(part.images[chosen]))
        texts.append(numpy.asarray(part.texts[chosen]))
        groups = part.split_manifest["assignments"]
        rows += [{**part.records[i].to_dict(), "root": part.root,
                  "group": groups[part.records[i].record_id]["group"]} for i in chosen]
    if any(row["split"] != "train" for row in rows):
        raise LeakageError("a held-out record would be indexed")
    if not rows:
        raise IndexProblem(f"{name}: there is no training record")
    out.mkdir(parents=True, exist_ok=True)
    for side, blocks in (("images", images), ("texts", texts)):
        index = faiss.IndexFlatIP(encoder["dim"])
        index.add(numpy.ascontiguousarray(numpy.concatenate(blocks), numpy.float32))
        _write(faiss, index, out / f"{side}.faiss")
    write_jsonl(out / ROWS, rows)
    meta = {
        "schema": INDEX_VERSION, "name": name, "encoder": encoder,
        "encoder_checkpoint_sha256": encoder["checkpoint_sha256"],
        "preprocessing": encoder["preprocessing"], "embedding_text": EMBEDDING_TEXT_VERSION,
        "dim": encoder["dim"], "count": len(rows), "metric": "cosine (inner product, unit rows)",
        "domains": dict(Counter(r["domain"] for r in rows)),
        "datasets": dict(Counter(r["dataset"] for r in rows)),
        "text_types": dict(Counter(r["text_type"] for r in rows)),
        "substitute_data": any(p.substitute for p in parts), "splits": ["train"],
        "sources": [{"dataset": p.records[0].dataset, "records_sha256": p.records_sha256,
                     "split_manifest_sha256": p.split_manifest["sha256"],
                     "images_sha256": p.embeddings["images_sha256"],
                     "texts_sha256": p.embeddings["texts_sha256"]} for p in parts],
        "across_datasets": None if not several else {
            "checked": across is not None, "left_out": left_out,
            "pairs": len(across["pairs"]) if across else None},
        "files": {f: file_sha256(out / f) for f in ("images.faiss", "texts.faiss", ROWS)},
        "faiss": faiss.__version__, "created": utc_now(),
    }
    write_json(out / META, meta)
    return meta


class DomainIndex:
    """A loaded index pair that answers searches."""

    def __init__(self, folder: Path) -> None:
        faiss, folder = _faiss(), Path(folder)
        if not (folder / META).is_file():
            raise IndexProblem(f"no index in {folder}; run the index command")
        self.meta = read_json(folder / META)
        for name, digest in self.meta["files"].items():
            if file_sha256(folder / name) != digest:
                raise IndexProblem(f"{folder / name} changed after it was built")
        self.rows = read_jsonl(folder / ROWS)
        self._sides = {s: _read(faiss, folder / f"{s}.faiss") for s in ("images", "texts")}
        for side, index in self._sides.items():
            if (index.ntotal, index.d) != (len(self.rows), self.meta["dim"]):
                raise IndexProblem(f"{folder}: the {side} index and its rows do not match")

    def search(
        self, vector: Any, side: str, k: int, *, leave_out: Collection[int] = ()
    ) -> list[tuple[int, float]]:
        """The ``k`` best rows as (row, cosine), ties in row order."""
        import numpy

        if side not in self._sides:
            raise ValueError(f"side must be images or texts, not {side!r}")
        if k < 1:
            raise ValueError("k must be at least 1")
        query = numpy.asarray(vector, numpy.float32).reshape(1, -1)
        if query.shape[1] != self.meta["dim"]:
            raise IndexProblem(f"the query has {query.shape[1]} values, "
                              f"the index {self.meta['dim']}")
        depth = min(k + len(leave_out), len(self.rows))
        scores, rows = self._sides[side].search(query, depth)
        found = [(int(r), float(s)) for r, s in zip(rows[0], scores[0])
                 if r >= 0 and int(r) not in leave_out]
        return sorted(found, key=lambda hit: (-hit[1], hit[0]))[:k]
