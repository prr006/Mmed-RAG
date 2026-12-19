"""Synthetic fixtures for S2 — deliberately data-free.

Each fixture reproduces one *verified* quirk of the released annotation files, so
the adapter's gate can run before a single byte of FairVLMed exists. When the real
files arrive at S2-data, the same assertions run again with the true counts; only
``EXPECTED_COUNTS`` changes.
"""

from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

#: Four images mirroring the released ``use`` values and the id type mix.
IMAGE_RECORDS: list[dict] = [
    {"id": 1, "use": "training", "glaucoma": 0, "report": "No glaucoma.", "gpt4_summary": "No glaucoma.",
     "race": "White", "gender": "Male", "ethnicity": "Not Hispanic", "language": "-1"},
    {"id": "2", "use": "training", "glaucoma": 1, "report": "Suspect glaucoma.", "gpt4_summary": "Suspect glaucoma.",
     "race": "Asian", "gender": "Female", "ethnicity": "Not Hispanic", "language": "-1"},
    {"id": 8003, "use": "test", "glaucoma": 1, "report": "Glaucoma present.", "gpt4_summary": "Glaucoma present.",
     "race": "Black", "gender": "Male", "ethnicity": "Not Hispanic", "language": "-1"},
    {"id": 8004, "use": "test", "glaucoma": 0, "report": "Normal disc.", "gpt4_summary": "Normal disc.",
     "race": "Asian", "gender": "Female", "ethnicity": "Unknown", "language": "Spanish"},
]

VQA_RECORDS: list[dict] = [
    {"id": 8003, "question": "Is there glaucoma?", "answer": "Yes."},
    {"id": 8003, "question": "Is the disc normal?", "answer": "YES"},
    {"id": 8004, "question": "Is there glaucoma?", "answer": "No."},
    {"id": 8004, "question": "Is this image gradable?", "answer": "Cannot tell."},
]


@contextmanager
def temp_json(payload: list[dict], *, layout: str = "jsonl", name: str = "rec.json") -> Iterator[Path]:
    """Write ``payload`` in one of the three layouts seen in the release."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        if layout == "jsonl":
            body = "\n".join(json.dumps(r) for r in payload) + "\n"
        elif layout == "concatenated_pretty":
            body = "\n".join(json.dumps(r, indent=2) for r in payload)
        elif layout == "array":
            body = json.dumps(payload, indent=2)
        else:  # pragma: no cover
            raise ValueError(f"unknown layout {layout!r}")
        path.write_text(body, encoding="utf-8")
        yield path


def cos_sequence(*, n: int = 9, start: float = 0.9, step: float = 0.05) -> list[float]:
    """A strictly decreasing, plausible cosine list of length ``n`` within [-1, 1]."""
    return [round(start - step * i, 6) for i in range(n)]


def splus(values: list[float]) -> list[float]:
    """Apply the C1 positivity transform to a cos list, for white-box walk tests."""
    return [(1.0 + v) / 2.0 for v in values]
