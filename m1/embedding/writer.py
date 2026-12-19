"""Minimal ``.npy`` writer for float32 matrices (S4.3a/b).

Stdlib only, deliberately: the extraction tool runs on the operator's machine where
numpy exists, but writing the payload through ``struct`` means the file layout is
the same one :mod:`m1.embedding.artifacts` reads and can be produced *and* verified in
the numpy-free gate suite. A format written by one library and parsed by another is
how silent layout mismatches happen.

The output is v1.0, C order, little-endian ``<f4`` — exactly what ``parse_npy_header``
expects and what the S4.0 reader refuses when it is anything else.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Sequence

MAGIC = b"\x93NUMPY"


def npy_bytes(rows: Sequence[Sequence[float]]) -> bytes:
    """Serialise a float32 matrix as a v1.0 ``.npy`` byte string."""
    matrix = [list(row) for row in rows]
    count = len(matrix)
    dim = len(matrix[0]) if matrix else 0
    for index, row in enumerate(matrix):
        if len(row) != dim:
            raise ValueError(f"row {index} has {len(row)} values, expected {dim}")
    header = "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d), }" % (count, dim)
    padding = 16 - ((10 + len(header) + 1) % 16)
    full_header = (header + " " * padding + "\n").encode("latin1")
    payload = b"".join(struct.pack(f"<{dim}f", *row) for row in matrix)
    return MAGIC + bytes([1, 0]) + struct.pack("<H", len(full_header)) + full_header + payload


def write_npy_f32(path: str | Path, rows: Sequence[Sequence[float]]) -> Path:
    """Write a float32 matrix to ``path``, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(npy_bytes(rows))
    return target
