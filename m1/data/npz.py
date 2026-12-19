"""S1 — reading NPZ structure and small values with the standard library only.

Why this exists
---------------
The S1 audit must answer questions about 10,000 ``.npz`` files — member names, array
shapes, dtypes, and a handful of scalar labels — without NumPy, because this project has
no third-party dependencies (D29) and installing one to *inspect* data would violate the
constraint that produced the whole reference implementation.

An ``.npz`` is just a ZIP of ``.npy`` files, and a ``.npy`` is a short header (magic,
version, a Python dict) followed by raw bytes. Both are readable with :mod:`zipfile`,
:mod:`struct` and :mod:`ast`, which is all that is used here.

Deliberate limits
-----------------
* Only the **header** is parsed for every member. Pixel payloads are never read, so a
  10,000-file audit touches kilobytes per file, not megabytes.
* Array *values* are decoded only for arrays of at most :data:`SMALL_ARRAY` elements —
  enough for a label, a shape vector or a scalar key, never for an image.
* No interpretation is attached to a member name. This module reports what is there;
  deciding what it *means* belongs to :mod:`m1.data.audit`, and guessing is forbidden.
"""

from __future__ import annotations

import ast
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

from m1.data.schema import M1Error

#: Elements above this are never decoded — headers only.
SMALL_ARRAY = 64

MAGIC = b"\x93NUMPY"

#: numpy typestr -> struct code. Endianness is applied separately.
_STRUCT_CODES: dict[str, str] = {
    "i1": "b",
    "u1": "B",
    "i2": "h",
    "u2": "H",
    "i4": "i",
    "u4": "I",
    "i8": "q",
    "u8": "Q",
    "f4": "f",
    "f8": "d",
    "b1": "?",
}


class NpzError(M1Error):
    """An NPZ or NPY member could not be read as declared."""


@dataclass(frozen=True, slots=True)
class NpyHeader:
    """The parsed header of one ``.npy`` member."""

    descr: str
    shape: tuple[int, ...]
    fortran_order: bool

    @property
    def dtype(self) -> str:
        """numpy-style typestr including byte order, e.g. ``<u1`` or ``|u1``."""
        return self.descr

    @property
    def kind(self) -> str:
        """The order-independent type, e.g. ``u1``. This is what varies legitimately."""
        return self.descr[1:] if self.descr[:1] in "<>|=" else self.descr

    @property
    def size(self) -> int:
        product = 1
        for dim in self.shape:
            product *= dim
        return product

    def label(self) -> str:
        return f"{'/'.join(str(d) for d in self.shape)}:{self.kind}"


@dataclass(frozen=True, slots=True)
class Member:
    """One array inside an NPZ."""

    name: str
    header: NpyHeader

    @property
    def label(self) -> str:
        return self.header.label()


@dataclass(frozen=True, slots=True)
class NpzFile:
    """Structure of one ``.npz``: member names and their headers."""

    path: Path
    members: tuple[Member, ...] = field(default_factory=tuple)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(m.name for m in self.members)

    def member(self, name: str) -> Member:
        for item in self.members:
            if item.name == name:
                return item
        raise NpzError(f"{self.path.name}: no member {name!r}; have {list(self.names)}")

    def schema(self) -> dict[str, str]:
        """member name -> ``shape:kind`` (byte order deliberately dropped)."""
        return {m.name: m.label for m in self.members}


def parse_npy_header(raw: bytes) -> NpyHeader:
    """Parse a ``.npy`` header from the first bytes of a member."""
    if len(raw) < 10 or not raw.startswith(MAGIC):
        raise NpzError("not a .npy stream (bad magic)")
    major = raw[6]
    offset = 8
    if major >= 3:
        raise NpzError(f"unsupported .npy format version {raw[6]}.{raw[7]}")
    if major == 1:
        (header_len,) = struct.unpack("<H", raw[offset:offset + 2])
        offset += 2
    else:
        (header_len,) = struct.unpack("<I", raw[offset:offset + 4])
        offset += 4
    text = raw[offset:offset + header_len].decode("latin1").strip()
    try:
        spec = ast.literal_eval(text)
    except (ValueError, SyntaxError) as exc:                       # pragma: no cover - corrupt file
        raise NpzError(f"unreadable .npy header: {exc}") from None
    if not isinstance(spec, dict) or not {"descr", "shape"} <= set(spec):
        raise NpzError(f".npy header missing keys: {sorted(spec) if isinstance(spec, dict) else spec}")
    shape = spec["shape"]
    if not isinstance(shape, tuple):
        shape = (shape,)
    return NpyHeader(
        descr=str(spec["descr"]),
        shape=tuple(int(dim) for dim in shape),
        fortran_order=bool(spec.get("fortran_order", False)),
    )


def _header_bytes(zf: zipfile.ZipFile, name: str, *, limit: int = 4096) -> bytes:
    with zf.open(name) as handle:
        return handle.read(limit)


def read_npz(path: str | Path, *, max_members: int = 64) -> NpzFile:
    """Read every member header of one NPZ. Payloads are not read."""
    target = Path(path)
    try:
        with zipfile.ZipFile(target) as zf:
            members = []
            for index, info in enumerate(zf.infolist()):
                if info.is_dir() or index >= max_members:
                    continue
                if not info.filename.lower().endswith(".npy"):
                    continue
                members.append(Member(name=info.filename, header=parse_npy_header(_header_bytes(zf, info.filename))))
    except (zipfile.BadZipFile, OSError) as exc:
        raise NpzError(f"{target.name}: unreadable NPZ ({exc})") from None
    return NpzFile(path=target, members=tuple(members))


def read_small_array(path: str | Path, member: str, *, limit: int = SMALL_ARRAY) -> tuple:
    """Decode a small member's values (labels, shapes, scalars). Refuses large ones."""
    target = Path(path)
    with zipfile.ZipFile(target) as zf:
        raw = _header_bytes(zf, member)
        header = parse_npy_header(raw)
        if header.size > limit:
            raise NpzError(
                f"{target.name}:{member} has {header.size} elements (> {limit}); "
                "refusing to decode a payload in an audit"
            )
        major = raw[6]
        length_bytes = 2 if major == 1 else 4
        prefix_len = 6 + 2 + length_bytes
        header_len = struct.unpack("<H" if major == 1 else "<I", raw[8:prefix_len])[0]
        # The payload starts at the next 64-byte boundary after the header (npy spec).
        # Fall back to the unaligned offset if the data cannot possibly be there: a writer
        # that mis-aligned its header should still be readable, and readable-but-reported
        # beats silently returning the wrong bytes.
        aligned = ((prefix_len + header_len + 63) // 64) * 64
        with zf.open(member) as handle:
            payload = handle.read()
    code = _STRUCT_CODES.get(header.kind)
    if code is None:
        raise NpzError(f"{target.name}:{member} dtype {header.descr!r} is not decodable here")
    width = struct.calcsize(code)
    need = header.size * width
    start = aligned if aligned + need <= len(payload) else prefix_len
    body = payload[start:]
    if len(body) < need:
        raise NpzError(f"{target.name}:{member} payload is {len(body)} bytes, need {need}")
    endian = "<" if header.descr[:1] in "<|=" else ">"
    return tuple(struct.unpack(f"{endian}{header.size}{code}", body[:need]))


def iter_npz(paths: Sequence[Path]) -> Iterator[NpzFile]:
    for path in paths:
        yield read_npz(path)


#: dtypes that may legitimately differ between files for the *same* member: unsigned
#: integer widths. Age is stored as U1 in two files and U2 in the other 9,998 — a real
#: property of the release, not corruption. Anything else changing is a defect.
WIDTH_VARIABLE_KINDS: frozenset[str] = frozenset({"u1", "u2", "u4", "u8"})


def kind_width(kind: str) -> int:
    return int(kind[1:])
