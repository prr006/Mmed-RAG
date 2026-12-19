"""S1 — reading NPZ structure and small values with the standard library only.

Why this exists
---------------
The S1 audit must answer questions about thousands of ``.npz`` files — member names, array
shapes, dtypes, and a handful of scalar labels — without NumPy, because this project has no
third-party dependencies (D29) and installing one to *inspect* data would violate the
constraint that produced the whole reference implementation.

An ``.npz`` is a ZIP of ``.npy`` files, and a ``.npy`` is a short header (magic, version, a
Python dict) followed by raw bytes. Both are readable with :mod:`zipfile`, :mod:`struct` and
:mod:`ast`, which is all that is used here.

Format coverage (all three on-disk versions, verified in G-DATA)
----------------------------------------------------------------
* **v1** — ``\\x93NUMPY`` + 2-byte minor, ``uint16`` header length, latin-1 header.
* **v2** — same magic, ``uint32`` header length, latin-1 header. Used when the header exceeds
  64 KiB, which a structured dtype or long field names can cause.
* **v3** — same magic, ``uint32`` header length, **UTF-8** header (field names may be non-ASCII).

Deliberate limits
-----------------
* Only the **header** is parsed for every member. A payload is decoded only for arrays of at
  most :data:`SMALL_ARRAY` elements, so an audit of 10,000 files reads kilobytes per file.
* Header length is bounded by :data:`MAX_HEADER_BYTES`. A declared length beyond that is treated
  as a malformed file rather than an allocation request.
* No interpretation is attached to a member name. This module reports what is there; deciding
  what it *means* belongs to :mod:`m1.data.audit`, and guessing is forbidden.
"""

from __future__ import annotations

import ast
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from m1.data.schema import M1Error

#: Elements above this are never decoded — headers only.
SMALL_ARRAY = 64

#: A legitimate ``.npy`` header is well under 10 KiB. This bound exists so a corrupt or hostile
#: file cannot make the audit allocate a gigabyte because a length field said so.
MAX_HEADER_BYTES = 1 << 20

#: Members above this are treated as malformed rather than as a 65th quietly ignored array.
MAX_MEMBERS = 1024

MAGIC = b"\x93NUMPY"

#: numpy typestr -> struct code. Byte order is applied separately.
_STRUCT_CODES: dict[str, str] = {
    "i1": "b",
    "u1": "B",
    "i2": "h",
    "u2": "H",
    "i4": "i",
    "u4": "I",
    "i8": "q",
    "u8": "Q",
    "f2": "e",     # float16 — struct's 'e' is exactly IEEE half precision
    "f4": "f",
    "f8": "d",
    "b1": "?",
}

#: Kinds we can decode to values. Anything else (unicode, bytes, void, structured) is reported
#: structurally and refused for value reads — never guessed at. This is also the set a label
#: member may come from: a label is a number in this release.
NUMERIC_KINDS: frozenset[str] = frozenset(_STRUCT_CODES)

#: Unsigned integer kinds. Their *width* may legitimately differ between files for the same
#: member. Whether that is allowed for a particular member is a dataset-policy question and lives
#: in :mod:`m1.data.audit`; this set only describes the format.
WIDTH_VARIABLE_KINDS: frozenset[str] = frozenset({"u1", "u2", "u4", "u8"})

#: Leading character of a numpy typestr -> the family it belongs to. Two kinds in different
#: families are different representations, not different widths, and must never be conflated:
#: ``<U2`` (Unicode text) and ``<u2`` (a 16-bit integer) are not the same array.
_KIND_FAMILIES: Mapping[str, str] = {
    "u": "unsigned",
    "i": "integer",
    "f": "float",
    "U": "unicode",
    "S": "bytes",
    "b": "bool",
}


class NpzError(M1Error):
    """An NPZ or NPY member could not be read as declared."""


@dataclass(frozen=True, slots=True)
class NpyHeader:
    """The parsed header of one ``.npy`` member."""

    descr: str                      # repr of the ``descr`` field; lists for structured dtypes
    shape: tuple[int, ...]
    fortran_order: bool
    version: tuple[int, int] = (1, 0)

    @property
    def structured(self) -> bool:
        """True for a structured (record) dtype, whose ``descr`` is a list of (name, type)."""
        return self.descr.lstrip().startswith("[")

    @property
    def dtype(self) -> str:
        """numpy-style typestr including byte order, e.g. ``<u1`` or ``|u1``."""
        return self.descr

    @property
    def kind(self) -> str:
        """Order-independent type: ``u1``, ``f8``, ``S5``, ``structured``..."""
        if self.structured:
            return "structured"
        text = self.descr.strip().strip("'\"")
        if text[:1] in "<>|=":
            return text[1:]
        return text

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
    duplicates: tuple[str, ...] = ()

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


# --------------------------------------------------------------------------- #
# Header parsing — v1, v2 and v3
# --------------------------------------------------------------------------- #
def header_prefix(raw: bytes) -> tuple[int, int, int]:
    """``(major, minor, prefix_len)`` for the first bytes of a ``.npy`` stream."""
    if len(raw) < 8 or not raw.startswith(MAGIC):
        raise NpzError("not a .npy stream (bad magic)")
    major, minor = raw[6], raw[7]
    if major == 1:
        prefix = 10                                  # magic(6) + version(2) + uint16 length
    elif major in (2, 3):
        prefix = 12                                  # magic(6) + version(2) + uint32 length
    else:
        raise NpzError(f"unsupported .npy format version {major}.{minor}")
    return major, minor, prefix


def declared_header_len(raw: bytes) -> tuple[int, int, int, int]:
    """``(major, minor, prefix_len, header_len)`` without reading the header body."""
    major, minor, prefix = header_prefix(raw)
    if len(raw) < prefix:
        raise NpzError("truncated .npy header length field")
    fmt = "<H" if major == 1 else "<I"
    (length,) = struct.unpack(fmt, raw[8:prefix])
    if length > MAX_HEADER_BYTES:
        raise NpzError(f"declared .npy header length {length} exceeds {MAX_HEADER_BYTES} (malformed)")
    return major, minor, prefix, length


def parse_npy_header(raw: bytes) -> NpyHeader:
    """Parse a ``.npy`` header. Supports format versions 1, 2 and 3."""
    major, minor, prefix, header_len = declared_header_len(raw)
    if len(raw) < prefix + header_len:
        raise NpzError(f"truncated .npy header: declared {header_len} bytes, have {len(raw) - prefix}")
    text = raw[prefix:prefix + header_len]
    try:
        decoded = text.decode("utf-8" if major >= 3 else "latin1")
    except UnicodeDecodeError:                        # v3 field names must be UTF-8
        raise NpzError(f"undecodable .npy header (version {major}.{minor})") from None
    try:
        spec = ast.literal_eval(decoded.strip())
    except (ValueError, SyntaxError) as exc:
        raise NpzError(f"unreadable .npy header: {exc}") from None
    if not isinstance(spec, dict) or not {"descr", "shape"} <= set(spec):
        raise NpzError(f".npy header missing keys: {sorted(spec) if isinstance(spec, dict) else spec}")
    shape = spec["shape"]
    if not isinstance(shape, tuple):
        shape = (shape,)
    try:
        shape = tuple(int(dim) for dim in shape)
    except (TypeError, ValueError):
        raise NpzError(f".npy header has a non-integer shape {shape!r}") from None
    if any(dim < 0 for dim in shape):
        raise NpzError(f".npy header has a negative dimension {shape}")
    return NpyHeader(
        descr=repr(spec["descr"]),
        shape=shape,
        fortran_order=bool(spec.get("fortran_order", False)),
        version=(major, minor),
    )


def _header_bytes(zf: zipfile.ZipFile, name: str) -> bytes:
    """Read exactly as much of a member as its declared header needs — never more."""
    with zf.open(name) as handle:
        prefix = handle.read(12)
        try:
            _, _, prefix_len, header_len = declared_header_len(prefix)
        except NpzError:
            return prefix                       # let the caller raise with better context
        need = prefix_len + header_len
        return prefix + handle.read(max(0, need - len(prefix)))


def read_npz(path: str | Path, *, max_members: int = MAX_MEMBERS) -> NpzFile:
    """Read every member header of one NPZ. Payloads are not read."""
    target = Path(path)
    members: list[Member] = []
    seen: dict[str, int] = {}
    try:
        with zipfile.ZipFile(target) as zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".npy"):
                    continue
                seen[info.filename] = seen.get(info.filename, 0) + 1
                if len(members) >= max_members:
                    raise NpzError(
                        f"{target.name}: more than {max_members} array members; "
                        "refusing to audit a file this shape"
                    )
                try:
                    header = parse_npy_header(_header_bytes(zf, info.filename))
                except NpzError as exc:
                    raise NpzError(f"{target.name}:{info.filename}: {exc}") from None
                members.append(Member(name=info.filename, header=header))
    except zipfile.BadZipFile as exc:
        raise NpzError(f"{target.name}: not a valid ZIP/NPZ ({exc})") from None
    except OSError as exc:
        raise NpzError(f"{target.name}: unreadable ({exc})") from None
    duplicates = tuple(sorted(name for name, count in seen.items() if count > 1))
    return NpzFile(path=target, members=tuple(members), duplicates=duplicates)


def read_small_array(path: str | Path, member: str, *, limit: int = SMALL_ARRAY) -> tuple:
    """Decode a small member's values (labels, shapes, scalars). Refuses large ones.

    Text, bytes, void and structured members are refused rather than interpreted: a label is a
    number in this release, and coercing anything else would be a guess.
    """
    target = Path(path)
    try:
        zf = zipfile.ZipFile(target)
    except zipfile.BadZipFile as exc:
        raise NpzError(f"{target.name}: not a valid ZIP/NPZ ({exc})") from None
    except OSError as exc:
        raise NpzError(f"{target.name}: unreadable ({exc})") from None
    with zf:
        try:
            raw = _header_bytes(zf, member)
        except KeyError:
            raise NpzError(f"{target.name}: no member {member!r}") from None
        header = parse_npy_header(raw)
        if header.size > limit:
            raise NpzError(
                f"{target.name}:{member} has {header.size} elements (> {limit}); "
                "refusing to decode a payload in an audit"
            )
        code = _STRUCT_CODES.get(header.kind)
        if code is None:
            raise NpzError(
                f"{target.name}:{member} dtype {header.descr!r} is not a numeric type this audit decodes"
            )
        width = struct.calcsize(code)
        need = header.size * width
        # The payload begins at the next 64-byte boundary after the header (npy spec). Fall back
        # to the unaligned offset when the data cannot be there, so a slightly misaligned writer
        # is still readable — and readable-but-reported beats silently wrong bytes.
        major, _, prefix_len, header_len = declared_header_len(raw)
        aligned = ((prefix_len + header_len + 63) // 64) * 64
        with zf.open(member) as handle:
            payload = handle.read()
    start = aligned if aligned + need <= len(payload) else prefix_len + header_len
    body = payload[start:]
    if len(body) < need:
        raise NpzError(f"{target.name}:{member} payload is {len(body)} bytes, need {need}")
    endian = "<" if header.descr.strip("'\"")[:1] in "<|=" else ">"
    return tuple(struct.unpack(f"{endian}{header.size}{code}", body[:need]))


def iter_npz(paths: Sequence[Path]) -> Iterator[NpzFile]:
    for path in paths:
        yield read_npz(path)


def kind_family(kind: str) -> str:
    """The representation family of a dtype kind: ``unsigned``, ``unicode``, ``structured``...

    ``U2`` is Unicode text and ``u2`` is a 16-bit integer. They are not interchangeable, and a
    member that changed from one to the other has not changed width — it has changed type.
    """
    if kind == "structured":
        return "structured"
    if not kind:
        return "unknown"
    return _KIND_FAMILIES.get(kind[:1], kind)


def kind_width(kind: str) -> int:
    """Width of a dtype kind in elements/characters, or ``0`` when it has no comparable width.

    Numeric widths are bit counts (``u2`` -> 2); Unicode and byte-string widths are character
    counts (``U2`` -> 2, i.e. two UTF-32 code points). Structured and unknown kinds have no single
    width and return ``0``, which the caller must treat as "not comparable" rather than "zero".
    """
    if kind == "structured":
        return 0
    digits = kind[1:]
    return int(digits) if digits.isdigit() else 0
