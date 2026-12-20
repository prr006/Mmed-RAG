"""Decode FairVLMed NPZ members with the standard library only.

Reuses :mod:`m1.data.npz` for header parsing (v1/v2/v3, bounds, refusals) and
adds the two decoders the application needs that the S1 audit deliberately
does not have:

* :func:`read_image_member` — a full ``slo_fundus`` payload (664×512 uint8),
  the only large read in the application, done on demand and cached by the
  service layer, never at startup;
* :func:`read_text_member` — the small ``<U`` demographic strings the audit
  refuses (it only ever decodes numbers, on purpose).

Every failure raises :class:`ImageReadError` with the file and member named —
no partial images, no guessed dtypes, no silent coercion.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from m1.data.npz import (
    MAX_HEADER_BYTES,
    NpzError,
    declared_header_len,
    parse_npy_header,
)

#: Anything larger than this is not an image this application will decode.
MAX_IMAGE_BYTES = 32 * 1024 * 1024

#: Demographic strings are tiny; anything beyond this is refused.
MAX_TEXT_BYTES = 4096


class ImageReadError(RuntimeError):
    """An NPZ member is missing, malformed, or not of the expected shape."""


def _member_payload(zf: zipfile.ZipFile, member: str, *, cap: int) -> tuple[bytes, object]:
    """Raw ``.npy`` bytes for one member (header + payload), capped."""
    try:
        info = zf.getinfo(member)
    except KeyError:
        raise ImageReadError(f"no member {member!r} (have {sorted(n for n in zf.namelist())[:8]}…)")
    if info.file_size > cap + MAX_HEADER_BYTES:
        raise ImageReadError(
            f"member {member!r} is {info.file_size} bytes — over the {cap} byte cap"
        )
    with zf.open(info) as handle:
        return handle.read(cap + MAX_HEADER_BYTES), info


def _payload_body(raw: bytes, size: int, width: int) -> bytes:
    """The data block of an ``.npy`` stream (64-byte aligned per spec)."""
    major, _, prefix_len, header_len = declared_header_len(raw)
    need = size * width
    aligned = ((prefix_len + header_len + 63) // 64) * 64
    start = aligned if aligned + need <= len(raw) - 0 else prefix_len + header_len
    # `raw` was read with slack; prefer the aligned offset, fall back to packed.
    if aligned + need <= len(raw):
        body = raw[aligned:aligned + need]
    else:
        body = raw[prefix_len + header_len:prefix_len + header_len + need]
    if len(body) < need:
        raise ImageReadError(f"payload is {len(body)} bytes, need {need}")
    _ = start  # documented preference is applied above; keep major for clarity
    return body


def read_image_member(path: str | Path, member: str = "slo_fundus") -> tuple[int, int, bytes]:
    """Return ``(width, height, raw uint8 pixels)`` for a 2-D ``u1`` member."""
    target = Path(path)
    name = member if member.endswith(".npy") else f"{member}.npy"
    try:
        with zipfile.ZipFile(target) as zf:
            raw, _ = _member_payload(zf, name, cap=MAX_IMAGE_BYTES)
    except zipfile.BadZipFile as exc:
        raise ImageReadError(f"{target.name}: not a valid NPZ ({exc})") from None
    except OSError as exc:
        raise ImageReadError(f"{target.name}: unreadable ({exc})") from None
    try:
        header = parse_npy_header(raw)
    except NpzError as exc:
        raise ImageReadError(f"{target.name}:{name}: {exc}") from None
    if header.kind != "u1":
        raise ImageReadError(
            f"{target.name}:{name}: dtype {header.descr!r} is not uint8 — "
            "refusing to reinterpret pixel bytes"
        )
    if header.fortran_order:
        raise ImageReadError(
            f"{target.name}:{name}: fortran_order=True — column-major pixels are not "
            "what this viewer renders"
        )
    if len(header.shape) != 2:
        raise ImageReadError(
            f"{target.name}:{name}: shape {header.shape} is not a 2-D image"
        )
    height, width = header.shape
    if height < 1 or width < 1 or height * width > MAX_IMAGE_BYTES:
        raise ImageReadError(f"{target.name}:{name}: implausible image shape {header.shape}")
    body = _payload_body(raw, header.size, 1)
    return int(width), int(height), body


def read_text_member(path: str | Path, member: str) -> str:
    """Decode a small ``<U``/``|S`` member (one string, or one per element)."""
    target = Path(path)
    name = member if member.endswith(".npy") else f"{member}.npy"
    try:
        with zipfile.ZipFile(target) as zf:
            raw, _ = _member_payload(zf, name, cap=MAX_TEXT_BYTES)
    except zipfile.BadZipFile as exc:
        raise ImageReadError(f"{target.name}: not a valid NPZ ({exc})") from None
    except OSError as exc:
        raise ImageReadError(f"{target.name}: unreadable ({exc})") from None
    try:
        header = parse_npy_header(raw)
    except NpzError as exc:
        raise ImageReadError(f"{target.name}:{name}: {exc}") from None
    descr = header.descr.strip("'\"")
    if header.kind.startswith("U"):
        try:
            chars = int(header.kind[1:])
        except ValueError:
            raise ImageReadError(f"{target.name}:{name}: odd unicode dtype {descr!r}") from None
        width = chars * 4
        body = _payload_body(raw, header.size, width)
        values = [
            body[i * width:(i + 1) * width].decode("utf-32-le").rstrip("\x00")
            for i in range(header.size)
        ]
    elif header.kind.startswith("S"):
        try:
            chars = int(header.kind[1:])
        except ValueError:
            raise ImageReadError(f"{target.name}:{name}: odd bytes dtype {descr!r}") from None
        body = _payload_body(raw, header.size, chars)
        values = [
            body[i * chars:(i + 1) * chars].decode("latin1").rstrip("\x00")
            for i in range(header.size)
        ]
    else:
        raise ImageReadError(
            f"{target.name}:{name}: dtype {descr!r} is not text — "
            "use m1.data.npz.read_small_array for numbers"
        )
    if not values:
        raise ImageReadError(f"{target.name}:{name}: empty text member")
    if len(values) == 1:
        return values[0]
    return ", ".join(v for v in values if v)


def read_numeric_member(path: str | Path, member: str) -> tuple:
    """Numeric scalar/small array via the audited S1 decoder."""
    from m1.data.npz import read_small_array

    try:
        return read_small_array(path, member if member.endswith(".npy") else f"{member}.npy")
    except NpzError as exc:
        raise ImageReadError(str(exc)) from None
