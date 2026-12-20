"""Minimal PNG writer — grayscale 8-bit, standard library only.

Why hand-rolled: Pillow is a heavyweight dependency for one job, and the
application must run on the user's existing ``.venv-s4`` with *minimal
documented dependencies*. A 2-D uint8 buffer becomes a valid PNG (color type
0, bit depth 8, filter 0) with one ``zlib`` compress and four CRCs.

Thumbnails are a box-downsample by an integer factor (nearest neighbour,
exact 2× for 664×512 → 332×256) — no interpolation, no colour shifts.
"""

from __future__ import annotations

import struct
import zlib

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def encode_grayscale_png(width: int, height: int, pixels: bytes) -> bytes:
    """Encode an 8-bit grayscale buffer as a PNG byte string."""
    if width < 1 or height < 1:
        raise ValueError(f"invalid image size {width}x{height}")
    if len(pixels) != width * height:
        raise ValueError(
            f"pixel buffer is {len(pixels)} bytes, expected {width * height}"
        )
    # One filter byte (0 = None) per scanline, then the raw rows.
    stride = width
    raw = bytearray()
    for row in range(height):
        raw.append(0)
        start = row * stride
        raw += pixels[start:start + stride]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(bytes(raw), 6)
    return PNG_MAGIC + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def box_downsample(width: int, height: int, pixels: bytes, factor: int) -> tuple[int, int, bytes]:
    """Nearest-neighbour downsample by an integer ``factor`` (>=1)."""
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    if factor == 1:
        return width, height, pixels
    if len(pixels) != width * height:
        raise ValueError(f"pixel buffer is {len(pixels)} bytes, expected {width * height}")
    out_w = max(1, width // factor)
    out_h = max(1, height // factor)
    out = bytearray(out_w * out_h)
    for oy in range(out_h):
        sy = oy * factor
        src_row = sy * width
        dst_row = oy * out_w
        for ox in range(out_w):
            out[dst_row + ox] = pixels[src_row + ox * factor]
    return out_w, out_h, bytes(out)


def thumbnail_png(width: int, height: int, pixels: bytes, *, target_width: int = 340) -> bytes:
    """PNG thumbnail with width ≈ ``target_width`` (integer factor only)."""
    factor = max(1, round(width / target_width))
    tw, th, tp = box_downsample(width, height, pixels, factor)
    return encode_grayscale_png(tw, th, tp)


def decode_png_size(png: bytes) -> tuple[int, int]:
    """Read ``(width, height)`` from a PNG's IHDR — used by tests to verify."""
    if not png.startswith(PNG_MAGIC):
        raise ValueError("not a PNG (bad magic)")
    length, kind = struct.unpack(">I4s", png[8:16])
    if kind != b"IHDR" or length != 13:
        raise ValueError("PNG missing IHDR")
    width, height = struct.unpack(">II", png[16:24])
    return width, height
