"""PIL-based PNG decoding for file-image datasets (WP-β1).

The app/tool layer owns codecs (D21: ``m1`` never imports ``app``); this
module is the decoder injected into ``IUxrayAdapter(file_decoder=...)`` /
``FileImageProvider`` for IU-Xray. Pillow is imported lazily: this module
imports cleanly without it, and :func:`read_png_rgb` refuses by name when
the dependency is absent.

Decoder contract (deterministic):

* input must be a real PNG file (header format ``PNG``), at most
  ``MAX_PNG_BYTES`` on disk and ``MAX_PIXELS`` pixels — anything else is
  refused before pixel decoding (decompression-bomb guard);
* source modes ``1/L/LA/P/RGB/RGBA/PA`` (all 8-bit) are accepted; 16-bit
  and float modes are refused rather than silently clipped/rescaled;
* pixels are converted with PIL ``convert("RGB")`` semantics — grayscale
  replicates into all three channels, alpha is *discarded* (never
  composited) — and returned as row-major RGB24 ``uint8`` bytes;
* corrupt/truncated files refuse naming the file. No partial image is
  ever returned, and there is no fallback image, ever.

The payload (:class:`DecodedPng`) exposes ``shape=(rows, cols, 3)`` and
``dtype="uint8"`` so the platform provider validates the decoded layout
against the dataset spec (IU-Xray declares channel-last RGB, ``HWC``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: Anything larger than this on disk is not an image this decoder accepts
#: (mirrors the NPZ reader's 32 MiB cap in ``app.npz_image``).
MAX_PNG_BYTES = 32 * 1024 * 1024

#: Decompression-bomb ceiling: refused from the header, before decoding.
MAX_PIXELS = 64_000_000

#: 8-bit source modes PIL can convert to RGB24 without bit-depth surgery.
_SUPPORTED_MODES = frozenset({"1", "L", "LA", "P", "PA", "RGB", "RGBA"})


class PngReadError(RuntimeError):
    """A PNG file is missing, corrupt, oversized, or of an unsupported kind."""


@dataclass(frozen=True, slots=True)
class DecodedPng:
    """One decoded PNG: RGB24 row-major ``uint8`` pixels plus provenance.

    ``shape``/``dtype`` are properties shaped like an ndarray's so the
    platform's layout validation (``m1.dataset.images``) engages without
    this layer depending on NumPy. ``source_mode`` is the PIL mode the
    file was stored in (e.g. ``"L"`` for IU-Xray's grayscale PNGs).
    """

    width: int
    height: int
    data: bytes
    source_mode: str

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, 3)

    @property
    def dtype(self) -> str:
        return "uint8"

    def pixel(self, row: int, col: int) -> tuple[int, int, int]:
        """The ``(R, G, B)`` triple at ``(row, col)`` (0-based)."""
        if not (0 <= row < self.height and 0 <= col < self.width):
            raise IndexError(
                f"pixel ({row}, {col}) outside {self.height}x{self.width} image"
            )
        base = (row * self.width + col) * 3
        return (self.data[base], self.data[base + 1], self.data[base + 2])


def read_png_rgb(path: str | Path) -> DecodedPng:
    """Decode the PNG at ``path`` to deterministic RGB24 pixels.

    Raises :class:`PngReadError` naming the file for every failure mode:
    Pillow missing, file absent/oversized, non-PNG format, implausible
    dimensions, unsupported mode/bit depth, or corrupt pixel data.
    """
    target = Path(path)
    try:
        from PIL import Image
    except ImportError:
        raise PngReadError(
            f"{target.name}: Pillow is required to decode PNG images "
            "(install the 'pillow' package) — refusing without a decoder"
        ) from None
    if not target.is_file():
        raise PngReadError(f"{target.name}: file does not exist")
    size = target.stat().st_size
    if size > MAX_PNG_BYTES:
        raise PngReadError(
            f"{target.name}: {size} bytes — over the {MAX_PNG_BYTES} byte cap"
        )
    try:
        with Image.open(target) as img:
            if img.format != "PNG":
                raise PngReadError(
                    f"{target.name}: format {img.format!r} is not PNG — "
                    "refusing unsupported image format"
                )
            width, height = img.size
            if width < 1 or height < 1 or width * height > MAX_PIXELS:
                raise PngReadError(
                    f"{target.name}: implausible image size {width}x{height} "
                    f"(cap {MAX_PIXELS} pixels)"
                )
            source_mode = img.mode
            if source_mode not in _SUPPORTED_MODES:
                raise PngReadError(
                    f"{target.name}: source mode {source_mode!r} unsupported "
                    f"(8-bit modes only: {sorted(_SUPPORTED_MODES)}) — refusing "
                    "to clip or rescale bit depth"
                )
            img.load()  # force pixel decode: truncation refuses here, not later
            data = img.convert("RGB").tobytes()
    except PngReadError:
        raise
    except Exception as exc:  # PIL raises OSError/ValueError/SyntaxError alike
        raise PngReadError(f"{target.name}: corrupt or unreadable PNG ({exc})") from None
    if len(data) != width * height * 3:
        raise PngReadError(
            f"{target.name}: decoded {len(data)} bytes for {width}x{height} RGB "
            f"(expected {width * height * 3}) — internal invariant broken"
        )
    return DecodedPng(width=int(width), height=int(height), data=data,
                      source_mode=source_mode)
