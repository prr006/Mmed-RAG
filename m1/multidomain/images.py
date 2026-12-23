"""Reading, checking and altering images. Needs Pillow; NPZ members also need NumPy."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

from m1.multidomain.schema import MultiDomainError

#: Larger inputs are refused rather than decoded: a 100-megapixel upload fills the memory.
MAX_PIXELS = 100_000_000


class ImageError(MultiDomainError):
    """The image is missing, damaged or not an image."""


def _checked_path(root: Path, image_path: str) -> tuple[Path, str | None]:
    name, _, member = image_path.partition("::")
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ImageError(f"{image_path!r} points outside {root}")
    if not path.is_file():
        raise ImageError(f"image not found: {path}")
    return path, member or None


def load_image(root: Path, image_path: str) -> Any:
    """One RGB image, fully decoded."""
    from PIL import Image

    path, member = _checked_path(root, image_path)
    try:
        if member is None:
            return decode(path)
        import numpy

        with numpy.load(path, allow_pickle=False) as bundle:
            pixels = bundle[member]
        if pixels.dtype != numpy.uint8 or pixels.ndim not in (2, 3):
            raise ImageError(f"{image_path}: {pixels.dtype} {pixels.shape} is not an image")
        return Image.fromarray(pixels).convert("RGB")
    except (KeyError, ValueError) as exc:
        raise ImageError(f"{image_path}: cannot be read ({exc})") from None


def decode(source: Any) -> Any:
    """Decode a path or a binary stream to RGB."""
    from PIL import Image, ImageOps

    try:
        with Image.open(source) as picture:
            if picture.width * picture.height > MAX_PIXELS:
                raise ImageError(f"{picture.width}x{picture.height} is too large")
            return ImageOps.exif_transpose(picture).convert("RGB")
    except ImageError:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        name = source if isinstance(source, (str, Path)) else "the file"
        raise ImageError(f"{name} is not a readable image ({type(exc).__name__})") from None


def image_checksum(root: Path, image_path: str) -> str:
    """SHA-256 of the file. An NPZ file holds one patient, so the whole file is hashed."""
    path, _ = _checked_path(root, image_path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


#: From this likeness on, two pictures count as the same one. Tried on other retina pictures
#: (DRIVE, HEI-MED, FIRE, laser scans of one patient): 23,572 pairs of different eyes had 0.28
#: at most. Copies saved as JPEG, brighter, noisier, moved by 3 % or turned by 2 degrees had
#: at least 0.49, and the 28 second photos of the same eye at least 0.63.
SAME_PICTURE = 0.4


def outline(picture: Any) -> Any:
    """A picture's pattern (vessels, optic disc) without its brightness and contrast: the
    phases of its waves with 3 to 32 periods, scaled so that an equal outline gives 1."""
    import numpy
    from PIL import Image

    width, height = 128, 166  # a quarter of FairVLMed's 512 x 664
    small = numpy.asarray(picture.convert("L").resize((width, height), Image.BOX), float)
    window = numpy.outer(numpy.hanning(height), numpy.hanning(width))
    waves = numpy.fft.rfft2((small - small.mean()) * window)
    periods = numpy.hypot(numpy.fft.fftfreq(height, 1 / height)[:, None],
                          numpy.arange(waves.shape[1]))
    waves[(periods <= 3) | (periods > 32)] = 0
    phases = waves / numpy.maximum(abs(waves), 1e-9)
    return phases / (numpy.sqrt(numpy.fft.irfft2(abs(phases) ** 2, small.shape)[0, 0]) or 1)


def likeness(one: Any, other: Any) -> float:
    """1 for the same outline, also if it was moved; about 0.1 for different eyes."""
    import numpy

    return float(numpy.fft.irfft2(one * other.conj()).max())


def near_duplicates(outlines: Mapping[str, Any], same_from: float = SAME_PICTURE
                    ) -> list[tuple[str, str, float]]:
    """Every pair of pictures whose outlines are at least ``same_from`` alike."""
    import numpy

    names = sorted(outlines)
    if len(names) < 2:
        return []
    stack = numpy.stack([outlines[n] for n in names]).astype(numpy.complex64)
    pairs = []
    for i in range(len(names) - 1):
        for start in range(i + 1, len(names), 64):          # 64 at a time keeps memory small
            waves = numpy.fft.irfft2(stack[i] * stack[start:start + 64].conj())
            for j, value in enumerate(waves.max(axis=(1, 2)), start):
                if value >= same_from:
                    pairs.append((names[i], names[j], round(float(value), 4)))
    return pairs


def diffusion_noise(image: Any, *, step: int, seed: int, total: int = 1000) -> Any:
    """The paper's equation 3: ``sqrt(xi) * image + sqrt(1 - xi) * noise``.

    ``xi`` is the cumulative product of a linear DDPM schedule at ``step``. The schedule is
    our choice; the paper does not state its own.
    """
    import numpy
    from PIL import Image

    if not 0 <= step < total:
        raise ValueError(f"step must be in [0, {total})")
    kept = math.exp(math.fsum(
        math.log1p(-(1e-4 + (0.02 - 1e-4) * i / (total - 1))) for i in range(step + 1)))
    pixels = numpy.asarray(image.convert("RGB"), numpy.float32) / 127.5 - 1.0
    noise = numpy.random.default_rng(seed).standard_normal(pixels.shape, numpy.float32)
    mixed = math.sqrt(kept) * pixels + math.sqrt(1 - kept) * noise
    return Image.fromarray(((mixed.clip(-1, 1) + 1) * 127.5).round().astype(numpy.uint8))
