"""WP-β1 — IU-Xray PNG pipeline: PIL decoder, provider wiring, containment.

GATE: G-DATASET. Stdlib harness (no pytest). Synthetic PNG fixtures only —
generated with Pillow inside a temp directory when Pillow is available;
when it is not, the decoder's named-dependency refusal is asserted instead
(the app layer must import and refuse cleanly without the optional
dependency). No real IU images are read, downloaded, or inspected.

What is proved: deterministic RGB conversion (gray replicates, alpha
discarded never composited); format/corruption/truncation/16-bit refusals;
size and pixel caps; provider root containment including ``..`` escapes,
absolute paths, and symlink escapes (while in-root symlinks still load);
missing decoder/image refusals with no silent substitution; view identity
stays opaque (no frontal/lateral labelling anywhere).
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

from app.png_image import DecodedPng, PngReadError, read_png_rgb
from m1.dataset import IU_XRAY, DatasetError, build_adapter
from m1.dataset.images import FileImageProvider, ImageProviderError

GATE = "G-DATASET"

_HAS_PIL = importlib.util.find_spec("PIL") is not None


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _fake_decoder(path: Path) -> DecodedPng:
    """PIL-free decoder stand-in: valid decoded payload, records nothing."""
    return DecodedPng(width=2, height=2, data=bytes([7] * 12), source_mode="L")


def _png_bytes(mode: str, size: tuple[int, int], color) -> bytes:
    from PIL import Image
    import io

    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Decoder contract
# --------------------------------------------------------------------------- #
def test_decoder_without_pillow_refuses_by_name() -> None:
    if _HAS_PIL:
        # Present: the named refusal becomes the missing-file refusal.
        _raises(PngReadError, lambda: read_png_rgb("definitely-absent.png"),
                match="does not exist")
        return
    exc = _raises(PngReadError, lambda: read_png_rgb("anything.png"),
                  match="Pillow is required")
    assert "pillow" in str(exc)


def test_gray_png_decodes_to_deterministic_rgb() -> None:
    if not _HAS_PIL:
        return
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="iu-png-") as tmp:
        path = Path(tmp) / "gray.png"
        img = Image.new("L", (3, 2))
        img.putdata([0, 64, 128, 192, 255, 10])
        img.save(path)
        first = read_png_rgb(path)
        second = read_png_rgb(path)
        assert first.data == second.data                      # deterministic
        assert first.shape == (2, 3, 3) and first.dtype == "uint8"
        assert first.source_mode == "L"
        assert first.pixel(0, 0) == (0, 0, 0)
        assert first.pixel(0, 2) == (128, 128, 128)           # gray replicates
        assert first.pixel(1, 1) == (255, 255, 255)


def test_rgb_roundtrip_and_rgba_alpha_discarded() -> None:
    if not _HAS_PIL:
        return
    with tempfile.TemporaryDirectory(prefix="iu-png-") as tmp:
        rgb_path = Path(tmp) / "rgb.png"
        rgb_path.write_bytes(_png_bytes("RGB", (2, 1), (10, 20, 30)))
        decoded = read_png_rgb(rgb_path)
        assert decoded.pixel(0, 0) == (10, 20, 30)
        assert decoded.source_mode == "RGB"

        rgba_path = Path(tmp) / "rgba.png"
        # Alpha 0 everywhere: convert("RGB") discards alpha (no compositing
        # onto a background), so the RGB values survive untouched.
        rgba_path.write_bytes(_png_bytes("RGBA", (1, 1), (200, 100, 50, 0)))
        decoded = read_png_rgb(rgba_path)
        assert decoded.pixel(0, 0) == (200, 100, 50)
        assert decoded.source_mode == "RGBA"


def test_non_png_and_corrupt_files_refuse() -> None:
    if not _HAS_PIL:
        return
    from PIL import Image
    import io

    with tempfile.TemporaryDirectory(prefix="iu-png-") as tmp:
        # A JPEG saved under a .png name: format checked from the header.
        jpeg_path = Path(tmp) / "fake.png"
        buf = io.BytesIO()
        Image.new("RGB", (2, 2), (1, 2, 3)).save(buf, format="JPEG")
        jpeg_path.write_bytes(buf.getvalue())
        _raises(PngReadError, lambda: read_png_rgb(jpeg_path), match="not PNG")

        # Plain text bytes.
        text_path = Path(tmp) / "text.png"
        text_path.write_text("not an image at all", encoding="utf-8")
        _raises(PngReadError, lambda: read_png_rgb(text_path),
                match="corrupt or unreadable")

        # Truncated PNG (valid header, cut pixel data).
        truncated = Path(tmp) / "trunc.png"
        good = _png_bytes("RGB", (8, 8), (9, 9, 9))
        truncated.write_bytes(good[: len(good) // 2])
        _raises(PngReadError, lambda: read_png_rgb(truncated),
                match="corrupt or unreadable")


def test_sixteen_bit_png_refused_not_clipped() -> None:
    if not _HAS_PIL:
        return
    with tempfile.TemporaryDirectory(prefix="iu-png-") as tmp:
        path = Path(tmp) / "deep.png"
        path.write_bytes(_png_bytes("I;16", (2, 2), 300))
        _raises(PngReadError, lambda: read_png_rgb(path), match="unsupported")


def test_oversized_file_refused_before_decode() -> None:
    if not _HAS_PIL:
        return
    from app.png_image import MAX_PNG_BYTES

    with tempfile.TemporaryDirectory(prefix="iu-png-") as tmp:
        path = Path(tmp) / "huge.png"
        path.write_bytes(b"\x89PNG" + b"x" * (MAX_PNG_BYTES + 1))
        _raises(PngReadError, lambda: read_png_rgb(path), match="byte cap")


# --------------------------------------------------------------------------- #
# Provider containment (PIL-free: fake decoder)
# --------------------------------------------------------------------------- #
def test_provider_containment_traversal() -> None:
    provider_sentinel = _fake_decoder
    with tempfile.TemporaryDirectory(prefix="iu-root-") as tmp:
        base = Path(tmp)
        root = base / "images"
        study = root / "CXR1_IM-1"
        study.mkdir(parents=True)
        (study / "0.png").write_bytes(b"x")
        outside = base / "outside.png"
        outside.write_bytes(b"x")
        provider = FileImageProvider(IU_XRAY, root, provider_sentinel)

        decoded = provider.load("CXR1_IM-1/0.png")
        assert decoded.ref == "CXR1_IM-1/0.png"
        assert decoded.shape == (2, 2, 3)

        absolute_inside = provider.load(str(study / "0.png"))
        assert absolute_inside.ref == "CXR1_IM-1/0.png"

        _raises(ImageProviderError, lambda: provider.load("../outside.png"),
                match="escapes")
        _raises(ImageProviderError, lambda: provider.load(str(outside)),
                match="escapes")
        _raises(ImageProviderError, lambda: provider.load("CXR1_IM-1/../../outside.png"),
                match="escapes")
        _raises(ImageProviderError, lambda: provider.load("CXR9_IM-9/0.png"),
                match="does not exist")


def test_provider_symlink_escape_refused_in_root_symlink_loads() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-root-") as tmp:
        base = Path(tmp)
        root = base / "images"
        study = root / "CXR1_IM-1"
        study.mkdir(parents=True)
        (study / "0.png").write_bytes(b"x")
        secret = base / "secret.png"
        secret.write_bytes(b"x")
        (study / "escape.png").symlink_to(secret)
        (study / "alias.png").symlink_to(study / "0.png")

        provider = FileImageProvider(IU_XRAY, root, _fake_decoder)
        _raises(ImageProviderError, lambda: provider.load("CXR1_IM-1/escape.png"),
                match="escapes")
        decoded = provider.load("CXR1_IM-1/alias.png")   # symlink stays inside: loads
        assert decoded.payload.pixel(0, 0) == (7, 7, 7)


def test_missing_decoder_and_missing_image_refuse_without_substitution() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-root-") as tmp:
        root = Path(tmp)
        study = root / "CXR1_IM-1"
        study.mkdir()
        (study / "0.png").write_bytes(b"x")

        bare = FileImageProvider(IU_XRAY, root)   # no decoder injected
        _raises(ImageProviderError, lambda: bare.load("CXR1_IM-1/0.png"),
                match="no decoder injected")

        provider = FileImageProvider(IU_XRAY, root, _fake_decoder)
        # Only 0.png exists: asking for the second view refuses — there is
        # never a silent substitution of the first image.
        _raises(ImageProviderError, lambda: provider.load("CXR1_IM-1/1.png"),
                match="does not exist")


# --------------------------------------------------------------------------- #
# Adapter-level wiring with the real decoder
# --------------------------------------------------------------------------- #
def test_adapter_provider_wiring_with_real_png_decoder() -> None:
    if not _HAS_PIL:
        return
    from PIL import Image

    adapter = build_adapter("iu-xray", file_decoder=read_png_rgb)
    with tempfile.TemporaryDirectory(prefix="iu-root-") as tmp:
        root = Path(tmp)
        study = root / "CXR101_IM-1"
        study.mkdir()
        Image.new("L", (4, 4), 90).save(study / "0.png")
        Image.new("L", (2, 2), 30).save(study / "1.png")

        provider = adapter.image_provider(root)
        assert provider.spec is IU_XRAY
        first = provider.load("CXR101_IM-1/0.png")
        second = provider.load("CXR101_IM-1/1.png")
        assert first.shape == (4, 4, 3) and first.payload.pixel(0, 0) == (90, 90, 90)
        assert second.shape == (2, 2, 3) and second.payload.pixel(0, 0) == (30, 30, 30)
        assert first.ref == "CXR101_IM-1/0.png"

        # Traversal through the adapter-wired provider refuses too.
        _raises(ImageProviderError, lambda: provider.load("../secret.png"),
                match="escapes")


def test_bare_adapter_refuses_image_loads_by_name() -> None:
    adapter = build_adapter("iu-xray")   # no decoder wired
    with tempfile.TemporaryDirectory(prefix="iu-root-") as tmp:
        root = Path(tmp)
        _raises(DatasetError, lambda: adapter.image_provider(root),
                match="no file decoder wired")


# --------------------------------------------------------------------------- #
# View identity stays opaque
# --------------------------------------------------------------------------- #
def test_view_identity_never_labelled() -> None:
    repo = Path(__file__).resolve().parents[2]
    for rel in ("m1/dataset/iuxray.py", "app/png_image.py", "m1/experiment/iu_paired.py"):
        source = (repo / rel).read_text(encoding="utf-8").lower()
        assert "frontal" not in source, rel
        assert "lateral" not in source, rel
    assert "opaque" in (repo / "m1/dataset/iuxray.py").read_text(encoding="utf-8")
