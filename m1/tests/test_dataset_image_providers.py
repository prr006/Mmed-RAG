"""WP4 — dataset-independent image-provider contract.

GATE: G-DATASET. Stdlib harness (no pytest). FairVLMed NPZ/grayscale
loading is exercised through its adapter with a fake injected reader
(the member name must come from the spec); a synthetic file-backed
dataset (variable dimensions, RGB channel-last, then a fixed-shape
variant) exercises the file provider and layout validation. Decoding
stays injected; providers never resample or reinterpret.
"""

from __future__ import annotations

import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

from m1.dataset import (
    FAIRVLMED,
    ArtifactLayout,
    DatasetSpec,
    EmbeddingSpec,
    EvalEndpoints,
    FairVLMedAdapter,
    FileImageProvider,
    ImageProviderError,
    ImageSpec,
    LicenseSpec,
    MetadataSchema,
    NpzMemberImageProvider,
    RetrievalConfig,
    SplitSpec,
    build_image_provider,
    validate_image_layout,
)

GATE = "G-DATASET"


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


class _FakeArray:
    """Duck-typed decoded payload exposing shape/dtype like an ndarray."""

    def __init__(self, shape, dtype="uint8"):
        self.shape = shape
        self.dtype = dtype


def _files_spec(*, shape=None, channels=3, channel_order="RGB") -> DatasetSpec:
    return DatasetSpec(
        dataset_id="synthetic-files",
        display_name="Synthetic Files",
        modality="synthetic radiograph file",
        license=LicenseSpec(
            name="CC0-1.0", url="https://example.invalid", terms="test fixture"
        ),
        splits=SplitSpec(
            train="fit", validation="dev", test="holdout",
            aliases={"fit": "fit", "train": "fit", "dev": "dev",
                     "holdout": "holdout", "test": "holdout"},
            reserved=frozenset()
        ),
        image=ImageSpec(
            member="pixels",
            dtype="uint8",
            shape=shape,
            description="synthetic file images",
            container="file-images",
            decoder="jpeg-file",
            path_pattern="images/*.jpg",
            channels=channels,
            channel_order=channel_order,
        ),
        metadata=MetadataSchema(fields=(), age_min=0, age_max=120, codebook_source="x"),
        labels=(),
        embedding=EmbeddingSpec(
            model_id="toy", display_name="Toy", tokenizer_id="toy-tok", dim=8,
            dtype="float32", precision="FP32", tol=1e-3, context_len=16, text_count=4,
        ),
        retrieval=RetrievalConfig(similarity="dot", metric="ip", k_store=7),
        eval=EvalEndpoints(
            p1="synthetic", p2="synthetic", subset_endpoints=(),
            subgroup_keys=(), expected_counts={},
        ),
        artifact_hints=ArtifactLayout(
            records="records.json", rankings="rankings.jsonl",
            summary="summary.json", test_labels="labels.json",
        ),
    )


def _write_npz(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("slo_fundus.npy", b"fake-npy-bytes")
    return path


def test_npz_provider_uses_spec_member_through_adapter() -> None:
    calls = []

    def fake_reader(path: Path, member: str):
        calls.append((Path(path), member))
        return (512, 664, b"\x00" * 8)  # (width, height, bytes) — the app tuple shape

    with tempfile.TemporaryDirectory() as tmp:
        target = _write_npz(Path(tmp) / "Training" / "data_00001.npz")
        adapter = FairVLMedAdapter(read_image=fake_reader)
        provider = adapter.image_provider()
        assert isinstance(provider, NpzMemberImageProvider)
        decoded = provider.load(target)
        assert calls == [(target, "slo_fundus")]          # member from the spec
        assert decoded.dataset_id == "fairvlmed"
        assert decoded.container == "npz"
        assert decoded.declared_shape == (664, 512)
        assert decoded.shape is None                      # tuple payload exposes none
        assert decoded.payload[2] == b"\x00" * 8
        # The adapter's own read path delegates identically.
        assert adapter.read_image(target) == (512, 664, b"\x00" * 8)

    # No reader wired: construction is fine, load refuses naming the injection.
    bare = FairVLMedAdapter()
    provider = bare.image_provider()
    with tempfile.TemporaryDirectory() as tmp:
        target = _write_npz(Path(tmp) / "x.npz")
        _raises(ImageProviderError, lambda: provider.load(target), match="no reader injected")
    _raises(
        ImageProviderError,
        lambda: NpzMemberImageProvider(_files_spec()),
        match="needs container 'npz'",
    )

    # An ndarray-shaped payload IS layout-checked against the spec.
    shaped = NpzMemberImageProvider(
        FAIRVLMED, lambda path, member: _FakeArray((664, 512))
    )
    with tempfile.TemporaryDirectory() as tmp:
        target = _write_npz(Path(tmp) / "x.npz")
        decoded = shaped.load(target)
        assert decoded.shape == (664, 512) and decoded.dtype == "uint8"
        wrong = NpzMemberImageProvider(
            FAIRVLMED, lambda path, member: _FakeArray((512, 664, 3))
        )
        _raises(ImageProviderError, lambda: wrong.load(target), match="gray")


def test_file_provider_variable_and_fixed_shapes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "images").mkdir()
        (root / "images" / "a.jpg").write_bytes(b"synthetic-jpeg")
        (root / "images" / "b.jpg").write_bytes(b"synthetic-jpeg")

        seen = []

        def decoder(path: Path):
            seen.append(Path(path))
            return _FakeArray((4, 5, 3))

        spec = _files_spec(shape=None)
        provider = FileImageProvider(spec, root, decoder)
        decoded = provider.load("images/a.jpg")
        assert decoded.ref == "images/a.jpg"
        assert decoded.shape == (4, 5, 3)
        assert decoded.declared_shape is None        # variable spatial dims
        assert decoded.channels == 3 and decoded.channel_order == "RGB"
        assert seen == [root.resolve() / "images" / "a.jpg"]

        # Channel layout stays mandatory even when dimensions vary.
        bad_channels = FileImageProvider(
            spec, root, lambda path: _FakeArray((4, 5, 1))
        )
        _raises(
            ImageProviderError,
            lambda: bad_channels.load("images/a.jpg"),
            match="channel-last",
        )
        gray_payload = FileImageProvider(spec, root, lambda path: _FakeArray((4, 5)))
        _raises(
            ImageProviderError,
            lambda: gray_payload.load("images/a.jpg"),
            match="channel-last",
        )

        # Fixed-shape spec: exact dims required, never resampled.
        fixed = _files_spec(shape=(8, 8, 3))
        ok = FileImageProvider(fixed, root, lambda path: _FakeArray((8, 8, 3)))
        assert ok.load("images/b.jpg").shape == (8, 8, 3)
        wrong_size = FileImageProvider(fixed, root, lambda path: _FakeArray((4, 4, 3)))
        _raises(
            ImageProviderError,
            lambda: wrong_size.load("images/b.jpg"),
            match="refusing to resample",
        )

        # Refusals: missing file, escaping ref, unwired decoder, bad spec.
        _raises(
            ImageProviderError,
            lambda: provider.load("images/missing.jpg"),
            match="does not exist",
        )
        _raises(
            ImageProviderError,
            lambda: provider.load("../outside.jpg"),
            match="escapes the provider root",
        )
        unwired = FileImageProvider(spec, root)
        _raises(
            ImageProviderError,
            lambda: unwired.load("images/a.jpg"),
            match="no decoder injected",
        )
        no_pattern = replace(spec, image=replace(spec.image, path_pattern=None))
        _raises(
            ImageProviderError,
            lambda: FileImageProvider(no_pattern, root, decoder),
            match="path_pattern",
        )
        _raises(
            ImageProviderError,
            lambda: FileImageProvider(FAIRVLMED, root, decoder),
            match="needs container 'file-images'",
        )


def test_validate_image_layout_orders() -> None:
    assert validate_image_layout(FAIRVLMED, (664, 512)) is None
    _raises(
        ImageProviderError,
        lambda: validate_image_layout(FAIRVLMED, (664, 512, 1)),
        match="gray",
    )
    chw = _files_spec(shape=None, channel_order="CHW")
    assert validate_image_layout(chw, (3, 8, 8)) is None
    _raises(
        ImageProviderError,
        lambda: validate_image_layout(chw, (8, 8, 3)),
        match="CHW",
    )
    _raises(
        ImageProviderError,
        lambda: validate_image_layout(FAIRVLMED, (664,)),
        match="2-/3-tuple",
    )
    _raises(
        ImageProviderError,
        lambda: validate_image_layout(FAIRVLMED, (664, 0)),
        match="positive ints",
    )


def test_build_image_provider_dispatch_and_wiring() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "images").mkdir()
        (root / "images" / "a.jpg").write_bytes(b"x")
        spec = _files_spec()
        provider = build_image_provider(
            spec, root=root, file_decoder=lambda p: _FakeArray((2, 2, 3))
        )
        assert isinstance(provider, FileImageProvider)
        assert provider.load("images/a.jpg").shape == (2, 2, 3)

        npz_provider = build_image_provider(
            FAIRVLMED, npz_reader=lambda p, m: _FakeArray((664, 512))
        )
        assert isinstance(npz_provider, NpzMemberImageProvider)

        _raises(
            ImageProviderError,
            lambda: build_image_provider(spec, file_decoder=lambda p: None),
            match="requires root=",
        )
        _raises(
            ImageProviderError,
            lambda: build_image_provider(spec, root=root),
            match="requires file_decoder=",
        )
        _raises(
            ImageProviderError,
            lambda: build_image_provider(FAIRVLMED),
            match="requires npz_reader=",
        )
        exotic = replace(spec, image=replace(spec.image, container="dicom"))
        _raises(
            ImageProviderError,
            lambda: build_image_provider(
                exotic, root=root, file_decoder=lambda p: None
            ),
            match="unsupported image container",
        )
