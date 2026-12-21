"""Dataset-independent image providers (WP4, additive).

The seam: an adapter owns *where* images live and *how* they decode; this
module owns the contract every provider satisfies, so retrieval/embedding
code never branches on NPZ-vs-file storage or on one dataset's member
names, shapes, or channel tricks.

Two providers cover the declared containers:

* :class:`NpzMemberImageProvider` — the FairVLMed path, unchanged: the
  member name comes from ``spec.image.member`` and decoding stays with the
  injected reader (``app.npz_image.read_image_member`` wired by the
  application layer, D21 — ``m1`` never imports ``app``).
* :class:`FileImageProvider` — file-backed images addressed by a
  spec-declared ``path_pattern`` under an explicit root, decoded by an
  injected callable.

Both return the same :class:`DecodedImage`: the verbatim payload plus the
layout the spec declares and — when the payload exposes a ``shape`` (e.g.
an ndarray) — the observed shape, validated against the spec's channel
layout (``channels``/``channel_order``) and fixed ``shape`` when declared.
Decoding and normalization stay dataset-specific: a provider never
resamples, reorders channels, or coerces dtypes; a layout mismatch is
refused, not repaired.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

from m1.data.schema import M1Error
from m1.dataset.spec import DatasetSpec

#: ``(path, member) -> decoded payload`` — same seam as the adapter's
#: ``ImageReader`` (kept structurally identical so one callable wires both).
NpzMemberReader = Callable[[Path, str], object]

#: ``path -> decoded payload`` for file-backed images, injected by the caller.
FileImageDecoder = Callable[[Path], object]


class ImageProviderError(M1Error):
    """An image cannot be provided as the spec declares — refuse, don't guess."""


@dataclass(frozen=True, slots=True)
class DecodedImage:
    """One decoded image: verbatim payload plus declared/observed layout."""

    dataset_id: str
    ref: str
    payload: Any
    declared_shape: tuple[int, ...] | None
    channels: int
    channel_order: str
    container: str
    shape: tuple[int, ...] | None = None    # observed, when the payload exposes one
    dtype: str | None = None                # observed, when the payload exposes one


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_image_layout(spec: DatasetSpec, shape: Any) -> None:
    """Refuse an observed ``shape`` that contradicts the spec's image declaration.

    Mirrors the WP1 validation rules for a *decoded* array: 2-D for
    ``gray``, channel-first for ``CHW``, channel-last otherwise, and exact
    equality with ``spec.image.shape`` when the spec fixes dimensions.
    ``shape=None`` on the spec (variable spatial dims) still enforces the
    channel layout.
    """
    image = spec.image
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) not in (2, 3)
        or any(not _is_int(v) or int(v) < 1 for v in shape)
    ):
        raise ImageProviderError(
            f"dataset {spec.dataset_id!r}: decoded image shape must be a 2-/3-tuple "
            f"of positive ints, got {shape!r}"
        )
    dims = tuple(int(v) for v in shape)
    if image.channel_order == "gray":
        if len(dims) != 2:
            raise ImageProviderError(
                f"dataset {spec.dataset_id!r}: channel_order 'gray' needs a 2-D "
                f"(rows, cols) payload, got shape {dims}"
            )
    elif image.channel_order == "CHW":
        if len(dims) != 3 or dims[0] != image.channels:
            raise ImageProviderError(
                f"dataset {spec.dataset_id!r}: channel_order 'CHW' needs shape "
                f"(channels={image.channels}, rows, cols), got {dims}"
            )
    else:
        if len(dims) != 3 or dims[-1] != image.channels:
            raise ImageProviderError(
                f"dataset {spec.dataset_id!r}: channel_order {image.channel_order!r} "
                f"needs a channel-last shape (rows, cols, channels={image.channels}), "
                f"got {dims}"
            )
    if image.shape is not None and dims != tuple(image.shape):
        raise ImageProviderError(
            f"dataset {spec.dataset_id!r}: decoded shape {dims} != declared "
            f"image.shape {tuple(image.shape)} — refusing to resample or crop"
        )


def _observed_shape(payload: Any) -> tuple[int, ...] | None:
    shape = getattr(payload, "shape", None)
    if isinstance(shape, (tuple, list)) and shape and all(_is_int(v) for v in shape):
        return tuple(int(v) for v in shape)
    return None


def _observed_dtype(payload: Any) -> str | None:
    dtype = getattr(payload, "dtype", None)
    return None if dtype is None else str(dtype)


def _decoded(spec: DatasetSpec, ref: str, payload: Any) -> DecodedImage:
    observed = _observed_shape(payload)
    if observed is not None:
        validate_image_layout(spec, observed)
    return DecodedImage(
        dataset_id=spec.dataset_id,
        ref=ref,
        payload=payload,
        declared_shape=None if spec.image.shape is None else tuple(spec.image.shape),
        channels=spec.image.channels,
        channel_order=spec.image.channel_order,
        container=spec.image.container,
        shape=observed,
        dtype=_observed_dtype(payload),
    )


@runtime_checkable
class ImageProvider(Protocol):
    """Everything the platform may ask for one image. Refuse, don't guess."""

    spec: DatasetSpec

    def load(self, ref: str | Path) -> DecodedImage:
        """Decode the image at ``ref`` exactly as stored; never normalize it away."""
        ...


class NpzMemberImageProvider:
    """NPZ-member images: ``spec.image.member`` decoded by the injected reader.

    This is the FairVLMed loading path behind the same contract file-backed
    datasets use. With no reader wired, :meth:`load` refuses naming the
    injection — constructing the provider is not itself an error (mirrors
    :class:`~m1.dataset.fairvlmed.FairVLMedAdapter`).
    """

    def __init__(
        self,
        spec: DatasetSpec,
        reader: NpzMemberReader | None = None,
        root: str | Path | None = None,
    ) -> None:
        if spec.image.container != "npz":
            raise ImageProviderError(
                f"dataset {spec.dataset_id!r}: NpzMemberImageProvider needs container "
                f"'npz', spec declares {spec.image.container!r}"
            )
        self.spec = spec
        self._reader = reader
        self._root = None if root is None else Path(root)

    def load(self, ref: str | Path) -> DecodedImage:
        if self._reader is None:
            raise ImageProviderError(
                f"dataset {self.spec.dataset_id!r}: NpzMemberImageProvider has no "
                "reader injected — wire a (path, member) -> payload callable at "
                "construction (e.g. app.npz_image.read_image_member)"
            )
        target = Path(ref)
        if not target.is_absolute() and self._root is not None:
            target = self._root / target
        if not target.is_file():
            raise ImageProviderError(
                f"dataset {self.spec.dataset_id!r}: image record {target} does not exist"
            )
        payload = self._reader(target, self.spec.image.member)
        return _decoded(self.spec, str(target), payload)


class FileImageProvider:
    """File-backed images under an explicit root, located by spec ``path_pattern``.

    ``ref`` is resolved against the root; absolute refs and ``..`` escapes
    outside the root are refused — a provider serves its own dataset's
    tree, never arbitrary paths. Decoding is the caller's callable; layout
    is checked against the spec whenever the payload exposes a shape.
    """

    def __init__(
        self,
        spec: DatasetSpec,
        root: str | Path,
        decoder: FileImageDecoder | None = None,
    ) -> None:
        if spec.image.container != "file-images":
            raise ImageProviderError(
                f"dataset {spec.dataset_id!r}: FileImageProvider needs container "
                f"'file-images', spec declares {spec.image.container!r}"
            )
        if not spec.image.path_pattern:
            raise ImageProviderError(
                f"dataset {spec.dataset_id!r}: FileImageProvider needs a declared "
                "image.path_pattern to locate files under the root"
            )
        root_path = Path(root)
        if not root_path.is_dir():
            raise ImageProviderError(
                f"dataset {spec.dataset_id!r}: provider root {str(root_path)!r} "
                "is not a directory"
            )
        self.spec = spec
        self._root = root_path.resolve()
        self._decoder = decoder

    @property
    def root(self) -> Path:
        return self._root

    def _resolve(self, ref: str | Path) -> Path:
        raw = Path(ref)
        candidate = raw if raw.is_absolute() else self._root / raw
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise ImageProviderError(
                f"dataset {self.spec.dataset_id!r}: image ref {str(ref)!r} escapes "
                f"the provider root {str(self._root)!r} — refusing"
            )
        return resolved

    def load(self, ref: str | Path) -> DecodedImage:
        if self._decoder is None:
            raise ImageProviderError(
                f"dataset {self.spec.dataset_id!r}: FileImageProvider has no decoder "
                "injected — wire a path -> payload callable at construction "
                f"(spec decoder {self.spec.image.decoder!r})"
            )
        target = self._resolve(ref)
        if not target.is_file():
            raise ImageProviderError(
                f"dataset {self.spec.dataset_id!r}: image file {target} does not exist"
            )
        payload = self._decoder(target)
        relative = target.relative_to(self._root).as_posix()
        return _decoded(self.spec, relative, payload)


def build_image_provider(
    spec: DatasetSpec,
    *,
    root: str | Path | None = None,
    npz_reader: NpzMemberReader | None = None,
    file_decoder: FileImageDecoder | None = None,
) -> ImageProvider:
    """Build the provider a spec's container declaration calls for.

    Wiring is checked eagerly here (unlike direct construction, which
    defers the missing-reader refusal to load time, mirroring the
    adapters): a factory caller that cannot name its decoder gets refused
    now, by name.
    """
    container = spec.image.container
    if container == "npz":
        if npz_reader is None:
            raise ImageProviderError(
                f"dataset {spec.dataset_id!r}: container 'npz' requires "
                "npz_reader=(path, member) -> payload"
            )
        return NpzMemberImageProvider(spec, npz_reader, root=root)
    if container == "file-images":
        if root is None:
            raise ImageProviderError(
                f"dataset {spec.dataset_id!r}: container 'file-images' requires "
                "root= the dataset tree to serve"
            )
        if file_decoder is None:
            raise ImageProviderError(
                f"dataset {spec.dataset_id!r}: container 'file-images' requires "
                "file_decoder=path -> payload"
            )
        return FileImageProvider(spec, root, file_decoder)
    raise ImageProviderError(
        f"dataset {spec.dataset_id!r}: unsupported image container {container!r}; "
        "supported: ['file-images', 'npz']"
    )
