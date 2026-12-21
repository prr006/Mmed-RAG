"""IU embedding extraction tooling — plumbing proof (synthetic, random-init).

GATE: G-DATASET. Stdlib harness. When torch/open_clip are absent, the
named-stack refusal is asserted (the tool must fail clearly, never
half-run). When present, plumbing is proved end-to-end with a
*random-initialized* RN50 (pretrained=None — weights are never asserted,
only shapes/keys/provenance wiring) on synthetic PNGs. Real CC12M weights
require egress to huggingface.co and are the operator's first run.
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

from m1.tests.test_iuxray_adapter import _tree
from tools.iu_embed import EmbedRefusal, build_encoder, extract_vectors

GATE = "G-DATASET"

_HAS_STACK = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("open_clip") is not None
    and importlib.util.find_spec("PIL") is not None
)


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def test_missing_stack_or_weights_refuse_by_name() -> None:
    if not _HAS_STACK:
        _raises(EmbedRefusal, lambda: build_encoder(), match="open_clip is required")
        return

    def failing_factory(model_name, pretrained, device):
        raise RuntimeError(
            "Failed to download file ... https://huggingface.co/... (simulated)"
        )

    _raises(EmbedRefusal,
            lambda: build_encoder(factory=failing_factory),
            match="cc12m")


def test_random_init_plumbing_keys_dims_and_sidecar() -> None:
    if not _HAS_STACK:
        return
    import open_clip
    from PIL import Image

    from m1.dataset import IUxrayAdapter

    def random_factory(model_name, pretrained, device):
        model, _train, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=None, device=device)
        return model, preprocess, open_clip.get_tokenizer(model_name)

    encoder = build_encoder(factory=random_factory)
    assert len(encoder["weights_sha256"]) == 64
    assert "RN50" in encoder["encoder_id"]

    with tempfile.TemporaryDirectory(prefix="iu-embed-") as tmp:
        base = Path(tmp)
        annotations = _tree(base / "ds")
        # restrict queries to one test study (CXR301) for a fast CPU proof
        test_dir = base / "ds" / "CXR301_IM-1"
        test_dir.mkdir(parents=True, exist_ok=True)
        Image.new("L", (8, 8), 200).save(test_dir / "0.png")
        Image.new("L", (8, 8), 60).save(test_dir / "1.png")
        records = IUxrayAdapter().load_canonical_records(annotations)
        subset = [r for r in records if r.split == "train"
                  or r.record_id == "CXR301_IM-1"]
        text_vectors, image_vectors = extract_vectors(
            subset, base / "ds", encoder=encoder, batch_size=2)
        assert set(text_vectors) == {"CXR101_IM-1", "CXR102_IM-2"}
        assert set(image_vectors) == {"CXR301_IM-1/0.png", "CXR301_IM-1/1.png"}
        assert all(len(v) == 1024 for v in text_vectors.values())
        assert all(len(v) == 1024 for v in image_vectors.values())
