"""IU-Xray RN50-CC12M embedding extraction (WP-gamma preparation).

Encodes, with the dataset spec's declared zero-shot encoder
(``RN50-CC12M`` — the forward-declared A0 arm):

* **report vectors** for every *train-split* study (corpus for
  ``tools/iu_paired.py``), keyed by study id;
* **image vectors** for every *test-split* image ref (both stored views,
  identity opaque), keyed by root-relative ref.

Images load through the confined ``FileImageProvider`` + PIL decoder
(``app.png_image``); any missing/corrupt image refuses the whole run
(no partial vector files). Vectors are stored raw (post-projection);
the evaluator L2-normalizes at load. A sidecar JSON records encoder
identity, model/tag, weights sha256 (over the loaded state dict), dim,
counts, and device — the provenance the paired evaluator cites via
``--encoder-id``. Weights download (open_clip ``cc12m`` tag, hosted on
Hugging Face) happens on first run on a machine with egress; failures
refuse naming the tag and host. No training anywhere in this tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_MODEL = "RN50"
DEFAULT_TAG = "cc12m"


class EmbedRefusal(RuntimeError):
    """The embedding stack or weights are unavailable — refuse by name."""


def _default_factory(model_name: str, pretrained: str | None, device: str):
    try:
        import open_clip
    except ImportError:
        raise EmbedRefusal(
            "open_clip is required for embedding extraction "
            "(install the S3 stack: pip install open-clip-torch torch pillow)"
        ) from None
    try:
        model, _train_transform, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
    except Exception as exc:  # weights download / tag resolution failures
        raise EmbedRefusal(
            f"failed to load {model_name!r} pretrained={pretrained!r} ({exc}) — "
            "weights are fetched from Hugging Face on first use; run on a "
            "machine with egress to huggingface.co (or pre-populate the cache)"
        ) from None
    tokenizer = open_clip.get_tokenizer(model_name)
    return model, preprocess, tokenizer


def _weights_sha256(model: Any) -> str:
    """Deterministic digest over the loaded state dict (sorted names)."""
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def build_encoder(
    *,
    model_name: str = DEFAULT_MODEL,
    pretrained_tag: str | None = DEFAULT_TAG,
    device: str = "cpu",
    factory: Callable[[str, str | None, str], tuple] | None = None,
) -> dict[str, Any]:
    """Load (model, preprocess, tokenizer) + provenance via the factory seam."""
    make = factory or _default_factory
    try:
        model, preprocess, tokenizer = make(model_name, pretrained_tag, device)
    except EmbedRefusal:
        raise
    except Exception as exc:
        raise EmbedRefusal(
            f"failed to load {model_name!r} pretrained={pretrained_tag!r} ({exc})"
        ) from None
    model.eval()
    tokenizer_name = getattr(tokenizer, "__class__", type(tokenizer)).__name__
    return {
        "model": model,
        "preprocess": preprocess,
        "tokenizer": tokenizer_name if isinstance(tokenizer_name, str) else str(tokenizer_name),
        "tokenizer_obj": tokenizer,
        "encoder_id": f"{model_name}-CC12M (open_clip pretrained={pretrained_tag}, {tokenizer_name})",
        "weights_sha256": _weights_sha256(model),
    }


def _to_lists(tensor: Any) -> list[list[float]]:
    return [[float(v) for v in row] for row in tensor.detach().cpu().tolist()]


def extract_vectors(records, image_root: Path, *, encoder: dict[str, Any],
                    batch_size: int = 32) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """(train text vectors by study id, test image vectors by ref). Refuses whole-run on any image failure."""
    import torch
    from PIL import Image

    from app.png_image import read_png_rgb
    from m1.dataset import IUxrayAdapter

    model = encoder["model"]
    preprocess = encoder["preprocess"]
    tokenizer = encoder["tokenizer_obj"]
    device = next(model.parameters()).device

    train_records = [r for r in records if r.split == "train"]
    test_records = [r for r in records if r.split == "test"]
    if not train_records or not test_records:
        raise EmbedRefusal("need both train (corpus) and test (query) records to embed")

    provider = IUxrayAdapter(file_decoder=read_png_rgb).image_provider(Path(image_root))

    # ---- image vectors (test refs, both views, opaque) -------------------- #
    refs: list[str] = []
    for record in test_records:
        refs.extend(r for r in record.texts.get("images", "").split("\n") if r)
    image_vectors: dict[str, list[float]] = {}
    failures: list[str] = []
    loaded: dict[str, Any] = {}
    for ref in refs:
        try:
            decoded = provider.load(ref)
            payload = decoded.payload
            loaded[ref] = Image.frombytes(
                "RGB", (payload.width, payload.height), payload.data)
        except Exception as exc:  # provider/decoder refusal: collect, refuse whole run
            failures.append(f"{ref}: {exc}")
    if failures:
        raise EmbedRefusal(
            "image embedding refused — failed/unavailable test images "
            f"({len(failures)}): " + "; ".join(failures[:5])
            + (" ... (see first 5; fix ingestion, then rerun)" if len(failures) > 5 else "")
        )
    with torch.no_grad():
        for start in range(0, len(refs), batch_size):
            batch_refs = refs[start:start + batch_size]
            batch = torch.stack([preprocess(loaded[r]) for r in batch_refs]).to(device)
            for ref, vec in zip(batch_refs, _to_lists(model.encode_image(batch))):
                image_vectors[ref] = vec

    # ---- report vectors (train corpus only) ------------------------------- #
    text_vectors: dict[str, list[float]] = {}
    reports = [r.texts.get("report", "") for r in train_records]
    with torch.no_grad():
        for start in range(0, len(reports), batch_size):
            batch_records = train_records[start:start + batch_size]
            tokens = tokenizer([r.texts.get("report", "") for r in batch_records]).to(device)
            for record, vec in zip(batch_records, _to_lists(model.encode_text(tokens))):
                text_vectors[record.record_id] = vec
    return text_vectors, image_vectors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations-root", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True,
                        help="derived per-study image tree (tools/iu_ingest.py output)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--pretrained-tag", default=DEFAULT_TAG)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encoder-id", default=None,
                        help="override the provenance encoder identity string")
    args = parser.parse_args(argv)

    from m1.dataset import DatasetError, IUxrayAdapter

    try:
        records = IUxrayAdapter().load_canonical_records(args.annotations_root)
    except DatasetError as exc:
        print(f"record load failed: {exc}", file=sys.stderr)
        return 2
    try:
        encoder = build_encoder(model_name=args.model,
                                pretrained_tag=args.pretrained_tag, device=args.device)
        text_vectors, image_vectors = extract_vectors(
            records, args.image_root, encoder=encoder, batch_size=args.batch_size)
    except EmbedRefusal as exc:
        print(f"embedding refused: {exc}", file=sys.stderr)
        return 2

    dim = len(next(iter(text_vectors.values()))) if text_vectors else None
    sidecar = {
        "encoder_id": args.encoder_id or encoder["encoder_id"],
        "model_name": args.model,
        "pretrained_tag": args.pretrained_tag,
        "weights_sha256": encoder["weights_sha256"],
        "dim": dim,
        "n_train_text_vectors": len(text_vectors),
        "n_test_image_vectors": len(image_vectors),
        "device": args.device,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "iu_text_vectors.json").write_text(
        json.dumps(text_vectors, sort_keys=True) + "\n", encoding="utf-8")
    (args.out_dir / "iu_image_vectors.json").write_text(
        json.dumps(image_vectors, sort_keys=True) + "\n", encoding="utf-8")
    (args.out_dir / "iu_embedding_sidecar.json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(sidecar, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
