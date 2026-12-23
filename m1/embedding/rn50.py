"""RN50-CC12M, the encoder that FairVLMed and IU-Xray both declare in their specs.

Weights and text encoding are loaded the way ``tools/s4_extract_text.py`` does it. The
few lines are repeated here because that file must not change: P1 refuses report vectors
whose extractor differs from the commit recorded with them. Image preprocessing is
OpenCLIP's evaluation transform for RN50: 224 bicubic resize, centre crop, CLIP mean and
std (``docs/S3_VISION_ENCODER_ASSESSMENT.md`` section D.4).

torch and open_clip are imported when an encoder is created, never at module scope.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Any, Sequence

from m1.data.schema import M1Error
from m1.dataset.spec import EmbeddingSpec
from m1.embedding.artifacts import sha256_file
from m1.embedding.text_extract import assert_context_length, check_rows

MODEL_ID = "RN50-CC12M"

#: ``open_clip_model.safetensors`` from huggingface.co/thaottn/OpenCLIP-resnet50-CC12M.
CHECKPOINT_NAME = "open_clip_model.safetensors"
CHECKPOINT_BYTES = 408_291_932
CHECKPOINT_SHA256 = "3c35fde8157cb414d4c6d04be39c69d16077b4ba8c604d1549f1f7511df16972"
CHECKPOINT_URL = (
    "https://huggingface.co/thaottn/OpenCLIP-resnet50-CC12M/resolve/main/" + CHECKPOINT_NAME
)

#: A fresh vector must match its stored one at least this closely to be comparable.
MIN_AGREEMENT = 0.9999


class EncoderError(M1Error):
    """The encoder cannot be loaded, or is not the one that made the stored vectors."""


def agreement(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine between two vectors."""
    if len(a) != len(b):
        raise EncoderError(f"vectors have different lengths: {len(a)} and {len(b)}")
    norm = math.sqrt(math.fsum(x * x for x in a) * math.fsum(y * y for y in b))
    if norm == 0.0:
        raise EncoderError("cannot compare a zero vector")
    return math.fsum(x * y for x, y in zip(a, b)) / norm


class RN50Encoder:
    """Image and text encoder for a dataset whose spec declares RN50-CC12M.

    ``expected_sha256=None`` is for tests only.
    """

    def __init__(
        self,
        checkpoint: Path,
        embedding: EmbeddingSpec,
        *,
        open_clip_src: Path | None = None,
        device: str = "cpu",
        expected_sha256: str | None = CHECKPOINT_SHA256,
    ) -> None:
        if embedding.model_id != MODEL_ID:
            raise EncoderError(f"the dataset declares {embedding.model_id!r}, not {MODEL_ID}")
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise EncoderError(f"RN50 weights not found: {checkpoint}")
        self.sha256 = sha256_file(checkpoint)
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise EncoderError(
                f"{checkpoint} is not the RN50 file behind the stored vectors "
                f"(sha256 {self.sha256[:12]}, expected {expected_sha256[:12]})"
            )
        if open_clip_src is not None and str(open_clip_src) not in sys.path:
            sys.path.insert(0, str(open_clip_src))
        try:
            import open_clip
            import open_clip.version
            import torch
            from safetensors.torch import load_file
        except ImportError as exc:
            raise EncoderError(
                f"cannot import {exc.name}: run this with the Python that has torch, "
                "safetensors, ftfy and OpenCLIP (.venv-s3)"
            ) from exc

        # OpenCLIP warns that the model starts from random weights; the real ones
        # are loaded on the next lines, strictly.
        logging.disable(logging.WARNING)
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                "RN50", pretrained=None, device=device
            )
        finally:
            logging.disable(logging.NOTSET)
        model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
        model.eval()
        tokenizer = open_clip.get_tokenizer("RN50")
        assert_context_length(tokenizer, expected=embedding.context_len)
        self.embedding = embedding
        self.device = device
        self.logit_scale = float(model.logit_scale.exp().item())
        self.versions = {
            "torch": str(torch.__version__),
            "open_clip": str(open_clip.version.__version__),
        }
        self._torch = torch
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer

    def parts(self) -> tuple[Any, Any, Any]:
        """Model, image transform and tokenizer: what ``tools/iu_embed.py`` builds on."""
        return self._model, self._preprocess, self._tokenizer

    def _rows(self, features: Any) -> list[list[float]]:
        rows = features.float().cpu().tolist()
        check_rows(rows, tol=self.embedding.tol, dim=self.embedding.dim)
        return rows

    def encode_image(self, image: Any) -> list[float]:
        """Encode one PIL image."""
        with self._torch.no_grad():
            pixels = self._preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
            return self._rows(self._model.encode_image(pixels, normalize=True))[0]

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts; anything past the 77-token window is dropped, as at extraction."""
        with self._torch.no_grad():
            tokens = self._tokenizer(list(texts)).to(self.device)
            return self._rows(self._model.encode_text(tokens, normalize=True))
