"""One interface over the candidate image-text encoders.

Every encoder here has two towers that end in the same space. There is no text-only path:
an encoder whose image tower cannot run cannot be loaded. Vectors come out as unit-length
float32 rows, and each encoder reports what produced them, so vectors of two encoders (or of
two preprocessings) are never compared by accident.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import logging
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from m1.embedding import rn50
from m1.multidomain.acquire import SOURCES
from m1.multidomain.schema import EMBEDDING_TEXT_VERSION, MultiDomainError, read_json


class EncoderUnavailable(MultiDomainError):
    """The encoder's files or libraries are missing, or its output is unusable."""


class EncoderMismatch(MultiDomainError):
    """A query and an index were made by different encoders."""


@dataclass(frozen=True)
class EncoderInfo:
    encoder_id: str
    checkpoint: str
    checkpoint_sha256: str
    dim: int
    context_tokens: int
    preprocessing: str
    #: Multiplies a cosine before the softmax or sigmoid; the context selection needs it.
    logit_scale: float
    logit_scale_source: str
    #: ``medical`` or ``general``: what it was trained on, as its publisher says.
    training: str
    device: str
    dtype: str
    versions: Mapping[str, str]

    @property
    def fingerprint(self) -> str:
        """Equal only for the same weights, preprocessing and text template."""
        body = [self.encoder_id, self.checkpoint_sha256, self.dim, self.context_tokens,
                self.preprocessing, EMBEDDING_TEXT_VERSION]
        return hashlib.sha256(json.dumps(body).encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "versions": dict(self.versions), "fingerprint": self.fingerprint}


def require_same_encoder(query: Mapping[str, Any], index: Mapping[str, Any]) -> None:
    if query["fingerprint"] != index["fingerprint"]:
        raise EncoderMismatch(
            f"the index was built with {index['encoder_id']} "
            f"({index['fingerprint'][:12]}), the query with {query['encoder_id']} "
            f"({query['fingerprint'][:12]}); scores between them mean nothing")


def sha256_cached(path: Path) -> str:
    """A model file's SHA-256, computed again only when its size or date changes."""
    path = Path(path)
    stat = path.stat()
    state = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    note = path.with_name(path.name + ".sha256.json")
    with contextlib.suppress(OSError, ValueError):
        known = json.loads(note.read_text(encoding="utf-8"))
        if {k: known.get(k) for k in state} == state:
            return str(known["sha256"])
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    with contextlib.suppress(OSError):               # a read-only folder is fine
        note.write_text(json.dumps({**state, "sha256": digest.hexdigest()}), encoding="utf-8")
    return digest.hexdigest()


class SharedEncoder:
    """Base class: subclasses fill in ``info``, ``_images``, ``_texts`` and ``_lengths``."""

    info: EncoderInfo

    def encode_images(self, images: Sequence[Any]) -> Any:
        return self._checked(self._images([i.convert("RGB") for i in images]), len(images))

    def encode_texts(self, texts: Sequence[str]) -> Any:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot encode an empty text")
        return self._checked(self._texts(list(texts)), len(texts))

    def count_cut(self, texts: Sequence[str]) -> int:
        """How many texts are longer than the encoder reads."""
        return sum(n > self.info.context_tokens for n in self._lengths(list(texts)))

    def close(self) -> None:
        """Free the weights, on the GPU too."""
        self.__dict__ = {"info": self.info}
        gc.collect()
        with contextlib.suppress(ImportError):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def __enter__(self) -> "SharedEncoder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _checked(self, rows: Any, count: int) -> Any:
        import numpy

        rows = numpy.asarray(rows, numpy.float32)
        if rows.shape != (count, self.info.dim):
            raise EncoderUnavailable(f"{self.info.encoder_id} returned {rows.shape}, "
                                     f"expected {(count, self.info.dim)}")
        norms = numpy.linalg.norm(rows, axis=1, keepdims=True)
        if not numpy.isfinite(rows).all() or (norms < 1e-6).any():
            raise EncoderUnavailable(f"{self.info.encoder_id} returned an unusable vector "
                                     "(half precision can cause this; try --dtype float32)")
        return rows / norms

    def _images(self, images: list[Any]) -> Any:
        raise NotImplementedError

    def _texts(self, texts: list[str]) -> Any:
        raise NotImplementedError

    def _lengths(self, texts: list[str]) -> list[int]:
        raise NotImplementedError


def _file(folder: Path, name: str) -> Path:
    path = Path(folder) / name
    if not path.is_file():
        raise EncoderUnavailable(f"{path} not found")
    return path


def _checked_weights(path: Path, source_id: str, verify: bool) -> str:
    digest = sha256_cached(path)
    expected = next(f.sha256 for f in SOURCES[source_id].files if f.name == path.name)
    if verify and digest != expected:
        raise EncoderUnavailable(f"{path} is not the published {source_id} file "
                                 f"(sha256 {digest[:12]}, expected {str(expected)[:12]})")
    return digest


@contextlib.contextmanager
def _torch_stack(*modules: str) -> Iterator[Any]:
    try:
        import torch

        for name in modules:
            __import__(name)
        yield torch
    except ImportError as exc:
        raise EncoderUnavailable(f"cannot import {exc.name}: use the Python that has torch, "
                                 f"{', '.join(modules)}") from exc


def _place(torch: Any, device: str, dtype: str) -> tuple[str, Any]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise EncoderUnavailable("this PyTorch sees no CUDA GPU; use --device cpu")
    if dtype == "auto":
        dtype = "float16" if device == "cuda" else "float32"
    return device, getattr(torch, dtype)


class _TorchEncoder(SharedEncoder):
    def _run(self, method: Any, *args: Any, **kwargs: Any) -> Any:
        with self._torch.inference_mode():
            out = method(*args, **kwargs)
        # transformers 5 wraps the pooled vectors in an output object.
        out = getattr(out, "pooler_output", out)
        return out.float().cpu().numpy()


class MedSigLIP(_TorchEncoder):
    """``google/medsiglip-448``. Half precision on the GPU needs about 1.8 GB for weights."""

    def __init__(self, folder: Path, *, device: str = "auto", dtype: str = "auto",
                 verify: bool = True) -> None:
        weights = _file(folder, "model.safetensors")
        digest = _checked_weights(weights, "medsiglip-448", verify)
        with _torch_stack("transformers", "sentencepiece") as torch:
            import transformers

            device, kind = _place(torch, device, dtype)
            model = transformers.SiglipModel.from_pretrained(
                str(folder), local_files_only=True, torch_dtype=kind)
            self._model = model.to(device).eval()
            self._processor = transformers.AutoImageProcessor.from_pretrained(
                str(folder), local_files_only=True)
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(folder), local_files_only=True)
        self._torch, self._device, self._kind = torch, device, kind
        config = model.config
        size = config.vision_config.image_size
        self.info = EncoderInfo(
            "medsiglip-448", str(weights), digest, config.vision_config.hidden_size,
            config.text_config.max_position_embeddings,
            f"SigLIP processor of the checkpoint, {size}x{size}, aspect ratio not kept",
            model.logit_scale.exp().item(), "checkpoint", "medical", device,
            str(kind).removeprefix("torch."),
            {"torch": str(torch.__version__), "transformers": transformers.__version__})

    def _images(self, images: list[Any]) -> Any:
        pixels = self._processor(images=images, return_tensors="pt")["pixel_values"]
        return self._run(self._model.get_image_features,
                         pixel_values=pixels.to(self._device, self._kind))

    def _texts(self, texts: list[str]) -> Any:
        tokens = self._tokenizer(
            texts, padding="max_length", truncation=True,
            max_length=self.info.context_tokens, return_tensors="pt")
        return self._run(self._model.get_text_features,
                         input_ids=tokens["input_ids"].to(self._device))

    def _lengths(self, texts: list[str]) -> list[int]:
        return [len(ids) for ids in self._tokenizer(texts)["input_ids"]]


class BiomedCLIP(_TorchEncoder):
    """Microsoft's BiomedCLIP, loaded from local files only."""

    #: ``microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`` is BERT-base. OpenCLIP would
    #: ask Hugging Face for this configuration; the strict weight loading checks its shapes.
    _BERT = {"model_type": "bert", "architectures": ["BertModel"], "vocab_size": 30522,
             "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
             "intermediate_size": 3072, "hidden_act": "gelu", "layer_norm_eps": 1e-12,
             "max_position_embeddings": 512, "type_vocab_size": 2, "pad_token_id": 0}

    def __init__(self, folder: Path, *, device: str = "auto", dtype: str = "auto",
                 verify: bool = True, bert: Mapping[str, Any] | None = None) -> None:
        folder = Path(folder)
        weights = _file(folder, "open_clip_pytorch_model.bin")
        config = read_json(_file(folder, "open_clip_config.json"))
        digest = _checked_weights(weights, "biomedclip", verify)
        with _torch_stack("open_clip", "transformers", "timm") as torch:
            import open_clip
            from open_clip.model import CustomTextCLIP
            from open_clip.tokenizer import HFTokenizer

            device, kind = _place(torch, device, dtype)
            model_config = json.loads(json.dumps(config["model_cfg"]))
            context = model_config["text_cfg"]["context_length"]
            with tempfile.TemporaryDirectory() as temporary:
                Path(temporary, "config.json").write_text(json.dumps(dict(bert or self._BERT)))
                model_config["text_cfg"]["hf_model_name"] = temporary
                model_config["text_cfg"]["hf_model_pretrained"] = False
                logging.disable(logging.WARNING)       # "no pretrained weights": loaded below
                try:
                    model = CustomTextCLIP(**model_config)
                finally:
                    logging.disable(logging.NOTSET)
            state = torch.load(weights, map_location="cpu", weights_only=True)
            state = state.get("state_dict", state)
            if (extra := "text.transformer.embeddings.position_ids") not in model.state_dict():
                state.pop(extra, None)                 # written by older transformers versions
            model.load_state_dict(state, strict=True)
            self._model = model.to(device, kind).eval()
            self._tokenizer = HFTokenizer(str(folder), context_length=context)
            preprocess = config["preprocess_cfg"]
            size = model_config["vision_cfg"]["image_size"]
            self._transform = open_clip.image_transform(
                size, is_train=False, mean=tuple(preprocess["mean"]), std=tuple(preprocess["std"]))
        self._torch, self._device, self._kind = torch, device, kind
        self.info = EncoderInfo(
            "biomedclip", str(weights), digest, model_config["embed_dim"], context,
            f"OpenCLIP evaluation transform, {size} bicubic, centre crop, CLIP mean and std",
            model.logit_scale.exp().item(), "checkpoint", "medical", device,
            str(kind).removeprefix("torch."),
            {"torch": str(torch.__version__), "open_clip": open_clip.__version__})

    def _images(self, images: list[Any]) -> Any:
        pixels = self._torch.stack([self._transform(i) for i in images])
        return self._run(self._model.encode_image, pixels.to(self._device, self._kind))

    def _texts(self, texts: list[str]) -> Any:
        return self._run(self._model.encode_text, self._tokenizer(texts).to(self._device))

    def _lengths(self, texts: list[str]) -> list[int]:
        return [len(ids) for ids in self._tokenizer.tokenizer(texts)["input_ids"]]


class RN50(_TorchEncoder):
    """The project's RN50-CC12M, loaded by the existing pipeline with its checksum."""

    def __init__(self, folder: Path, *, device: str = "auto", dtype: str = "float32",
                 verify: bool = True, open_clip_src: Path | None = None) -> None:
        from m1.dataset import FAIRVLMED

        folder = Path(folder)
        weights = folder if folder.is_file() else _file(folder, rn50.CHECKPOINT_NAME)
        with _torch_stack() as torch:
            device, _ = _place(torch, device, "float32")
        spec = FAIRVLMED.embedding
        inner = rn50.RN50Encoder(
            weights, spec, device=device, open_clip_src=open_clip_src,
            expected_sha256=rn50.CHECKPOINT_SHA256 if verify else None)
        self._torch, self._device = torch, device
        self._model, self._transform, self._tokenizer = inner.parts()
        self.info = EncoderInfo(
            "rn50-cc12m", str(weights), inner.sha256, spec.dim, spec.context_len,
            "OpenCLIP evaluation transform, 224 bicubic, centre crop, CLIP mean and std",
            inner.logit_scale, "checkpoint", "general", device, "float32", inner.versions)

    def _images(self, images: list[Any]) -> Any:
        pixels = self._torch.stack([self._transform(i) for i in images])
        return self._run(self._model.encode_image, pixels.to(self._device))

    def _texts(self, texts: list[str]) -> Any:
        return self._run(self._model.encode_text, self._tokenizer(texts).to(self._device))

    def _lengths(self, texts: list[str]) -> list[int]:
        return [len(self._tokenizer.encode(t)) + 2 for t in texts]      # plus start and end


class OnnxClip(SharedEncoder):
    """A CLIP-type pair of ONNX files, described by an ``encoder.json`` beside them.

    For machines without PyTorch, and for testing the pipeline with a small model. The
    description names the files, image size, mean, std and token limit.
    """

    def __init__(self, folder: Path, *, device: str = "auto", dtype: str = "auto",
                 verify: bool = True) -> None:
        try:
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise EncoderUnavailable(f"cannot import {exc.name}") from exc
        if device == "cuda":
            raise EncoderUnavailable("the ONNX encoder runs on the CPU only")
        folder = Path(folder)
        self._setup = setup = read_json(_file(folder, "encoder.json"))
        files = [_file(folder, setup[k]) for k in ("vision_file", "text_file")]
        digests = [sha256_cached(f) for f in files]
        if verify and digests != [setup["vision_sha256"], setup["text_sha256"]]:
            raise EncoderUnavailable(f"{folder}: the ONNX files do not match encoder.json")
        self._vision, self._text = (
            onnxruntime.InferenceSession(str(f), providers=["CPUExecutionProvider"])
            for f in files)
        tokenizer = Tokenizer.from_file(str(_file(folder, "tokenizer.json")))
        # From version 1.0 on, tokenizers encodes with a compiled copy only.
        self._tokenizer = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
        dim = self._vision.get_outputs()[0].shape[-1]
        if dim != self._text.get_outputs()[0].shape[-1]:
            raise EncoderUnavailable("the two ONNX towers end in different spaces")
        self.info = EncoderInfo(
            setup["encoder_id"], str(folder),
            hashlib.sha256("".join(digests).encode()).hexdigest(), int(dim),
            setup["context_tokens"],
            f"{setup['image_size']} {setup['resize']}, centre crop, mean {setup['mean']}, "
            f"std {setup['std']}",
            float(setup["logit_scale"]), setup["logit_scale_source"], setup["training"],
            "cpu", setup.get("dtype", "float32"), {"onnxruntime": onnxruntime.__version__})

    def _images(self, images: list[Any]) -> Any:
        import numpy
        from PIL import Image, ImageOps

        size = self._setup["image_size"]
        method = Image.Resampling[self._setup["resize"].upper()]
        # ``fit`` scales the shorter side to the size and cuts the rest off evenly.
        pixels = numpy.stack([
            numpy.asarray(ImageOps.fit(i, (size, size), method), numpy.float32) for i in images])
        pixels = (pixels / 255 - numpy.float32(self._setup["mean"])) \
            / numpy.float32(self._setup["std"])
        return self._vision.run(None, {
            self._vision.get_inputs()[0].name: pixels.transpose(0, 3, 1, 2)})[0]

    def _texts(self, texts: list[str]) -> Any:
        import numpy

        limit = self.info.context_tokens
        tokens = numpy.zeros((len(texts), limit), numpy.int64)
        for row, text in enumerate(texts):
            ids = list(self._tokenizer.encode(text).ids)
            if len(ids) > limit:
                ids = [*ids[:limit - 1], ids[-1]]          # the end mark is what is pooled
            tokens[row, :len(ids)] = ids
        return self._text.run(None, {self._text.get_inputs()[0].name: tokens})[0]

    def _lengths(self, texts: list[str]) -> list[int]:
        return [len(self._tokenizer.encode(t).ids) for t in texts]


LOADERS: dict[str, type] = {
    "medsiglip-448": MedSigLIP, "biomedclip": BiomedCLIP, "rn50-cc12m": RN50, "onnx": OnnxClip,
}


def load_encoder(kind: str, folder: Path, **options: Any) -> SharedEncoder:
    if kind not in LOADERS:
        raise EncoderUnavailable(f"unknown encoder {kind!r}; known: {', '.join(LOADERS)}")
    return LOADERS[kind](Path(folder), **options)
