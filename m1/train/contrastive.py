"""Contrastive fine-tuning of the RN50 image encoder (paper Eq. 2; A.1.2).

Honest scope
------------
This is the *actual training loop* for the ophthalmology-first retriever
experiment: symmetric InfoNCE over (image, ``gpt4_summary``) pairs from
:class:`m1.train.protocol.TrainPairs`, seeded and configured by
:class:`m1.train.protocol.TrainSpec`, saving a checkpoint plus its integrity
manifest. It is written against the released MMed-RAG methodology (RN50 tower,
InfoNCE with temperature τ, AdamW, batch/lr ladder D05/D20, epochs D19) and the
approved config constants — with two documented deviations from the *paper*
text, both recorded rather than hidden:

* the paper's A.1.2 is internally inconsistent about batch/lr (32/1e-3 vs
  512/1e-4); this repo's approved constants (batch 128, lr 1e-4) govern, per
  D05/D20;
* the InfoNCE temperature is a required spec field, not a constant here,
  because no approved value exists in the config (the paper's τ for Eq. 2 is
  not restated consistently).

Everything in this module imports torch/open_clip/PIL **lazily inside
functions** — importing the module is stdlib-safe (D29), and on a machine
without the training stack every entry point raises
:class:`TrainingEnvironmentError` naming what is missing instead of failing
halfway through an epoch.

**Verification status:** the surrounding protocol (spec validation, fold pairs,
checkpoint manifests, preflight) is tested in ``m1/tests/test_train_protocol.py``;
this loop itself is *implemented but not fully verified* — it has never run in
this sandbox (no torch, no dataset, no checkpoint, no downloads permitted).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Sequence

from m1.data.schema import M1Error
from m1.train.protocol import (
    TrainPairs,
    TrainSpec,
    TrainingProtocolError,
    preflight_training_environment,
    write_checkpoint_manifest,
)


class TrainingEnvironmentError(M1Error):
    """The training stack is not available here; nothing was trained."""


def require_training_env() -> dict:
    """Import the training stack or refuse by name (never a partial import)."""
    report = preflight_training_environment()
    if not report["ok"]:
        missing = ", ".join(report["missing"])
        raise TrainingEnvironmentError(
            f"training needs {missing} importable here; nothing was trained. "
            "Install the S3 stack (torch, open_clip, Pillow) on the operator "
            "machine, re-run `train_retriever --dry-run`, then execute."
        )
    import torch

    return {"torch": torch}


def _load_pairs_images(spec: TrainSpec, pairs: TrainPairs, image_root: Path, device: str):
    """Build the (image tensor, text) dataset; refuses missing files by name."""
    torch = require_training_env()["torch"]
    from PIL import Image
    import open_clip

    tokenizer = open_clip.get_tokenizer(spec.model_id)
    images = []
    texts: list[str] = []
    missing: list[str] = []
    for filename, text in pairs.pairs:
        path = image_root / filename
        if not path.is_file():
            missing.append(filename)
            continue
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        images.append(image)
        texts.append(text)
    if missing:
        raise TrainingProtocolError(
            f"{len(missing)} image file(s) missing under {image_root}, e.g. {missing[:3]}"
        )
    if not images:
        raise TrainingProtocolError("no training images resolved")
    return torch, tokenizer, images, texts


def evaluate_retrieval(
    *,
    model,
    tokenizer,
    image_root: Path,
    pairs: TrainPairs,
    ks: Sequence[int] = (1, 5, 10),
) -> dict:
    """Image→text Recall@k / MRR@10 over the fold's held-out query half.

    Uses the *same* endpoint code as P1 (``m1.eval.retrieval_metrics``), so a
    training-time eval number and a final P1 number are computed by one
    implementation, not two.
    """
    import torch
    from PIL import Image

    from m1.eval import retrieval_metrics as rmetrics
    from m1.eval.retrieval import Pair

    query_names = list(pairs.eval_queries)
    if not query_names:
        raise TrainingProtocolError("fold has no eval queries")
    text_of = dict(pairs.pairs)
    # corpus = the eval queries' own paired texts, indexed by position
    corpus_texts = [text_of[name] for name in query_names if name in text_of]
    if len(corpus_texts) != len(query_names):
        raise TrainingProtocolError("an eval query has no paired text in this fold")

    model.eval()
    with torch.no_grad():
        tokens = tokenizer(list(corpus_texts))
        text_feats = model.encode_text(tokens.to(next(model.parameters()).device))
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        image_list = []
        for name in query_names:
            with Image.open(image_root / name) as handle:
                image_list.append(handle.convert("RGB"))
        # one image at a time keeps the 4 GB card out of trouble (D23 batch 64
        # applies to training; eval is not a throughput contest)
        image_feats = []
        transform = _image_transform(int(model.visual.image_size))
        for image in image_list:
            batch = transform(image).unsqueeze(0)
            feat = model.encode_image(batch.to(next(model.parameters()).device))
            image_feats.append(feat / feat.norm(dim=-1, keepdim=True))
        image_feats = torch.cat(image_feats, dim=0)
        logits = image_feats @ text_feats.t()

    rankings: dict[str, list[int]] = {}
    for row, name in enumerate(query_names):
        order = torch.argsort(logits[row], descending=True).tolist()
        rankings[name] = [int(i) for i in order]
    pairs_for_endpoints = [
        Pair(query=name, document=str(index)) for index, name in enumerate(query_names)
    ]
    endpoints = rmetrics.p1_endpoints(rankings, pairs_for_endpoints)
    return {
        "n_queries": len(query_names),
        "endpoints": endpoints["endpoints"],
        "rank_distribution": endpoints["rank_distribution"],
    }


class ContrastiveTrainer:
    """Runs one fold's fine-tune end to end, or refuses before touching data."""

    def __init__(
        self,
        spec: TrainSpec,
        pairs: TrainPairs,
        *,
        image_root: str | Path,
        base_checkpoint: str | Path | None,
        work_dir: str | Path,
        code_sha: str,
        device: str = "cuda",
    ) -> None:
        violations = spec.validate()
        if violations:
            raise TrainingProtocolError("spec refuses to run: " + "; ".join(violations))
        if pairs.fold != spec.fold:
            raise TrainingProtocolError(
                f"pairs are for fold {pairs.fold} but the spec says {spec.fold}"
            )
        pairs.assert_label_free()
        self.spec = spec
        self.pairs = pairs
        self.image_root = Path(image_root)
        self.base_checkpoint = Path(base_checkpoint) if base_checkpoint else None
        self.work_dir = Path(work_dir)
        self.code_sha = code_sha

    def run(self) -> dict:
        """Execute the fold; returns checkpoint paths, manifest and eval numbers."""
        env = require_training_env()
        torch = env["torch"]
        import open_clip

        spec = self.spec
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            raise TrainingEnvironmentError(
                "CUDA is not available; fine-tuning RN50 at the approved scale on "
                "CPU is not a supported path (record a deviation or run on the "
                "target machine)"
            )

        model = open_clip.create_model(spec.model_id, pretrained=None, device=device)
        if self.base_checkpoint is not None:
            if not self.base_checkpoint.is_file():
                raise TrainingProtocolError(
                    f"base checkpoint not found: {self.base_checkpoint}"
                )
            from safetensors.torch import load_file

            state = load_file(str(self.base_checkpoint), device="cpu")
            model.load_state_dict(state, strict=True)
        model.train()

        torch, tokenizer, images, texts = _load_pairs_images(
            spec, self.pairs, self.image_root, device
        )
        transform = _train_transform(model.visual.image_size)
        optimizer = torch.optim.AdamW(model.parameters(), lr=spec.lr)

        steps_per_epoch = math.ceil(len(images) / spec.batch_size)
        total_steps = steps_per_epoch * spec.epochs
        started = time.perf_counter()
        step = 0
        loss_value = float("nan")
        for _epoch in range(spec.epochs):
            order = torch.randperm(len(images))
            for start in range(0, len(images), spec.batch_size):
                idx = order[start : start + spec.batch_size]
                if len(idx) < 2:
                    continue  # a batch of 1 has no in-batch negatives
                batch_images = torch.stack(
                    [transform(images[int(i)]) for i in idx.tolist()]
                ).to(device)
                tokens = tokenizer([texts[int(i)] for i in idx.tolist()]).to(device)
                image_feats = model.encode_image(batch_images)
                text_feats = model.encode_text(tokens)
                image_feats = image_feats / image_feats.norm(dim=-1, keepdim=True)
                text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
                logits = image_feats @ text_feats.t() / float(spec.temperature)
                labels = torch.arange(len(idx), device=device)
                loss = 0.5 * (
                    torch.nn.functional.cross_entropy(logits, labels)
                    + torch.nn.functional.cross_entropy(logits.t(), labels)
                )
                if spec.accum_freq > 1:
                    loss = loss / spec.accum_freq
                loss.backward()
                if (step + 1) % spec.accum_freq == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                loss_value = float(loss.detach().cpu())
                step += 1
                if step >= total_steps:
                    break
            if step >= total_steps:
                break

        if not math.isfinite(loss_value):
            raise TrainingProtocolError("training produced a non-finite loss")

        self.work_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = self.work_dir / f"fold{self.spec.fold}.pt"
        torch.save(model.state_dict(), checkpoint)
        manifest_path = write_checkpoint_manifest(
            self.work_dir,
            checkpoint_path=checkpoint,
            spec=self.spec,
            code_sha=self.code_sha,
            n_items=self.pairs.n_items,
        )
        wall = time.perf_counter() - started

        model.eval()
        eval_report = evaluate_retrieval(
            model=model, tokenizer=tokenizer, image_root=self.image_root, pairs=self.pairs
        )
        return {
            "fold": self.spec.fold,
            "checkpoint": str(checkpoint),
            "checkpoint_manifest": str(manifest_path),
            "wall_clock_s": round(wall, 3),
            "steps": step,
            "final_loss": loss_value,
            "eval": eval_report,
            "device": device,
        }


def _train_transform(image_size: int):
    from PIL import Image
    import open_clip

    # open_clip's own preprocessing for RN50 — no hand-rolled resize (S3 rule)
    return open_clip.image_transform(image_size, is_train=True)


def _image_transform(size: int):  # noqa: F811 - eval-time determinism
    import open_clip

    return open_clip.image_transform(size, is_train=False)
