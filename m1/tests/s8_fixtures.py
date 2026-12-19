"""Shared synthetic fixtures for the S8 suites — no dataset, no GPU, no randomness
that is not seeded."""

from __future__ import annotations

import random

from m1 import config
from m1.eval import gamma
from m1.eval.gamma import QueryCase, GammaFreeze
from m1.eval.manifest import RunManifest


def sample_cases(n: int = 12, *, width: int = 9, seed: int = 0) -> list[QueryCase]:
    """Queries whose candidates descend smoothly, so deeper γ ⇒ wider k."""
    rng = random.Random(seed)
    cases: list[QueryCase] = []
    for _ in range(n):
        scores = sorted((rng.uniform(-1.0, 1.0) for _ in range(width)), reverse=True)
        ids = tuple(range(100, 100 + width))
        labels = {item: rng.randint(0, 1) for item in ids}
        cases.append(
            QueryCase(
                item_ids=ids,
                scores=tuple(scores),
                labels=labels,
                query_label=rng.randint(0, 1),
            )
        )
    return cases


def sample_freeze(*, cv_folds: tuple[int, ...] = (0, 1, 2, 3, 4)) -> GammaFreeze:
    result = gamma.sweep_gamma(sample_cases(), provenance=config.SWEEP_PROVENANCE)
    return gamma.freeze_gamma(result, cv_folds=cv_folds)


def cv_manifest(fold: int = 0, **overrides) -> RunManifest:
    frame = dict(
        stage="cv_train",
        arm="A1",
        fold=fold,
        batch_size=128,
        effective_negatives=128,
        accum_freq=1,
        lr=1e-4,
        epochs=360,
        steps=15840,          # ceil(5600/128) × 360
        n_items=5600,
        wall_clock_s=3600.0,
        s_per_epoch=10.0,
        peak_tensor_mem_mb=2100.0,
        peak_device_mem_mb=2600.0,
        git_sha="a" * 40,
    )
    frame["seed"] = 1000 + fold if isinstance(fold, int) else 12345
    frame.update(overrides)
    return RunManifest(**frame)


def refit_manifest(**overrides) -> RunManifest:
    frame = dict(
        stage="refit",
        arm="A1",
        fold=None,
        batch_size=128,
        effective_negatives=128,
        accum_freq=1,
        lr=1e-4,
        epochs=360,
        steps=19800,          # ceil(7000/128) × 360
        n_items=7000,
        seed=12345,
        wall_clock_s=3600.0,
        s_per_epoch=10.0,
        peak_tensor_mem_mb=2100.0,
        peak_device_mem_mb=2600.0,
        git_sha="b" * 40,
    )
    frame.update(overrides)
    return RunManifest(**frame)


def test_eval_manifest(freeze_digest: str | None = None, **overrides) -> RunManifest:
    frame = dict(
        stage="test_eval",
        arm="A1",
        fold=None,
        batch_size=128,
        effective_negatives=128,
        accum_freq=1,
        lr=1e-4,
        epochs=360,
        steps=5760,           # ceil(2000/128) × 360
        n_items=2000,
        seed=12345,
        wall_clock_s=720.0,
        s_per_epoch=2.0,
        peak_tensor_mem_mb=2100.0,
        peak_device_mem_mb=2600.0,
        git_sha="c" * 40,
        freeze_digest=freeze_digest,
    )
    frame.update(overrides)
    return RunManifest(**frame)
