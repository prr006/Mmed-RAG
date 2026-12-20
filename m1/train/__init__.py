"""Retriever training infrastructure — protocol (stdlib) + loop (torch, lazy).

``m1.train.protocol`` is the stdlib half: specs, fold pairs, checkpoint
integrity and environment preflight — everything that can be verified without a
GPU. ``m1.train.contrastive`` is the torch half: the actual InfoNCE fine-tune,
imported only when a run is executed (the suite stays green without torch).
"""

from m1.train.protocol import (
    CheckpointManifest,
    TrainPairs,
    TrainSpec,
    TrainingProtocolError,
    fold_training_pairs,
    preflight_training_environment,
    read_training_texts,
    verify_checkpoint_manifest,
    write_checkpoint_manifest,
)

__all__ = [
    "CheckpointManifest",
    "TrainPairs",
    "TrainSpec",
    "TrainingProtocolError",
    "fold_training_pairs",
    "preflight_training_environment",
    "read_training_texts",
    "verify_checkpoint_manifest",
    "write_checkpoint_manifest",
]
