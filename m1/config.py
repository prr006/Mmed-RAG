"""Single source of truth for every M1 constant.

Rule: no other module may hard-code a scientific constant. Anything that could
change a number gets a name here, so a diff to this file *is* a protocol change
and has to be accompanied by an amendment in docs/M1_DECISION_RECORD.md.

Provenance tags used throughout M1:
  [P] = taken from the paper (arXiv 2410.13085)
  [V] = verified by reading the released implementation
  [D] = derived by us (arithmetic on verified inputs)
  [H] = hypothesis, must be re-verified at S1 before any number depends on it
"""

from __future__ import annotations

from typing import Final

# --------------------------------------------------------------------------- #
# Splits. Values are exactly the strings observed in the released annotation
# files [V]; the id ranges are [V] but are re-asserted at S1 (gate G-DATA).
# --------------------------------------------------------------------------- #
TRAIN: Final = "training"
VAL: Final = "validation"
TEST: Final = "test"

SPLIT_ALIASES: Final[dict[str, str]] = {
    "training": TRAIN,
    "train": TRAIN,
    "validation": VAL,
    "val": VAL,
    "test": TEST,
}

#: D03 / K11 — ``validation`` is reserved. No M1 code path may consume it.
RESERVED_SPLITS: Final[frozenset[str]] = frozenset({VAL})

#: Counts the reconciliation at S2 must reproduce (§3 of the spec).
EXPECTED_COUNTS: Final[dict[str, int]] = {
    "train_images": 7000,
    "val_images": 1000,
    "test_images": 713,          # the 713-subset; the full test split is 2000 (D01)
    "test_images_full": 2000,
    "glaucoma_test_pos": 358,
    "glaucoma_test_neg": 355,
    "vqa_items": 4285,
    "vqa_images": 711,
    "vqa_yes": 3685,
    "vqa_no": 577,
    "vqa_noncanonical": 23,
    "pairs_total": 2281,
    "pairs_images": 909,
}

# --------------------------------------------------------------------------- #
# Retrieval / adaptive-k (D14, D15, D16, X3)
# --------------------------------------------------------------------------- #
EPS: Final = 1e-6                 # floor inside log() and ratios
K_MAX: Final = 9                  # D14 pre-registered comparison width
K_GRID: Final = (1, 3, 5, 9)      # D16 arm C
K_MAX_SWEEP: Final = (5, 9, 15)   # X-C5 secondary: empirical cliff, not assumed
TAU: Final = 1.5                  # [V] released shell scripts
GAMMA_GRID: Final = (0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00)  # D13

#: Number of neighbours used by the confirmatory kNN classifier (D17).
PRIMARY_K: Final = 5

# --------------------------------------------------------------------------- #
# Training — declared now, unused until S9. Kept here so the freeze tag covers
# them (D19, D20, D21).
# --------------------------------------------------------------------------- #
BATCH_SIZE: Final = 128           # D05
BATCH_FALLBACK: Final = (128, 96, 64)   # D20, strict order
LR: Final = 1e-4                  # [P] A.1.2
LR_LINEAR_FALLBACK: Final[dict[int, float]] = {128: 1e-4, 96: 7.5e-5, 64: 5e-5}
LR_CONTINGENCY: Final = 2.5e-5    # D27 only
WEIGHT_DECAY: Final = 1e-2
EPOCHS: Final = 360
WARMUP: Final = 200
EMBED_BATCH_SIZE: Final = 64      # D23 / K03
N_FOLDS: Final = 5                # D04
FOLD_SEEDS: Final = tuple(1000 + i for i in range(N_FOLDS))  # D21

# --------------------------------------------------------------------------- #
# Evaluation (D12, D18, K06, K07)
# --------------------------------------------------------------------------- #
ALPHA: Final = 0.05
N_RESAMPLES: Final = 2000         # production; tests use far fewer
EVAL_SEED: Final = 12345
MIN_SUBGROUP_N: Final = 30        # K07
#: Holm-corrected family for the confirmatory endpoint (D17/D18).
SECONDARY_FAMILY: Final = (
    "p1_r1",
    "p2_auroc_713",
    "p3_cost_matched_utility",
)

# --------------------------------------------------------------------------- #
# Annotation hygiene
# --------------------------------------------------------------------------- #
#: Answers that count as canonical after normalisation (X2). Everything else is
#: enumerated for M2, never silently coerced.
CANONICAL_ANSWERS: Final[frozenset[str]] = frozenset({"yes", "no"})

#: Metadata columns we expect to be able to subgroup on (K07). ``None`` means
#: "absent from the record", which is different from an explicit "unknown".
SUBGROUP_KEYS: Final = ("race", "gender", "ethnicity", "language")


# --------------------------------------------------------------------------- #
# S8 — cross-validation partitioning (added 2025-12-19, D31).
# APPEND-ONLY: no value above this line was changed when this block was added.
# --------------------------------------------------------------------------- #
#: Fixed literal seed for the fold assignment — deliberately **not** a timestamp,
#: so the partition is reproducible years from now and on another machine.
PARTITION_SEED: Final = 20251219
PARTITION_STRATEGY: Final = "stratified"
PARTITION_STRATEGIES: Final = ("stratified", "hash")

#: Provenance tag a gamma sweep is allowed to carry. Anything else is refused (D12).
SWEEP_PROVENANCE: Final = "cv"
FORBIDDEN_SWEEP_PROVENANCE: Final = ("test", "validation", "val")

#: K04 run-manifest stage names and the memory ceiling of the target GPU.
STAGES: Final = ("embedding", "cv_train", "refit", "contingency", "test_eval")
VRAM_LIMIT_MB: Final = 4096          # hard ceiling of the RTX 2050 (spec)
VRAM_WARN_MB: Final = 3600           # G-TRAIN working budget


class ConfigError(RuntimeError):
    """Raised when a constant is used in a way its own definition forbids."""


def resolve_split(name: str) -> str:
    """Map any accepted spelling to a canonical split name."""
    try:
        return SPLIT_ALIASES[name.strip().lower()]
    except KeyError:
        raise ConfigError(f"unknown split {name!r}; known: {sorted(SPLIT_ALIASES)}") from None


def guard_split(name: str, *, allow_val: bool = False) -> str:
    """Enforce D03/K11: the reserved split cannot be loaded by accident.

    ``allow_val`` exists only so that an *explicit* future caller can opt in; no
    M1 module may pass it. A CI test asserts that every shipped caller does not.
    """
    canonical = resolve_split(name)
    if canonical in RESERVED_SPLITS and not allow_val:
        raise ConfigError(
            f"split {canonical!r} is reserved (D03): it backs the RAG-PT preference "
            "set and must not be used for training, tuning or model selection"
        )
    return canonical
