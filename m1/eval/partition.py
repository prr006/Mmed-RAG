"""S8 — deterministic five-fold partitioning (X1, D04, D09, D31).

What X1 requires
----------------
The folds partition the **training** corpus. For fold ``f`` the model trains on
``train_ids(f)`` (5,600 images) and is queried with ``query_ids(f)`` (1,400 images
it has never seen). The 7,000 corpus reports form the retrieval index in every
fold, because the query image's own report must be *present* to be findable — the
leak being prevented is train-on-test for the **image encoder**, not the presence
of the text target.

How the partition is chosen (D31)
---------------------------------
``strategy="stratified"`` (default): items are grouped by glaucoma label, each
stratum is shuffled with a seed derived from ``(PARTITION_SEED, label)``, and the
concatenated order is dealt round-robin across folds. Two properties follow:

* every fold carries both classes, so a per-fold AUROC is defined at all — with
  contiguous id blocks this is not guaranteed;
* fold sizes differ by at most 1 after a deterministic rebalancing pass.

``strategy="hash"``: order by ``sha256(seed, item_id)``. Label-free, equally
deterministic, used when labels are deliberately withheld — it is the control that
shows the stratification is doing something.

Both are **order-independent**: the input sequence is sorted before anything else
happens, so a caller that scans files in a different order gets the identical plan.
That is asserted at the call site by a digest, and by a test.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields, is_dataclass
from typing import Iterable, Mapping, Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.dataset.fairvlmed import FAIRVLMED


class PartitionError(M1Error):
    """The fold plan is impossible or internally inconsistent."""


def _digest_int(seed: int, key: object) -> int:
    """Stable 64-bit integer from ``(seed, key)`` — unlike ``hash()``, which is salted."""
    raw = f"{seed}:{key}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _stratum_order(ids: Sequence[int], seed: int, key: object) -> list[int]:
    ordered = sorted(ids)                       # sort first: input order cannot matter
    rng_seed = _digest_int(seed, key)
    # local import keeps the module import-light for the pure helpers above
    import random

    random.Random(rng_seed).shuffle(ordered)
    return ordered


@dataclass(frozen=True, slots=True)
class Fold:
    """One cross-validation split: what the model never sees, and what it does."""

    index: int
    query_ids: tuple[int, ...]
    train_ids: tuple[int, ...]

    @property
    def n_query(self) -> int:
        return len(self.query_ids)

    @property
    def n_train(self) -> int:
        return len(self.train_ids)

    def leakage(self) -> set[int]:
        """Ids present in both halves. Must always be empty."""
        return set(self.query_ids) & set(self.train_ids)


@dataclass(frozen=True, slots=True)
class TrainingSplit:
    """Exactly what the retriever may see for one fold: **ids, and nothing else**.

    D31 is accepted on condition that the labels used to *build* the stratified
    partition never reach retrieval-model training or hyperparameter tuning outside
    the pre-registered evaluation protocol. This type is how that condition is
    enforced rather than promised: it has no label field, no mapping, no derived
    attribute that could carry one, so a training path that wants labels has to go
    and find them somewhere else — which is then visible in review.
    """

    fold: int
    item_ids: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.item_ids)


#: Field/attribute markers that indicate an object is carrying per-item labels.
#: Structural marker names that never belong in a training payload, plus
#: every recorded-label name from the dataset spec (FairVLMed contributes
#: "glaucoma"). The refusal set for FairVLMed is unchanged.
_LABEL_MARKERS: tuple[str, ...] = (
    "label",
    "target",
    "class_id",
    "ground_truth",
    *(f.name.casefold() for f in FAIRVLMED.labels),
)


def assert_label_free(payload: object, *, where: str = "training payload") -> None:
    """Refuse to hand a label-bearing object to a training path (D31 condition b).

    This is a coarse structural check on purpose: it catches the realistic mistake
    (someone passes the ``dict[int, int]`` they stratified with) without pretending
    to be a capability system.
    """
    if isinstance(payload, Mapping):
        # the realistic mistake: handing over the dict used for stratification
        names = [str(key) for key in payload]
    elif is_dataclass(payload) and not isinstance(payload, type):
        names = [f.name for f in fields(payload)]
    elif hasattr(payload, "__dict__"):
        names = [name for name in vars(payload)]
    elif isinstance(payload, (list, tuple, set, frozenset)):
        sample = next(iter(payload), None)
        names = [str(key) for key in sample] if isinstance(sample, Mapping) else []
    else:
        names = []
    hits = sorted({name for name in names for marker in _LABEL_MARKERS if marker in name.lower()})
    if hits:
        raise PartitionError(
            f"{where} carries label-bearing field(s) {hits}; labels may only be used by the "
            "pre-registered evaluation protocol, never by retrieval training or tuning (D31)"
        )


@dataclass(frozen=True, slots=True)
class FoldPlan:
    n_folds: int
    seed: int
    strategy: str
    assignment: Mapping[int, int]
    folds: tuple[Fold, ...]

    # ------------------------------------------------------------------ access
    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.assignment))

    def fold_of(self, item_id: int) -> int:
        try:
            return int(self.assignment[int(item_id)])
        except KeyError:
            raise PartitionError(f"item {item_id} is not part of this plan") from None

    def query_ids(self, fold: int) -> tuple[int, ...]:
        return self._fold(fold).query_ids

    def train_ids(self, fold: int) -> tuple[int, ...]:
        return self._fold(fold).train_ids

    def _fold(self, index: int) -> Fold:
        if not 0 <= index < self.n_folds:
            raise PartitionError(f"fold {index} out of range 0..{self.n_folds - 1}")
        return self.folds[index]

    def training_split(self, fold: int) -> TrainingSplit:
        """The label-free view a training loop receives for this fold."""
        split = TrainingSplit(fold=self._fold(fold).index, item_ids=self._fold(fold).train_ids)
        assert_label_free(split, where=f"training split for fold {fold}")
        return split

    def sizes(self) -> dict[int, int]:
        return {fold.index: fold.n_query for fold in self.folds}

    # ------------------------------------------------------------ validation
    def assert_valid(self, expected_ids: Iterable[int] | None = None) -> None:
        """Coverage, disjointness, balanced sizes, and no fold leakage."""
        planned = set(self.assignment)
        if expected_ids is not None:
            expected = {int(i) for i in expected_ids}
            missing = sorted(expected - planned)[:5]
            extra = sorted(planned - expected)[:5]
            if missing or extra:
                raise PartitionError(f"plan does not match the corpus (missing {missing}, extra {extra})")

        if len(self.folds) != self.n_folds:
            raise PartitionError(f"{len(self.folds)} folds built for n_folds={self.n_folds}")

        for fold in self.folds:
            if fold.leakage():
                sample = sorted(fold.leakage())[:5]
                raise PartitionError(f"fold {fold.index} leaks {len(fold.leakage())} query ids into training, e.g. {sample}")
            union = set(fold.query_ids) | set(fold.train_ids)
            if union != planned:
                raise PartitionError(f"fold {fold.index} does not cover the corpus ({len(union)} of {len(planned)})")
            if not fold.query_ids:
                raise PartitionError(f"fold {fold.index} has no query items")
            if not fold.train_ids and self.n_folds > 1:
                raise PartitionError(f"fold {fold.index} has no training items")

        sizes = [len(fold.query_ids) for fold in self.folds]
        if max(sizes) - min(sizes) > 1:
            raise PartitionError(f"fold sizes are imbalanced: {sizes}")

        for item_id, fold_index in self.assignment.items():
            if item_id not in self.folds[fold_index].query_ids:
                raise PartitionError(f"item {item_id} is assigned to fold {fold_index} but absent from it")

    # --------------------------------------------------------------- identity
    def digest(self) -> str:
        payload = {
            "n_folds": self.n_folds,
            "seed": self.seed,
            "strategy": self.strategy,
            "assignment": sorted((int(i), int(f)) for i, f in self.assignment.items()),
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()

    def summary(self) -> str:
        sizes = ", ".join(f"f{i}:{n}" for i, n in sorted(self.sizes().items()))
        return f"FoldPlan({self.strategy}, n={len(self.assignment)}, {sizes}, digest {self.digest()[:12]}…)"


def _rebalance(assignment: dict[int, int], n_folds: int) -> None:
    """Move the highest ids from the largest folds until sizes differ by at most 1."""
    for _ in range(len(assignment)):          # bounded: every move reduces imbalance
        counts = {f: 0 for f in range(n_folds)}
        for fold in assignment.values():
            counts[fold] += 1
        largest = max(counts, key=lambda f: (counts[f], -f))
        smallest = min(counts, key=lambda f: (counts[f], f))
        if counts[largest] - counts[smallest] <= 1:
            return
        movable = sorted(i for i, f in assignment.items() if f == largest)
        assignment[movable[-1]] = smallest
    else:  # pragma: no cover - would need a pathological plan
        raise PartitionError("rebalancing did not converge")


def make_folds(
    item_ids: Sequence[int],
    *,
    labels: Mapping[int, int] | None = None,
    n_folds: int = config.N_FOLDS,
    seed: int = config.PARTITION_SEED,
    strategy: str = config.PARTITION_STRATEGY,
) -> FoldPlan:
    """Build the deterministic fold plan. Raises rather than guessing."""
    ids = sorted(int(i) for i in item_ids)
    if len(set(ids)) != len(ids):
        raise PartitionError("duplicate item ids in the corpus")
    if n_folds < 2:
        raise PartitionError(f"n_folds must be >= 2, got {n_folds}")
    if len(ids) < n_folds:
        raise PartitionError(f"{len(ids)} items cannot fill {n_folds} folds")
    if strategy not in config.PARTITION_STRATEGIES:
        raise PartitionError(f"unknown strategy {strategy!r}; known: {config.PARTITION_STRATEGIES}")

    if strategy == "stratified":
        if labels is None:
            raise PartitionError("strategy='stratified' needs labels; pass strategy='hash' to partition without them")
        missing = [i for i in ids if i not in labels]
        if missing:
            # never fall back to a different strategy silently (the whole point of D31)
            raise PartitionError(
                f"strategy='stratified' needs a label for every item; {len(missing)} missing, e.g. {missing[:5]}"
            )
        strata: dict[int, list[int]] = {}
        for item_id in ids:
            label = int(labels[item_id])
            if label not in (0, 1):
                raise PartitionError(f"item {item_id} has label {label}; only 0/1 are stratified")
            strata.setdefault(label, []).append(item_id)
        order: list[int] = []
        for label in sorted(strata):
            order.extend(_stratum_order(strata[label], seed, f"label:{label}"))
    else:  # "hash"
        order = sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())

    assignment = {item_id: position % n_folds for position, item_id in enumerate(order)}
    _rebalance(assignment, n_folds)

    folds = []
    for index in range(n_folds):
        query = tuple(i for i in ids if assignment[i] == index)
        train = tuple(i for i in ids if assignment[i] != index)
        folds.append(Fold(index=index, query_ids=query, train_ids=train))

    plan = FoldPlan(
        n_folds=n_folds,
        seed=seed,
        strategy=strategy,
        assignment={i: assignment[i] for i in ids},
        folds=tuple(folds),
    )
    plan.assert_valid(expected_ids=ids)
    return plan


# --------------------------------------------------------------------------- #
# Leakage helpers used by S1/S8 gates
# --------------------------------------------------------------------------- #
def overlap(left: Iterable[int], right: Iterable[int]) -> set[int]:
    return {int(i) for i in left} & {int(i) for i in right}


def assert_no_overlap(left: Iterable[int], right: Iterable[int], *, label: str) -> None:
    """Corpus/test (or any two populations) must be disjoint; silence is a bug."""
    shared = overlap(left, right)
    if shared:
        sample = sorted(shared)[:5]
        raise PartitionError(f"populations overlap ({label}): {len(shared)} ids, e.g. {sample}")
