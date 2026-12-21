"""Dataset registry — explicit registration, explicit refusal (Stage 1).

Mirrors :class:`m1.routing.domain.DomainRegistry`: construction validates,
lookup never guesses, and an unknown id is refused *by name* — routing a
query through the wrong dataset would be a methodology substitution, not a
convenience. There is no silent default: the caller (settings, later stages)
must name the dataset it wants.
"""

from __future__ import annotations

from typing import Iterable

from m1.data.schema import M1Error
from m1.dataset.spec import DatasetSpec


class DatasetError(M1Error):
    """A dataset id, registration, or spec is invalid."""


class DatasetRegistry:
    """Known datasets. Construction validates; lookup never guesses."""

    def __init__(self, specs: Iterable[DatasetSpec] = ()) -> None:
        self._specs: dict[str, DatasetSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: DatasetSpec) -> None:
        """Register one spec; duplicate ids are refused, never replaced."""
        dataset_id = spec.dataset_id
        if not dataset_id or dataset_id != dataset_id.strip():
            raise DatasetError(
                f"dataset id {dataset_id!r} must be non-empty and unpadded"
            )
        if dataset_id in self._specs:
            raise DatasetError(
                f"dataset {dataset_id!r} is already registered — "
                "refusing to replace it"
            )
        self._specs[dataset_id] = spec

    def get(self, dataset_id: str) -> DatasetSpec:
        """Return the registered spec, or refuse — no fallback, no guessing."""
        try:
            return self._specs[dataset_id]
        except KeyError:
            known = ", ".join(sorted(self._specs)) or "<none>"
            raise DatasetError(
                f"unknown dataset id {dataset_id!r} — refusing to guess; "
                f"registered: {known}"
            ) from None

    def __contains__(self, dataset_id: object) -> bool:
        return dataset_id in self._specs

    def ids(self) -> tuple[str, ...]:
        """Every registered id, sorted (stable for reports and tests)."""
        return tuple(sorted(self._specs))
