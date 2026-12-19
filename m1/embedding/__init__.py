"""Embedding artefacts for S4: integrity, filename alignment, guarded row access.

NumPy is imported inside functions only, so this package imports on a machine
without it (G-RETR E1) and ``make m1-verify`` keeps working there.
"""

from m1.embedding.alignment import (
    Alignment,
    AlignmentError,
    RecordEntry,
    Records,
    assert_subset_of,
    build_alignment,
    forbidden_and_present,
    parse_records,
)
from m1.embedding.artifacts import (
    ArtifactError,
    ArtifactInfo,
    ArtifactSpec,
    NumpyRequired,
    ValueCheck,
    check_finite_and_unit_norm,
    inspect,
    inspect_all,
    iter_rows,
    row_values,
    sha256_array,
    sha256_file,
)
from m1.embedding.store import (
    EmbeddingStore,
    MissingRecord,
    SplitAbsent,
    SplitForbidden,
    SplitView,
    StoreError,
)

__all__ = [
    "Alignment",
    "AlignmentError",
    "ArtifactError",
    "ArtifactInfo",
    "ArtifactSpec",
    "EmbeddingStore",
    "MissingRecord",
    "NumpyRequired",
    "RecordEntry",
    "Records",
    "SplitAbsent",
    "SplitForbidden",
    "SplitView",
    "StoreError",
    "ValueCheck",
    "assert_subset_of",
    "build_alignment",
    "check_finite_and_unit_norm",
    "forbidden_and_present",
    "inspect",
    "inspect_all",
    "iter_rows",
    "parse_records",
    "row_values",
    "sha256_array",
    "sha256_file",
]
