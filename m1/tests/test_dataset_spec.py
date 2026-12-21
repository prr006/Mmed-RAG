"""Phase 2 Stage 1 — dataset spec, registry, and config re-exports.

GATE: G-DATASET. Stdlib harness (no pytest). Three things are pinned here:

1. the spec is frozen, complete, and holds the exact historical FairVLMed
   values (an extraction typo must fail loudly, not drift silently);
2. the registry refuses unknown ids by name — no silent default dataset;
3. ``m1.config`` re-exports bind to the spec (same objects, same values),
   and the explorer's unchanged constants still match the spec, so the two
   homes cannot diverge before Stage 3 removes the explorer's copies.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

from m1 import config
from m1.dataset import FAIRVLMED, REGISTRY, DatasetError, DatasetRegistry
from m1.dataset.spec import ArtifactLayout

GATE = "G-DATASET"


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def test_spec_is_frozen() -> None:
    _raises(FrozenInstanceError, lambda: setattr(FAIRVLMED, "dataset_id", "x"))
    _raises(FrozenInstanceError, lambda: setattr(FAIRVLMED.embedding, "dim", 512))
    _raises(FrozenInstanceError, lambda: setattr(FAIRVLMED.splits, "train", "fit"))


def test_fairvlmed_spec_is_complete() -> None:
    spec = FAIRVLMED
    assert spec.dataset_id == "fairvlmed"
    assert spec.display_name == "Harvard-FairVLMed"
    assert spec.modality == "Slo fundus photograph"
    assert spec.license.name == "CC BY-NC-ND 4.0"
    assert spec.license.url.startswith("https://")
    assert spec.license.terms
    assert (spec.splits.train, spec.splits.validation, spec.splits.test) == (
        "training", "validation", "test",
    )
    assert spec.image.member == "slo_fundus"
    assert spec.image.dtype == "uint8"
    assert spec.image.shape == (664, 512)
    assert spec.image.dims == "664 x 512"
    assert [f.name for f in spec.metadata.fields] == [
        "age", "gender", "race", "ethnicity", "language", "marital_status",
    ]
    assert (spec.metadata.age_min, spec.metadata.age_max) == (0, 120)
    assert spec.metadata.codebook_source
    assert [lb.name for lb in spec.labels] == ["glaucoma"]
    assert spec.labels[0].codebook == {0: "Non-Glaucoma", 1: "Glaucoma"}
    assert spec.embedding.model_id == "RN50-CC12M"
    assert spec.embedding.display_name == "RN50-CC12M (OpenCLIP)"
    assert spec.embedding.dim == 1024
    assert spec.retrieval.similarity == "cosine"
    assert spec.retrieval.k_store == 15
    assert spec.eval.subset_endpoints == ("report_bridge_713",)
    assert spec.eval.subgroup_keys == ("race", "gender", "ethnicity", "language")
    assert len(spec.eval.expected_counts) == 13
    assert spec.artifact_hints == ArtifactLayout(
        records="records.json",
        rankings="rankings.jsonl",
        summary="summary.json",
        test_labels="test_labels.json",
    )
    assert len(spec.research_notes) == 5


def test_config_values_are_unchanged() -> None:
    """Extraction must not alter a single historical value (D34)."""
    assert config.EXPECTED_COUNTS == {
        "train_images": 7000,
        "val_images": 1000,
        "test_images": 713,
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
    assert config.EMBED_DIM == 1024
    assert config.EMBED_DTYPE == "float32"
    assert config.EMBED_TOL == 1e-5
    assert config.TEXT_COUNT == 7000
    assert config.TEXT_CONTEXT_LEN == 77
    assert config.SUBSET_713 == "report_bridge_713"
    assert config.SUBGROUP_KEYS == ("race", "gender", "ethnicity", "language")
    assert config.RESERVED_SPLITS == frozenset({"validation"})
    assert config.SPLIT_ALIASES == {
        "training": "training",
        "train": "training",
        "validation": "validation",
        "val": "validation",
        "test": "test",
    }
    assert (config.TRAIN, config.VAL, config.TEST) == (
        "training", "validation", "test",
    )


def test_config_reexports_bind_to_the_spec() -> None:
    """Containers are the spec's own objects; scalars compare equal."""
    spec = FAIRVLMED
    assert config.EXPECTED_COUNTS is spec.eval.expected_counts
    assert config.SPLIT_ALIASES is spec.splits.aliases
    assert config.RESERVED_SPLITS is spec.splits.reserved
    assert config.SUBGROUP_KEYS is spec.eval.subgroup_keys
    assert config.EMBED_DIM == spec.embedding.dim
    assert config.EMBED_DTYPE == spec.embedding.dtype
    assert config.EMBED_TOL == spec.embedding.tol
    assert config.TEXT_COUNT == spec.embedding.text_count
    assert config.TEXT_CONTEXT_LEN == spec.embedding.context_len
    assert config.SUBSET_713 == spec.eval.subset_endpoints[0]


def test_config_helpers_still_behave() -> None:
    assert config.resolve_split("Train") == "training"
    assert config.resolve_split("TEST") == "test"
    _raises(config.ConfigError, lambda: config.resolve_split("holdout"),
            match="unknown split")
    assert config.guard_split("test") == "test"
    _raises(config.ConfigError, lambda: config.guard_split("validation"),
            match="reserved")


def test_registry_get_and_membership() -> None:
    empty = DatasetRegistry()
    assert empty.ids() == ()
    assert "fairvlmed" not in empty
    _raises(DatasetError, lambda: empty.get("fairvlmed"), match="refusing to guess")
    reg = DatasetRegistry((FAIRVLMED,))
    assert reg.get("fairvlmed") is FAIRVLMED
    assert "fairvlmed" in reg
    assert reg.ids() == ("fairvlmed",)


def test_unknown_dataset_id_refuses_by_name() -> None:
    exc = _raises(DatasetError, lambda: REGISTRY.get("mimic-cxr"),
                  match="unknown dataset id")
    assert "refusing to guess" in str(exc)
    assert "fairvlmed" in str(exc)          # the refusal names what IS known
    _raises(DatasetError, lambda: REGISTRY.get(""), match="unknown dataset id")
    _raises(DatasetError, lambda: REGISTRY.get(None), match="unknown dataset id")


def test_production_registry_holds_only_fairvlmed() -> None:
    # WP-α2: IU-Xray (annotation-only) joins the registry; FairVLMed
    # remains the only *production* dataset. ids() is sorted.
    assert REGISTRY.ids() == ("fairvlmed", "iu-xray")
    assert REGISTRY.get("fairvlmed") is FAIRVLMED


def test_duplicate_registration_refuses_replacement() -> None:
    reg = DatasetRegistry((FAIRVLMED,))
    _raises(DatasetError, lambda: reg.register(FAIRVLMED),
            match="already registered")
    assert reg.get("fairvlmed") is FAIRVLMED


def test_retrieval_k_store_matches_protocol_depth() -> None:
    from m1.retrieval.rank_run import K_STORE
    assert FAIRVLMED.retrieval.k_store == K_STORE == 15


def test_explorer_constants_match_the_spec() -> None:
    """Stage 3 will delete the explorer's copies; until then they must match."""
    from app import explorer
    spec = FAIRVLMED
    assert explorer.IMAGE_MEMBER == spec.image.member
    assert explorer.META_MEMBERS == tuple(f.name for f in spec.metadata.fields)
    assert explorer.META_MEMBER_ALIASES == spec.metadata.aliases()
    assert explorer.FAIRVLMED_CODES == spec.metadata.codebooks()
    assert (explorer.AGE_MIN, explorer.AGE_MAX) == (
        spec.metadata.age_min, spec.metadata.age_max,
    )
    assert explorer.LIMITATIONS == spec.research_notes
