"""Phase 2 Stage 3 — explorer ↔ dataset abstraction wiring (G-APP).

GATE: G-APP. Stdlib harness (no pytest). Proves:

* settings gain ``dataset_id`` (``M1_APP_DATASET``, default ``fairvlmed``)
  and the service resolves its spec/adapter through the registry — an
  unknown id is refused by name at construction;
* dashboard/dataset facts are read from the *injected* spec: a toy dataset
  served through a fake adapter must produce toy values everywhere, so no
  FairVLMed literal can survive in the dashboard path;
* the FairVLMed defaults reproduce the historical values byte-for-byte
  (the HTTP golden comparison is run separately against :8000/:8002).

Synthetic fixtures only — no research artifacts, rankings, or real data.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from app.demo import build_fixture
from app.explorer import ExplorerService
from app.settings import Settings, load_settings
from m1.dataset import (
    FAIRVLMED,
    ArtifactLayout,
    DatasetError,
    DatasetSpec,
    EmbeddingSpec,
    EvalEndpoints,
    FairVLMedAdapter,
    ImageSpec,
    LicenseSpec,
    MetadataSchema,
    RetrievalConfig,
    SplitSpec,
    build_adapter,
)

GATE = "G-APP"


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _minimal_root(base: Path) -> Path:
    """One record, no artifacts — enough for dashboard/dataset stats."""
    root = base / "ds"
    (root / "Training").mkdir(parents=True)
    (root / "records.json").write_text(
        json.dumps([
            {"filename": "data_00001.npz", "split": "Training",
             "path": "Training/data_00001.npz"},
        ]),
        encoding="utf-8",
    )
    return root


def _service(root: Path, **overrides) -> ExplorerService:
    adapter = overrides.pop("adapter", None)
    kwargs: dict = dict(
        dataset_root=str(root),
        records_path=str(root / "records.json"),
        embeddings_path="",
        p2_run_dir=str(root / "p2-run"),
        p2_provenance="",
        demo_mode=True,
    )
    kwargs.update(overrides)
    return ExplorerService(Settings(**kwargs), adapter=adapter)


def _toy_spec() -> DatasetSpec:
    """A deliberately un-FairVLMed spec: different member, dims, model, k."""
    return DatasetSpec(
        dataset_id="toy",
        display_name="Toy Set",
        modality="synthetic",
        license=LicenseSpec(name="CC0-1.0", url="https://example.invalid",
                            terms="test fixture"),
        splits=SplitSpec(
            train="train", validation="validation", test="test",
            aliases={"train": "train", "validation": "validation",
                     "test": "test"},
            reserved=frozenset(),
        ),
        image=ImageSpec(member="pixels", dtype="uint8", shape=(4, 4),
                        description="toy image"),
        metadata=MetadataSchema(fields=(), age_min=1, age_max=2,
                                codebook_source="test"),
        labels=(),
        embedding=EmbeddingSpec(
            model_id="toy", display_name="Toy-Embed", tokenizer_id="toy",
            dim=8, dtype="uint8", precision="INT8", tol=0.0,
            context_len=4, text_count=12,
        ),
        retrieval=RetrievalConfig(similarity="dot", metric="dot", k_store=7),
        eval=EvalEndpoints(
            p1="toy p1", p2="toy p2", subset_endpoints=(),
            subgroup_keys=(), expected_counts={"train_images": 12},
        ),
        artifact_hints=ArtifactLayout(
            records="records.json",
            rankings="toy-rankings.jsonl",
            summary="toy-summary.json",
            test_labels="toy-labels.json",
        ),
        research_notes=("toy note",),
    )


class _ToyAdapter:
    """Minimal adapter stand-in: carries a spec, serves the dashboard path."""

    def __init__(self, spec: DatasetSpec) -> None:
        self.spec = spec
        self.capabilities = frozenset({"toy"})


# --------------------------------------------------------------------------- #
# settings.dataset_id
# --------------------------------------------------------------------------- #
def test_settings_dataset_id_default_and_override() -> None:
    assert load_settings(env={}).dataset_id == "fairvlmed"
    explicit = load_settings(env={"M1_APP_DATASET": "fairvlmed"})
    assert explicit.dataset_id == "fairvlmed"
    assert Settings().dataset_id == "fairvlmed"


# --------------------------------------------------------------------------- #
# service construction: registry-backed, injection-ready, fail-fast
# --------------------------------------------------------------------------- #
def test_service_defaults_to_fairvlmed_spec_and_adapter() -> None:
    with tempfile.TemporaryDirectory(prefix="m1-s3-") as tmp:
        svc = _service(_minimal_root(Path(tmp)))
    assert svc.spec is FAIRVLMED
    assert isinstance(svc.adapter, FairVLMedAdapter)
    assert svc.adapter.spec is svc.spec
    # construction loads nothing: no records, no rankings, no labels
    assert svc._records is None and svc._rankings is None


def test_service_refuses_unknown_dataset_id() -> None:
    _raises(
        DatasetError,
        lambda: ExplorerService(Settings(dataset_id="mimic-cxr")),
        match="unknown dataset id",
    )
    exc = _raises(
        DatasetError,
        lambda: ExplorerService(Settings(dataset_id="mimic-cxr")),
    )
    assert "fairvlmed" in str(exc)          # refusal names what IS registered


def test_build_adapter_returns_fairvlmed_with_spec() -> None:
    adapter = build_adapter("fairvlmed")
    assert isinstance(adapter, FairVLMedAdapter)
    assert adapter.spec is FAIRVLMED
    _raises(DatasetError, lambda: build_adapter("retina-x"),
            match="unknown dataset id")


def test_injected_adapter_carries_its_spec() -> None:
    toy = _ToyAdapter(_toy_spec())
    with tempfile.TemporaryDirectory(prefix="m1-s3-") as tmp:
        svc = ExplorerService(Settings(), adapter=toy)
    assert svc.spec is toy.spec
    assert svc.spec.dataset_id == "toy"


# --------------------------------------------------------------------------- #
# dashboard facts come from the injected spec (no FairVLMed literals)
# --------------------------------------------------------------------------- #
def test_toy_dashboard_reads_every_fact_from_the_injected_spec() -> None:
    toy_spec = _toy_spec()
    with tempfile.TemporaryDirectory(prefix="m1-s3-") as tmp:
        svc = _service(_minimal_root(Path(tmp)), adapter=_ToyAdapter(toy_spec))
        dash = svc.dashboard()
        stats = svc.dataset_stats()

    assert dash["embeddings"]["model"] == "Toy-Embed"
    assert dash["embeddings"]["precision"] == "INT8"
    assert dash["retrieval"]["similarity"] == "dot"
    assert dash["retrieval"]["k_stored"] == 7
    assert dash["retrieval"]["rankings_path"].endswith("toy-rankings.jsonl")
    assert dash["limitations"] == ("toy note",)
    assert dash["dataset"]["image"] == {
        "member": "pixels", "dtype": "uint8", "dims": "4 x 4",
        "description": "toy image",
    }
    assert stats["image"] == dash["dataset"]["image"]
    # Stage 4: presentation facts are read from the injected spec too
    assert dash["dataset"]["display_name"] == "Toy Set"
    assert dash["dataset"]["modality"] == "synthetic"
    assert dash["dataset"]["license"] == {
        "name": "CC0-1.0", "url": "https://example.invalid",
        "terms": "test fixture",
    }
    assert dash["dataset"]["codebook_source"] == "test"


def test_default_dashboard_reproduces_fairvlmed_values() -> None:
    with tempfile.TemporaryDirectory(prefix="m1-s3-") as tmp:
        svc = _service(_minimal_root(Path(tmp)))
        dash = svc.dashboard()
        stats = svc.dataset_stats()

    spec = FAIRVLMED
    assert dash["embeddings"]["model"] == spec.embedding.display_name
    assert dash["embeddings"]["model"] == "RN50-CC12M (OpenCLIP)"
    assert dash["embeddings"]["precision"] == "FP32"
    assert dash["retrieval"]["similarity"] == "cosine"
    assert dash["retrieval"]["k_stored"] == 15
    assert dash["retrieval"]["rankings_path"].endswith("rankings.jsonl")
    assert dash["limitations"] == spec.research_notes
    assert dash["dataset"]["image"] == {
        "member": "slo_fundus", "dtype": "uint8", "dims": "664 x 512",
        "description": "Slo fundus photograph, uint8 grayscale, exactly as stored.",
    }
    assert stats["image"] == dash["dataset"]["image"]
    # Stage 4 (additive): spec-backed presentation facts for the frontend
    ds = dash["dataset"]
    assert ds["display_name"] == spec.display_name == "Harvard-FairVLMed"
    assert ds["modality"] == spec.modality == "Slo fundus photograph"
    assert ds["license"] == {
        "name": spec.license.name,
        "url": spec.license.url,
        "terms": spec.license.terms,
    }
    assert ds["license"]["name"] == "CC BY-NC-ND 4.0"
    assert ds["codebook_source"] == spec.metadata.codebook_source


# --------------------------------------------------------------------------- #
# ranking payload: corpus string derived from expected_counts
# --------------------------------------------------------------------------- #
_FIXTURE: Path | None = None


def _fixture() -> Path:
    global _FIXTURE
    if _FIXTURE is None:
        dest = Path(tempfile.mkdtemp(prefix="m1-s3-fx-")) / "demo"
        build_fixture(dest, records=40, seed=7)
        _FIXTURE = dest
    return _FIXTURE


def test_ranking_corpus_string_matches_expected_counts() -> None:
    svc = _service(_fixture())
    payload = svc.ranking(32, k=5)
    expected = FAIRVLMED.eval.expected_counts["train_images"]
    assert payload["corpus"] == (
        f"training split ({expected:,} rows on the full dataset)"
    )
    assert payload["corpus"] == "training split (7,000 rows on the full dataset)"


# --------------------------------------------------------------------------- #
# static assets: presentation facts are never hard-coded (Stage 4 acceptance)
# --------------------------------------------------------------------------- #
def test_static_assets_carry_no_hardcoded_dataset_facts() -> None:
    root = Path(__file__).resolve().parents[2]
    static = root / "app" / "static"
    banned = (
        "FairVLMed", "FairCLIP", "Harvard-", "RN50", "CC12M",
        "slo_fundus", "CC BY-NC-ND", "664", "7,000", "2,000", "10,000",
    )
    for name in ("app.js", "index.html"):
        text = (static / name).read_text(encoding="utf-8")
        for token in banned:
            assert token not in text, f"{name} still contains dataset literal {token!r}"

    # styles.css is the Ocular Atlas design system (plan Stage 4: untouched).
    # Prose/name literals are still banned there; the 664/512 aspect-ratio
    # constants stay by design — they are layout boxes, not stated facts, and
    # images render into them whatever the dataset provides.
    css = (static / "styles.css").read_text(encoding="utf-8")
    for token in ("FairVLMed", "FairCLIP", "RN50", "slo_fundus", "CC BY-NC-ND"):
        assert token not in css, f"styles.css contains dataset literal {token!r}"
