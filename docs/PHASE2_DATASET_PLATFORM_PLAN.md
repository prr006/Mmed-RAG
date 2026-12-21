# Phase 2 — Multi-Dataset Medical-Image Retrieval Platform

## Architecture audit and ordered implementation plan

**Status:** audit complete, no code changed by this document.
**Branch:** `arena/b49dfdf7-mmed-rag` (base `49caae66`). This document is an
uncommitted working-tree artifact; no commits or pushes were made during the
audit.

**Mission:** make MMed-RAG dataset-independent while keeping the FairVLMed
research results reproducible and untouched.

### Non-negotiable boundaries honored by this plan

| Boundary | How the plan complies |
|---|---|
| No new or downloaded dataset | Registry ships with exactly one dataset (`fairvlmed`). A second adapter is proven only with in-test synthetic data. |
| No embedding modification/regeneration | Embedding artifacts stay byte-identical; only where their *described* metadata is read from changes (config → spec), behind re-exports. |
| No P1/P2 or research evaluation reruns | All plan stages run only the existing offline test suite and jsdom checks; no ranking, summary, or report file is produced or touched. |
| No modification of rankings/reports/provenance/dataset files | Reader paths unchanged; provenance gains fields only for *future* runs, never rewritten for existing ones. |
| No deletion/reset/overwrite of artifacts | Plan contains zero write operations outside new source/test files. |
| Preserve Ocular Atlas + real FairVLMed integration | Stage acceptance includes byte-identical dashboard JSON for the `fairvlmed` spec and the live fixture/real-schema HTTP proofs re-run unchanged. |
| Preserve ranking-parser fix + metadata changes | The `rankings.jsonl` multi-line parser and `decode_record_metadata` contract are explicitly listed as untouched-by-stage constraints (§F, stages 3–4). |
| No invented patient records/metadata | Canonical schema rules (§E) forbid defaulting, synthesizing, or translating undocumented codes. |
| No commits/pushes during audit | This document only. |

Baseline at audit time: `python3 tools/m1_verify.py` → **542 tests / 9 gates /
0 failures** (normal and numpy-blocked); jsdom `smoke.js` 58/58, `prod.js`
23/23; live servers `:8000` (fixture) and `:8002` (real-schema).

---

## A. FairVLMed-specific assumption inventory

Every assumption found, by layer, with location. "K" = tightly coupled
(dataset facts hard-coded where a spec field belongs); "R" = reusable as-is;
"T" = reusable behind a parameter that already exists.

### A.1 Configuration — `m1/config.py`

| Assumption | Location | Class |
|---|---|---|
| `EXPECTED_COUNTS` = 7,000/1,000/2,000, test-subset 713, glaucoma 358/355, VQA 87,700/12,400/24,950, pairs 7,900/2,000 — FairVLMed release facts | `m1/config.py:50` | K |
| `EMBED_DIM = 1024` (RN50-CC12M, both towers) | `:200` | K |
| `TEXT_COUNT = 7000` (FairVLMed train text rows) | `:191` | K |
| `TEXT_CONTEXT_LEN = 77` (OpenCLIP tokenizer) | `:193` | T (model fact → EmbeddingSpec) |
| `SUBSET_713` = deferred 713-image endpoint (FairVLMed P1) | `:164` | K |
| `SUBGROUP_KEYS = (race, gender, ethnicity, language)` — FairVLMed demographic fields | `:141` | K |
| `RESERVED_SPLITS = {validation}` — protocol decision D03 (FairVLMed study design) | `:136` | K (protocol-flavored but study-specific) |
| `SPLIT_ALIASES` Training/Validation/Test + lower/upper — FairCLIP directory naming | `:120` | K |
| `EXPECTED_SPLIT_COUNTS = EXPECTED_COUNTS` | `:174` | K |
| `PRIMARY_K = 5`, `K_STORE = 15`, K-grid, γ/τ grids, α=0.05, folds=1000 | various | R (scientific protocol — stays in config) |

### A.2 Data layer — `m1/data/`

| Assumption | Location | Class |
|---|---|---|
| `ImageRecord` fields: `glaucoma`, `report`, `gpt4_summary`, `race`, `gender`, `ethnicity`, `language` — the FairVLMed row shape | `schema.py:47` | K |
| `VQARecord` with FairVLMed column names; `PairRecord` 7,900/2,000 semantics | `schema.py:106,141` | K (research-only surfaces) |
| Split resolution from FairCLIP artifacts: `Training/Validation/Test` dirs, `split_files.csv`, `data_summary.csv`; join candidates `filename/file/npz/npz_name` | `source.py:113,129,179,220` | K |
| Escalation prose references FairCLIP issue/README | `source.py:327` | K (cosmetic) |
| `EXPECTED_SPLIT_COUNTS` enforcement; glaucoma NPZ↔CSV agreement; label column candidates `glaucoma/label`; default `image_member=slo_fundus.npy` | `audit.py:106,232,450,711` | K/T (member already a parameter) |
| `load_images()` expects `id/image_id/img_id`, `use/split`, `glaucoma`, `report/gpt4_summary`, `race/gender/ethnicity/language` columns | `annotations.py:180,196,205,213` | K |
| NPZ/npy header parsing v1/v2/v3, no member-name interpretation | `npz.py:1-34` | R |
| `test_labels.json` (filename → label) consumed by app | `explorer.py:671` | K (FairVLMed P2 artifact) |

### A.3 Embedding pipeline — `m1/embedding/`

| Assumption | Location | Class |
|---|---|---|
| `bundle.provenance()["embed_dim"]` read from global `config.EMBED_DIM` | `bundle.py:105` | K |
| Store validation: every artifact dim must equal `config.EMBED_DIM` (K16) | `store.py:46`, `text_extract.py:46` | K |
| Alignment join by filename; split agreement vs CSV `use` column | `alignment.py:1-17` | T (contract generic, column names dataset-bound) |
| Writer emits `.npy` with dtype from config | `writer.py:19` | T |

### A.4 Retrieval — `m1/retrieval/`

| Assumption | Location | Class |
|---|---|---|
| Backend protocol, stdlib/faiss implementations, similarity (cosine/ip), corpus search, exact index | `backends.py`, `similarity.py`, `corpus.py`, `index.py` | R |
| `RankingPlan` + `K_STORE` validation; `m1.s4.run/1` manifest schema | `rank_run.py:125`, `retrieval_run.py:125` | R (schema name is historical) |
| Shape check `dim == config.EMBED_DIM` | `retrieval_run.py:196,210` | K (should read EmbeddingSpec) |
| Adaptive γ/τ policy constants | `adaptive.py` | R (protocol) |
| P2 plan: corpus = split `train`, queries = split `test`, strict 7,000/2,000 from `EXPECTED_COUNTS` | `experiment/p2_plan.py:2,56` | K for counts; split roles → SplitSpec |

### A.5 Evaluation — `m1/eval/`

| Assumption | Location | Class |
|---|---|---|
| P1 = image→report retrieval (R@1/5/10, MRR@10); P2 = glaucoma label-transfer kNN AUROC@5; 713-image deferred endpoint | `retrieval.py:1-20` | K (endpoint definitions are study-specific) |
| Report prose hard-codes "7,000 training images", "713-image secondary endpoint", dataset design statements | `report.py:280-300` | K |
| Top-k label fraction over corpus labels; label-transfer framing | `retrieval_metrics.py:1-19` | T (generic over any binary label) |
| Label markers include `"glaucoma"` | `partition.py:61` | K |
| AUROC/CI/bootstrap/McNemar/Holm/nDCG/gamma/ablation math | `metrics.py`, `stats.py`, `ndcg.py`, `gamma.py`, `ablation.py` | R |
| Manifest/report provenance: dataset/design statements in report header | `manifest.py:304` | K |

### A.6 Experiment orchestration — `m1/experiment/`

| Assumption | Location | Class |
|---|---|---|
| P1 manifest report text: pairs 7,900/2,000, 713 deferred | `p1_manifest.py:134,169` | K |
| `s4_driver` provenance: `image_emb/text_emb/records/checkpoint`, model `open_clip:RN50` default | `s4_driver.py:9,159,196` | T |
| K04 runner stage manifest (embedding/cv/refit/contingency/test) | `runner.py:26` | R (structure) |

### A.7 Routing — `m1/routing/`

| Assumption | Location | Class |
|---|---|---|
| `DomainRegistry`/`DomainRouter` with per-domain corpus+retriever bindings, refuse-unknown | `domain.py:31-70` | R — **already the multi-entity pattern Phase 2 needs** (domain ≠ dataset; both registries coexist) |

### A.8 Application — `app/`

| Assumption | Location | Class |
|---|---|---|
| `WINDOWS_DEFAULTS` paths `D:\data\FairVLMed`, `derived\RN50_CC12M_FP32\...`, `runs\p2-full-20261220`, `provenance\p2_provenance.json` | `settings.py:17-25` | K (deployment defaults; keep as *fairvlmed profile*) |
| Env knobs `M1_APP_DATASET_ROOT` etc. — one global dataset | `settings.py:28-36` | K |
| `IMAGE_MEMBER = "slo_fundus"` | `explorer.py:35` | K → ImageSpec |
| `META_MEMBERS` + `FAIRVLMED_CODES` (verified FairCLIP data dictionary) + `AGE_MIN/MAX` | `explorer.py:36-137` | K → MetadataSchema |
| `decode_record_metadata` six-key contract, tri-state values, `maritalstatus→marital_status` alias | `explorer.py:139-215` | T (mechanism generic; schema dataset-bound) — **preserve verbatim** |
| `rankings.jsonl` multi-line score parser + non-increasing validation | `explorer.py:497-517` | R — **local fix, preserve verbatim** |
| Hard-coded `"664 x 512"` image dims (stats block + API) | `explorer.py:832` | K → ImageSpec |
| Hard-coded `"RN50-CC12M (OpenCLIP)"` model name | `explorer.py:976` | K → EmbeddingSpec |
| `LIMITATIONS` tuple naming FairVLMed/Slo fundus/RN50 | `explorer.py:1024-1039` | K → spec text |
| `k_stored: 15` in dashboard | `explorer.py:983` | T (→ RetrievalConfig) |
| `glaucoma_label` join via `test_labels.json`; neighbour glaucoma labels in rankings | `explorer.py:671,751` | K (label name) |
| `glaucoma_fraction` neighbour-statistics from `m1.eval.retrieval` | `explorer.py:580` | T |
| Demo fixture: 664×512 `slo_fundus` NPZ, 8 members, FairVLMed column names | `demo.py:1-18,85-107` | K (but it *is* the fairvlmed fixture — correct by definition) |
| Frontend FairVLMed strings: data-dictionary legend, hero note, About bullets, license, model name, `664 × 512` fallbacks | `app.js:193,234,302,373,1363-1377,1437`; `index.html:60` | K → API-served spec fields |

### A.9 Tools — `tools/`

| Assumption | Location | Class |
|---|---|---|
| Preflight: FairVLMed archive reconnaissance, HF source-of-record, CC BY-NC-ND statement | `preflight_dataset.py:1-24` | K (S1 is inherently dataset-specific) |
| Audit defaults `--image-member slo_fundus.npy --image-shape 664x512 --members 8`, 7,000/1,000/2,000 | `audit_dataset.py:77-87` | T (all already flags; defaults = fairvlmed profile) |
| `--expect-counts` override exists | `audit_dataset.py:87` | T |
| Synthetic generator: FairVLMed-shaped (8 members, slo_fundus, glaucoma yes/no, 11-col CSV) | `synthetic_dataset.py:1-36,59-64` | K (correct: fairvlmed fixture factory) |
| Archive fingerprinting (S1 conditions 4-9) | `fingerprint_archive.py:1-8` | K |
| `s4_prepare_p1.py` / `s4_extract_text.py` docstrings: `D:\data\FairVLMed\...`, `gpt4_summary`/`image_id`/`use` columns | both files | K (cosmetic + column contract) |
| `m1_s4.py`, `train_retriever.py`, `s4_benchmark.py` FairVLMed paths/mentions | various | K (cosmetic) |

### A.10 Tests — `m1/tests/`

G-DATA (S1 audit/hardening/preflight) and G-SPLIT (S2 annotations) gates are
FairVLMed-shaped by design; `fixtures.py` builds FairVLMed-shaped synthetic
data. Class R: they are the regression net for stage 1–5 and must stay green
unchanged; only *new* gates may be added.

---

## B. Reusable vs tightly-coupled summary

**Reusable without change (R):** NPZ/npy header parsing (`m1/data/npz.py`),
PNG codec (`app/png.py`), stdlib NPZ container reading (`app/npz_image.py`
mechanism), rankings parser + freeze/verify machinery, retrieval backends +
similarity + corpus + exact index, adaptive-γ/τ policy, AUROC/CI/bootstrap/
McNemar/Holm/nDCG/γ math, domain registry pattern, HTTP layer + API shapes,
frontend design system + view structure, audit/preflight evidence discipline,
K04 stage manifest structure, `m1_verify` gate harness.

**Reusable behind a parameter (T):** member/shape/dtype audit flags (already
CLI), image member reading, label-fraction metrics, checkpoint/provenance
blocks, alignment join contract, `k_stored`, env-driven settings.

**Tightly coupled (K):** everything in the tables above — dataset counts,
embedding dimension, metadata schema + codebooks, split artifacts/columns,
label semantics + report prose, display strings, tool defaults, demo fixture
shape (correctly so), VQA/pairs surfaces.

**Structural observation:** the platform already has (1) a *protocol*
constant home (`m1/config.py`, decision-record governed), (2) a *domain*
registry (`m1.routing.domain`), (3) a *run artifact* schema
(`m1.s4.run/1`). Phase 2 adds the missing fourth pillar: a **dataset spec +
registry + adapter**, and re-homes every "K" item into it.

---

## C. Target architecture

```
m1/dataset/                      ← NEW package (Phase 2)
├── spec.py         DatasetSpec, SplitSpec, ImageSpec, MetadataSchema,
│                   Codebook, LabelSpec, EmbeddingSpec, RetrievalConfig,
│                   EvalEndpoints, LicenseSpec  (frozen dataclasses)
├── registry.py     DatasetRegistry: register/get/require; unknown id →
│                   refuse (same philosophy as DomainRegistry, no fallback)
├── adapter.py      DatasetAdapter protocol (discovery, records, image,
│                   metadata, labels, splits, annotations, capabilities)
├── fairvlmed.py    FairVLMedSpec + FairVLMedAdapter — first implementation,
│                   all constants moved here verbatim from config/explorer
└── (future) png_csv.py  second adapter — NOT part of initial delivery

m1/config.py        ← protocol constants only (K-grid, γ/τ, α, folds,
                      PRIMARY_K, K_STORE); dataset facts re-exported from
                      fairvlmed.py during migration so no call site breaks

app/
├── settings.py     + dataset_id (env M1_APP_DATASET, default "fairvlmed");
│                   path defaults become a per-dataset profile
├── explorer.py     ExplorerService(settings, spec) — module constants
│                   replaced by spec fields; ranking parser + metadata
│                   decode contract unchanged
└── (API)           dataset block in /api/dashboard + /api/dataset gains
                    display fields served from spec (license, model, image
                    dims, limitations)

m1/embedding|retrieval|eval|experiment
                    dimension/counts/labels read from the active spec
                    (passed explicitly or resolved via registry), never from
                    a new global
```

### Design rules

1. **One direction of dependency:** `fairvlmed.py → spec.py`; app and m1
   layers depend on `spec`/`registry`, never on `fairvlmed` literals.
2. **No new globals.** The active dataset is resolved once (settings →
   registry) and passed down; nothing reads a module-level "current dataset".
3. **Config stays the protocol home.** `m1/config.py` keeps scientific
   constants; dataset facts move to spec with temporary re-export aliases so
   `from m1.config import EXPECTED_COUNTS` keeps working during migration.
   The config invariant ("no other module hard-codes a constant") is
   *strengthened*: constants have exactly one owner either way.
4. **Refuse, don't guess.** Unknown dataset id, missing spec field, or
   unsupported capability raises (mirrors `DomainRouter`).
5. **Provenance is append-only.** Existing provenance/summary/report files
   are read exactly as today. New runs *may* add `dataset_id` +
   `spec_digest` fields; nothing rewrites old files.

---

## D. Dataset abstraction — `DatasetSpec` (concrete)

```python
@dataclass(frozen=True, slots=True)
class DatasetSpec:
    dataset_id: str                 # "fairvlmed"
    display_name: str               # "Harvard-FairVLMed"
    modality: str                   # "Slo fundus photograph (OCT-derived)"
    license: LicenseSpec            # name, url, terms (CC BY-NC-ND 4.0…)
    splits: SplitSpec               # canonical names + aliases + reserved
    image: ImageSpec                # member/layout, dtype, dims, description
    metadata: MetadataSchema        # fields, codebooks, age range, aliases
    labels: tuple[LabelSpec, ...]   # glaucoma: member, codebook, task role
    embedding: EmbeddingSpec        # model id, dim, dtype, precision, ctx
    retrieval: RetrievalConfig      # similarity, k_store, metric, notes
    eval: EvalEndpoints             # p1/p2 definitions, subset endpoints,
                                    # subgroup keys, expected counts (strict)
    artifact_hints: ArtifactLayout  # records/rankings/summary/provenance
                                    # conventional locations (informational)
    research_notes: tuple[str, ...] # limitations text (served to UI)
```

**Canonical metadata schema** (per record, three layers — preserves original
fields/values, invents nothing):

```json
{
  "raw":      { "<original member/column name>": <original value>, ... },
  "canonical": {
    "age":            {"value": 62, "source": "age", "codebook": null,
                       "status": "ok"},
    "gender":         {"value": "Male", "source": "gender",
                       "codebook": "fairvlmed-gender-v1", "status": "ok"},
    "marital_status": {"value": null, "source": "maritalstatus",
                       "status": "absent"}
  },
  "labels":   {"glaucoma": {"value": 1, "meaning": "Glaucoma",
                            "codebook": "fairvlmed-glaucoma-v1"}}
}
```

Rules (all already enforced by the shipped decode contract — the schema
formalizes them):
- `raw` is never transformed, dropped, or renamed — original dataset fields
  and values survive byte-for-byte in meaning.
- absent member → `status: "absent"`, `value: null` ("not recorded"), never
  a default.
- present but undecodable → `status: "error"`, reason string, raw quoted.
- integer code with a *verified* codebook → translated + codebook id;
  without a verified codebook → raw int + `"codebook": null` + note
  ("meaning not documented") — **never** a guessed translation.
- age validated 0–120 only; out-of-range → error object (no clamping).
- labels are recorded dataset labels, framed as such, never as diagnoses.
- codebooks are data (tuples in `fairvlmed.py`) sourced from the maintainers'
  FairCLIP data dictionary; adding a codebook is a reviewed diff, not runtime
  discovery.

**Codebook provenance note:** the six FairVLMed code tables
(gender/race/ethnicity/language/maritalstatus/glaucoma) currently in
`FAIRVLMED_CODES` move to `fairvlmed.py` unchanged — already verified against
the dataset maintainers' repository.

---

## E. Dataset adapter interface

```python
class DatasetAdapter(Protocol):
    spec: DatasetSpec
    capabilities: frozenset[str]    # {"npz", "csv-annotations",
                                    #  "split-dirs", "split-files",
                                    #  "in-npz-labels", "sidecar-labels"}

    def discover(self, root: Path) -> Discovery:
        """Locate splits/annotations/images from published artefacts only.
        Evidence-based; never id ranges or filename arithmetic."""

    def load_records(self, root: Path) -> list[ImageRecord]:
        """Canonical rows (row order authoritative where the dataset
        defines it)."""

    def read_image(self, path: Path) -> DecodedImage:
        """Container decode — NPZ member, PNG, … per capabilities."""

    def read_metadata(self, path: Path) -> RecordMetadata:
        """Three-layer canonical schema (§D). Original values preserved."""

    def read_label(self, path: Path, label: str) -> LabelValue | None:
        """Recorded label + codebook; None = not labelled in this release."""

    def resolve_splits(self, root: Path) -> SplitResolution:
        """Authoritative split artefact (D28 rules), join column (U4)."""

    def annotation_columns(self) -> AnnotationContract:
        """Which columns exist, which join, which are labels/demographics."""
```

**Interface rationale:** every method maps to a seam that already exists in
the code (`discover`/`resolve_splits` → `m1.data.source`; `read_image` →
`app.npz_image`; `read_metadata` → `decode_record_metadata`; `read_label` →
`test_labels.json` + in-NPZ members; `load_records` → `annotations.load_images`
+ `records.json`). Phase 2 *moves* these behind the protocol; it does not
rewrite their logic. Format/annotation/split/license differences are exactly
what `capabilities` + `spec` declare, so an unsupported dataset fails loudly
at registration, not at first query.

---

## F. Ordered staged migration plan

Each stage is independently landable, keeps the suite green, and lists
files / dependencies / tests / acceptance. Stages 1–2 are pure addition;
stages 3–5 re-home reads behind re-exports; stage 6 is tools+docs.

### Stage 0 — Audit (this document)
- **Files:** `docs/PHASE2_DATASET_PLATFORM_PLAN.md` (new, uncommitted during
  audit per boundary).
- **Deps:** none.
- **Tests:** none (re-verified baseline 542/9/0 + jsdom recorded above).
- **Acceptance:** inventory covers app, ingestion, metadata, embedding,
  retrieval, evaluation, provenance, tools, tests; every Phase 2 question
  (mission items 1–8) answered in §A–§G.

### Stage 1 — Spec + registry + fairvlmed extraction (pure addition)
- **Files (new):** `m1/dataset/__init__.py`, `m1/dataset/spec.py`,
  `m1/dataset/registry.py`, `m1/dataset/fairvlmed.py`.
  **Files (edited):** `m1/config.py` — dataset facts become re-export
  aliases (`EXPECTED_COUNTS`, `EMBED_DIM`, `TEXT_COUNT`, `SUBSET_713`,
  `SUBGROUP_KEYS`, `RESERVED_SPLITS`, `SPLIT_ALIASES`) bound to
  `FAIRVLMED.spec`; **no value changes**. `m1/config.py` docstring gains a
  decision-record pointer for the split of ownership (append next free D-id
  to `docs/M1_DECISION_RECORD.md` in stage 6 with the docs batch, or
  immediately if reviewers require it with the code).
- **Deps:** none (first code stage).
- **Tests:** new `m1/tests/test_dataset_spec.py`, `GATE = "G-DATASET"`
  (auto-discovered by `tools/m1_verify.py`): spec completeness (every
  required field non-empty), registry `get`/`require`/unknown-refusal,
  alias equality (`config.EXPECTED_COUNTS == FAIRVLMED.spec.eval.expected_counts`),
  codebook sanity (all six FairVLMed tables present, age bounds), frozen
  dataclass immutability.
- **Acceptance:** full suite green ≥542+new in both modes; `git diff`
  touches only the four new files + `m1/config.py` alias block; zero
  behavior change (all existing imports resolve identically).

### Stage 2 — Adapter protocol + FairVLMed adapter (addition, no readers moved yet)
- **Files (new):** `m1/dataset/adapter.py`, extend `m1/dataset/fairvlmed.py`
  with `FairVLMedAdapter` delegating to existing functions
  (`m1.data.source`, `annotations.load_images`, `app.npz_image`,
  `decode_record_metadata` import — note: app→m1 direction already exists
  (`app.explorer` imports `m1.eval`/`m1.data.npz`), so `m1.dataset` must
  NOT import `app.*` at module level: the metadata/image decode seams get
  injected as callables or the adapter lives with thin shims — decide in
  implementation: **prefer dependency injection** (explorer passes its
  decode functions into the adapter) to keep `m1` app-free (D21).
- **Deps:** stage 1.
- **Tests:** `m1/tests/test_dataset_adapter.py` (G-DATASET): contract tests
  over the demo fixture tree (tmp builds, same pattern as `test_app_explorer`)
  + capability refusal tests; round-trip `raw` preservation (original member
  values survive in `raw`).
- **Acceptance:** suite green; no edits to `app/explorer.py`,
  `m1/data/*`, or any artifact reader yet.

### Stage 3 — Explorer consumes the spec (core decoupling)
- **Files (edited):** `app/explorer.py` (module constants → `self.spec`
  fields: `IMAGE_MEMBER`, `META_MEMBERS`, `FAIRVLMED_CODES`, `AGE_MIN/MAX`,
  dims string, model name, `LIMITATIONS`, `k_stored`, label name/join),
  `app/settings.py` (`+dataset_id`, profile-resolved defaults, env
  `M1_APP_DATASET` default `fairvlmed`), `app/routes.py` (construct service
  with spec), `app/demo.py` (fixture registers as fairvlmed-shaped — shape
  unchanged).
  **Explicitly untouched:** rankings parser (`explorer.py:497-517`),
  `decode_record_metadata` contract and tri-state semantics, `glaucoma_label`
  default-hiding (`?meta=1` gate), disclaimer/IA strings.
- **Deps:** stages 1–2.
- **Tests:** G-APP additions: (a) golden dashboard JSON for the fixture with
  fairvlmed spec ≡ pre-stage output (key-by-key); (b) injection test with an
  in-test synthetic spec (toy dataset id, different member/dims/labels)
  proving ExplorerService has no FairVLMed literal requirement; (c) existing
  542 tests unchanged. `test_app_explorer` metadata tests must pass
  unmodified (contract preservation).
- **Acceptance:** suite green both modes; fixture `:8000` and real-schema
  `:8002` HTTP proofs re-run byte-identical (dashboard keys, `?meta=1`
  behavior, edge-case error objects); no FairVLMed literal remains in
  `explorer.py` except inside the adapter/spec package or comments citing
  the data dictionary.

### Stage 4 — Frontend serves dataset facts from the API
- **Files (edited):** `app/explorer.py` (dashboard `dataset` block + new
  fields: `display_name`, `license`, `modality`, `image.dims` (already),
  `embedding.model` (already served — de-hardcode source), `limitations`
  from spec), `app/static/app.js` (FairVLMed/664×512/RN50 literals at
  :193,234,302,373,1363-1377,1437 → read from API payload; About/hero
  copy templated), `app/static/index.html` (:60 footer → API or generic).
  **Untouched:** design system, view structure, nav IA, disclaimer,
  research-number rendering (`String(p2.auroc)`), `?meta=1` frontend gate.
- **Deps:** stage 3 (API fields must exist first).
- **Tests:** jsdom `smoke.js`/`prod.js` updated for the new payload fields
  (expectation changes only where literals moved to API); G-APP API golden
  gains the new dataset fields; a static grep-test asserting no
  `FairVLMed|664 × 512|RN50` literal in `app.js`/`index.html` (except
  none — all served).
- **Acceptance:** jsdom suites green (counts may shift with added checks —
  report actual numbers); fixture HTTP proof re-run; dashboard still shows
  identical research numbers for fairvlmed.

### Stage 5 — Embedding / retrieval / eval read the spec
- **Files (edited):** `m1/embedding/bundle.py` + `store.py` +
  `text_extract.py` (dim/tolerance from `EmbeddingSpec` parameter,
  default = fairvlmed spec → identical values),
  `m1/experiment/retrieval_run.py` (shape check vs spec dim),
  `m1/experiment/p2_plan.py` (strict counts from `spec.eval.expected_counts`),
  `m1/eval/retrieval.py` + `report.py` (report prose templated from spec:
  counts, endpoint names; 713 endpoint guarded by
  `spec.eval.subset_endpoints`), `m1/eval/partition.py` (label markers from
  spec), `m1/embedding/alignment.py` (column contract from
  `spec` annotation contract — param only, same defaults).
  **Untouched:** all math, all freeze/digest logic, `m1/data/npz.py`
  (G-DATA-gated), any artifact on disk.
- **Deps:** stage 1 (spec) — can proceed in parallel with 3–4; recommend
  after 3 to keep review order linear.
- **Tests:** G-RETR/G-METRICS/G-SPLIT/G-DATA all unchanged and green (they
  exercise fairvlmed defaults ≡ current behavior); new G-DATASET cases for
  a second in-test spec with non-1024 dim + different counts proving no
  global leaks (run bundle validation + p2_plan strictness against toy
  spec); numpy-blocked mode green.
- **Acceptance:** full suite green both modes; `grep -r "EXPECTED_COUNTS\|EMBED_DIM\|SUBSET_713"`
  outside `m1/config.py`, `m1/dataset/*`, and their tests shows only
  re-export usage; no evaluation executed (suite runs fixture-level tests
  only — no P1/P2 run command anywhere in the plan).

### Stage 6 — Tools, docs, decision record
- **Files (edited):** `tools/audit_dataset.py` (+`--dataset fairvlmed`
  default profile; flags unchanged), `tools/preflight_dataset.py` +
  `tools/fingerprint_archive.py` + `tools/synthetic_dataset.py` (docstrings
  gain "fairvlmed profile" framing; behavior unchanged),
  `tools/s4_prepare_p1.py`/`s4_extract_text.py` (docstring paths parameterized),
  `docs/APP_GUIDE.md` (dataset configuration section), new
  `docs/PHASE2_DATASET_ADAPTER_GUIDE.md` (how to add dataset #2: spec
  fields, adapter methods, capability list, test checklist),
  `docs/M1_DECISION_RECORD.md` (append D-id: dataset-spec ownership split).
- **Deps:** stages 1–5 (docs describe the final shape).
- **Tests:** suite green; `m1_verify` shows the new G-DATASET gate in its
  table; guide examples compile (snippets are copy-paste of real API).
- **Acceptance:** every stage-1..5 acceptance still holds; docs state the
  boundaries (no second dataset ships; adding one requires its own license
  review and is out of scope until requested).

### Dependency graph

```
Stage 0 (audit)
   └─ Stage 1 (spec+registry+aliases) ── Stage 2 (adapter protocol)
          │                                   │
          ├──────────── Stage 3 (explorer) ◄──┘
          │                 └─ Stage 4 (frontend/API fields)
          ├──────────── Stage 5 (m1 embedding/retrieval/eval)   [parallel to 3–4]
          └──────────── Stage 6 (tools+docs) ◄── all previous
```

### Global acceptance (Phase 2 initial delivery)

1. `python3 tools/m1_verify.py` green in normal and numpy-blocked modes
   (542 existing + new G-DATASET tests, 0 failures).
2. jsdom `smoke.js` + `prod.js` green.
3. Fixture `:8000` + real-schema `:8002` HTTP proofs byte-identical for
   research-relevant fields (dashboard, `?meta=1`, edge errors).
4. `git status`: only intended source/test/doc files; zero artifact,
   ranking, report, provenance, dataset, or fixture changes (fixture SHA
   checks remain valid).
5. Grep gates: no FairVLMed display literals left in `app/static` or
   `app/explorer.py` outside spec/adapter; `m1/config.py` dataset facts
   are re-exports only.
6. No commits/pushes until the user authorizes (audit boundary — applies
   until explicitly lifted for stage commits).

---

## G. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Config-ownership invariant (D-decisions) violated by moving facts | Re-export aliases keep one live owner (`fairvlmed.spec`); config docstring amended; decision-record entry in stage 6. |
| Silent behavior change during reader migration | Stage 3/5 golden tests compare output structures against pre-stage fixtures; all existing 542 tests are the contract. |
| `m1` importing `app` (dependency inversion) | Adapter receives decode callables via injection (stage 2 decision recorded); D21 (stdlib-only, no app deps in m1) preserved. |
| Scope creep toward a second dataset | Registry ships one entry; second adapter is in-test synthetic only; real dataset #2 explicitly out of scope. |
| Provenance drift | Existing files never rewritten; new fields only on future runs; readers treat missing fields as absent. |
| Frontend/API contract break | API keys are additive only; jsdom + G-APP goldens pin shapes. |
