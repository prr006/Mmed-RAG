# Dataset Adapter Guide (WP8/WP9)

How to bring a new dataset onto the platform, what the platform then does
with it automatically, and where the honest limits are. FairVLMed remains
the reference implementation (`m1/dataset/fairvlmed.py`); everything below
was exercised end-to-end on a synthetic second dataset
(`m1/tests/test_synthetic_dataset_e2e.py`).

## 1. Declare the dataset: one spec

A dataset is one frozen `DatasetSpec` (`m1/dataset/spec.py`) — the single
owner of everything the platform needs to know:

| Declaration | Contents |
|---|---|
| identity | `dataset_id`, `contract_version`, `display_name`, `modality`, `license` |
| `image` | container (`npz` member or `file-images` + `path_pattern`), dtype, shape/dims, channels + channel order |
| `embedding` | model, precision, dim, normalization, tolerance |
| `retrieval` | similarity, metric, tie-break, `k_store`, similarity transform |
| `splits` | canonical train/validation/test names, accepted aliases, display labels, reserved split |
| `metadata` | fields with members, kinds, verified codebooks, age bounds |
| `labels` | names, codebooks, positive/negative codes, **kind** (`binary` / `multiclass` / `multilabel` / `ordinal`), role |
| `eval.tasks` | task id, kind (`paired_image_text` / `label_transfer` / `image_image`), label name, query/corpus splits, metric names, claim scope, deferred flag |
| `artifact_hints` | conventional run file names (records, rankings, summary, test labels) |

Register it in `m1/dataset/__init__.py`'s `REGISTRY` and validate the
declaration explicitly with `validate_dataset_spec(spec)` (opt-in; it
refuses incoherent declarations by name — unknown task kinds, metric/label
pairings the registry cannot serve, image layout contradictions).

**No dataset literal belongs anywhere else.** Engines, the Explorer, and
the CLI read identity, splits, codebooks, bindings, and tasks from the
spec; dataset-specific knowledge (how its annotations join, how its images
decode) lives only in its adapter.

## 2. Write the adapter

An adapter implements the `DatasetAdapter` protocol
(`m1/dataset/adapter.py`) and owns that dataset's I/O knowledge:

- `spec` — the declaration above.
- `capabilities` — what the dataset offers (annotations, images, splits…).
- `load_records(root)` — its own annotation format → legacy records.
- `read_image(path)` — its own decode seam (injected reader for NPZ
  members; the platform never decodes container internals itself).
- WP2 bridge (recommended): `canonical_record_from_image_record()` +
  `load_canonical_records(root)` produce `CanonicalRecord`s in spec
  vocabulary — one `LabelValue` per recorded label, uniform metadata
  width, canonical split names.
- WP4 view (recommended): `image_provider()` returns the dataset's
  `ImageProvider` (`NpzMemberImageProvider` for NPZ containers,
  `FileImageProvider` for file trees located by `image.path_pattern`).
  Providers validate layout and confinement; decoding stays the
  caller's injected callable.

## 3. What the platform then does automatically (WP8 wiring)

- **Execution** — `m1/experiment/generic_run.py` runs any declared task:
  WP5 compatibility gate → WP2 records validation → WP4 image loading →
  settings-driven ranking (spec similarity/metric/tie-break/`k_store`) →
  WP6 contract scoring (binary AUROC/accuracy, multiclass macro-F1/
  balanced accuracy, multilabel metrics, label-relevance R@k/MRR) →
  provenance manifest (`summary.json` + `rankings.jsonl`, dataset
  identity, binding fingerprint, output digests). Vectors are supplied
  by the operator (frozen embedding-pass output keyed by record id);
  the runner never embeds.
- **Operator CLI** — `tools/generic_dataset.py audit|inspect|run`
  (`--dataset-id`, `--root`, `--task`, `--vectors`, `--out`). Existing
  FairVLMed commands (`tools/m1_s4.py`, `audit_dataset.py`,
  `preflight_dataset.py`) are unchanged.
- **Explorer/API** — the descriptor endpoint (`/api/dataset/descriptor`)
  and the additive `dataset_id`/`descriptor`/`label` payload fields are
  computed from the spec, so labelling, codebook meanings, split chips,
  and stats render from declarations. Legacy FairVLMed keys
  (`glaucoma_label`, P1/P2 blocks) are preserved verbatim.

## 4. Supported capabilities

- Spec v2 declarations: NPZ-member and file-backed image containers;
  binary, multiclass, and multilabel label kinds (`ordinal` declares but
  has no dedicated metric descriptor yet).
- Tasks: paired image–text retrieval stays on the frozen P1 path;
  `label_transfer` (kNN score + classification metrics) and
  `image_image` (label-relevance R@k/MRR) run on the generic path.
- Compatibility: embedding normalisation vs. similarity/metric pairing,
  `k_store` depth vs. declared R@k, paired-task text requirements —
  refused by name before anything runs.
- Provenance: WP7 dataset identity everywhere; generic-run manifests
  carry the WP5 binding fingerprint, SHA-256 input identities (records and
  vectors actually used, order-invariant), the effective ranking depth,
  and per-output SHA-256 digests. Outputs are never overwritten unless
  `force`/`--force` is given deliberately.

## 5. Current limitations (stated, not hidden)

- **Frozen engines stay FairVLMed-pinned.** `RankingPlan`, the embedding
  store, and the S4 driver still encode the frozen P1/P2 contract; the
  generic runner is the additive path for other datasets, not a rewrite.
  P1 paired-text scoring has no generic route yet.
- **Vectors are operator-supplied.** No generic embedding pass exists;
  supplying vectors keyed by canonical record id is the caller's job
  (the platform never recomputes a frozen pass).
- **Decoders are injected.** `FileImageProvider` ships no built-in
  JPEG/PNG codec (stdlib-only core); NPZ decoding rides the dataset's
  reader. Providers validate and confine; they never resample.
- **Explorer record browsing is NPZ-shaped.** The descriptor/labels/
  split generalisation is dataset-generic, but record pages still stream
  through the adapter's NPZ image seam; file-image datasets get the
  generic run + descriptor/API surface first.
- **Similarity transforms are refused, not approximated.** A declared
  `similarity_transform` other than `none` makes generic runs refuse by
  name rather than silently scoring untransformed similarities.
- **One registered dataset at a time per service.** `Settings.dataset_id`
  selects it; unknown ids are refused at construction.

## 6. Adding a dataset — checklist

1. Write the `DatasetSpec`; run `validate_dataset_spec`.
2. Implement the adapter (+ WP2 bridge, + WP4 provider view).
3. Register in `REGISTRY`; confirm zero WP5 compatibility violations via
   `require_compatible` / `validate_embedding_retrieval_compatibility`.
4. Supply frozen vectors; run one declared task end-to-end
   (`generic_run` or the CLI) on a small tree — synthetic first.
5. Serve it: point `M1_APP_DATASET` at the new id; the descriptor,
   labels, and stats follow the spec with no code change.

## 7. IU-Xray (WP-α2): an annotation-only second dataset

IU-Xray (`iu-xray`) is registered with an **annotation-only** adapter
(`m1/dataset/iuxray.py`). WP-α2 deliberately does not download or decode
images, generate embeddings, or run retrieval; the `file-images`
capability is unclaimed and the paired-retrieval task (`IU-PAIRED`) is
declared **deferred/descriptive** — the generic runner does not score
paired-text relevance (legacy P1 path only), so this adapter claims no IU
retrieval score.

- **Splits come from files, never the raw field.** In the pinned release
  every IU row of `radiology_val.json` carries `split='train'`; the
  adapter assigns train/validation/test by annotation-file membership
  under the upstream `data/` layout and refuses duplicate ids and
  cross-split `report_uid` overlap at load.
- **Identifiers.** Annotation ids look like `CXR3030_IM-1405`;
  `report_uid` is the first token (`CXR<n>`, the Open-i per-report uid).
  The source collection was built with one study per patient
  (Demner-Fushman et al., JAMIA 2016), so `report_uid` disjointness is
  patient-level disjointness — inferred from that construction plus the
  uid mapping, not from any patient identifier in the files (none
  exists). Raw ids and both image refs (original order) are preserved.
- **VQA is a separate resource.** `load_vqa` preserves raw answers
  verbatim and buckets them explicitly as `yes`/`no`/`unknown`
  (free-text/hedged/empty → `unknown`, never discarded or rewritten),
  with loud join validation against the report-test file.
- **Alignment pool stays separate.** The authors' 936-study alignment
  (DPO preference) pool lies entirely inside the validation split;
  `load_alignment_pool` exposes it with provenance and refuses any study
  outside validation or touching test. It is never merged into canonical
  train/test records.
- **Metadata N/A is explicit.** IU annotations carry no age field and no
  codebooks, so `age_min`/`age_max`/`codebook_source` are `None` — never
  fabricated placeholders. `validate_dataset_spec` ties them: an
  `age`-kind field requires bounds, a codebook requires a source, mixed
  bounds are refused. FairVLMed's real `0/120` + FairCLIP source are
  untouched.
- **License posture.** The spec records NLM's FAQ statement (CC
  BY-NC-ND 4.0 for the IU collection) *as the FAQ's statement* — Open-i
  also shows per-image license info, so it is not encoded as settled
  per-image law. NLM's requests (do not share outside the research
  group; attribute and cite PMID 26133894) are recorded separately from
  license terms. Project policy stays conservative: private gated
  storage, no redistribution of originals or derived per-sample
  artifacts, aggregates only.
- **WP-β gate.** Image work starts only when (a) a PNG file decoder is
  injected at the adapter seam (D21: m1 never imports `app`), and
  (b) the operator has acknowledged the license terms + NLM requests
  with a gated image store ready. Until then every image/label read
  refuses by name.

### WP-β1/β2 addendum (image pipeline + paired evaluator)

- **Decoder (WP-β1).** `app.png_image.read_png_rgb` (Pillow, lazy import;
  IU-Xray image users install it via `pip install .[s1]` — `pillow>=10` —
  while unrelated datasets/workflows need neither Pillow nor this
  decoder, and loads refuse by name when it is absent)
  is wired through `build_adapter(file_decoder=...)` /
  `FileImageProvider`. Deterministic contract: PNG header format must be
  PNG; 32 MiB / 64 MP caps refuse before pixel decode; 8-bit modes only
  (16-bit refused, never clipped); `convert("RGB")` semantics (gray
  replicates, alpha discarded — never composited); payload is a
  `DecodedPng` exposing `shape=(rows, cols, 3)`, `dtype="uint8"`. The
  spec therefore declares the *decoded* layout `HWC`/3ch while stored
  PNGs remain grayscale. Loads are confined to the provider root
  (resolve + relative-to-root: `..`, absolute escapes, and symlink
  escapes refuse); missing files/decoders refuse by name — there is no
  fallback image. View identity stays opaque.
- **Paired evaluator (WP-β2).** `m1.experiment.iu_paired` (+ CLI
  `tools/iu_paired.py`) scores image→report retrieval with
  operator-supplied vectors only (encoder identity is caller-declared
  provenance): queries = test studies, corpus = **train reports only**,
  validation/alignment-pool studies actively excluded. Three modes are
  compared (first view / second view / mean of the two L2-normalized
  views; `mean` requires both). Ordering is cosine, score-desc then
  study-id-asc. Relevance is **verbatim-text twin retrieval** (the
  query's own report is absent from the corpus by design), so
  Recall@1/5/10, MRR@10, and median first-twin rank measure twin
  retrieval — never gold-report retrieval, text-similarity quality, VQA
  accuracy, or clinical validity. Every run records config, encoder id,
  vector/record/corpus/query hashes, exclusions, twin disclosure, and
  code revision; artifacts refuse to overwrite without `--force`.
- **Still gated.** Real image ingestion waits on the license
  acknowledgment + gated store (WP-α2 §7); no IU embeddings exist until
  an encoder pass is authorized. VQA answers are never read by the
  evaluator and must never tune retrieval or aggregation.
