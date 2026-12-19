# M1 — Ophthalmology Retrieval Subsystem: Engineering Specification

**Parent project:** faithful reproduction of MMed-RAG (ICLR 2025), tier T0
**Scope:** Milestone 1 — the retrieval methodology, evaluated *before* any vision-language model integration
**Target hardware:** i5-12450H · RTX 2050 4 GB (sm_86, 112 GB/s) · 16 GB RAM · Fedora 45 · 512 GB SSD
**Upstream reference:** `richard-peng-xia/MMed-RAG` @ `45ceed33eef4c443e5af3313da391f5edf6c16db` (MIT)
**Status of this document:** specification only. **No code written, no model or dataset downloaded, no dependency installed, no project file modified.** The single artefact produced is this file.

**Evidence tags** (as in the parent audit): `[V]` verified from repo/paper/primary source · `[D]` derived arithmetic, method shown · `[A]` engineering assumption, not measured · `[U]` unverified.

---

## 0. Non-goals (explicit)

| Out of scope for M1 | Why |
|---|---|
| LLaVA-Med inference, RAG-PT/DPO, LLM prompting | Milestone 2+; M1 must be evaluable with zero LLM |
| Radiology & pathology retrievers | Blocked on credentialed MIMIC / gated Quilt-1M (parent audit §2.5) |
| Domain-identification classifier | Milestone 2 (needs all three domains to be meaningful); M1 builds the *interface* only |
| Reproducing Table 1/2 numbers | Impossible without author checkpoints (parent audit §2.4) |
| Answer-generation, hallucination, CR/OR metrics | Need the LLM |

---

## 1. Executive summary — the ten decisions this spec commits to

1. **Target = ophthalmology (Harvard-FairVLMed), base model `hf-hub:thaottn/OpenCLIP-resnet50-CC12M`.** Only domain where every input is restriction-free and fully available `[V]`.
2. **Training is feasible locally.** ~90–102 M params, 7,000 pairs, est. **2.5–8 h** on the 2050 at batch 128 `[D]`. No external compute needed for M1.
3. **Batch 512 (paper) is impossible; batch 128–192 is the target.** Gradient accumulation is *not* a substitute for InfoNCE (negative-pool size ≠ effective batch) — this is a documented deviation, not a silent one (§7.3).
4. **The released training loop computes no retrieval metric at all.** `evaluate()` logs a val contrastive loss plus ImageNet zero-shot (which self-disables here). Every Recall@K must be written by us (§4, row M6).
5. **The released `finetune_clip.sh` is broken for Harvard**: it passes `--dataset-type radiology` while the Harvard annotations have no `image_root` key → immediate `KeyError`. Correct flag is `--dataset-type Harvard` `[V]`.
6. **Two evaluation protocols, both ours, both defensible**: **P1** intrinsic paired-report retrieval via 5-fold CV *inside* the 7,000 corpus (costs no extra forward passes); **P2** weakly-supervised utility on the 713 test images using the `glaucoma` label + demographic subgroups. Neither protocol exists in the paper.
7. **Critical data finding that shapes the split policy**: the 909 RAG-PT/preference images are **100 % inside the 1,000-image `harvard_val_1000` file**, and disjoint from both the corpus and the test set `[V]`. Therefore `val_1000` is *reserved for Milestone 6* and M1's dev/tuning split comes from cross-validation inside the corpus.
8. **The paper's adaptive-k equation cannot be applied to raw scores.** Released scores are `logit_scale · cos ∈ (−14.3, +14.3)` and can be ≤ 0, where `log(S_i/S_{i+1})` is undefined. We apply the paper's equation to a strictly-positive monotone map of cosine (§6.6, C1).
9. **Pre-registered primary endpoint**: AUROC of a K=5 retrieval-weighted kNN glaucoma classifier on the 713 test images (fine-tuned vs zero-shot base). Everything else is secondary — this stops the "garden of forking paths".
10. **Provenance discipline**: upstream code is vendored unmodified at a pinned commit; our changes live in a numbered `.patch` series plus a `PROVENANCE.md`. `git diff` inside the vendored tree must stay empty.

---

## 2. Task 1 — Reusable code inventory

All paths relative to the upstream repo. Licences: repo root **MIT** (© 2024 Peng Xia) `[V]`; vendored `train/open_clip` is the **MIT**-licensed mlfoundations OpenCLIP `[V]`; vendored `train/dpo/llava` is **Apache-2.0** (LLaVA) `[V]`. No copyleft obligations; notices must be preserved.

| # | Path | LOC | Verdict | What we actually use |
|---|---|---|---|---|
| R1 | `train/open_clip/src/open_clip/` | ~6 k | **Reuse as-is (vendored)** | `create_model_and_transforms`, `get_tokenizer`, `CLIP.encode_image/encode_text(normalize=True)`, `transform.py`, `loss.py` |
| R2 | `train/open_clip/src/training/main.py` | 537 | **Reuse with patch (P-01)** | `--distributed` off, single-process path, arg plumbing |
| R3 | `train/open_clip/src/training/train.py` | 615 | **Reuse; add our own eval (P-02)** | `train_one_epoch`, checkpointing, `--accum-freq` (understood, not trusted) |
| R4 | `train/open_clip/src/training/data.py` | 1 889 | **Patch (P-03)** | `HarvardDataset` (text = `gpt4_summary`, image path = `img_root` + `image_path`), `get_HarvardDataset` |
| R5 | `train/open_clip/src/retrieve_clip_report.py` | 291 | **Reference, then rewrite** | Feature extraction + top-k pattern; **not** its threshold rule (C2), output schema, or 32-worker loaders |
| R6 | `train/open_clip/src/retrieve_clip_VQA.py` | 275 | Reference | Same as R5 |
| R7 | `train/open_clip/src/training/params.py` | 488 | Reference | Arg names/semantics (`--dataset-type`, `--img_root`, `--epochs`, `--accum-freq`) |
| R8 | `train/open_clip/src/training/zero_shot.py` | 153 | **Ignore** | `run_retrieve` is a dead-end stub (returns `pred`, never accumulates); irrelevant here |
| R9 | `scripts/finetune_clip.sh` | 26 | **Rewrite** | Superseded by our config-driven launcher; contains the `--dataset-type` bug (C3) |
| R10 | `train/dpo/**` | ~11 k | **Ignore in M1** | M6 only |
| R11 | `data/training/retriever/ophthalmology/*.json` | — | **Reuse as data** | 7,000 train + 1,000 val pairs |

**Deliberately not reused:** the released retrieval scripts' I/O (32 dataloader workers, `num_workers=32` on a 16 GB box will thrash), their output JSONL schema (drops scores), and their k-selection logic.

### 2.1 The reusable core, precisely

```python
# Exact behaviour we depend on (verified in vendored source):
model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
    "hf-hub:thaottn/OpenCLIP-resnet50-CC12M", pretrained=None)
# model.forward(image, text) -> (image_features, text_features, logit_scale.exp())
#   where encode_image/encode_text are called with normalize=True  [V: model.py:265-275, :358-364]
# preprocess_val = Resize(224, bicubic) -> CenterCrop(224) -> ToTensor -> Normalize(
#                   mean=[0.48145466,0.4578275,0.40821073], std=[0.26862954,0.26130258,0.27577711])
# tokenizer: CLIP BPE, context_length=77, truncate=True, vocab 49408   [V: open_clip_config.json + factory.py:109-120]
```

Consequence for us: retrieval similarity is **`S = logit_scale · cos(u,v)`**, i.e. scaled cosine, not raw dot product. This matters for the adaptive-k rule (C1) and for nothing else (ranking is invariant to the positive scale).

---

## 3. Task 2 — Ophthalmology assets: files, formats, licences, image availability

### 3.1 Annotation files released by the authors `[V]`

| File | Rows | Purpose in the paper | Fields |
|---|---|---|---|
| `data/training/retriever/ophthalmology/harvard_train_7000.json` | **7,000** | Retriever training pairs (and the retrieval corpus) | `id, image_path, filename, report, age, gender, race, ethnicity, language, maritalstatus, note, gpt4_summary, glaucoma, use` |
| `data/training/retriever/ophthalmology/harvard_val_1000.json` | **1,000** | Official validation split; **also the source pool of the RAG-PT preference data** (§3.3) | same |
| `data/training/alignment/ophthalmology/harvard_vqa.json` | **1,854** | RAG-PT preference pairs, VQA | `id, image, conversations, rejected_conversations, rejected_noised` |
| `data/training/alignment/ophthalmology/harvard_report.json` | **427** | RAG-PT preference pairs, report generation | same |
| `data/test/report/harvard_test.json` | **713** | Report-generation test | `id, image_path, filename, report, age, gender, race, ethnicity, language, maritalstatus, note, gpt4_summary, glaucoma, use` |
| `data/test/vqa/harvard_test.jsonl` | **4,285** | VQA test | `question_id, question, answer, image, report` |

Field semantics: `filename` = `data_XXXXX.npz` (the original FairVLMed file); `image_path` = `slo_fundus_XXXXX.jpg` (**a JPEG the authors produced themselves — those JPEGs are *not* in the repo**); `report` is byte-identical to `gpt4_summary` in **100 %** of the 7,713 records we checked `[V]`; `note` is the raw de-identified clinical note (median 147 words).

### 3.2 Image availability `[V]`

- Images live in `harvardairobotics/FairVLMed` on Hugging Face as **one archive: `Dataset/dataset.zip`, 2.67 GB** (repo total 2.69 GB). No visible gate; licence field on the card is blank, while the upstream FairCLIP repo states **CC BY-NC-ND 4.0** — treat it as **NC-ND** `[V]`.
- 10,000 NPZ files, each with keys `slo_fundus` (image), `md`, `tds`, `age`, `gender`, `race`, `ethnicity`, `language`, `maritalstatus`, `glaucoma`, `note`, `note_extra` (per FairCLIP README `[V]`).
- **The authors' `slo_fundus_XXXXX.jpg` filenames do not exist upstream** — they are a derived artefact of `data_XXXXX.npz` → JPEG. Our ingest must reproduce the mapping `data_00001.npz → slo_fundus_00001.jpg` (§3.4).
- Image resolution/shape is **`[U]`** until ingest; record it on first run (FairCLIP pre-trains CLIP at its own resolution; SLO fundus images are expected to be square and ≥ 512 px).

**Storage:** 2.67 GB archive → ~2.7 GB extracted (+ optional 0.6–1.0 GB 512 px JPEG cache) `[D]`.

### 3.3 The split map — and the finding that changes our design `[V]`

| Group | n | Image-id range | Overlap |
|---|---|---|---|
| Retriever corpus (`harvard_train_7000.json`) | 7,000 | `00001–07000` | disjoint from all others |
| Retriever "val" (`harvard_val_1000.json`) | 1,000 | `07001–08000` | — |
| **RAG-PT preference pool** (`harvard_vqa` ∪ `harvard_report`) | **909 unique images** | `07001–08000` | **909/909 inside `val_1000`**; **0** in corpus; **0** in test |
| Test (`harvard_test.json`, `harvard_test.jsonl`) | 713 imgs / 4,285 QA | `08003–09999` | 0 overlap with anything |

Total distinct images across all four groups: **8,713**.

Implications:
- The paper's claim (issue #34) that "the whole training set is split into a retriever part and a DPO part" is **not** what the ophthalmology release does: the DPO pool is drawn from the **validation** split, and 91 % of `val_1000` is consumed by it.
- **Therefore `val_1000` is a contaminated dev set for any model that will later use the RAG-PT pairs.** M1 reserves it (§10.4) and tunes on cross-validation inside the corpus instead.
- It also *explains* audit discrepancy **D6**: 909/1,000 images × ~2.5 items/image ≈ 2,281 released preference items; the paper's 3,247 is consistent with having used all 1,000 val images. The ~966-item gap is the 91 unobserved images, not lost code.

### 3.4 Ingest contract (deterministic, testable)

```
INPUT   Dataset/dataset.zip  (2.67 GB, 10,000 × data_XXXXX.npz)
RULE    image_path := "slo_fundus_" + zero_padded5(n) + ".jpg"   where n = int(XXXXX)
RULE    text       := json["gpt4_summary"]        (fallback: json["report"])
RULES   split(n): 1<=n<=7000 -> corpus | 7001<=n<=8000 -> val | 8001<=n<=10000 -> test
OUTPUT  images/<split>/slo_fundus_XXXXX.jpg  (512 px longest side, quality 95, EXIF stripped)
        manifest.parquet  (n, split, jpg_path, npz_sha256, jpg_sha256, w, h, dtype)
VERIFY  n_files == 10000; per-split counts 7000/1000/2000; JPEG decode round-trip PSNR ≥ 40 dB
        vs. source array (grayscale-replicated-to-RGB if npz is 2-D) -- documented in manifest
```

*Deviation D-IMG:* the authors' JPEG conversion parameters are unknown `[U]`; our conversion changes pixel values slightly. We quantify it (PSNR) and additionally support an `npz-in-memory` dataset so a trained checkpoint can be re-embedded both ways (Δcos reported).

### 3.5 Label and text statistics that govern metric choice `[V]`

| Quantity | Value | Consequence |
|---|---|---|
| `glaucoma` (corpus) | 3,535 yes / 3,465 no | near-balanced → AUROC/kNN are meaningful |
| `glaucoma` (test) | 358 yes / 355 no | near-balanced, n=713 |
| VQA answers (test) | `Yes.` 3,685 (86.0 %), `No.` 577 (13.5 %), **23 answers are not exactly these two strings** (trailing spaces, refusals, parentheticals, and further variants to be enumerated in S2) | **all-Yes baseline = 86.0 % accuracy.** Accuracy alone is useless; F1/AUROC and balanced accuracy are mandatory, and the normaliser must be explicit |
| Report words (corpus) | mean 31.9, p50 30, p90 45, p95 53, p99 71, max 137 | at ~1.3 CLIP-BPE tokens/word, ≈**2–5 %** of reports exceed the 77-token limit `[D]` → truncation is a *tail* problem for ophthalmology (it is severe for radiology, M3); measure exactly in S2/S4 |
| Raw `note` words | p50 147, p99 293 | using `note` as retrieval text would truncate ~81 % — do **not** |
| VQA items per image | 6.03 mean (1–20), 711 unique images | per-item bootstrap must cluster by image (see §10.5) |

Those 23 answers need an explicit normaliser (`Yes.`/`No.` case-folded, trailing whitespace stripped, everything else → `unparseable` and reported separately — never silently binned into `No`). S2 must emit the full variant inventory.

---

## 4. Task 3 — Paper methodology ↔ released implementation

| # | Method element (paper) | Released implementation | Verdict |
|---|---|---|---|
| M1 | Per-domain retriever `ℛ_d`, one per domain | `--dataset-type {radiology,pathology,Harvard}` selects a dataset class; **checkpoint identity is implicit** — one training run per domain | ✅ concept preserved; we make the domain explicit in the artefact name |
| M2 | Two-tower contrastive, InfoNCE over image↔text similarity (Eq. 2) | `open_clip` symmetric CE with learnable `logit_scale`, init `log(1/0.07)` | ✅ faithful |
| M3 | Text target = the clinical report | **`entry["gpt4_summary"]`**, not `report` (`data.py:986`) | ✅ equivalent in this release (identical strings), but the key must be honoured |
| M4 | Vision encoder ResNet-50, text encoder BioClinicalBERT (A.1.2) | ResNet-50 + **vanilla CLIP text transformer** (77 ctx, 49408 vocab) | ❌ **deviation in the released artefact** (parent audit D1) — we reproduce the *checkpoint as shipped*, and document it |
| M5 | Optimiser AdamW, lr 1e-4 (A.1.2) / 1e-3 (§5.1), wd 1e-2, batch 512, 360 epochs | script: lr 1e-4, batch 512, 360 epochs, `--precision amp`; paper internally inconsistent | ⚠️ follow the **script** (1e-4/512/360); batch must drop to ≤192 here (§7) |
| M6 | Evaluation of the retriever (implied) | **None.** `evaluate()` computes ImageNet zero-shot (self-disabling: `zero_shot_eval` returns `{}` without `imagenet-val`) and a val contrastive loss. No Recall@K, no MRR anywhere in the repo `[V]` | ❌ **we implement all retrieval metrics** |
| M7 | Retrieval = top-k most similar reports | Full N×N `logit_scale·cos` matmul then `topk`; no ANN index, no normalisation at query time (features already normalised) | ✅ faithful; we keep brute-force as the reference oracle and add FAISS (§6.5) |
| M8 | Adaptive k via `u_i = log(S_i/S_{i+1}) > γ` | Different rule: `S_1/S_i < threshold` (`1.5`) | ❌ **we implement the paper's** (C2) |
| M9 | Domain identification feeds the router | absent | ⏭ M2 scope; interface only |
| M10 | Reports for retrieval come from the training split only | corpus = the retriever training file | ✅ and we assert it structurally (§6.3) |

---

## 5. Task 4 — Corrections to implement (numbered, each testable)

Our corrections are **additive and isolated**: vendored upstream code is never edited in place; each change lands as a `.patch` with a test. Naming: `C-n` = correction to reproduce the paper; `D-n` = documented deviation we cannot remove.

### C1 — Similarity definition must be strictly positive for the log-ratio rule
**Problem.** Released scores are `S = logit_scale · cos` (CLIP init `exp(2.659) ≈ 14.29`; the learnt value is read from the checkpoint at S3 `[D]`), so `S ∈ (−logit_scale, +logit_scale)` — i.e. **signed**, not a similarity in `[0,1]`. `u_i = log(S_i/S_{i+1})` is **undefined** whenever either score is ≤ 0, which happens for genuinely dissimilar pairs (cos < 0). The released code's `S_1/S_i` rule is likewise unstable (negative ratios compare as "very similar" to a positive threshold).
**Fix.**
```
S⁺_i = (1 + cos_i) / 2     ∈ [0, 1]     # strictly monotone in cos, hence rank-preserving
u_i  = log( (S⁺_i + ε) / (S⁺_{i+1} + ε) ),  ε = 1e-6
```
**Guarantees.** Ranking (and therefore Recall@K) is *unchanged* by any monotone map, so this correction cannot flatter our retrieval numbers. `u_i` is invariant to any positive rescaling of `S⁺`, so `logit_scale` and any temperature choice are irrelevant to the truncation decision. `u_i = 0` when consecutive scores tie; `u_i > 0` always after the ε guard.
**Test.** Unit test: for 10⁵ random score vectors with mixed signs, `u` is finite; truncation identical to the raw formula whenever all `S > 0`.

### C2 — Implement the paper's adaptive-k rule (keep the released rule as a baseline arm)
**Problem.** Released code implements a *different statistic* (audit D2).
**Fix.** Two pure functions behind one interface:
```python
def truncate_paper(cos: np.ndarray, gamma: float, k_max: int) -> int      # returns k*
def truncate_released(cos: np.ndarray, tau: float, k_max: int) -> int    # S1/Si < tau, for parity
```
**Test.** `gamma=inf` ⇒ `k* = k_max`; `gamma=0` and a real cliff at rank 2 ⇒ `k* = 2`; the two functions disagree on a constructed vector, and that disagreement is asserted (regression test on the D2 claim).

### C3 — Fix the dataset-type wiring (upstream script is unrunnable for Harvard)
`finetune_clip.sh` passes `--dataset-type radiology`, whose loader reads `entry["image_root"]`; Harvard annotations have no such key → `KeyError` `[V]`. Correct invocation: `--dataset-type Harvard`. **Test:** dataset unit test asserts 7,000 items and that `image_path` resolves under `img_root`.

### C4 — Honour `gpt4_summary`, not `report`
Keep the upstream key priority (`gpt4_summary`, fallback `report`) and assert equality once at ingest, logging a warning if they ever diverge in a future release.

### C5 — Truncation audit as a first-class artefact
For every corpus document store `n_tokens` (post-BPE, pre-truncation) and `truncated ∈ {0,1}`. Report the truncated fraction alongside every metric, so a reader can see whether retrieval quality is limited by context truncation. **No architecture change** (CLIP text positional embeddings are fixed at 77 — exceeding them requires surgery and would break checkpoint parity).

### C6 — Implement all retrieval metrics (nothing upstream)
Recall@{1,5,10}, MRR@10, P@K, label-consistency@K, kNN-AUROC, bootstrap CIs, McNemar, DeLong. See §9.

### C7 — Be explicit that accumulation ≠ batch 512 for InfoNCE
`train.py` computes the contrastive loss **per micro-batch**, then steps every `accum_freq` batches `[V: train.py:64-141]`. With in-batch negatives the negative pool is `batch_size`, so `batch 128 × accum 4` has 128 negatives per positive, not 512. We therefore (a) maximise the real batch within VRAM, (b) log `effective_negatives` into the run manifest, (c) report the lr/batch choice as a deviation. *Optional enhancement, only if metrics demand it:* GradCache-style two-pass contrastive (cache features for a large virtual batch, recompute in micro-batches) — implementable in ~100 lines, no external dependency `[A]`.

### C8 — Determinism in ranking
FAISS top-k ties are not stable. Retrieve `k+8`, then stable-sort by `(-score, corpus_id)` and cut to `k`. Fixed seeds everywhere; `torch.use_deterministic_algorithms(False)` is acceptable for speed only if embedding repro-diff < 1e-6 (tested).

### D-IMG — NPZ→JPEG conversion (unavoidable, quantified)
Unknown upstream parameters `[U]`. We produce the JPEG cache *and* keep an NPZ reader; a trained checkpoint is re-embedded both ways and Δcos is reported.

### D-VAL — `val_1000` is the RAG-PT pool
Reserved, not used for M1 tuning (§3.3). M1 tuning uses CV folds inside the 7,000 corpus.

---

## 6. Task 5 — System design

### 6.1 Module tree (new code; upstream stays pristine under `vendor/`)

```
m1/
├── config/
│   ├── base.yaml                # model, preprocess, seeds, paths
│   ├── train.harvard.yaml       # lr 1e-4, wd 1e-2, epochs 360, batch 128
│   └── eval.p1.yaml / eval.p2.yaml / eval.p3.yaml
├── vendor/                      # git submodule @ 45ceed3 (MIT/Apache notices kept)
├── patches/
│   ├── P-01_single_process.patch
│   ├── P-02_add_recal_eval.patch
│   └── P-03_harvard_dataset_paths.patch
├── data/
│   ├── ingest_fairvlmed.py      # npz -> jpg cache + manifest (offline)
│   ├── annotations.py           # 6 released JSONs -> canonical frames
│   └── harvard_dataset.py       # torch Dataset: (image, text, meta)
├── models/
│   ├── loader.py                # open_clip factory + fingerprint assertions
│   └── embed.py                 # batch embedding, fp16 compute -> fp32 store, L2 renorm
├── index/
│   ├── faiss_store.py           # IndexFlatIP + id map + save/load + checksum
│   └── oracle.py                # exact numpy matmul (reference implementation)
├── ranking/
│   ├── similarity.py            # cos -> S+ map  (C1)
│   ├── adaptive_k.py            # truncate_paper / truncate_released (C2)
│   └── ranker.py                # stable top-k, score ledger
├── eval/
│   ├── metrics.py               # R@K, MRR, P@K, consistency@K, kNN-AUROC
│   ├── stats.py                 # bootstrap, McNemar, DeLong, power
│   ├── protocols.py             # P1 (5-fold), P2 (test utility), P3 (adaptive-k)
│   └── latency.py               # p50/p95/p99 harness
├── runs/                        # artifacts: embeddings, indexes, metrics.json
└── cli.py                       # ingest | embed | index | eval | train | report
```

### 6.2 Image embedding pipeline

```
for batch in DataLoader(HarvardDataset(split), batch_size=64, num_workers=4, pin_memory=True):
    img  = preprocess_val(PIL.open(path).convert("RGB"))     # 224 centre-crop, CLIP stats
    with torch.autocast("cuda", dtype=torch.float16), torch.no_grad():
        feat = model.encode_image(img, normalize=False)      # (B,1024) fp16
    feat = F.normalize(feat.float(), dim=-1)                 # renorm in fp32  <-- required
    store(feat.cpu().numpy().astype(np.float32), ids)
```
Rules: compute in fp16, **renormalise in fp32** (fp16 unit-norm rescaling loses ~1e-3 on norm; cheap to fix); store fp32; record `torch.__version__`, GPU name, and a hash of the first 8 rows for reproducibility.
Throughput `[D]`: M1 embeds **7,713 images** (corpus 7,000 + test 713; `val_1000` is embedded only in M6) ÷ 64 = 121 batches; even at a pessimistic 60 ms/batch that is ~7 s of GPU plus ~40 s of JPEG decode.

### 6.3 Text embedding pipeline

```
tok  = get_tokenizer("hf-hub:thaottn/OpenCLIP-resnet50-CC12M")   # 77 ctx, BPE
ids  = tok(texts_truncated)                                      # truncate=True
feat = model.encode_text(ids, normalize=False) -> normalize(fp32)
log  = {"doc_id", "n_tokens_pre_trunc", "truncated"}
```
**Corpus identity rule:** the corpus is exactly the image set of `harvard_train_7000.json` (7,000). A startup assertion fails the run if any test/val image id appears in the corpus (structural leakage guard, parent audit §6.6).

### 6.4 Domain-specific retrieval

Even though M1 has one domain, the interface is final:
```python
@dataclass(frozen=True)
class DomainIndex:
    domain: Literal["ophthalmology", "radiology", "pathology"]
    retriever_id: str          # e.g. "ret__ophthalmology__ft360__b128"
    checkpoint_sha256: str
    index_path: Path
    image_ids: np.ndarray      # (N,) int64, sorted, == FAISS id order

class Router:
    def __call__(self, domain_label: str) -> DomainIndex: ...   # M2 supplies the classifier
```
Non-ophthalmology domains are registered as `Unavailable` and raise a typed error — never silently fall back to another corpus.

### 6.5 FAISS indexing

```python
index = faiss.IndexFlatIP(1024)          # exact inner product on L2-normalised vectors == cosine
index.add(image_feats.float32)            # vectors MUST be contiguous & float32
ids   = np.arange(N, dtype=np.int64)      # explicit, sorted, persisted
```
- **Exactness requirement**: `IndexFlatIP` only. `IVF*`/`PQ` would change rankings and therefore the science. (Optional `IndexIVFFlat` experiment allowed *only* as a latency report, clearly labelled non-scientific.)
- Persistence: `faiss.write_index` + a sibling `.json` with `{dim, n, metric, sha256_of_index, model_fingerprint, corpus_sha256}`.
- **Oracle cross-check**: for 200 random queries, `numpy` `feats @ corpus.T` must agree with FAISS to `max|Δ| < 1e-5` and produce identical top-10 *sets*. This is a CI test, not a one-off.
- Size: 7,000 × 1024 × 4 B = **28.7 MB**; brute-force search is ~7 M multiply-adds/query → sub-millisecond `[D]`.

### 6.6 Similarity ranking + adaptive-k (the paper's actual equation)

```python
def rank_and_truncate(q_vec, index, ids, k_max=9, gamma=0.35, eps=1e-6):
    S, I = index.search(q_vec[None, :], k_max + 8)        # over-fetch for stable ties
    pairs = sorted(zip(S[0].tolist(), ids[I[0]].tolist()), key=lambda t: (-t[0], t[1]))
    S = np.array([p[0] for p in pairs[:k_max]], dtype=np.float64)
    doc = [p[1] for p in pairs[:k_max]]

    cos  = np.clip(S / LOGIT_SCALE, -1.0, 1.0)            # published scores are logit_scale * cos
    Sp   = (1.0 + cos) / 2.0                              # C1: strictly positive, rank-preserving
    u    = np.log((Sp[:-1] + eps) / (Sp[1:] + eps))       # paper's u_i = log(S_i / S_{i+1})

    k_star = len(Sp)
    for i, ui in enumerate(u, start=1):                   # 1-based rank i
        if ui > gamma:
            k_star = i
            break
    return doc[:k_star], S[:k_star], u, k_star
```

Guarantees / edge cases: `k=1` ⇒ `u` empty ⇒ `k*=1`; all-ties ⇒ `u=0` ⇒ never truncates; `gamma ≥ log((1+ε)/ε)` ⇒ always `k*=1`; `gamma ≤ 0` ⇒ never truncates early. `γ` is **not** given in the paper — it is tuned on dev only (§9.3) and the sweep is reported, never hidden.

### 6.7 Retrieval evaluation (module surface)

```python
evaluate_p1(feats, meta, folds=5, K=(1,5,10))  -> {recall@k, mrr, ci, per_fold}
evaluate_p2(feats, corpus, test, K=(1,3,5,9))  -> {consistency@k, knn_auroc, subgroup, ci}
evaluate_p3(feats, corpus, test, gammas)       -> {k_bar, utility, oracle_gap, pareto}
latency(query_batches, n_warmup=50, n=500)     -> {preprocess, embed, search, total: p50/p95/p99}
```
Every result is written as `runs/<run_id>/metrics.json` with a provenance block (`git_sha`, `model_sha256`, `corpus_sha256`, `config_sha`, `seeds`, `torch_version`, `gpu`).

---

## 7. Task 6 & 7 — Can it be trained locally? Memory, storage, time

### 7.1 Parameter accounting `[D]`

| Component | Params |
|---|---|
| ResNet-50 trunk (width 64, layers 3-4-6-3) | ≈ 23.5 M |
| Visual projection 2048→1024 | ≈ 2.1 M |
| CLIP text token embedding (49,408 × 512) | ≈ 25.3 M |
| Text transformer, 12 layers × d512 (attn 4·512² + MLP 2·512·2048) | ≈ 37.7 M |
| Text projection 512→1024, LN | ≈ 0.5 M |
| **Total** | **≈ 89 M** |

Consistent with the published checkpoint size (408 MB fp32 ⇒ ≈ 102 M params including the unused classification head) `[V]`. **It fits comfortably in 4 GB at any reasonable batch.**

### 7.2 Training memory model (AMP, batch B) `[D]`

```
params (fp32)                    0.36 GB
AdamW moments (2 × fp32)         0.72 GB
gradients (fp32)                 0.36 GB
activations, ResNet-50 @224      ≈ 5 MB/image × B × 0.5 (fp16 autocast)
text activations @77 tokens      ≈ 0.4 MB/sample × B
CUDA context + cuDNN workspace   ≈ 0.40 GB
--------------------------------------------------------------
B=128  ->  ≈ 2.6 GB     B=192 -> ≈ 3.3 GB     B=256 -> ≈ 4.1 GB (over budget)
```
**Target batch 128; try 192; keep ≥ 400 MB free.** Verify with a 30-step calibration run before the real run (`nvidia-smi` peak), and fall back to 96 if the display/compositor steals memory.

### 7.3 Why not accumulate to 512 (C7)
Contrastive loss is not decomposable across micro-batches: with `accum_freq=4` and batch 128 you still get **128 negatives per positive**, not 512. An effective batch of 512 can only be reached by (a) GradCache, (b) a bigger GPU, or (c) accepting the deviation. We accept it, log it, and quantify the effect by training at 64 vs 128 vs 192 (three short runs) and reporting R@1 vs batch size.

### 7.4 Compute and wall-clock `[D]`

```
ResNet-50 @224: ~4.1 GFLOPs forward -> ~12.3 GFLOPs fwd+bwd per image
step (B=128)      : 128 × 12.3 GFLOPs      ≈ 1.58 TFLOPs
RTX 2050 fp16     : ~12 TFLOPS peak (2048 CUDA, Tensor cores) [V]
at 30 % MFU       : ~3.6 TFLOPS            ≈ 0.44 s/step
steps/epoch       : 7000 / 128             ≈ 55
compute / epoch   : ≈ 24 s      × 360 epochs ≈ 2.4 h
+ JPEG decode     : 2.5 M decodes @ ~2-3 ms ≈ 1.5-2 h
+ overhead        : dataloader, checkpointing, logging
--------------------------------------------------------------
realistic total   : 3-8 h  (single overnight run)
```
Cross-check against the paper: 7,000 × 360 / 512 = **4,922 optimizer steps**; ours is 19,687 at a smaller batch — same data passes, ~4× more updates. Expect ours to be *no worse* and possibly better-converged at fixed epochs; that is a legitimate difference to report, not to hide.

### 7.5 Storage budget `[D]`

| Item | Size |
|---|---|
| FairVLMed archive (download, keep for re-ingest) | 2.67 GB |
| Extracted NPZ (if kept alongside JPEG cache) | ~2.7 GB |
| 512 px JPEG cache (7,713 needed for M1; all 10,000 built at ingest) | 0.6–1.0 GB |
| Base checkpoint | 0.41 GB |
| Fine-tuned checkpoint (each arm) | 0.41 GB (×3 arms = 1.2 GB) |
| Embeddings: 7,713 images + 7,000 texts × 1024 × 4 B | 0.06 GB |
| FAISS index + ids | 0.03 GB |
| Runs/artefacts (metrics, score ledgers, logs) | 0.2 GB |
| **Total M1** | **≈ 6–8 GB** |

Comfortable on 512 GB. Note the SSD also hosts the 15.1 GB backbone later (M2+).

### 7.6 Verdict on task 6

**Yes — training the retriever is realistic on this laptop.** It is the only heavyweight stage of the whole project that is; the constraint is not memory but *wall-clock discipline* (one 3–8 h run per arm, so arms must be chosen deliberately: base = zero-shot, then one lr probe, then the final config).

---

## 8. Task 8 — Metric definitions (implement exactly these)

Notation: one query `q`, ranked list `r_1..r_K`, single relevant item per query in P1; `y ∈ {0,1}` glaucoma label in P2.

### 8.1 Intrinsic paired-report retrieval (P1)
| Metric | Definition | Notes |
|---|---|---|
| `Recall@K` | `1[rank(paired_report) ≤ K]` averaged over queries | K ∈ {1,5,10}; chance floor `K/N` (5,600/fold) |
| `MRR@10` | `mean( 1/rank )` with 0 if outside top-10 | primary ranking-quality scalar |
| `P@K` | `(1/K)·Σ_{i≤K} 1[rank = i]` | in the single-relevant regime this is `R@K/K`; reported for completeness, **not** used for decisions |
| `median rank` | distribution of ranks, incl. misses | diagnostic |
| `truncation rate` | fraction of corpus docs with `n_tokens > 77` | context audit (C5) |

### 8.2 Weakly-supervised utility (P2) — the honest substitute for end-to-end accuracy
| Metric | Definition |
|---|---|
| `consistency@K` | `(1/K)·Σ_{i≤K} 1[y(r_i) = y(q)]` |
| `kNN-AUROC@K` | score `p(q) = Σ_i w_i·y(r_i) / Σ_i w_i`, `w_i = exp(cos_i/τ)`, `τ=0.07`; AUROC of `p` vs `y(q)` |
| `kNN-F1 / balanced acc` | threshold at prevalence-matched cut-off, reported with CI |
| `subgroup AUROC` | same metric within `race`, `gender`, `ethnicity`, `language` levels; report `max − min` gap with CI |
| `majority baseline` | always-yes accuracy (0.86 on VQA-style labels) — printed next to every accuracy-like number |

### 8.3 Adaptive-k effectiveness (P3)
| Metric | Definition |
|---|---|
| `k̄` | mean/median/p90 of `k*` over queries |
| `utility_adaptive` | `consistency@k*` computed **per query** on its own selected set |
| `utility_fixed(k)` | `consistency@k` for k ∈ {1,3,5,9} |
| `oracle_gap` | `max_k utility_fixed(k) − utility_adaptive` (≥ 0 means adaptive left something on the table) |
| `context saving` | `1 − k̄/k_max` (proxy for prompt-token cost saved) |
| `cliff alignment` | Spearman ρ between `u_i` and the empirical marginal utility drop at rank `i`, computed on the dev fold |
| `γ-sensitivity` | utility and `k̄` as functions of γ over a fixed grid |

### 8.4 Latency protocol (must be reproducible)
- Warm-up 50 iterations (excluded); measure n=500 single-query and 50×batch-64 runs.
- Report `p50/p95/p99` for: `decode+preprocess`, `encode_image`, `faiss_search`, `end_to_end`; GPU timings via CUDA events, CPU via `time.perf_counter_ns`.
- Record: GPU name, driver, clocks before/after, `nvidia-smi` throttle reason, `torch.get_num_threads()`, ambient pass/fail vs. target.
- **Targets (not results):** warm p95 end-to-end < 100 ms (GPU), < 400 ms (CPU-only fallback). Print measured values even if targets are missed; never adjust targets post-hoc.

### 8.5 Statistical machinery
- **Bootstrap**: 10,000 resamples; for P2 **cluster by image** (VQA has 6 items/image) — otherwise CIs are falsely narrow.
- **Paired comparisons**: McNemar for binary outcomes, paired bootstrap for continuous ones, Wilcoxon signed-rank as a robustness check.
- **AUROC comparison**: DeLong test (implement; ~40 lines) or paired bootstrap on the AUROC difference.
- **Multiplicity**: primary endpoint pre-registered; all secondary comparisons Holm-corrected within family; report raw and adjusted p.

---

## 9. Task 9 — The initial experiment (small, statistically meaningful, fully local)

### 9.1 Arms (4 embedding sets, 1 training run each where applicable)

| Arm | Checkpoint | Purpose |
|---|---|---|
| **A0** | `thaottn/OpenCLIP-resnet50-CC12M` (zero-shot, no fine-tune) | floor + "is fine-tuning necessary?" |
| **A1** | fine-tuned, lr 1e-4, batch 128, 360 epochs | main candidate (paper hyperparams, adapted batch) |
| **A2** | fine-tuned, lr 2.5e-5 (linear-scaled 1e-4/4), same batch/epochs | tests the batch↔lr coupling (C7 sensitivity) |
| **A3** | A1 at 90 epochs (25 %) | is 360 epochs necessary? cheap ablation |

Total GPU cost: ≤ 3 full runs + 1 short run ≈ **10–20 h** `[D]`, spread over nights.

### 9.2 Protocols

**P1 — intrinsic, 5-fold CV inside the 7,000 corpus.**
Stratified by `glaucoma`. Per fold: index 5,600, query 1,400. Embeddings computed **once** for all 7,000 (they do not depend on the fold), so 5 folds cost ~0 extra compute — this is why we can afford n=7,000 queries instead of 1,000.
Endpoints: R@1 (primary), R@5, R@10, MRR@10, with bootstrap CIs (query-level, 10k).

**P2 — utility on the 713 test images** (corpus = all 7,000; `val_1000` untouched).
Endpoints: `kNN-AUROC@5` (**pre-registered primary**), `consistency@5`, subgroup AUROC gaps, and the majority-class reference.

**P3 — adaptive-k** on A1 only:
γ grid `{0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0}` tuned on **fold 0** (nested), evaluated on folds 1–4; test-set evaluation reported separately and never used for tuning. Compare: fixed k ∈ {1,3,5,9}, paper-rule adaptive, released-rule (`τ=1.5`) adaptive.

### 9.3 Power `[D]`

Paired binary endpoint (McNemar regime), α=0.05, power 0.8, discordance ~20 % ⇒ detectable difference ≈ `2.8·sqrt(d/n)` `[D]`:

| n | detectable Δ |
|---|---|
| 7,000 (P1, pooled) | ≈ 1.5 pp |
| 1,400 (P1, single fold) | ≈ 3.3 pp |
| 2,000 (P2, full official test split) | ≈ 2.8 pp |
| 713 (P2, released test file) | ≈ 4.7 pp |

⇒ **P1 resolves ~1.5 pp; P2 on 713 images only resolves ~4.7 pp** — stated up front so a P2 null result is not over-read.
⇒ If P2 needs ~3 pp resolution, extend queries from 713 to the full 2,000-image official test split (costs one extra minute of embedding, still within the NC-ND licence) — **decide before looking at results** (§13.1).

### 9.4 Pre-registration (write once, freeze, commit before any run)

```
PRIMARY      : P2 kNN-AUROC@5, A1 vs A0, paired bootstrap CI (10k), DeLong p
SECONDARY    : P1 R@1/R@5/R@10/MRR (A0..A3); P2 consistency@5 + subgroup gaps;
               P3 oracle_gap, mean k*, context saving
EXPLORATORY  : γ-sweep shape, truncation correlation, JPEG-vs-NPZ delta, batch/lr ablation
SEEDS        : data order 0 (run), fold seeds 0..4, bootstrap seed 12345
STOP RULE    : if A1's P1 R@1 is below A0's, stop and debug the training path before P2/P3
```

### 9.5 Deliverables of the experiment
1. `runs/…/metrics.json` for 4 arms × 3 protocols.
2. One figure: utility vs `k̄` Pareto curve (fixed-k points + adaptive point).
3. One table: A0..A3 × {R@1, R@5, MRR, AUROC@5, consistency@5} with CIs.
4. A short memo: does the paper's adaptive rule beat fixed-k on *this* retriever, and by how much; does batch/lr choice matter at our scale.

---

## 10. Task 10 — Implementation sequence (deliverables + verification criteria)

Each step is independently shippable and gated. "Gate" = objective pass/fail; do not proceed past a red gate.

| S | Step | Deliverable | Verification criteria (gate) | Est. `[A]` |
|---|---|---|---|---|
| **S0** | Repo scaffolding & vendoring | `m1/` skeleton; `vendor/` submodule pinned to `45ceed3`; `PROVENANCE.md`; Makefile; `pyproject.toml` (no installs performed yet) | `git submodule status` == `45ceed3…`; `git -C vendor diff --stat` empty; licence files present; `make lint` passes on empty tree | 0.5 d |
| **S1** | Ingest FairVLMed | `images/` + `manifest.parquet` (§3.4) | 10,000 files; per-split 7000/1000/2000; zero missing; PSNR ≥ 40 dB on a 50-image sample; manifest sha256 stable across two runs | 0.5 d |
| **S2** | Annotation adapter | canonical frames for the 6 released JSONs + a reconciliation report vs. paper Tables 6–8 | counts 7000/1000/713/4285/1854/427; `report == gpt4_summary` asserted; the 23 non-canonical VQA answers enumerated and normalised; id-range assertions from §3.3 pass | 0.5 d |
| **S3** | Model loader & fingerprint | `models/loader.py` with assertions | `embed_dim == 1024`; tokenizer ctx == 77; `logit_scale` finite & > 0 **and recorded in the manifest** (CLIP init is `exp(2.659) ≈ 14.29`, but the CC12M checkpoint's learnt value may differ — record, do not gate on it); loading the same weights twice yields identical embeddings (exact) | 0.5 d |
| **S4** | Embedding pipeline | `runs/emb/<arm>/image_feats.npy`, `text_feats.npy` + manifests | shapes `(7713,1024)` images / `(7000,1024)` texts; `‖v‖₂ = 1 ± 1e-5`; thread count pinned; re-run max abs diff < 1e-6 | 1 d |
| **S5** | FAISS store + oracle cross-check | `index/faiss_store.py`, `index/oracle.py` | identical top-10 sets on 200 queries; `max|Δip| < 1e-5`; save→load→search bit-identical; self-retrieval top-1 == self for all 7,000 | 0.5 d |
| **S6** | Ranking + adaptive-k | `ranking/*` with C1/C2 implemented | property tests: scale invariance of `u`; `γ=∞ ⇒ k_max`; `γ=0 ⇒` no early cut; paper-rule ≠ released-rule on the D2 fixture; 10⁵ random vectors produce no NaN | 1 d |
| **S7** | Metrics + stats | `eval/metrics.py`, `eval/stats.py` | analytic fixtures (perfect / random / worst retriever) reproduce closed-form values; our AUROC vs sklearn < 1e-9 on 5 synthetic sets; bootstrap CI covers the true value in ≥ 93 of 100 simulation draws | 1.5 d |
| **S8** | P1 harness + A0 baseline | `eval/protocols.py`, `runs/A0/metrics.json` | A0 R@1 lands *between* chance (1/5600) and 1.0 — a sanity interval, not a target; per-fold variance reported; determinism: rerun reproduces to the last digit | 1 d |
| **S9** | Fine-tune A1 | checkpoint + `train_manifest.json` (incl. `effective_negatives: 128`) | no NaN; val contrastive loss decreases; S8 gate: `R@1(A1) > R@1(A0)` else STOP-RULE triggers; reloading the checkpoint reproduces its own embeddings exactly | 1 d code + 1 night GPU |
| **S10** | Ablations A2/A3 | 2 checkpoints + metrics | same gates as S9; wall-clock recorded | 2 nights GPU |
| **S11** | P2 / P3 / latency + report | `metrics.json` ×3 protocols; figures; `M1_RESULTS.md`; `make m1-eval` end-to-end | one command regenerates every number from artefacts; provenance block complete; report states deviations C1–C8, D-IMG, D-VAL explicitly | 1.5 d |

**Total: ~9–10 working days + 3–4 GPU nights.** No step requires network access beyond the initial (later) dataset/model fetch, which is *not* part of M1 implementation.

### 10.1 Make targets contract

```
make m1-ingest      # S1  (offline; needs the zip already present)
make m1-annot       # S2
make m1-embed ARM=A1
make m1-index ARM=A1
make m1-eval        # P1+P2+P3 -> runs/<arm>/metrics.json
make m1-latency
make m1-train CFG=config/train.harvard.yaml   # S9/S10
make m1-report      # tables + figures
make m1-verify      # full gate suite (CI, CPU-only, no GPU needed except S9/S10)
```

### 10.2 CI policy

All gates except S9/S10 must run **CPU-only on synthetic fixtures** (2 images, 2 texts, hand-built 6×6 similarity matrices) so the suite is fast and deterministic. GPU-specific assertions (fp16 path, FAISS-vs-oracle on real data) live behind `@pytest.mark.gpu`.

### 10.3 What "done" looks like
A single command produces, from artefacts only: (a) the 4×3 metric table with CIs, (b) the utility/`k̄` Pareto plot, (c) a provenance-signed JSON, (d) a one-page memo answering "does the paper's adaptive rule and fine-tuning actually help on this domain, by how much, with what caveats".

### 10.4 Split policy (summary)

| Data | M1 use | Later use |
|---|---|---|
| corpus 7,000 | train + 5-fold CV (P1) | retrieval corpus for M2/M6 |
| `val_1000` | **reserved — not touched in M1** | RAG-PT preference pool (it is 91 % of the released DPO images) |
| test 713 (or 2,000) | P2/P3 evaluation | final end-to-end evaluation |

### 10.5 Known statistical hazards
- VQA items cluster within images (6.03/image) → cluster bootstrap, or evaluate at image level.
- 86 % yes-rate → never headline accuracy; print the majority baseline.
- `k*` is a random variable → report `k̄` with CI, and treat `gamma` as a *dev-tuned* hyperparameter with its sensitivity curve shown.
- Multiple arms × protocols → the pre-registered primary endpoint is the only confirmatory test.

---

## 11. Provenance: separating original code from ours

| Artefact | Rule |
|---|---|
| `vendor/` | Unmodified submodule at `45ceed3`; MIT/Apache notices intact; `git -C vendor diff` must be empty in CI |
| `patches/*.patch` | Every upstream change, one patch per correction, each with a test named `test_patch_P0x_*` |
| `m1/**` | New code, MIT, headers `SPDX-License-Identifier: MIT` + `Derived from MMed-RAG (MIT) / OpenCLIP (MIT)` |
| `PROVENANCE.md` | Table: file → origin (upstream \| ours \| adapted) → C/D identifier → justification |
| `runs/*/metrics.json` | `provenance` block mandatory: `git_sha`, `model_sha256`, `corpus_sha256`, `config_sha`, `seeds`, `torch`, `gpu`, `effective_negatives`, `k_policy` |
| Report wording | Paper's numbers quoted **only** as "paper reports X (Table N)"; our numbers never presented as reproduction of X |

**Licence note `[V]`:** upstream code is MIT and vendored OpenCLIP is MIT — permissive. The *data* is CC BY-NC-ND 4.0: we may use it for non-commercial research, we may **not** redistribute derived per-sample outputs (predictions, embeddings tied to images) publicly. Code + aggregate metrics only.

---

## 12. M1-specific risks and mitigations

| # | Risk | P | Impact | Mitigation (concrete) |
|---|---|---|---|---|
| R1 | Fine-tuned R@1 does **not** beat the zero-shot base (plausible: 7,000 pairs is small, and CC12M features are generic) | Medium | High | S9 STOP-RULE; if it fails, debug data path first (image↔text pairing, `gpt4_summary` key, preprocessing), then try lr sweep, then 2× epochs; report a negative result honestly — it is still a finding |
| R2 | Truncation at 77 tokens caps quality | Low–Med (3–5 % of docs) | Medium | C5 audit artefact; report metrics with/without truncated docs |
| R3 | Batch 128 harms quality vs paper's 512 | Medium | Medium | A1 vs A2 (lr scaling) + batch-size probe; log `effective_negatives`; GradCache as a stretch goal |
| R4 | NPZ→JPEG difference changes embeddings | Low | Low | PSNR gate + dual-reader Δcos report (D-IMG) |
| R5 | 4 GB VRAM fragmentation after many runs | Medium | Medium | One process per stage; `torch.cuda.empty_cache()` between arms; calibration run before each training |
| R6 | Thermal throttling on a laptop skews latency numbers | High | Low | Report clocks + throttle flags; latency is secondary in M1 |
| R7 | Using `val_1000` "just for a quick check" contaminates M6 | Medium | High | Enforced in code: `load_split("val")` raises unless `allow_val=True`, which M1 configs must not set; CI test asserts it |
| R8 | NC-ND licence breach via published per-sample artefacts | Low | High (legal) | Aggregates only in the public repo; per-sample ledgers stay local/gated |
| R9 | FAISS tie instability makes reruns differ | Medium | Low | C8 stable sort + reproducibility test in CI |
| R10 | Scope drift into LLM work | Medium | Medium | M1 gate = `make m1-eval` passes with **no** LLM dependency in the environment |

---

## 13. Decisions needed before S1 (blocking, small)

1. **Test-split size for P2:** 713 (released) or the full 2,000-image official test split? Recommend **2,000** for 3 pp resolution — costs one extra minute of embedding, changes nothing else. Must be chosen **before** any result is seen.
2. **P1 fold count:** 5 (recommended) or 10? 5 gives 1,400 queries/fold, ~1.1 pp resolution pooled — adequate.
3. **Whether A2/A3 ablations are in scope now** (2 extra GPU nights) or deferred until A1's result is known.
4. **Confirm `val_1000` is reserved** (recommended) — this is the one decision that protects Milestone 6.

---

## Appendix A — Config skeleton (`config/train.harvard.yaml`)

```yaml
model: "hf-hub:thaottn/OpenCLIP-resnet50-CC12M"
data:
  annotations: "data/training/retriever/ophthalmology/harvard_train_7000.json"
  image_root: "images/train"
  text_key: gpt4_summary
train:
  epochs: 360
  batch_size: 128          # paper: 512 (impossible here; see C7)
  accum_freq: 1            # deliberately 1 -- accumulation does not enlarge the negative pool
  lr: 1.0e-4               # paper A.1.2 / released script
  weight_decay: 0.01
  warmup: 200
  scheduler: cosine
  precision: amp
  workers: 4               # NOT the upstream 32
retrieval:
  k_max: 9
  gamma: 0.35              # tuned on dev fold only; sweep reported
  eps: 1.0e-6
eval:
  folds: 5
  K: [1, 5, 10]
  knn_tau: 0.07
  bootstrap: 10000
  bootstrap_seed: 12345
guard:
  allow_val: false         # D-VAL: val_1000 is reserved for M6
```

## Appendix B — Canonical record schema

```python
@dataclass(frozen=True)
class FundusRecord:
    split: Literal["corpus", "val", "test"]
    image_id: int            # 1..10000  (data_XXXXX)
    image_path: str          # images/<split>/slo_fundus_XXXXX.jpg
    text: str                # gpt4_summary (== report in this release)
    glaucoma: bool
    age: float
    gender: str              # female | male
    race: str                # asian | black | white
    ethnicity: str
    language: str
    n_tokens: int            # CLIP-BPE length before truncation (C5)
    truncated: bool
    source_json: str
    source_sha256: str
```

## Appendix C — Exact upstream commands (for the provenance record, not to be run yet)

```bash
# Upstream (documented, and broken for Harvard -- see C3):
#   bash ./scripts/finetune_clip.sh
#   -> torchrun --nproc_per_node=2 -m training.main --model hf-hub:thaottn/OpenCLIP-resnet50-CC12M \
#        --train-data <train.json> --dataset-type radiology --img_root <root> --batch-size 512 \
#        --precision amp --workers 4 --lr 0.0001 --epochs 360 --val-data <val.json> \
#        --val-frequency 10 --report-to tensorboard --logs <dir>
# Our equivalent (S9), single process, corrected dataset type and batch:
#   python -m training.main --model hf-hub:thaottn/OpenCLIP-resnet50-CC12M \
#        --train-data data/training/retriever/ophthalmology/harvard_train_7000.json \
#        --dataset-type Harvard --img_root images/train --batch-size 128 --accum-freq 1 \
#        --precision amp --workers 4 --lr 1e-4 --wd 0.01 --epochs 360 --warmup 200 \
#        --logs runs/A1 --report-to none
```

---

## Appendix D — One-page answer to "can we do this on our hardware?"

| Question | Answer |
|---|---|
| Can we train the original retriever architecture locally? | **Yes.** ~90 M params, batch 128 ≈ 2.6 GB, ~2.5 h of pure compute, 3–8 h wall-clock per arm. |
| Can we reproduce the paper's exact training regime? | **No.** Batch 512 exceeds 4 GB, and accumulation does not restore the contrastive negative pool. Deviation documented (C7) with an lr-scaling ablation. |
| Can we evaluate retrieval faithfully? | **Yes, and better than the paper does** — no code exists upstream for retrieval metrics; we add R@K/MRR/P@K plus two protocols with bootstrap CIs and paired tests. |
| Do we need the LLM? | **No.** M1 is independent of LLaVA-Med; the whole pipeline runs today on public, restriction-free data. |
| What can go wrong that we can't control? | The fine-tuned retriever may not beat the zero-shot base at 7,000 pairs (R1). That is a scientific result, not a failure — the STOP-RULE makes it cheap to discover. |
