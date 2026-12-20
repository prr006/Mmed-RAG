# MMed-RAG — Paper-to-Implementation Reproduction Gap Analysis

**Date:** 2026-12-20 · **Status:** investigation deliverable (read-only audit; no code, docs,
checkpoints, tests or frozen artifacts were modified; this file is the only repository change)

**Session branch:** `arena/b49dfdf7-mmed-rag` (branched from `main` @ `49caae6`).
**Implementation under audit:** branch `arena/8160ba4f-mmed-rag`, head `6124b04`, inspected
read-only via `git archive` / `git show` (never checked out, never modified).
**Upstream pinned:** `richard-peng-xia/MMed-RAG` @ `45ceed33eef4c443e5af3313da391f5edf6c16db`
(2025-01-23, MIT; clone used for this audit lives outside the repository).
**Paper:** Xia et al., *MMed-RAG: Versatile Multimodal RAG System for Medical Vision Language
Models*, arXiv:2410.13085v2 (ICLR 2025) — full HTML including Appendix A/B read for this audit.

### Evidence legend (used everywhere below)

| Tag | Meaning |
|---|---|
| `[V]` | **Verified** by direct inspection in this audit (source file + line, data file, API result, or a test run I performed) |
| `[P]` | Stated in the **paper** (section/table cited) |
| `[D]` | **Derived** by arithmetic on verified inputs |
| `[A]` | **Assumption** or engineering estimate — not measured |
| `[U]` | **Unavailable** — information that could not be established from any accessible source |
| `[R]` | Reasonable **engineering recommendation** (not a decision; decisions are listed in §12) |
| `[L]` | **Literature** value quoted from a source we did not re-verify here |

Anything not tagged is background prose. Decisions that require the project owners' approval are
collected in §12 and are **not** taken in this document.

---

## 1. Executive summary

1. **The original MMed-RAG system has three trainable components** — a domain-identification
   classifier, one contrastive retriever per medical domain, and a DPO/LoRA ("RAG-PT") fine-tune of
   LLaVA-Med-1.5 — plus a non-trainable adaptive context-selection rule and an evaluation harness
   (paper §3, Algorithm 1). The authors released **data annotations and training code only**:
   no checkpoints (retriever, domain head, or DPO/LoRA) and no inference/evaluation code exist in
   any public location `[V: upstream README; issues #41, #24, #46, #48]`.

2. **Our current implementation faithfully reproduces the retrieval-side *machinery*** —
   exact top-k search, the paper's and the released adaptive-k rules side by side, metrics,
   statistics, manifests, provenance, 426 tests across 8 gates — and has produced the first
   real FairVLMed embedding artifacts (10,000 × 1,024 FP32 image; 7,000 × 1,024 FP32 text)
   `[V: docs/S4_RETRIEVAL_PLAN.md §8.2, §17]`. **It has not yet run a single training step**,
   and its current embeddings come from the *base* checkpoint `thaottn/OpenCLIP-resnet50-CC12M`,
   i.e. they represent the paper's **zero-shot (A0) arm, not the trained retriever** `[V: checkpoint
   SHA-256 3c35fde8…16972 recorded in docs/S4_RETRIEVAL_PLAN.md:226]`.

3. **Our RN50/OpenCLIP pipeline does correspond to the original retrieval methodology — at the
   architecture level of the *released code*, not of the *paper text*.** The release trains an
   OpenCLIP ResNet-50 with a vanilla CLIP text tower (77-token context) `[V: scripts/finetune_clip.sh;
   train/open_clip/src/open_clip/model_configs/RN50.json]`, while the paper states the text encoder
   is BioClinicalBERT `[P: §5.1, A.1.2]`. This divergence (ledger item D1) is real, documented in our
   repository, and must be reported, not resolved silently.

4. **The gap that matters is not code volume; it is three hard constraints:** (a) no reference
   checkpoints → absolute parity with Tables 1–3 is unattainable, only *relative* ablation parity;
   (b) MIMIC-CXR (credentialed) and Quilt-1M (gated) block the radiology/pathology corpora;
   (c) the 7B backbone cannot run on the 4 GB GPU at any reasonable precision, so the RAG-PT stage
   and the full evaluation matrix require rented GPU compute `[D: feasibility report §3.3]`.

5. **Most faithful realistic target (full answer in §13):** a *complete, faithful reproduction of
   the retrieval half of MMed-RAG* — domain-aware per-domain retrievers (fine-tuned RN50, trained
   locally), both adaptive-k rules with frozen γ, exact evaluation with pre-registered protocols, a
   BiomedCLIP domain router — **plus an ophthalmology-first end-to-end vertical slice** (no-RAG /
   fixed-k / adaptive-k rows of Table 4) using LLaVA-Med-1.5 in 4-bit CPU inference on stratified
   subsets, with **RAG-PT executed only if a rented 24–48 GB GPU (~3–5 h) is approved**; radiology
   and pathology corpora added as access permits; and every deviation labelled (C1–C8, D1–D10,
   D-IMG, D-VAL in `PROVENANCE.md` / `docs/M1_RETRIEVAL_SPEC.md`).

6. The ten "review features" (§8) are **application/research extensions**, not part of the original
   system; four of them map onto our existing X1–X7 extension ledger, six do not, and **none of the
   ten can be traced to a project-review record inside this repository** — provenance for each is
   marked accordingly and must be confirmed by the reviewers (§12, decision D-8).

**Branch note (transparency):** the mission brief names `arena/8160ba4f-mmed-rag` as the working
branch; this session runs on `arena/b49dfdf7-mmed-rag` (fresh from `main`). All implementation
evidence below was read from `origin/arena/8160ba4f-mmed-rag` @ `6124b04` without checking it out.

---

## 2. Original architecture reconstruction

### 2.1 System overview (paper §3, Figure 1, Algorithm 1)

```
input medical image x_v
      │
      ▼
ℱ(·)  domain identification  ── fine-tuned BiomedCLIP, d = ℱ(x_v)          [paper §3.1]
      │                          (3-way: radiology / ophthalmology / pathology;
      │                           99.83 % accuracy reported [P: A.7];
      │                           dataset size, head, split: UNDOCUMENTED [U])
      ▼
ℛ_d(·)  domain-specific multimodal retriever                               [paper §3.1, Eq. 2]
      │   two-tower contrastive (InfoNCE) model: E_img, E_txt
      │   S = (V_img/‖V_img‖)·(V_txt/‖V_txt‖)ᵀ ;  L = (L_img + L_txt)/2
      │   returns top-k reports x_r with similarity scores S_1 ≥ S_2 ≥ …
      ▼
adaptive context selection                                                 [paper §3.2, Fig. 2]
      │   u_i = log(S_i / S_{i+1}), 0 < i ≤ k ; truncate at first u_i > γ
      │   (gap-statistic inspired; γ fixed, value UNDOCUMENTED [U])
      ▼
prompt assembly: image x_v + question x_t + k reference reports x_r        [templates: A.5 Table 9
      │                                                        (QA generation); inference prompt
      │                                                        NOT printed in paper [U] — recovered
      │                                                        from released preference data,
      │                                                        feasibility report Appendix A [V]]
      ▼
ℳ(·)  Med-LVLM = LLaVA-Med-1.5 7B, optionally RAG-PT fine-tuned            [paper §5.1]
      │   vision tower openai/clip-vit-large-patch14-336 (576 visual tokens @336px pad)
      ▼
output y (VQA yes/no answer or generated report)
```

**Training stage (Algorithm 1, lines 1–20):** for each sample, retrieve x_r with the assigned
domain; construct a noisy image x_v* (lowest-similarity corpus image + forward diffusion noise,
Eq. 3: `x_v* = √ξ_s·x_v' + √(1−ξ_s)·ε`, with
`ξ = Sigmoid(l_t)·(0.5×10⁻² − 10⁻⁵) + 10⁻⁵` [P: A.1.2]); build preference pairs:

| Subset | Preferred (y_w) | Dispreferred (y_l) | Purpose |
|---|---|---|---|
| 𝒟_cm (cross-modality) | ℳ(x_v,(x_t,x_r)) = y | ℳ(x_v*,(x_t,x_r)) = y (model answered right using the *wrong* image) | force reliance on the image |
| 𝒟_oa¹ (overall-1) | ℳ(x_v,(x_t,x_r)) = y | ℳ(x_v,x_t) ≠ y (fails without retrieval) | teach use of retrieved knowledge |
| 𝒟_oa² (overall-2) | ℳ(x_v,x_t) = y | ℳ(x_v,(x_t,x_r)) ≠ y (retrieval corrupted a right answer) | suppress over-reliance |

then optimize DPO-style loss Eq. 4:
`ℒ_pt = −E[log σ(α·log π_θ(y_w,o|x)/π_o(y_w,o|x) − α·log π_θ(y_l,o|x*)/π_o(y_l,o|x*))]`.

**Inference stage (Algorithm 1, lines 21–24):** top-k retrieval with domain label →
p ← ℳ(x_v,(x_t,x_r)).

### 2.2 Component-by-component, as released in code `[V]`

| Component | Paper | Released code | Released weights |
|---|---|---|---|
| Domain identification ℱ | fine-tuned BiomedCLIP (§3.1) | **absent** (zero hits for domain-classifier logic outside unrelated vendored files) | none |
| Retriever ℛ_d | one contrastive retriever per domain (Eq. 2) | ✅ `train/open_clip/src/training/{main,train,data,params}.py` + `scripts/finetune_clip.sh`; datasets `RadiologyDataset`, `PathologyDataset`, `HarvardDataset`, `IUXrayDataset`, `pmc_oa_Dataset`, `quilt_1m_Dataset` (data.py:64–1019) | **none** (base init `hf-hub:thaottn/OpenCLIP-resnet50-CC12M`, 408 MB) |
| Adaptive selection (paper rule) | `u_i = log(S_i/S_{i+1}) > γ` (§3.2) | **not implemented as written** — `retrieve_topk_per_image` uses `ratios = top1_logit / sorted_logits < threshold` (`--clip_threshold`, default `''`, shell scripts show `1.5` commented) `retrieve_clip_VQA.py:12–49` | — |
| Fixed-k retrieval | — | ✅ `--fixed_k` is the required path in both shell scripts | — |
| Preference-pair construction | Algorithm 1 lines 3–17 | **absent** — no script writes `rejected_conversations`; only the trainer reads them | **pairs shipped** as `data/training/alignment/**` |
| RAG-PT (DPO, LoRA) | Eq. 4, two phases (A.1.2) | ✅ `train/dpo/train_dpo_2stages.py` (1,302 LOC), `dpo_trainer_2stages.py` (`beta=0.1` default at :127, `dpo_loss` at :424, `_get_noisy_batch_logps` at :501), ZeRO-3, LoRA r=128 α=256, lr 1e-7, 3 epochs, batch 1, 4 GPUs (`scripts/train_dpo_2stages.sh`) | **none** |
| Inference + evaluation | Alg. 1 l. 21–24; Acc/F1/AUROC, BLEU/ROUGE-L/METEOR (§5.1) | **absent** — README `## Inference` / `## Test` blocks are HTML-commented out; author on issue #24: *"We do not provide these."* | — |

### 2.3 Known paper ↔ code fidelity breaks (our ledger, all `[V]`)

| ID | Paper says | Code/data does | Consequence |
|---|---|---|---|
| **D1** | text encoder = BioClinicalBERT (§5.1, A.1.2) | vanilla CLIP text transformer, ctx **77**, vocab 49408 (`RN50.json`, checkpoint config) | retriever ≠ described architecture; reports truncated at 77 tokens |
| **D2** | consecutive log-ratio rule (§3.2) | cumulative ratio-to-top-1 (`S_1/S_i < τ`, τ=1.5) | different estimator; we implement **both** (`m1/retrieval/adaptive.py`, five arms D16) |
| **D3** | unrelated image = lowest-similarity corpus image + diffusion (Eq. 3) | trainer defines `add_diffusion_noise` (:99) but **never calls it**; when `rejected_noised==1` it applies Gaussian σ=1 to the **same** image (:782–790) | released code does not implement the paper's cross-modality construction |
| **D4** | lr 1e-3, batch 32 (§5.1) vs lr 1e-4, batch 512 (A.1.2) | script = 1e-4 / 512 (`finetune_clip.sh`) | paper internally inconsistent; follow script, record deviation |
| **D5** | "20 h on one A100 80G" **and** "roughly 3–4 h" on 4×A6000 (A.1.2) | — | cannot budget from the paper; measure ourselves |
| **D6** | ophthalmology RAG-PT = 3,247 (Tables 6/7) | released `harvard_vqa` 1,854 + `harvard_report` 427 = **2,281** `[V: loaded]` | ~30 % of claimed preference data missing or table wrong |
| **D7** | Table 8: PMC-OA 530 imgs/3,124 QA; Quilt 559/1,994 | released: PMC 800/1,994; Quilt 1,000/3,124 `[V: loaded]` | columns appear swapped |
| **D8** | README "whole data released" | `data/` = 56 MB annotations only; no images, no QA-generation code, no domain labels | datasets must be re-fetched and re-aligned |
| **D9** | "first phase 3 epochs, second phase 1 epoch" (A.1.2) | one optimizer run, `--num_train_epochs 3`, subsets concatenated | "2 stages" is data-level, not two loops — unverified dynamics |
| **D10** | — | **hardcoded W&B API key** at `train_dpo_2stages.py:60`; absolute `/home/wenhao/...` paths in every annotation JSON | key treated as leaked/never reused; path remapping mandatory |

Additional recorded findings: upstream `--dataset-type radiology` is *accepted* by
`params.py:69–72` and mapped by `data.py:1834` — our README's older "KeyError, use Harvard"
finding could **not** be reproduced from the pinned source in this audit and is marked
**[U: needs re-verification]** before being cited again.

### 2.4 What is *not* publicly documented (cannot be reconstructed from paper or code) `[U]`

- The domain-identification training set (size, label source, split) and head architecture (§3.1
  only says "a small dataset"); only the resulting 99.83 % accuracy is reported (A.7).
- The numeric γ used for the paper's adaptive rule, and the k / τ used for the headline results
  (scripts ship `--fixed_k` as a placeholder; Fig. 2 only says "nearly top-9").
- The exact inference prompt (Appendix A.5 only gives the *QA-generation* prompts, Table 9). Our
  reconstruction from released preference JSONs is faithful to training data but remains an
  interpretation `[V: feasibility report Appendix A]`.
- The AUROC extraction protocol for generative yes/no outputs (token probability vs verbalized vs
  string match) — paper silent; we must pre-register ours.
- The mechanics of the "two-stage" RAG-PT schedule (D9), the noise step distribution `l_t` used for
  Eq. 3, and any seed(s).
- Any evaluation code, per-sample predictions, or trained weights.

---

## 3. Complete dataset inventory

All counts in the "Released annotations" columns were **re-counted by loading the files in the
authors' repo during this audit** `[V]`; paper counts are from Tables 6–8 `[P]`.

**Roles in the original system:** each *domain* pools its datasets into **one retrieval corpus**
plus separate evaluation sets — the paper runs **domain-specific configurations simultaneously**
(radiology corpus = MIMIC + IU-Xray; pathology corpus = Quilt-1M + PMC-OA; ophthalmology =
Harvard-FairVLMed only) `[V: image_root fields in training/retriever/*]`. VQA test sets feed
Tables 1/3/11; report-generation test sets feed Tables 2/17 (pathology excluded from report
generation, §5.1). `data/training/alignment/**` are the RAG-PT preference pairs; GPT-4 generated
the yes/no QA pairs from reports (A.5, Table 9) with self-check + manual filtering.

| # | Dataset | Specialty / modality | Released annotations (re-counted `[V]`) | Paper Table 8 `[P]` | Intended role | Access / licence | Storage | Preprocessing required | Authors provide prepared data? |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **MIMIC-CXR-JPG v2.0.0** | Radiology / chest X-ray + reports | retriever train 4,034 pool total incl. 3,000 MIMIC rows; test report 700; VQA 3,470 | 700 imgs / 3,470 QA | retrieval corpus (3,000), VQA + RG evaluation | 🔴 PhysioNet **credentialed + DUA** (CITI, no redistribution) | full corpus 377,110 imgs / 227,827 studies `[V-feasibility]` — subset only (~1–2 GB `[D]`) | per-subject partial download `pXX/pXXXXXXXX/sXXXXXXXX/…`; JPEG already | annotations yes (`mimic_test.json[l]`), images no |
| 2 | **IU-Xray** | Radiology / chest X-ray + reports | 1,034 retriever rows; test report 590; VQA 2,573 | 589 / 2,573 | retrieval corpus (1,034), VQA + RG evaluation | 🟢 public (Google Drive via R2GenGPT) | ~1.7 GB `[U]` | image path remap from `/home/wenhao/...` | annotations yes, images no |
| 3 | **Harvard-FairVLMed** | Ophthalmology / SLO fundus (grayscale 664×512 NPZ) | retriever 7,000 train + 1,000 val; test report 713; VQA 4,285; alignment 1,854 + 427 | 713 / 4,285 | retrieval corpus (7,000), VQA + RG evaluation, RAG-PT pairs, **domain-ID training candidate** | 🟡 HF `harvardairobotics/FairVLMed`, **CC BY-NC-ND 4.0**, research-only, no clinical use, no derivatives redistribution | archive ≈2.67 GB; 10,000 NPZ (7k/1k/2k) `[V: S1 audit]` | NPZ → JPEG conversion (D-IMG, PSNR audit D22) | **annotations + NPZ yes; acquired & audited on operator machine (S1 closed)**; JPEGs the authors used are unpublished |
| 4 | **PMC-OA** (pathology subset) | Pathology / figure-caption pairs (H&E etc.) | retriever 2,000 rows; test report 800; VQA 1,994 | 530 / 3,124 *(apparent swap, D7)* | retrieval corpus (2,000), VQA evaluation | 🟢 public HF `axiong/pmc_oa` (PMC content terms) | **28.8 GB** single archive `[V-feasibility]` | GPT-4 pathology caption filter already applied in annotations; path remap | annotations yes, images no |
| 5 | **Quilt-1M** | Pathology / histopathology image-text | retriever 3,000 rows; test report 1,000; VQA 3,124 | 559 / 1,994 *(apparent swap, D7)* | retrieval corpus (3,000), VQA evaluation | 🟡 **gated**: Zenodo rescaled 512 px (36 GB) or Google-Form full (110 GB) | as stated | path remap | annotations yes, images gated |
| 6 | **PubMedVision** (external validation) | fundus + microscopy subsets | not released | not in Table 8 | external validation only (A.6.7, Table 16) | 🟡 public-but-heavy | large | subset extraction | no — out of core scope `[R: drop]` |
| 7 | **LITE / CRW-Temp / CRW-Flow** | *non-medical* (environmental) | not released | — | RAG-PT transfer proof (A.6.4, Table 13) | outside medical scope | — | — | `[R: exclude, documented]` |

**Splits:** FairVLMed official 7,000/1,000/2,000 confirmed by our S1 audit (CSV `use` column vs
directory, 8 checks, 0 mismatches; operator-run, instrument verified in-repo) `[V: docs/S1_DATASET_RESOLUTION.md]`.
Released retriever `val` files: `radiology_val` 2,035, `pathology_val` 2,000, `harvard_val_1,000`
`[V: loaded]`. Corpus/eval leakage policy (author, issue #34): retriever-training pool ≠ DPO pool ≠
inference retrieval source — must be enforced as a hard invariant.

**Storage budget (all datasets, rescaled Quilt): ≈95–120 GB + ~15 GB transient model download**
`[D: feasibility §8.7]`. Licensing consequences: MIMIC-derived and FairVLMed-derived per-sample
artifacts must stay in a gated store; public releases = code + aggregate metrics only.

---

## 4. Checkpoint and model inventory

| Model | Architecture / id | Size | Pretrained / fine-tuned / scratch | Authors provide? | Download | VRAM need (our box) | Role | Reproducible here? |
|---|---|---|---|---|---|---|---|---|
| **LLaVA-Med-1.5** | Mistral-7B + ViT-L/14-336, `microsoft/llava-med-v1.5-mistral-7b` | 15.1 GB (4 shards) | pretrained Med-LVLM (SFT by LLaVA-Med authors) | ✅ public HF | ✅ | bf16 ≈15–16.5 GB ✗; NF4 ≈4.7–5.7 GB ✗ (4 GB); CPU 4-bit ≈4.5 GB RAM ⚠️ slow `[D]` | RAG-PT base + all inference | GPU no; CPU-4bit subsets yes `[A]` |
| **Vision tower** | `openai/clip-vit-large-patch14-336` (576 tokens) | ≈0.6 GB | pretrained | bundled in backbone | ✅ | 0.6 GB | inside ℳ | yes |
| **Retriever init** | OpenCLIP **RN50** + CLIP text-77, `hf-hub:thaottn/OpenCLIP-resnet50-CC12M` | 408 MB | pretrained (CC12M) | ✅ public | ✅ | ≈0.25 GB fp16 | ℛ_d initialization, **our current embeddings** | ✅ yes (already used) |
| **Fine-tuned retrievers ×3** | same arch, InfoNCE-finetuned per domain | 3 × ~0.41 GB | **must train** (360 epochs, batch 512 script / 32 paper) | ❌ **not released** (issues #46 open) | — | training: batch 128 AMP fits `[D: ~1.5–2.5 GB]` | the actual ℛ_d used in Tables 1–4 | ✅ trainable locally (reduced batch, C7) |
| **Domain-ID base** | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (ViT-B/16 + PubMedBERT) | 789 MB | pretrained | ✅ public (paper names it, code absent) | ✅ | ≈2–3 GB @ batch 32 fp16 `[D]` | ℱ base (our C1 implementation) | ✅ yes |
| **Domain-ID head** | linear/MLP (ours) | <0.1 M | from scratch | ❌ (never released) | — | negligible | ℱ classifier | ✅ yes; **protocol undocumented** `[U]` |
| **GPT-4** | QA-pair generation (A.5) | — | service | n/a | paid API — **prohibited** | — | QA synthesis | not needed: QA sets already released (F23) |
| **LLaMA3-Med42-70B/7B** | rationale-guided RAG variant (A.6.12) | huge | — | public Med42 | ✅ | ≫ our budget | optional appendix variant | ❌ out of scope `[R]` |
| **Baseline Med-LVLMs** (Med-Flamingo, MedVInT, RadFM, miniGPT-Med, Quilt-LLaVA, RetinaVLM) + RAG baselines (MedDr, FactMM-RAG, RULE) | various ≥7B | — | — | public | ✅ | mostly ✗ | Tables 1–3/12 comparisons | ❌ multi-GPU programme, out of scope (F17) |
| **Decoding baselines** (greedy/beam/DoLa/OPERA/VCD) | logits manipulation on backbone | — | — | code public | ✅ | same as ℳ | Table 1 rows | ⚠️ same wall as ℳ (F18) |

**Critical audit result `[V]`:** no MMed-RAG-trained weights exist publicly — README lists exactly
one checkpoint to download (LLaVA-Med-1.5); issue #41 author reply: *"We have already released the
preference data and the DPO scripts. You can re-implement it based on these."*; issues #46/#48
(open, unanswered) request precisely the missing retriever/DPO/inference artifacts. **Every
downstream number must be retrained by us; absolute-score parity is off the table.**

---

## 5. Original experimental methodology

### 5.1 Setup (paper §5.1, A.1.2)

- **Backbone:** LLaVA-Med-1.5 7B; LoRA fine-tuning (r=128, α=256, mm_projector_lr 2e-5,
  lr 1e-7, cosine, warmup 0.03, 3 epochs, batch 1/GPU, bf16, ZeRO-3, 4 GPUs, max len 1024,
  gradient checkpointing) `[V: scripts/train_dpo_2stages.sh]`.
- **Retriever:** ResNet-50 vision tower; text tower stated as BioClinicalBERT (§5.1) but release
  uses CLIP-77 (D1); AdamW; §5.1 says lr 1e-3 / batch 32 / wd 1e-2, A.1.2 says lr 1e-4 / batch 512
  (D4); 360 epochs; hyperparameters by grid-search cross-validation (A.1.2).
- **RAG-PT noise:** ξ = Sigmoid(l_t)·(0.5×10⁻²−10⁻⁵)+10⁻⁵ (A.1.2); diffusion steps from lowest-
  similarity retrieved image (§3.3, A.9).
- **Retrieval source at inference:** training set of the corresponding dataset (A.1.2); DPO-time
  retrieval excludes DPO pairs (author, issue #34).
- **Hardware:** four NVIDIA RTX A6000; PyTorch 2.1.2; claimed "3 h CLIP + 4 h LLaVA-Med" and
  "20 h on one A100" (mutually inconsistent, D5).

### 5.2 Evaluation (§5.1)

- **VQA:** Accuracy, F1, AUROC on yes/no QA (GPT-4-generated from reports; manual filtering).
- **Report generation:** BLEU, ROUGE-L, METEOR (pathology excluded).
- **Misalignment probes:** Copy-Reference (CR) rate and Over-Reliance (OR) rate (§3.3, A.10:
  OR = initially-correct→wrong-after-RAG, relative to total incorrect); attention maps (Fig. 4).
- **Baselines:** decoding (Greedy, Beam, DoLa, OPERA, VCD); RAG (MedDr, FactMM-RAG, RULE);
  other Med-LVLMs (Med-Flamingo, MedVInT, RadFM, miniGPT-Med, GPT-4o, Gemini-1.5, …).

### 5.3 Headline results (for gap comparison)

- +43.8 % average factual-accuracy improvement (abstract); +18.5 % VQA / +69.1 % RG over the
  original Med-LVLM; +2.8 %/+16.1 % over RAG baselines (§5.2).
- Ablation (Table 4): IU-Xray VQA 68.99 → 77.12 (+DR) → 79.56 (+RCS) → 85.80 (+RAG-PT);
  FairVLMed VQA 66.63 → 72.69 → 75.74 → 87.18.
- CR 55.08 % → 28.19 %; OR 43.31 % → 8.38 % after MMed-RAG (§3.3, Fig. 3).
- Domain-ID accuracy 99.83 % (A.7). Retriever R@1/R@5 on radiology: CLIP 3.91/7.88, BiomedCLIP
  15.7/23.8, **Ours 45.6/71.8** (A.6.11, Table 20).
- General (pooled) retrievers fail: BiomedCLIP-FT 79.09, MedCLIP-FT 75.13, CLIP-MoE-FT 72.13 vs
  domain-specific 84.82 on IU-Xray (A.6.9, Table 18) — **the paper's own evidence for keeping
  per-domain retrievers rather than one shared index.**
- Preference-subset ablation: 1+2+3 best (Table 15); rationale-guided variant marginal (A.6.12).

---

## 6. Current implementation audit

### 6.1 What is actually in our repository (branch `arena/8160ba4f-mmed-rag` @ `6124b04`) `[V]`

```
README.md · PROVENANCE.md · WINDOWS_MIGRATION.md · Makefile · pyproject.toml · vendor/PIN
docs/    18 documents (6,515 lines total): feasibility report (1,021), M1 retrieval spec (692),
         decision record D01–D31 (300), S1×4, S3×3, S4×3, S5/S8/S9 core reports, S0_S2_S6_S7
m1/      stdlib-only modules: config (all scientific constants), data/, embedding/, eval/,
         retrieval/, experiment/  + 18 test modules
tools/   m1_verify · audit_dataset · preflight_dataset · s4_extract_text · s4_prepare_p1
         · s4_benchmark · benchmark_index · synthetic_dataset · fingerprint_archive · m1_vendor
```

**Verification run performed for this audit** `[V]`: extracted the branch to a scratch checkout,
initialised a synthetic git history, ran `python3 tools/m1_verify.py` → **426 tests discovered
across 8 gates** (G-ADAPT 16 · G-DATA 96 · G-FREEZE 40 · G-INDEX 34 · G-METRICS 12 · G-RETR 169 ·
G-SPLIT 32 · G-TRAIN 27). 425 passed; the single failure
(`test_code_sha_that_predates_an_extractor_change_is_refused`) is an artifact of my *synthetic*
one-commit history lacking the real extractor-change commit, not a code defect — consistent with
the claimed green run on the real branch. **No source was modified.**

**Artifact facts (from our docs, digests re-checked) `[V]`:**

| Artifact | Value |
|---|---|
| FairVLMed image embeddings | `(10000, 1024)` float32, SHA-256 `F0BC7F10427E…07E4C0D` |
| FairVLMed text embeddings | `(7000, 1024)` float32, `gpt4_summary` of the 7,000 train rows, ctx 77 |
| Checkpoint used for both | `thaottn/OpenCLIP-resnet50-CC12M`, SHA-256 `3c35fde8157c…df16972` (**base**, not fine-tuned) |
| Records digest | `84be486b2b91…f6f2b12` |
| P1 preparation | adapter `tools/s4_prepare_p1.py` + 1,198-line test module exist; **P1 preparation not yet completed**; image-row↔record *historical* correspondence independently provable? **no** (recorded limitation); records↔CSV checks pass |
| P1/P2 ranking | implemented + tested; **execution not authorized**; no labels accessed |
| Training | **zero gradient steps ever** (README, feasibility §2) |
| Application layer | **absent** (no FastAPI/DB/frontend anywhere in the tree) |

### 6.2 Component mapping (original → original implementation → ours → status → required work)

| Original component | Original implementation (paper / release) | Our implementation | Status | Required work |
|---|---|---|---|---|
| Domain identification ℱ(x_v)→d | BiomedCLIP fine-tune (§3.1); **no code** | none | **Missing** | implement 3-class head + training + router; labels derivable from dataset provenance; validate against 99.83 % `[P]` |
| Per-domain retriever training (DR, InfoNCE Eq. 2) | `finetune_clip.sh` (batch 512, lr 1e-4, 360 ep) | architecture pinned & assessed (S3); training constants frozen (D05/D19/D20: batch 128→96→64, lr 1e-4, 360 ep); **no torch execution yet** | **Partially implemented** | run S9 fine-tune ladder locally (5 folds + refit per X1/D11, or lean variant per Y1), then re-extract embeddings (D23 fixed batch 64) |
| Retriever text tower per **paper** (BioClinicalBERT) | paper §5.1/A.1.2 vs release CLIP-77 | deliberately follows **release** (S3 assessment §A.2) | **Implemented differently** (documented) | keep as primary; optional paper-faithful arm only if reviewers demand `[R: decision D-4]` |
| Embedding generation (image + text) | retrieval scripts, batch 64 | FairVLMed 10k image + 7k text FP32 with manifests/digests; `s4_extract_text.py` + preflight | **Complete and faithful** (for the *base* encoder) | re-run after fine-tuning; P1 prep completion first |
| Retrieval & similarity (top-k, `logit_scale·cos`) | `retrieve_clip_VQA/report.py::get_logits` | `m1/retrieval/{similarity,ranking,index,corpus,backends}.py` — float64, canonical ties, chunked, FAISS parity harness | **Complete and faithful** | wire to live artifacts (after P1 authorization) |
| Adaptive context selection | paper rule (§3.2) vs released rule (D2) | **both**, as five pre-registered arms A/B1/B2/C/D (`m1/retrieval/adaptive.py`), γ grid + freeze (`m1/eval/gamma.py`, D12/D13) | **Implemented differently** (deliberate superset) | execute on real scores; report divergence (publishable finding) |
| Preference-pair construction (Alg. 1 l. 3–17) | **absent upstream**; pairs shipped | none (released pairs loadable as-is) | **Missing** (data available) | use released pairs; optional CR/OR probe reconstruction (A.8–A.10) |
| Preference optimization (RAG-PT DPO) | `train/dpo/*` (4×GPU ZeRO-3) | none | **Missing · Blocked by compute** | rented 24–48 GB GPU, ~3–5 h `[A]` — **decision D-1** |
| Med-LVLM integration (ℳ) | HF checkpoint | not downloaded | **Blocked by compute** (GPU) / CPU-4bit possible | download 15.1 GB; 4-bit CPU harness or rented GPU |
| Inference + prompt assembly | **absent upstream** | prompt templates recovered from preference JSONs (feasibility Appendix A) `[V]` | **Missing** | build generation script from vendored LLaVA builder (`load_4bit` supported) + recovered templates |
| Evaluation metrics (Acc/F1/AUROC, BLEU/ROUGE/L/METEOR) | **absent upstream** (issue #24 refusal) | retrieval metrics + kNN-AUROC + bootstrap/Holm stats (`m1/eval/*`); **text metrics not yet**; AUROC protocol pre-registered in decision record | **Partially implemented** | add sacrebleu/rouge-score/nltk engines; publish protocol sensitivity (2–3 AUROC variants) |
| CR/OR + attention analyses | described (§3.3, Fig. 3/4); no code | none | **Missing** | reconstruct as labelled interpretation (M10) |
| Multi-domain corpora (radiology, pathology) | annotations released; images external | not acquired | **Blocked by data** | MIMIC credentialing (long pole), Quilt terms, PMC-OA 28.8 GB download |
| Ophthalmology corpus (FairVLMed) | annotations + NPZ released | **acquired, audited, embeddings extracted** | **Complete and faithful** | — |
| Test-set ingestion for all 5 datasets | released JSON/JSONL | FairVLMed reconciled (S2, G-SPLIT); other four not ingested | **Partially implemented** | ingest annotation files (checksummed) when evaluation scope widens |
| Integrity / provenance / test infrastructure | none upstream | 426 tests, 8 gates, digests, ledgers, claim-scope allowlist, label firewall | **Complete and faithful** (exceeds original) | maintain; no check may be weakened |
| Application layer (FastAPI/PostgreSQL/React) | not part of original | none | **Missing** (out of original scope) | B-track (§11) |
| **Our RN50/OpenCLIP pipeline ↔ original retrieval methodology?** | — | architecture **identical to the release** (RN50, CLIP-77, L2-normalized 1024-d, logit-scaled cosine, grayscale RGB-triplicate, 224 px) `[V: S3 assessment §A.1]`; **training state = base checkpoint (A0)**, not the fine-tuned ℛ_d | **Partially implemented** — faithful *encoder*, not yet the *retriever* | fine-tune (S9), then re-extract; both arms (A0 vs A1) reported side by side |

### 6.3 Audit conclusions

1. The **retrieval subsystem is real, tested, and materially ahead of the upstream release** in
   determinism, provenance, and metric rigor; nothing in it contradicts the original methodology.
2. The **generative half of MMed-RAG does not exist in our tree** — by design (hardware) and by
   sequencing (staged ladder S0–S11, currently at S4).
3. The single most important scientific caveat: **every embedding we hold today is A0 (base
   encoder)**. Any P1 number produced now measures pretrained alignment, not the MMed-RAG retriever
   — already pre-registered as such (`claim_scope="frozen_alignment"`, §5.4 of the S4 plan).

---

## 7. Multi-specialty integration strategy (radiology · ophthalmology · pathology)

**The original design is explicit and evidence-backed: do NOT merge all images into one index.**

- Paper A.6.9 (Table 18): a single general retriever trained on pooled modalities is *worse*
  (BiomedCLIP-FT 79.09, MedCLIP-FT 75.13, CLIP-MoE-FT 72.13 vs domain-specific 84.82 on IU-Xray)
  `[P]`. A.7 states the domain-ID model routes each input to its dedicated database with 99.83 %
  accuracy `[P]`.
- Released corpora confirm per-domain pooling *within* a specialty (radiology = MIMIC+IU;
  pathology = Quilt+PMC) `[V: image_root in training/retriever/*]`.

**Therefore:**

| Layer | Recommendation | Rationale |
|---|---|---|
| Indexes | **Separate index (or corpus store) per domain** | matches ℛ_d design; enables per-domain γ and per-domain metrics; avoids cross-modality false neighbours |
| Retriever weights | **One fine-tuned checkpoint per domain** (same RN50 init) | original design; 3 × 0.41 GB fits budget |
| Shared components | Share: encoder *initialization*, preprocessing, code, prompt templates, ℳ (one LLaVA-Med), metrics, γ-sweep machinery | the paper shares everything except ℛ_d and the router |
| Single pooled index | **Rejected** — contradicts Table 18 evidence | only re-open if reviewers request it as an *ablation*, labelled as such |
| Domain router | ℱ = BiomedCLIP image encoder + 3-class head; input = any of the three modalities; output → checkpoint + index shard | implements missing C1; training labels derivable from dataset provenance (we *know* which dataset every image comes from) — a defensible reconstruction of the undocumented "small dataset" `[R]` |
| Unknown-domain behavior | confidence threshold τ_d; below τ_d → explicit "domain uncertain" response ( surfaced to UI), never silent fallback | prevents cross-domain contamination (D25 principle) |
| Rollout order | ① ophthalmology (unblocked) → ② radiology-IU (public) → ③ radiology+MIMIC (credentialed) → ④ pathology-PMC (public) → ⑤ pathology+Quilt (gated) | open-data-first; each addition is one corpus + one index + router retrain/eval |

Routing accuracy must be reported per-domain (confusion matrix) — our first quantitative
reproduction target for the paper's 99.83 % claim.

---

## 8. Review-feature integration

**Provenance statement:** none of the ten features below can be traced to a project-review record
*inside this repository* — no such record exists in the tree `[V: grep of docs/]`. They are carried
forward verbatim from the mission brief. Provenance status for each: **"stated in brief; review
record not verifiable here — requires reviewer confirmation (D-8)."** Where a feature matches our
pre-existing extension ledger X1–X7 (`docs/MMED-RAG_FEASIBILITY_REPORT.md` §7), that mapping is
noted. None of the ten is invented beyond the brief.

| # | Feature | 1. Purpose | 2. In original system? | 3. How it integrates | 4. Backend/model changes | 5. Frontend changes | 6. Scientifically defensible? |
|---|---|---|---|---|---|---|---|
| F1 | **Explainable retrieval with similarity scores** | show *why* each report was retrieved and where truncation happened | **Partial** — paper computes CLIP scores and plots the score cliff (Fig. 2); no per-answer evidence ledger | attach to `/v1/retrieve` + generation responses: per-rank score, ratio-to-top-1, consecutive log-ratio, kept/dropped, γ/τ policy label; map = X1 evidence ledger | persist `retrieval_hits` (score, ratio, log_ratio, kept) — schema already drafted in feasibility §6.4 | Evidence Inspector panel (rank, score bars, truncation marker) | ✅ yes — pure measurement of the retrieval step; extends paper rather than contradicts |
| F2 | **Visual-region inspection** | show which image regions drive the answer | **Partial** — paper shows attention maps (Fig. 4) qualitatively only | attention rollout over 576 visual tokens (X1) or grad-CAM on RN50 for retrieval-side saliency; tied to a `generation_id` | attention-capture worker (eager/SDPA, not flash-attn); artifact store for maps (float16, aggregated) | overlay heatmap on image; patch grid | ⚠️ defensible as *visualization*; must not claim causal faithfulness without an ablation (pair with LOME) |
| F3 | **Confidence-aware responses** | know when the model is unsure; abstain | **No** — paper reports accuracy only (X2) | calibrated confidence = token logprob + self-consistency (N=3–5) + retrieval margin S₁−S_k + domain-ID confidence; conformal yes/no sets; abstention threshold τ | N× inference cost (subset-scaled); ECE/reliability computation | confidence badge, reliability diagram, abstain state | ✅ yes — pre-registered protocol required (AUROC/confidence conventions are undocumented upstream, so we define them) |
| F4 | **Interactive multi-question medical VQA** | sustained case discussion, not single QA | **No** — benchmark is single-turn yes/no (plus single-shot RG) | session objects in DB; each turn reuses or re-triggers retrieval (policy switchable: per-turn vs per-session); same ℳ | session/state tables; retrieval caching; token budget management for multi-turn context (1024 limit!) | chat workspace, per-turn evidence drawer | ✅ as an *application*; scientifically neutral — keep benchmark evaluation strictly single-turn to stay comparable |
| F5 | **Retrieval comparison dashboard** | compare policies/baselines side by side | **No** — paper has fixed tables (X5) | run registry + ablation matrix (no_rag / fixed-k / paper-γ / released-τ / +domain-router / +DPO) with paired bootstrap; consumes existing `RetrievalLedger`/`eval_runs` schema | read-only query API over run records | comparison table + charts with CIs, cost columns | ✅ yes — this is the reproducibility engine; strongest defensible extension with X4/X5 |
| F6 | **Hallucination evaluation** | measure CR/OR and contradiction rates with rigor | **Partial** — paper defines CR 55.08→28.19 % and OR 43.31→8.38 % (Fig. 3, Table 14) as single aggregates; no code | reconstruct CR/OR probes per A.8–A.10 (labelled as interpretation), add bootstrap CIs, per-domain strata, NLI contradiction check vs reference report (X3) | probe runner + NLI model (small cross-encoder, CPU-feasible) | per-sample CR/OR drill-down, strata charts | ✅ yes if protocols are pre-registered and the reconstruction is labelled (paper lacks code → our operationalization is a contribution, not a replication) |
| F7 | **Medical report interpretation** | explain/structure a generated or retrieved report for the user | **No** — the system *generates* reports; it does not interpret them. Closest relative is the rationale-guided variant (A.6.12), which is different | post-hoc structured summary (findings/impairs/impression) via ℳ prompting or rule-based sectioning of retrieved reports; clearly separate from diagnosis | one extra generation path; template store | report viewer with sections + source citations | ⚠️ defensible as UX; must be labelled decision-support-only, never diagnostic (licence + ethics constraint) |
| F8 | **User feedback collection** | capture clinician/student ratings for later analysis | **No** | feedback table keyed to `generation_id` + provenance block; export for analysis; **no online learning** in scope | DB table + API; no model changes | rating controls, free text | ✅ as research instrument; requires ethics/consent review before real users (D-9) |
| F9 | **Performance monitoring** | latency/VRAM/drift visibility on a 4 GB box | **No** (X6) | per-stage p50/p95, tok/s, VRAM/RSS, precision-fallback alerts, retrieval-drift PSI on score distributions | Prometheus + structured logs; capability probe at startup | ops dashboard | ✅ yes — on this hardware, performance *is* a correctness concern (silent CPU fallback changes results) |
| F10 | **Domain-wise evaluation** | report metrics per specialty, not pooled | **Partial** — paper reports per-dataset tables (Tables 1/2) and per-domain averages (Table 3), but no harness | our evaluation driver already partitions by domain/dataset; add subgroup gaps (race/gender/ethnicity where present — K07) and Holm-corrected families | none beyond run records | per-domain scorecards | ✅ yes — required for any claim of "versatility" across radiology/ophthalmology/pathology |

**Ordering `[R]`:** F1/F5/F10 first (they ride on existing retrieval records, zero model risk),
then F3/F6 (need inference), then F2/F4/F7 (need full ℳ interaction), F8/F9 alongside the
application build.

---

## 9. Hardware feasibility (i5-12450H · RTX 2050 4 GB · 16 GB RAM · Windows 11 · torch 2.1.2+cu118 in `.venv-s3`)

Classification key: 🟢 runs locally without difficulty · 🟡 local with reduced batch/precision ·
🟠 CPU-feasible but slow · 🔴 requires substantial optimisation · ⛅ requires rented GPU/cloud ·
⛔ not reproducible with current resources.

| Operation | Class | Evidence & realistic estimates |
|---|---|---|
| Stdlib test gates, annotation audits, digests, P1/P2 *preparation* | 🟢 | 426 tests ≈ 8 s total `[V: gate run]` |
| Exact retrieval ranking P1 (7,000×7,000) / P2 (2,000×7,000) | 🟠 | measured 0.3457 s/query (vCPU) → ≈40 min / ≈11.5 min chunked `[V/D: S4 plan §565–569]` |
| FairVLMed image/text embedding extraction (RN50, 10k imgs + 7k texts) | 🟡 | **already done** on operator machine (batch 64, FP32, digests) `[V]`; re-run after fine-tune ≈ tens of minutes GPU `[A]` |
| Retriever fine-tuning (RN50, ≤7k pairs/domain, 360 epochs) | 🟡 | batch 128 AMP + fallback 96/64 with lr scaling (D05/D20); ~102 M params → AdamW states ≈0.8 GB + activations ⇒ fits 4 GB `[D, unverified]`; plan budget **6 runs ≈18–48 h GPU total** (decision record §8) — long but local `[A]` |
| Domain-ID fine-tune (BiomedCLIP, 3-class) | 🟡 | ≈196 M params, batch 32 fp16 ≈2–3 GB `[D]`; small dataset → hours |
| FAISS / index build, γ sweeps, metrics, statistics | 🟢 | pure CPU, seconds–minutes |
| LLaVA-Med-1.5 **download** | 🟡 | 15.1 GB + ~30 GB transient HF cache; check disk first `[V-feasibility]` |
| LLaVA-Med-1.5 inference on GPU | ⛅/⛔ | NF4 estimate 4.7–5.7 GB > 4 GB even before headroom `[D: feasibility §3.3]`; empirically test once (5 min), plan for failure |
| LLaVA-Med-1.5 inference on CPU 4-bit | 🟠 | ≈4.5 GB RAM fits in 16 GB; est. ~2–5 tok/s `[A]` → a 300–600-item subset is days, full test sets are weeks → subsets only, or one rented GPU for the final pass |
| RAG-PT / DPO LoRA r=128 (2-stage) | ⛅ | paper: 4×A6000 48 GB, ZeRO-3; QLoRA estimate ≥16 GB `[D]` → **requires rented GPU** (~24–48 GB, 3–5 h `[A]`) — **decision D-1** |
| Full Tables 1–3 evaluation (5 datasets × variants × 7B) | ⛅ | needs both the DPO model and credentialed/gated corpora → cloud pass after local subset validation |
| RULE / MedDr / FactMM-RAG baselines; other Med-LVLMs | ⛅/⛔ | multi-GPU programme; out of scope `[R]` (feasibility F17) |
| GPT-4 QA regeneration | ⛅ (paid API, prohibited) | not needed — released QA sets suffice (F23) |
| Storage | 🟡 | ≈95–120 GB datasets+artifacts + 15 GB transient models `[D: feasibility §8.7]`; verify D: free space |
| RAM pressure (16 GB) with 8-bit CPU LLM | 🔴 | 8.5 GB weights marginal alongside OS → prefer 4-bit CPU or GPU |

**Hard rule (existing discipline, preserved):** no number produced on the sandbox may be presented
as an RTX 2050 measurement; every estimate above is `[D]/[A]` until measured on the target box.

---

## 10. Reproduction gap analysis

### 10.1 Gap register (capability → gap type → what closes it)

| # | Capability | Gap type | Closes when |
|---|---|---|---|
| G-1 | Trained per-domain retrievers (ℛ_d) | **code-execution + local GPU time** | S9 fine-tune runs green on target box (A2) |
| G-2 | P1 preparation completion & P1/P2 ranking | **authorization** (operator run; digests exist) | P1 prep finishes; ranking authorized (A1) |
| G-3 | Domain identification ℱ | **code (never existed upstream)** | C1 module built + trained + routed (A3) |
| G-4 | Adaptive-γ on real scores | **depends on G-1/G-2** | A4 (execution, not code) |
| G-5 | ℳ inference (no-RAG / RAG rows) | **compute** (4 GB wall) + 15.1 GB download | CPU-4bit subset harness (A5) or rented GPU |
| G-6 | RAG-PT training | **compute** (⛔ local) | decision D-1 → rented GPU (A6) |
| G-7 | Text metrics + AUROC protocol | **code + protocol definition** | metric engines + pre-registration (A5/A7) |
| G-8 | Radiology corpus (MIMIC) | **data access** (credentialed) | PhysioNet credentialing (A0 long pole) |
| G-9 | Pathology corpus (Quilt-1M) | **data access** (gated) | terms granted; PMC-OA-only fallback documented |
| G-10 | CR/OR probes, attention maps | **reconstruction** (no upstream code) | M10 probe implementation, labelled interpretation |
| G-11 | Absolute parity with Tables 1–3 | **unattainable** (no reference weights, metric ambiguity, D6/D7 data discrepancies) | *never* — replaced by relative ablation parity + CIs |
| G-12 | Application layer (backend/DB/UI) | **greenfield engineering** | B-track |
| G-13 | Image-row ↔ record historical correspondence | **cannot verify** (extraction log lacks payload digest at source) | accepted limitation, already recorded; adapter verifies everything that *can* be verified |

### 10.2 What can be claimed after each stage (fidelity ladder)

| Stage | Defensible claim |
|---|---|
| T0 (now → A1/A4) | "Faithful reference implementation of the MMed-RAG retrieval methodology + evaluation discipline; frozen-encoder alignment diagnostics on FairVLMed; paper-vs-code discrepancy ledger (D1–D10) quantified." |
| T1 (→ A2/A3/A5) | "Retrained domain-specific retrievers and domain router reproduce the *direction* of the paper's DR/RCS gains (Table 4 rows) on stratified subsets with CIs." |
| T2 (→ A6/A7, needs D-1) | "Full RAG-PT reproduction on rented compute; relative ablation parity with Table 4/5; CR/OR probes move in the paper's direction." — the closest attainable to the original system |
| Never | absolute Table 1–3 score parity, or reproduction of the authors' exact trained weights |

---

## 11. Revised implementation roadmap (dependency-aware)

Legend: **P** prerequisites · **D** deliverables · **Dep** dependencies · **HW** hardware ·
**V** validation criteria · **∥?** parallelizable?

### A. Faithful reproduction

| ID | Milestone | P | D | Dep | HW | V | ∥? |
|---|---|---|---|---|---|---|---|
| **A0** | Access & acquisition: MIMIC credentialing (CITI+DUA), Quilt-1M terms, PMC-OA 28.8 GB download, LLaVA-Med-1.5 download, disk audit | nothing | access attestations recorded; datasets manifested (sha256) | — | network + disk (≥120 GB) | `datasets` manifest rows + attestation rows exist | ✅ start **now** (longest pole) |
| **A1** | Complete P1 preparation; execute authorized P1/P2 rankings with the *base* encoder (A0 arm) | embeddings + text payload (exist), P1 prep adapter (exists) | P1/P2 run records in `RetrievalLedger`, claim_scope `frozen_alignment`/`knn_confirmatory`, report with digests | G-2 authorization | 🟢 CPU (40 + 11.5 min) | gates green; digests match §8.2; report refuses diagnostics among endpoints | ✅ |
| **A2** | Retriever fine-tuning ladder (ophthalmology first; 5 folds + refit per X1/D11, or lean single-run per Y1 — **scope decision D-3**) | S3 env on target box (`.venv-s3`), FairVLMed JPEG cache (D22 Δcos audit) | per-fold checkpoints + training journals (D06), refit model | A0 (data ✅ already), D-5 env check | 🟡 local GPU, batch 128→64, 18–48 h `[A]` | P1 R@1(A1) > R@1(A0) with fold dispersion; negative-result protocol D26/D27 honored | ✅ after A1 |
| **A3** | Domain identification module (BiomedCLIP + 3-class head + router) | A0 labels from dataset provenance | `ℱ` checkpoint + confusion matrix + router wiring | — | 🟡 local GPU (hours) | accuracy reported vs paper's 99.83 %; per-domain routing test | ✅ ∥ A1/A2 |
| **A4** | Per-domain indexes + adaptive-k evaluation on *fine-tuned* embeddings; γ sweep frozen | A2 checkpoints, A1 pipeline | index artifacts + γ freeze digest + arm comparison report (A/B1/B2/C/D) | A2, A1 | 🟢 CPU + light GPU re-embedding | G-ADAPT/G-METRICS green; γ selected on CV only (D12), test unlock gated (K02) | after A2 |
| **A5** | Inference harness: prompt assembly (recovered templates), no-RAG / fixed-k / adaptive-k variants | LLaVA-Med download (A0) | generation script + cached predictions + Acc/F1/AUROC engines with **pre-registered protocol** | A0, A4 (for adaptive row) | 🟠 CPU-4bit on 300–600-item stratified subsets; ⛅ optional rented GPU for full sets | Table-4-direction check on subset; protocol sensitivity table (2–3 AUROC variants) | ✅ ∥ A2/A3 (starts with no-RAG row) |
| **A6** | RAG-PT preference fine-tuning (DPO, LoRA r=128) on released pairs | **D-1 approval** + rented GPU; A5 harness for evaluation | DPO/LoRA adapter artifact + training logs | A5 (eval), A6 approval | ⛅ rented 24–48 GB, ~3–5 h per run `[A]` | preference loss decreases; CR/OR probes improve; VQA subset gains vs A5 | after A5; gated on D-1 |
| **A7** | Original evaluation suite: 5 test sets × VQA/RG, six metrics, CR/OR, ablation tables with CIs | A0 data (MIMIC/Quilt for full scope), A6 (for RAG-PT rows) | reconstructed Tables 1/2/4-style outputs + discrepancy ledger | A5, A6, A0 | ⛅ for ℳ rows; 🟢 for retrieval metrics | every number carries provenance block; limitations section lists D1–D10, G-11 | after A5/A6 |

### B. Application development (parallel track; no dependency on A6)

| ID | Milestone | P | D | Dep | HW | V | ∥? |
|---|---|---|---|---|---|---|---|
| **B1** | FastAPI skeleton + provenance-signed response model (feasibility §6.3) | none | `/healthz`, `/v1/capabilities`, OpenAPI | — | 🟢 | contract tests | ✅ ∥ everything |
| **B2** | PostgreSQL schema (§6.4) + artifact store (content-addressed) | B1 | migrations, registry/datasets/runs tables | — | 🟢 | schema tests; digests stored | ✅ |
| **B3** | Retrieval endpoints wired to m1/S4 bundle + per-domain indexes (first-class `/v1/retrieve`, no LLM) | A1/A4 artifacts | query→evidence[] with scores, policy labels, k_selected | A1, B1, B2 | 🟢 | end-to-end retrieval test on live FairVLMed | ✅ after A1 |
| **B4** | Frontend: case workspace + evidence inspector (F1) | B1–B3 | React SPA, SSE-ready | B3 | 🟢 | demo query shows ranked evidence with scores | ✅ |
| **B5** | Inference endpoints + streaming (uses A5 harness as worker) | A5 | `/v1/query`, `/v1/answer/{id}/explain` stub | A5, B1 | 🟠/⛅ | one image end-to-end answer with provenance block | after A5 |
| **B6** | Retrieval history + visualization (γ-sweep simulator, embedding explorer — F4/X4) | A4, B2 | dashboards reading run records | A4 | 🟢 | replay any frozen run from DB alone | after A4 |

### C. Additional research features (from §8)

| ID | Feature(s) | P | D | Dep | HW | V | ∥? |
|---|---|---|---|---|---|---|---|
| **C1** | F1 explainability + F10 domain-wise scorecards | B3 | evidence ledger API + per-domain reports | B3 | 🟢 | every answer cites ranks/scores/keep-drop | ✅ after B3 |
| **C2** | F3 confidence + F6 hallucination probes (CR/OR reconstruction) | A5 | confidence fields; probe runner + CIs; NLI check | A5 | 🟠 CPU NLI cheap | pre-registered protocols; strata tables | ∥ after A5 |
| **C3** | F5 comparison dashboard (ablation matrix + paired bootstrap) | A4/A5 runs exist | compare API + UI | B2, A4/A5 | 🟢 | two runs → paired Δ with CI | after first two runs |
| **C4** | F2 region inspection + F4 multi-turn VQA + F7 report interpretation | B5, A6 (for quality) | attention capture; session model; report sections | B5 | 🟠 | tied to generation_id; faithfulness caveats stated | later |
| **C5** | F8 feedback + F9 monitoring | B1/B5 | feedback tables; Prometheus/Grafana | B1 | 🟢 | live metrics; exportable feedback | ✅ ∥ |

**Preserve vs modify**

- **Preserve unchanged:** all 426 tests/gates; `m1/` core; S1–S4 pipeline and every frozen digest
  (`F0BC7F10…`, `3c35fde8…`, `84be486b…`); decision record D01–D31; provenance discipline; the
  P1/P2 pre-registration; label firewall; Windows migration notes.
- **Extend (add, never weaken):** torch execution layer (S3→S9), fine-tune + re-extraction loops,
  C1 domain-ID module, inference harness, text-metric engines, application stack.
- **Do not reuse:** upstream W&B key (D10), upstream absolute paths (path-remap layer), and the
  assumption that base-encoder P1 numbers describe the trained retriever (R17).

---

## 12. Risks, unknowns and decisions requiring approval

### 12.1 Decisions we need from you (nothing below is decided here)

| ID | Decision | Options | Recommendation |
|---|---|---|---|
| **D-1** | **Rent GPU for RAG-PT + final eval?** (~24–48 GB, 3–5 h, est. $10–40 `[A]`) | rent → T2 fidelity; don't → T1 ceiling (retrieval-faithful, RAG-PT documented infeasible) | rent once after T1 validates the harness |
| **D-2** | Domain priority for the demo | ophthalmology-only vs wait for MIMIC/Quilt | ophthalmology-first; apply for MIMIC in parallel (A0) |
| **D-3** | Retriever training scope | lean: 1 run/domain (Y1 precedent) vs full 5-fold + refit (X1/D04) | lean first (fold-0 gate, D27 contingency), full CV only if reviewers require |
| **D-4** | Text-tower fidelity | release-faithful CLIP-77 (primary) vs paper-stated BioClinicalBERT arm | release-faithful primary; paper arm only as labelled ablation |
| **D-5** | Evaluation basis | 4-bit CPU subsets as headline, or reserve exactness for one rented-GPU fp16 pass | 4-bit for iteration; one fp16 pass for the final table |
| **D-6** | Default k-policy in the product | paper-γ (fidelity) vs released-τ (code parity) vs both exposed | both exposed; default paper-γ with the divergence displayed (F1) |
| **D-7** | AUROC protocol | token-prob vs verbalized vs string-match | pre-register token-prob primary, report all three (sensitivity) |
| **D-8** | **Review-feature provenance** | confirm the ten features of §8 are the review's list (no record exists in-repo) | reviewers to confirm or amend the list |
| **D-9** | User feedback (F8) with real users | ethics/consent review needed before any external user | internal-only until reviewed |
| **D-10** | Quilt-1M / PMC-OA scope | full pathology (28.8 GB + gated 36 GB) vs PMC-OA-only fallback | submit Quilt request now; PMC-only fallback pre-documented (R3) |

### 12.2 Principal risks (top of existing register R1–R14)

| Risk | P×I | Mitigation (already designed) |
|---|---|---|
| No reference checkpoints → absolute numbers unreachable | certain × high | claim ladder (§10.2); relative parity + CIs only |
| 4-bit CPU too slow to finish evaluations | high × high | stratified subsets + power analysis; cache predictions; D-1 |
| Retriever fine-tune fails to converge (issue #37 users report near-zero recall) | med × high | reproduce script recipe first; watch Recall@1; 77-token truncation (D1) as prime suspect; D26/D27 negative-result protocol |
| Metric definitions diverge from authors' (AUROC) | high × high | D-7 pre-registration + sensitivity table |
| Licence violations (MIMIC redistribution; FairVLMed ND) | med × legal | gated artifact store; aggregates only in public; attestations |
| Dependency drift (torch 2.1.2/transformers 4.33 vs modern bnb; flash-attn) | high × med | two isolated envs; SDPA not flash-attn; no mid-project upgrades |
| D6/D7 data discrepancies poison training-set assumptions | med × med | count-diff CI against Tables 6–8 (already catching them) |
| Scope creep into "generic medical RAG chatbot" | med × high | every feature must map to §6.2 or §8; reviewer gate on new endpoints |

### 12.3 Unavailable information (accepted unknowns)

Upstream: γ value, main-result k, domain-ID dataset/protocol, inference prompt (reconstructed),
AUROC extraction method, "2-stage" mechanics, seeds, all trained weights, all eval code
(issue #24 refusal), the authors' unpublished FairVLMed JPEG conversion (D-IMG), historical
proof of image-embedding row↔record correspondence (recorded limitation, adapter verifies what
is verifiable), full IU-Xray corpus size `[U: not re-verified here]`.

---

## 13. Final answer — the most faithful version we can realistically reproduce, extend and demonstrate

**Target: "MMed-RAG-Retrieval-Full + Ophthalmology-First Vertical Slice, RAG-PT on rented compute if
approved."** Concretely, the most faithful system that our hardware, artifacts, datasets and academic
constraints can support is:

1. **Faithful reproduction of the complete retrieval subsystem (this is the core claim).**
   - Domain-aware retrieval architecture exactly as released: OpenCLIP RN50 two-tower retrievers,
     **fine-tuned per domain with InfoNCE** (the missing S9 step — trainable locally on the RTX 2050
     at reduced batch), plus a **BiomedCLIP domain router** (the paper's missing C1, reconstructible
     because dataset provenance gives free domain labels).
   - **Both adaptive context-selection rules** — the paper's `log(S_i/S_{i+1}) > γ` and the
     released ratio-to-top-1 — implemented, γ-swept on CV, frozen, and reported side by side. This
     is *more* faithful to the paper than the authors' own code, and the divergence is a
     defensible small finding.
   - Exact, provenance-signed evaluation (R@1/5/10, MRR, kNN-AUROC, bootstrap CIs) with the
     pre-registered protocols our decision record already fixes — running first on FairVLMed
     (acquired, audited, embedded) and extending to radiology/pathology as MIMIC/Quilt access
     permits. **Per-domain indexes, never one pooled vector store** (Table 18 evidence).

2. **An end-to-end demonstration on the ophthalmology domain** — input fundus image → domain
   router → fine-tuned retriever → adaptive-k evidence → LLaVA-Med-1.5 answering with the
   recovered training prompts — under **no-RAG / fixed-k / adaptive-k** variants on a stratified
   300–600-item subset using **4-bit CPU inference** (the only local option; GPU inference of the
   7B backbone does not fit 4 GB). This reproduces the *direction and mechanism* of Table 4's
   +DR/+RCS rows, with confidence intervals, not their absolute values.

3. **RAG-PT (the paper's signature contribution) only as a separately-approved rented-GPU run**
   (~24–48 GB, 3–5 h) using the released preference pairs. Without that approval, the faithful
   boundary is T1: we reproduce the system's *retrieval and alignment-selection* methodology in
   full, demonstrate it live across radiology/ophthalmology/pathology *indexes* as data allows, and
   document RAG-PT as **compute-blocked, code-reproduced, data-ready** — which is still a
   technically defensible reproduction, not merely an application inspired by the name.

4. **Explicitly out of the faithful envelope:** absolute parity with Tables 1–3 (no reference
   weights exist — G-11), reproducing the authors' BioClinicalBERT retriever as primary (D1/D-4),
   regenerating QA sets with GPT-4 (prohibited, unnecessary), the full baseline matrix (F17), and
   any claim of clinical use (FairVLMed licence + ethics).

5. **The ten review features (§8) sit on top of this as the extension layer** — they do not alter
   the reproduction claim; F1/F5/F10 arrive first because the retrieval records already support
   them, and every feature's provenance is marked pending reviewer confirmation (D-8).

In one sentence: **we can faithfully rebuild the retrieval heart of MMed-RAG — domain-aware,
adaptive, per-domain, fully instrumented — demonstrate it end-to-end on the ophthalmology domain
with the real Med-LVLM on CPU-quantized subsets, and complete the loop with the original RAG-PT
fine-tuning only by renting one GPU session; everything beyond that would be an approximation we
must label as such, not a reproduction.**

---

*Sources consulted: arXiv:2410.13085v2 (full HTML, §§1–7 + Appendices A.1–A.10, B); upstream
`richard-peng-xia/MMed-RAG` @ `45ceed33` (scripts, vendored open_clip/dpo code, all 22 released
annotation files loaded and counted, issues #21/#24/#34/#37/#41/#46/#48 via GitHub API); our
branch `arena/8160ba4f-mmed-rag` @ `6124b04` (18 docs, 105 files, 426-test gate run performed
read-only in a scratch extraction); HuggingFace/PhysioNet/Zenodo metadata as recorded in
`docs/MMED-RAG_FEASIBILITY_REPORT.md` references. No repository content was modified other than
this file; no datasets, checkpoints or weights were downloaded; no training, ranking or label
access occurred.*
