# S3 — Vision encoder feasibility assessment

**Status:** assessment only. No packages installed, no checkpoint downloaded, no dataset touched, no GPU
workload run, no source modified, nothing committed. Every number below is either **quoted from a
source** or **derived arithmetic**; none is a measurement on the target machine. Labels: `[V]`
verified from source here · `[P]` published · `[E]` estimate/derivation · `[U]` unresolved.

**Target machine (as stated):** Windows 11, Python 3.10.0, i5-12450H, RTX 2050 4 GB, 16 GB RAM
(~3.89 GB free), ~133 GB free on D:. NumPy + Pillow present. No torch/torchvision/transformers/timm/
FAISS/safetensors.

**Data (already verified in S1):** 10,000 grayscale fundus images, 664×512, uint8, 7,000/1,000/2,000.

---

## 0. Recommendation in one paragraph

Reproduce with the **upstream encoder exactly**: OpenCLIP **ResNet-50** initialised from
`hf-hub:thaottn/OpenCLIP-resnet50-CC12M`, 224×224 RGB (grayscale triplicated), L2-normalised
1024-d features, fine-tuned per domain. It is the only choice that is *the released implementation*
rather than an interpretation of it, it is the smallest of the four, and it is the only one whose
text tower gives us the paired text embeddings the retriever needs. Use **DINOv2 ViT-S/14** (frozen,
22 M, 384-d) as the lightweight non-medical control — explicitly *not* a drop-in retriever, because
it has no text tower. Use **RETFound** as the optional domain-specific comparison, frozen, on a
subset, accepting CC BY-NC 4.0 and gated weights. Use **BiomedCLIP** for the paper's C1 domain-ID
module (absent from the release) and as a second frozen control, not as the retriever. Begin with
one image, then a batch of 8, then 256, measuring VRAM at each step before touching 10,000.

---

# Part A — Upstream requirements (pinned `45ceed33eef4c443e5af3313da391f5edf6c16db`)

Repository: `richard-peng-xia/MMed-RAG` (confirmed in `vendor/PIN`). Inspected via the GitHub API at
that exact commit.

## A.1 What the released code actually instantiates

| Property | Value in the release | Source |
|---|---|---|
| Image encoder | **ResNet-50** (`layers [3,4,6,3]`, `width 64`, attention pooling), OpenCLIP `RN50` config | `train/open_clip/src/open_clip/model_configs/RN50.json` `[V]` |
| Initialisation checkpoint | `hf-hub:thaottn/OpenCLIP-resnet50-CC12M` | `scripts/finetune_clip.sh`, `scripts/retrieve_clip_VQA.sh` `[V]` |
| Fine-tuned checkpoint | **none released** — per-domain checkpoints are user-produced (`--checkpoint_path`) | `retrieve_clip_VQA.sh`; feasibility report §3 (issues #46, #48 open) `[V]` |
| Embedding dim | **1024** (`embed_dim: 1024`), attention-pooled, post-projection | `RN50.json` `[V]` |
| Input resolution | **224 × 224** (`vision_cfg.image_size: 224`) | `RN50.json` `[V]` |
| Preprocessing | `open_clip.create_model_and_transforms(model_name, pretrained=...)` → the checkpoint's registered transform | `retrieve_clip_VQA.py::main` `[V]` |
| Grayscale handling | `Image.open(path).convert("RGB")` — a single-channel image is triplicated, not averaged | `training/data.py::HarvardDataset.__getitem__` `[V]` |
| Feature normalisation | **L2-normalised**: `forward()` calls `encode_image(image, normalize=True)` / `encode_text(..., True)` | `open_clip/model.py:302–303` `[V]` |
| Similarity | `logit_scale * image_features @ text_features.t()` — cosine × learned temperature | `retrieve_clip_VQA.py::get_logits` `[V]` |
| Extraction layer | pooled output of `model(image, text)` — i.e. the 1024-d projected embedding, **not** a pre-projection 2048-d feature map | `retrieve_clip_VQA.py` `[V]` |
| Training recipe | batch 512, lr 1e-4, 360 epochs, AMP, 2 GPUs, contrastive InfoNCE | `finetune_clip.sh` `[V]` |
| Text tower (retriever) | vanilla OpenAI-CLIP transformer, `context_length 77`, vocab 49 408 — **not** the paper's BioClinicalBERT | `RN50.json` + feasibility report C2 `[V]` |
| Second encoder (generative backbone) | `openai/clip-vit-large-patch14-336` as LLaVA's vision tower — belongs to S6/S7, not to retrieval | upstream `README.md:87` `[V]` |
| Domain-ID encoder (paper C1) | BiomedCLIP — **no code in the release** | repo tree has no domain-classifier module `[V]` |

Two consequences that constrain S3:

1. **The retriever is image→text.** Cross-modal retrieval needs a *paired* image and text tower. Any
   encoder without a matching text encoder (DINOv2, RETFound) cannot produce the query/document
   embeddings the MMed-RAG retriever compares. They are image-feature extractors, not retrievers.
2. **The encoder never sees the NPZ arrays.** Upstream consumes `slo_fundus_XXXXX.jpg`, a JPEG the
   authors produced themselves and did not publish (our `M1_RETRIEVAL_SPEC.md` D-IMG). Our pipeline
   must convert NPZ → image, and that conversion is an uncontrolled deviation: unknown JPEG quality,
   unknown chroma treatment. It is quantifiable (PSNR, Δcos between NPZ-direct and JPEG-round-tripped
   embeddings) and must be reported, not assumed away.

## A.2 Paper methodology vs released implementation

| Aspect | Paper (as verified in `docs/MMED-RAG_FEASIBILITY_REPORT.md` §3) | Release | Status |
|---|---|---|---|
| Retriever shape | CLIP-style two-tower, per domain, InfoNCE | OpenCLIP RN50 two-tower | consistent |
| Retriever vision backbone | not pinned in the paper text we verified | ResNet-50 / CC12M | **paper silent → release decides** `[U]` |
| Retriever text backbone | **BioClinicalBERT** | vanilla CLIP transformer (77 tokens) | **divergent** `[V]` |
| Domain identification | fine-tuned **BiomedCLIP** (§3.1) | absent | **absent** `[V]` |
| Adaptive context selection | consecutive log-ratio (Eq. in §3.2) | ratio-to-top-1 (`--clip_threshold 1.5`) | **divergent** `[V]` |
| Fine-tuned weights | — | none published | **must retrain** `[V]` |

So "faithful reproduction" has two defensible readings, and S3 must state which it uses:
**(i) reproduce the release** (RN50 + vanilla text tower) or **(ii) reproduce the paper**
(BiomedCLIP domain-ID + BioClinicalBERT text tower). This assessment recommends (i) for the
retriever, because it is the only one we can validate against published artefacts, and (ii) only for
C1, which the release does not implement anyway. Both must be recorded in the decision record.

## A.3 Can the encoder be reused without architectural changes?

**Yes.** `open_clip.create_model_and_transforms("hf-hub:thaottn/OpenCLIP-resnet50-CC12M")` yields the
exact architecture the release trained; nothing needs editing to load it, and `state_dict`s interchange
with the upstream `--checkpoint_path` format. The three things that must be reproduced *around* it are
not architectural: the RGB triplication of a grayscale image, the 224×224 resize/crop, and L2
normalisation before cosine. Our G-MODEL gate already pins `embed_dim=1024`, ctx 77 — matching this
encoder exactly.

---

# Part B — Candidate comparison

| | **Upstream RN50** | **RETFound** | **DINOv2 ViT-S/14** | **BiomedCLIP** |
|---|---|---|---|---|
| Architecture | ResNet-50 + attention pool, CLIP two-tower | ViT-L/16 MAE (24 blocks, 1024-d, 16 heads) | ViT-S/14 (12 blocks, 384-d, 6 heads) | ViT-B/16 + PubMedBERT text tower |
| Parameters | ≈38 M vision · ≈102 M with text `[P]` | ≈300 M `[P]` | ≈22 M `[P]` | ≈196 M (86 M vision + 110 M text) `[P]` |
| Checkpoint | `thaottn/OpenCLIP-resnet50-CC12M` (HF) | `YukunZhou/RETFound_mae_natureCFP` (HF, **gated: account + form**) `[V]` | `dinov2_vits14` (torch.hub / HF) | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` |
| Download size | unknown from here — **HF unreachable** `[U]`; ballpark 150–420 MB `[E]` | unknown `[U]`; ballpark ≈1.2 GB FP32 `[E]` | ≈90 MB `[E]` | 789 MB (recorded in our feasibility report) `[V]` |
| Licence | checkpoint card not readable here `[U]`; vendored OpenCLIP is MIT `[V]` | **CC BY-NC 4.0** — non-commercial `[V]` | **Apache 2.0** `[V]` | reported MIT `[U]` (HF card unreachable) |
| Preprocessing | resize 224 bicubic → centre-crop 224 → ToTensor → CLIP mean/std from the checkpoint's `preprocessor_config.json` (OpenCLIP fallback: 0.48145466/0.4578275/0.40821073, 0.26862954/0.26130258/0.27577711) | resize 256 → centre-crop 224 → ImageNet mean/std (0.485/0.456/0.406, 0.229/0.224/0.225) `[V]` | resize 256 → centre-crop 224 → ImageNet mean/std `[V]` | resize 224 bicubic → centre-crop 224 → CLIP mean/std `[P]` |
| Grayscale fundus | `convert("RGB")` triplication — native path `[V]` | expects RGB; triplication standard | expects RGB; triplication standard | expects RGB; triplication standard |
| Feature dim | **1024** (pooled, projected) | 1024 (CLS token) | **384** (CLS) | **512** (pooled) |
| Extraction layer | `model(image, text)[0]`, L2-normalised | `model.forward_features(x)[:,0]` (CLS) or mean-patch | `forward_features(x)["x_norm_clstoken"]` | `encode_image(x)` |
| Text tower | **yes** (77 tokens) — retrieval-ready | no | no | yes (256 tokens) |
| Frozen inference | yes | yes | yes | yes |
| Fine-tuning on 4 GB | **yes** — full fine-tune with AMP + accumulation | not full (≈4.8 GB states); LoRA/linear probe only `[E]` | yes, trivially | yes (≈3.1 GB states) `[E]` |
| Role in a faithful reproduction | **the retriever** | domain-specific control | lightweight control | paper's C1 + second control |

### Per-candidate notes

**Upstream RN50.** The only candidate that is the release. Smallest weights, native grayscale path,
and the only one with the text tower the retriever compares against. Its weakness is the one the
paper already documents: a CLIP text transformer, not BioClinicalBERT, and 77 tokens truncate the
tail of ophthalmology reports (our spec measured p99 = 71 words).

**RETFound.** Strongest domain match (1.6 M retinal images, MAE self-supervised) and the natural
"does ophthalmology pretraining matter?" control. Three frictions: gated weights requiring an HF
account and a form (`[V]`), **CC BY-NC 4.0** (non-commercial only — acceptable for research, must be
recorded), and 300 M parameters that make full fine-tuning impossible on 4 GB. No text tower, so it
cannot substitute for the retriever — it can only be evaluated with a linear probe / frozen k-NN
(which is exactly how RETFound is meant to be used) or as an image-side embedding for a
cross-encoder-style reranker.

**DINOv2 ViT-S/14.** Apache 2.0, 22 M, and the cheapest possible sanity check that our embedding and
index machinery works on realistic features. 384-d means it does **not** satisfy G-MODEL/G-EMBED's
`embed_dim=1024` assertion: using it requires a decision-record amendment and a separate index
configuration. It is a control, not a candidate retriever.

**BiomedCLIP.** The paper's choice for domain identification, and the only candidate whose text tower
is medical. It is *not* what the release uses for retrieval. Two roles: implement C1 as the paper
describes (the release does not), and use its frozen embeddings as the "medical CLIP" control against
RN50/CC12M. 512-d, ≈196 M, fits comfortably for inference.

---

# Part C — Hardware feasibility on RTX 2050 4 GB

**Nothing here was measured.** No GPU workload was started. Every figure is arithmetic from parameter
counts, or a stated rule of thumb, labelled `[E]`. The measurement protocol that replaces them is in
§D.5.

## C.1 Budget

On Windows the usable VRAM is not 4.0 GB: the CUDA context and cuDNN/cuBLAS workspaces cost roughly
**0.4–0.6 GB**, and WDDM allows the desktop compositor to hold some as well. **Planning budget:
≈3.2–3.5 GB `[E]`.** Anything that "fits at 3.9 GB" does not fit.

## C.2 Weights (exact arithmetic: bytes = params × precision)

| Model | FP32 | FP16 |
|---|---|---|
| RN50 vision only (38 M) | 0.15 GB | 0.08 GB |
| RN50 whole CLIP as loaded (102 M) | 0.41 GB | 0.20 GB |
| BiomedCLIP (196 M) | 0.78 GB | 0.39 GB |
| RETFound ViT-L (300 M) | 1.20 GB | 0.60 GB |
| DINOv2 ViT-S (22 M) | 0.09 GB | 0.04 GB |

## C.3 Activations (rule of thumb `[E]`, stated so it can be falsified)

- ViT: per sample ≈ tokens × width × 4 B × ~10 retained layers, plus a transient attention matrix
  (heads × tokens² × 4 B). At 224 with patch 14 or 16: 197–257 tokens.
  - ViT-S: ≈3–5 MB/sample FP32 · ViT-B: ≈6–10 MB · ViT-L: ≈8–12 MB.
- ResNet-50 at 224: sum of the four stage activations ≈ 6 M floats ≈ 24 MB/sample FP32.
- Text tower at 77 tokens: negligible below batch 32.
- Inference needs no stored activations (no autograd); training stores ~2–3× the inference figure.

## C.4 Peak VRAM estimates (FP16 weights + FP16 compute, 0.5 GB context)

| Model | B=1 | B=2 | B=4 | B=8 | verdict at B=8 |
|---|---|---|---|---|---|
| RN50 (whole CLIP) | ≈0.75 GB | ≈0.78 GB | ≈0.83 GB | ≈0.95 GB | comfortable |
| BiomedCLIP | ≈0.95 GB | ≈1.0 GB | ≈1.05 GB | ≈1.2 GB | comfortable |
| RETFound ViT-L | ≈1.15 GB | ≈1.2 GB | ≈1.3 GB | ≈1.5 GB | fits; full FT does not |
| DINOv2 ViT-S | ≈0.60 GB | ≈0.61 GB | ≈0.63 GB | ≈0.67 GB | trivial |

FP32 roughly: add the weights difference and double the activation term — RN50 ≈1.1 GB, BiomedCLIP
≈1.5 GB, RETFound ≈2.4 GB, DINOv2 ≈0.75 GB at B=1. **All four fit for inference in either
precision.** The binding constraint is *training*, not inference:

| Training mode | State memory (16 B/param: weights + grad + Adam m,v) | Plus activations | Fits 4 GB? |
|---|---|---|---|
| RN50 full fine-tune (38 M) | 0.61 GB | ≈0.7 GB at B=8 + 0.5 ctx | **yes** (B=8–16 with AMP) |
| BiomedCLIP full (196 M) | 3.1 GB | — | **no** — LoRA/linear probe |
| RETFound full (300 M) | 4.8 GB | — | **no** — LoRA/linear probe |
| DINOv2 ViT-S full (22 M) | 0.35 GB | ≈0.2 GB | yes |

Batch size for *training* the retriever must therefore be reached by accumulation: the S1-era decision
**D05 fixes batch 128**; RN50 at B=8 with 16 accumulation steps reproduces it exactly, at the cost of
speed, not fidelity (`[E]`).

## C.5 CPU RAM and storage

- **RAM:** inference needs weights (FP32 if loaded on CPU) + one decoded batch. A 664×512 uint8 image
  is 0.34 MB; 8 of them plus transform buffers is single-digit MB. Peak process RSS ≈ weights + 1–2 GB
  `[E]`. With ~3.89 GB free, loading a 1.2 GB ViT-L and holding a 10,000-row DataFrame plus the image
  cache is the only real risk — treat the 3.89 GB free as the constraint it is, and stream.
- **Embeddings on disk** (exact): 10,000 × dim × bytes.

| dim | FP16 | FP32 |
|---|---|---|
| 384 (ViT-S) | 7.68 MB | 15.36 MB |
| 512 (BiomedCLIP) | 10.24 MB | 20.48 MB |
| 768 | 15.36 MB | 30.72 MB |
| **1024 (RN50, RETFound)** | **20.48 MB** | **40.96 MB** |

Even FP32 for all 10,000 is 41 MB — storage is a non-issue at every dimension. What costs space is
*checkpoints* (0.1–1.2 GB each) and the JPEG corpus (~1–3 GB `[E]`), both comfortably inside 133 GB.

## C.6 What cannot be estimated honestly

Throughput (images/s) is not derivable from parameter counts — it depends on kernel selection, memory
bandwidth, and whether cuDNN picks Winograd for this ResNet on this die. **No timings are given here
and none should be quoted from this document.** They are measured in §D.5.

---

# Part D — Recommendation

## D.1 Primary encoder (faithful reproduction)

**OpenCLIP RN50, `hf-hub:thaottn/OpenCLIP-resnet50-CC12M`, fine-tuned per domain on FairVLMed.**

Rationale: it *is* the release; it is the only candidate with the text tower the retriever needs; it is
the smallest; it fits 4 GB for both inference and fine-tuning; and it matches the `embed_dim=1024`
already asserted by G-MODEL/G-EMBED. Every deviation we might want (BioClinicalBERT text tower,
BiomedCLIP domain-ID) is a *documented* deviation from the release, not a silent substitution.

## D.2 Lightweight baseline

**DINOv2 ViT-S/14, frozen, 384-d** — but only as a control, and only after an explicit amendment:
it has no text tower, so it cannot serve the retriever. Its purpose is to prove the embedding →
index → metrics path works on features that are neither medical nor CLIP, at 22 M parameters and
under a permissive licence. If its numbers look surprising relative to RN50, something in our
harness is wrong — that is the point of a control.

## D.3 Optional domain-specific comparison

**RETFound ViT-L/16, frozen, CLS token, linear probe.** Accept CC BY-NC 4.0, obtain gated weights
manually (the sandbox cannot, and must not, do this), and fine-tune nothing — probe only. Report it
as a *domain-specific upper-bound probe*, not as a retriever, and not as a fair head-to-head unless
the protocol is stated (frozen features + identical splits + identical metrics).

## D.4 Exact preprocessing protocol

Canonical path for every encoder, with the deviations named:

```
NPZ → slo_fundus.npy (uint8, 664×512, grayscale)
  → Pillow: Image.fromarray(arr, mode="L")          # no rescale, no histogram equalisation
  → .convert("RGB")                                  # R=G=B; this is what upstream does
  → resize 224 (bicubic, antialias) → centre-crop 224
  → float32 / 255 → (x − mean) / std
```

- **RN50 (upstream):** mean/std taken from the checkpoint's `preprocessor_config.json`; OpenCLIP's
  fallback is the OpenAI CLIP pair (0.48145466, 0.4578275, 0.40821073) / (0.26862954, 0.26130258,
  0.27577711). Which one actually applies is `[U]` until the checkpoint is fetched on the target
  machine — record it, do not guess.
- **DINOv2 / RETFound:** ImageNet mean/std (0.485, 0.456, 0.406) / (0.229, 0.224, 0.225), resize 256
  → centre-crop 224.
- **Never** apply CLAHE, per-image contrast normalisation, or green-channel extraction. All are
  defensible for fundus work and all of them silently change the comparison.
- **JPEG caveat (D-IMG):** upstream consumed the authors' JPEGs. We must use the NPZ arrays. Quantify
  the deviation: for ≥200 images, embed both the NPZ-direct tensor and a JPEG-round-trip (quality 95,
  then the same pipeline) and report mean/min cosine similarity. If Δcos is small, one sentence in the
  report; if not, it is a finding.
- **Resolution ordering:** do the resize on the single-channel image, then triplicate, or triplicate
  then resize — these are numerically equivalent for bicubic on identical channels; pick one, assert
  it in a test, and never mix them.

## D.5 Staged validation strategy

Each stage has a gate; none is skipped, and each records VRAM and wall time to a JSON artefact
(outside Git).

| Stage | What runs | Gate to proceed |
|---|---|---|
| **S3.0** | Environment probe: torch present? CUDA available? `torch.cuda.mem_get_info()`; record driver/CUDA/cuDNN versions | prints a capability table; aborts cleanly if no GPU |
| **S3.1** | **One image**, forward under `no_grad`, FP32 | tensor shape `(1,1024)`, `‖v‖ = 1 ± 1e-5`, no OOM |
| **S3.2** | **One image, FP16 + `autocast`** | same norm gate; Δcos(FP32, FP16) ≥ 0.999 recorded |
| **S3.3** | **Batch 8**, then 4, then 2, then 1 — descending to find the boundary | peak VRAM per batch recorded via `max_memory_allocated` + `max_memory_reserved` |
| **S3.4** | **256 images**, deterministic order, seed fixed | embeddings reproducible across two runs (`< 1e-6`), throughput recorded |
| **S3.5** | **10,000 images**, streamed | 10,000 × 1024 FP16 artefact ≈ 20.5 MB, hash recorded |

Only after S3.5 does S4 (embedding pipeline) and the retriever fine-tune begin. Every stage reports
**measured** VRAM/time; the estimates above are the prior that the measurements test.

## D.6 Risks

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| 1 | `thaottn/OpenCLIP-resnet50-CC12M` is a **third-party community checkpoint** (not OpenAI's) | if it is unavailable or differs, "faithful" loses its anchor | fetch once on the target machine, record SHA-256 + parameter count + licence before any training |
| 2 | Checkpoint licences unreadable from this sandbox (CC12M RN50, BiomedCLIP) | possible non-commercial or unspecified terms | verify each card on the target machine; record in the decision record before use |
| 3 | No fine-tuned retriever weights exist upstream | our retriever is ours, not theirs | already accepted in S1/feasibility; report relative ablations, never absolute parity |
| 4 | JPEG proxy for the authors' unpublished images (D-IMG) | embedding shift of unknown size | quantify with PSNR/Δcos on ≥200 images |
| 5 | Text tower truncates at 77 tokens | tail reports lose content | already measured (p99 = 71 words); report truncation rate |
| 6 | Windows WDDM + desktop compositor steal VRAM | "fits" at 3.9 GB actually OOMs | plan to 3.2–3.5 GB; use `max_memory_reserved` not "free VRAM" as the signal |
| 7 | FP16 on RN50 can overflow in rare images | NaNs in embeddings | assert finiteness per batch; fall back to FP32 for the offending batch |
| 8 | Fine-tuning 7,000 pairs at batch 128 on 4 GB takes days `[E]` | schedule risk | measure epoch time at 256 images first; decide scope (full 360 epochs vs. a stated shorter schedule) *with data in hand* |
| 9 | Using DINOv2 384-d against `embed_dim=1024` gates | silent protocol drift | decision-record amendment + separate index config, or don't use it |
| 10 | RETFound is CC BY-NC | cannot be used in any commercial or hosted setting | record the restriction; keep it out of any deployment path |

## D.7 Unresolved uncertainties (explicit)

1. **Checkpoint size, licence and exact preprocessor config of `thaottn/OpenCLIP-resnet50-CC12M`** —
   HuggingFace is unreachable from this sandbox (TLS EOF). Must be read on the target machine before
   the first forward pass. `[U]`
2. **BiomedCLIP licence and card contents** — same reason. Our own feasibility report records 789 MB
   and MIT, unverified today. `[U]`
3. **RETFound weight file size and the exact gated-access terms** — the README confirms a form/account
   requirement (`[V]`); size is not published in the repo. `[U]`
4. **Whether the paper used RN50 specifically** — the paper text we verified does not pin a vision
   backbone; the release does. `[U]`
5. **All timings and true VRAM peaks** — by instruction, none measured. `[E]` until §D.5 runs.
6. **Whether FP16 RN50 is numerically safe across all 10,000 images** — likely, unverified. `[U]`

## D.8 Recommended next step

1. **No installs yet.** First action on the target machine is **S3.0**: a read-only environment probe
   (`torch` absent → report, do not install) plus a decision on *how* torch will be installed
   (CUDA 12.x wheel, matching the RTX 2050), recorded before anything is downloaded.
2. **S3.1 then S3.2** — one image, FP32 then FP16, both gates. This is minutes of work and it settles
   the only two questions that matter at this stage: does the checkpoint load, and does its output
   normalise to 1.
3. **Then S3.3** to establish the real VRAM curve at B = 8/4/2/1 on *this* GPU rather than on my
   arithmetic.
4. Only then fetch the corpus images, run S3.4/S3.5, and unlock S4.

The decision record needs three entries when we proceed: the encoder choice (RN50/CC12M, release
fidelity), the DINOv2 control and its 384-d exception to G-MODEL/G-EMBED, and the JPEG-proxy
deviation from D-IMG with its measured impact.

---

## Sources

- Pinned upstream, commit `45ceed33eef4c443e5af3313da391f5edf6c16db` — `scripts/finetune_clip.sh`,
  `scripts/retrieve_clip_VQA.sh`, `train/open_clip/src/open_clip/model_configs/RN50.json`,
  `train/open_clip/src/open_clip/model.py`, `train/open_clip/src/training/data.py`,
  `train/open_clip/src/retrieve_clip_VQA.py`, `README.md`
- `https://github.com/rmaphoh/RETFound_MAE` — README (gated access), `LICENSE` (CC BY-NC 4.0),
  `util/datasets.py` (transforms)
- `https://github.com/facebookresearch/dinov2` — `MODEL_CARD.md` (dims, Apache 2.0),
  `dinov2/data/transforms.py` (ImageNet mean/std, resize 256/crop 224)
- Local records: `docs/MMED-RAG_FEASIBILITY_REPORT.md` (§3 C1/C2, 789 MB BiomedCLIP),
  `docs/M1_RETRIEVAL_SPEC.md` (D-IMG, report statistics), `docs/M1_DECISION_RECORD.md`
  (G-MODEL/G-EMBED, D05 batch 128), `docs/S1_DATASET_RESOLUTION.md` (verified dataset properties)
- Not reachable from this sandbox: `huggingface.co` (checkpoint cards), `arxiv.org` (paper text);
  paper claims are quoted from our own earlier verified extraction.
