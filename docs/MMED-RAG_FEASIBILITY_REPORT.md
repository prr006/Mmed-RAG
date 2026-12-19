# MMed-RAG (ICLR 2025) — Technical Feasibility & Reproduction Audit

**Target paper:** Xia, Zhu, Li, Wang, Shi, Wang, Zhang, Zou, Yao — *MMed-RAG: Versatile Multimodal RAG System for Medical Vision Language Models*, ICLR 2025 ([arXiv:2410.13085v2](https://arxiv.org/abs/2410.13085), [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/a559a5a8aa5ae6682ced009ad97cdb16-Paper-Conference.pdf))
**Target code:** `richard-peng-xia/MMed-RAG` @ `45ceed33eef4c443e5af3313da391f5edf6c16db` (last commit 2025-01-23)
**Audit date:** 2025-12-19
**Auditor stance:** senior ML systems architect; goal is *fidelity before features*.

---

## 0. Scope, method, and evidence discipline

### 0.1 How this audit was performed

| Step | What was done | Constraints respected |
|---|---|---|
| Repo audit | Upstream repo cloned to a scratch path **outside** the project tree and read-only inspected (110 Python files, 26,831 LOC, 76 MB incl. `data/`) | No modification of the project tree; no dependency installation |
| Paper audit | Full arXiv HTML v2 read end-to-end (method §3, analysis §4, experiments §5, Appendix A.1–A.6) | — |
| Model audit | HF model cards + file trees read directly for every checkpoint (exact byte sizes) | **No checkpoint downloaded** |
| Dataset audit | Primary source pages (PhysioNet, HF dataset cards, Quilt-1M repo, FairCLIP repo) read for access class, license, size | **No dataset downloaded** |
| Release-gap audit | GitHub issue tracker read (40 most recent of 48 numbered threads) for author statements about missing checkpoints/code | — |

> Note on the local checkout: `prr006/Mmed-RAG` at audit time contained only a 1-line `README.md`. **All findings below refer to the upstream repository**, not to this fork, whose history is unrelated.

### 0.2 Evidence labels used throughout

Every non-obvious claim carries one of these, so you can see what is verified vs. reasoned vs. guessed:

- **`[V]` Verified** — read directly from the repo, paper, model card, or primary dataset page during this audit.
- **`[D]` Derived** — arithmetic from verified inputs (parameter counts, byte sizes, memory bandwidth). Method shown so you can re-derive it.
- **`[A]` Assumption** — our engineering judgement, explicitly not measured.
- **`[U]` Unverified** — plausible but we could not confirm from a primary source.

**No hardware benchmark in this document was measured.** Every performance number is either a cited spec or labelled `[D]`/`[A]` arithmetic. This is deliberate: fabricating tok/s or VRAM figures would be the single most damaging thing this report could do.

---

## 1. Executive summary

### 1.1 The one-paragraph verdict

MMed-RAG's **method** is fully specified in the paper, but its **released implementation covers roughly half the pipeline**. Of the six architectural components, three have code (`retriever fine-tuning`, `retrieval`, `two-stage preference fine-tuning`) and three do not (`domain identification`, `preference-pair construction`, `inference + evaluation`). **No fine-tuned checkpoint is released** — not the retriever, not the domain classifier, not the DPO/LoRA weights — and the authors state in their own issue tracker that they will not provide evaluation code. On the stated hardware (RTX 2050, 4 GB VRAM), the 7B backbone cannot be served on GPU at any reasonable precision, and the RAG-PT (DPO) training stage that produces the paper's headline numbers is out of reach even in QLoRA form. **We can faithfully reproduce the retrieval subsystem and the evaluation methodology locally, and we can reproduce the backbone's behaviour only in slow CPU quantized inference. We cannot reproduce Tables 1–3 (absolute scores) without external GPU compute and credentialed MIMIC-CXR access.**

### 1.2 Component-level verdict

| # | Component | Paper § | Code shipped? | Checkpoint shipped? | Local (RTX 2050 4 GB) feasibility |
|---|---|---|---|---|---|
| C1 | Domain identification module (fine-tuned BiomedCLIP) | §3.1 | ❌ **absent** | ❌ | ✅ Feasible — we implement it (ViT-B/16, ~196 M params) |
| C2 | Per-domain contrastive retrievers (OpenCLIP ResNet-50) | §3.1, Eq. 2 | ✅ `scripts/finetune_clip.sh` | ❌ | ✅ Feasible with batch reduction + accumulation |
| C3 | Adaptive retrieved-context selection | §3.2 | ⚠️ **partial & divergent** (ratio-to-top-1, not paper's consecutive log-ratio) | n/a | ✅ Feasible |
| C4 | Preference-pair construction (𝒟_cm, 𝒟_oa¹, 𝒟_oa²) | §3.3, Alg. 1, Eq. 3 | ❌ **absent** | ⚠️ **pairs themselves released** as JSON | ⚠️ Data usable; construction is external-compute |
| C5 | Two-stage RAG-PT (DPO + LoRA r=128) | §3.3, Eq. 4 | ✅ `train/dpo/train_dpo_2stages.py` (1,302 LOC) | ❌ | ❌ Needs external GPU (est. ≥16–24 GB) |
| C6 | Inference + evaluation harness | Alg. 1 l.21–24, §5.1 | ❌ **absent** (author: "We do not provide these") | — | ⚠️ Must be rebuilt; metrics are CPU-cheap |

### 1.3 Reproduction tiers — what "done" can mean here

Because full reproduction is impossible locally, we propose three explicit, separately-scored tiers. This is the core recommendation of the report.

| Tier | Scope | Compute | Fidelity to paper | Verdict |
|---|---|---|---|---|
| **T0 — Retrieval subsystem** | C1 + C2 + C3 + retrieval-level metrics (Recall@k, MRR, domain-ID accuracy, score-gap behaviour vs. Fig. 2) | Local GPU/CPU only | High — all inputs are public or self-constructed | ✅ **Go now** |
| **T1 — End-to-end, no RAG-PT** | T0 + LLaVA-Med-1.5 quantized inference + context injection + full metric harness → reproduces the **+DR** and **+RCS** ablation rows (Table 4) and the no-RAG baseline | Local CPU inference (days/subset) | Medium — reproduces direction & magnitude of retrieval gains; **cannot** reach Table 1 absolute values | ⚠️ **Go on a subset** (e.g. 300–600 VQA items) |
| **T2 — Full MMed-RAG** | T1 + RAG-PT training on released preference data + final evaluation of all 5 test sets | Rented single 24–48 GB GPU (hours) + credentialed MIMIC + gated Quilt-1M | Highest attainable without author checkpoints | 🔶 **Blocked on budget + data access** |

**Headline recommendation:** commit to **T0 immediately** (it is fully unblocked and produces a publishable retrieval-side contribution), run **T1 on a stratified 300–600-item subset** to validate the harness, and treat **T2 as a separately-funded decision** — the decisive question is whether we may rent GPU hours (~$10–40 [A]) for one DPO run, since it is the only path to the paper's actual claim.

### 1.4 What we will *not* do

Per the brief and good practice: no substitution of the architecture with a generic medical RAG chatbot. Anything we cannot reproduce faithfully will be **labelled and bounded**, not silently replaced. Where we must deviate (e.g. CPU quantization, GPT-4 unavailable for new QA synthesis), the deviation is recorded in the discrepancy ledger (§4.2) and the limitations list (§8.5).

---

## 2. Phase 1 — Research repository audit

### 2.1 What is actually in the repository

```
MMed-RAG/                          76 MB total, 110 .py files, 26,831 LOC
├── README.md                      Setup + train + retrieve. Inference/Test sections are HTML-commented out.
├── LICENSE                        MIT (© 2024 Peng "Richard" Xia)
├── requirements.txt               203 pinned packages (torch 2.1.2+cu118, transformers 4.33.0, deepspeed 0.14.2, flash-attn 2.5.9, bitsandbytes 0.43.1)
├── asset/logo.png                 Figure 1 of the paper
├── data/                          56 MB — annotations only, **no images**
│   ├── test/{report,vqa}/{harvard,iuxray,mimic,pmc-oa,quilt-1m}_test.json[l]
│   └── training/{retriever,alignment}/{radiology,pathology,ophthalmology}/*.json
├── scripts/
│   ├── finetune_clip.sh           Retriever training (torchrun --nproc_per_node=2)
│   ├── retrieve_clip_VQA.sh       Retrieval for VQA
│   ├── retrieve_clip_report.sh    Retrieval for report generation
│   └── train_dpo_2stages.sh       RAG-PT (deepspeed --include localhost:0,1,2,3)
└── train/
    ├── open_clip/                 Vendored OpenCLIP 2.29 + MMed-RAG dataset/retrieval code
    │   └── src/{retrieve_clip_VQA.py (275), retrieve_clip_report.py (291),
    │            training/{data.py (1889), main.py (537), train.py (615), params.py (488), ...}}
    └── dpo/                       Vendored LLaVA + LLaVA-Med + RAG-PT trainer
        ├── train_dpo_2stages.py (1302)
        ├── dpo_trainer_2stages.py (846), llava_trainer_2stages.py (264)
        ├── tool/{dpo_trainer.py (846), dpo_trainer_inherent.py (869)}
        └── llava/                 model, serve, eval (general-domain LLaVA miscellany)
```

**Task-specific surface** (excluding vendored `open_clip` / `llava` upstreams): **≈8.6 k LOC**, of which the genuinely novel code is `train_dpo_2stages.py` + `dpo_trainer_2stages.py` + `retrieve_clip_*.py` (~2.7 k LOC). `[V]`

### 2.2 Architectural components (paper ↔ code mapping)

#### C1 — Domain identification `ℱ(x_v) → d`
- **Paper:** "we create a small dataset with medical images as inputs and their corresponding domain labels as outputs, using this dataset to fine-tune the **BiomedCLIP** model … to improve its domain awareness" (§3.1).
- **Code:** **absent.** `grep -ri "biomedclip|domain_id|domain_classifier"` over the repo returns **zero** hits outside vendored OpenCLIP's unrelated `zero_shot_classifier.py`. There is no label file, no head definition, no training script, no routing logic. `[V]`
- **Consequence:** the module the paper calls its *first* contribution is 100 % reimplementation work. The paper does not state the size of the "small dataset", the head architecture, the split, or the domain-ID accuracy achieved. This is an undocumented degree of freedom in our reproduction.

#### C2 — Per-domain multimodal retrievers `ℛ_d(·)`
- **Paper:** one contrastive retriever per domain; CLIP-style two-tower, InfoNCE (Eq. 2), top-k reports returned.
- **Code:** ✅ present and runnable — `train/open_clip/src/training/{main,train,data}.py` with custom `RadiologyDataset`, `PathologyDataset`, `HarvardDataset`, `IUXrayDataset`, `pmc_oa_Dataset`, `quilt_1m_Dataset` (each annotated `# TODO` by the authors).
- **Base model:** `hf-hub:thaottn/OpenCLIP-resnet50-CC12M`.
- **⚠️ Fidelity finding (retriever text tower):** the paper states the text encoder is **BioClinicalBERT** (A.1.2, §5.1). The released base checkpoint's `open_clip_config.json` defines `text_cfg: {context_length: 77, vocab_size: 49408, width: 512, heads: 8, layers: 12}` — i.e. the **vanilla OpenAI-CLIP text transformer**, not BioClinicalBERT (PubMed vocab ≈ 30 522, different dims). `[V]`
  Two consequences: (i) the released retriever is *not* the paper's stated architecture; (ii) **reports are truncated to 77 tokens**, which silently discards most of a radiology report. Any recall number we produce is a property of *this* retriever, not the paper's described one.

#### C3 — Adaptive retrieved-context selection
- **Paper:** `u_i = log(S_i / S_{i+1})`, for `i ≤ k`; truncate at the first `i` where `u_i > γ`. Inspired by the gap statistic (§3.2).
- **Code:** ⚠️ **a different rule.** `retrieve_clip_report.py::retrieve_topk_per_image` computes `ratios = top1_logit / sorted_logits` and keeps indices where `ratios < threshold` (default `--clip_threshold 1.5` in the shell scripts). That is a **ratio to the top-1 score**, not the **consecutive log-ratio** of the paper. `[V]`
- **Consequence:** the paper's Eq. is *not* what the released retrieval script does. A faithful reproduction must implement the paper's rule; we recommend implementing **both** and reporting the difference (this is a genuine, publishable small finding). Note `log(1.5) ≈ 0.405`, so the script's threshold and a `γ ≈ 0.4` are superficially comparable — do not be fooled, the statistics differ.

#### C4 — Preference-pair construction (𝒟_cm, 𝒟_oa¹, 𝒟_oa²)
- **Paper:** Alg. 1 lines 3–17. Requires, per sample, model calls under {real image, noisy image} × {with retrieval, without retrieval}; noisy image = **lowest-similarity image from the corpus** + forward-diffusion noise (Eq. 3, `ξ = sigmoid(l_t)·(0.5e-2 − 1e-5) + 1e-5`).
- **Code:** **absent.** No script writes `rejected_conversations`; only `train_dpo_2stages.py` reads them. `[V]`
- **⚠️ Second fidelity finding (noise mechanism):** the *trainer* does not implement Eq. 3. It defines `add_diffusion_noise(...)` (Eq. 3) but **never calls it**; instead `generate_gaussian_noise(image, mean=0, stddev=1.0)` is applied to **the original image itself** (`rejected_image = generate_gaussian_noise(image, ...)`) when `rejected_noised == 1`. So in the released code the "unrelated image" is a heavy Gaussian-noise version of the *same* image — no lowest-similarity retrieval, no diffusion schedule. `[V]`
- **Mitigating factor:** the *pairs themselves* are shipped (see C4 data below), so RAG-PT can be run without rebuilding them.

#### C5 — Two-stage RAG-PT (DPO)
- **Paper:** Eq. 4; LoRA; stage 1 = 3 epochs, stage 2 = 1 epoch (A.1.2).
- **Code:** ✅ `train_dpo_2stages.py` (1,302 LOC) + `dpo_trainer_2stages.py` (846) + `tool/dpo_trainer{,_inherent}.py`. Shipped config: `--lora_enable True --lora_r 128 --lora_alpha 256 --mm_projector_lr 2e-5`, `lr 1e-7`, `model_max_length 1024`, `bf16`, `gradient_checkpointing`, DeepSpeed **ZeRO-3**, `per_device_train_batch_size 1`, 4 GPUs. `[V]`
- **Note:** `--num_train_epochs 3` is passed once; the "1 epoch second stage" is a *data-level* distinction (the two preference subsets are concatenated), not a second optimizer loop — worth confirming during implementation since it changes the training dynamics claim.

#### C6 — Inference and evaluation
- **Paper:** Alg. 1 l. 21–24; metrics Acc/F1/AUROC (VQA) and BLEU/ROUGE-L/METEOR (RG); plus CR-rate / OR-rate analyses (Fig. 3, Table 14) and attention maps (Fig. 4).
- **Code:** **absent.** README's `## Inference` and `## Test` blocks are HTML-commented out. No file in the repo computes any of the six metrics (`grep -l "sacrebleu|rouge_score|meteor|f1_score|roc_auc"` → **no hits**). `[V]`
- **Author statement (verbatim, issue #24):** *"We do not provide these. The evaluation tasks and datasets we used are all mature pipelines, i.e., VQA and report generation."* `[V]`
- **Practical bridge:** `train/dpo/llava/model/builder.py` *does* support `load_4bit`/`load_8bit`/`device_map`, and `llava_mistral.py` implements the Mistral backbone, so a generation script can be assembled by hand from the vendored LLaVA code + the prompt templates recovered from the released preference JSON (§Appendix A). This is the most important actionable finding for T1.

### 2.3 Pretrained model dependencies

| Role | Exact identifier | Status |
|---|---|---|
| Med-LVLM backbone | `microsoft/llava-med-v1.5-mistral-7b` | ✅ Public, 15.1 GB |
| Vision tower (inside backbone) | `openai/clip-vit-large-patch14-336` | ✅ Public |
| Retriever initialisation | `hf-hub:thaottn/OpenCLIP-resnet50-CC12M` | ✅ Public, 408 MB |
| Domain identification base | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | ✅ Public, 789 MB |
| Reference policy for DPO | the LLaVA-Med-1.5 checkpoint itself | ✅ (paper's `π_ref` = supervised-finetuned model; no extra weights) |
| QA-pair generator (data construction) | GPT-4 (paper §5.1, Table 9) | ❌ **Prohibited by our constraints** |

### 2.4 Checkpoint availability — the critical audit result

**No MMed-RAG-trained weights exist in any public location we could find.** Evidence, all `[V]`:

1. README §Requirements lists exactly **one** checkpoint to download: LLaVA-Med-1.5. No retriever, no DPO, no domain head.
2. Issue **#46** (open, 0 replies): *"Could you please share the fine-tuned model weights (or LoRA adapters) … 1. The fine-tuned CLIP retriever. 2. The final MMed-RAG model (after DPO training)."*
3. Issue **#48** (open, 0 replies): confirms a user finished both training stages and hit a wall: *"there isn't any inference code provided for feeding the 'image + question + retrieved reference' into the generative model trained with DPO?"*
4. Issue **#41** (closed) — author reply: *"We have already released the preference data and the DPO scripts. You can re-implement it based on these."* → explicit non-release.
5. Issue **#21 / #10 / #24** — same outcome.
6. GitHub API `search/repositories?q=MMed-RAG` → 8 repos, all forks/reimplementations with 0 stars, no weights. No HF org under either author hosts MMed-RAG artifacts.

> **Therefore: "training code published" ≠ "trained model available."** Every downstream number in the paper requires us to retrain, and our retrained model will differ from theirs for reasons we cannot control (data ordering, seeds, prompt reconstruction, retriever quality). Absolute-score parity is off the table; **relative** ablation parity (Table 4 deltas) is the defensible target.

### 2.5 Dataset availability and access restrictions

| Dataset | Role in MMed-RAG | Access class | Size (verified) | Where it bites |
|---|---|---|---|---|
| **MIMIC-CXR-JPG v2.0.0** | 3,000/4,034 radiology retriever pairs; 700 test images; 3,470 VQA items; RG test | 🔴 **PhysioNet credentialed access + DUA** (CITI training, signed agreement, no redistribution) | 377,110 images / 227,827 studies `[V]`; full release is very large — do **not** download whole | Radiology corpus *and* radiology test are both blocked on this |
| **IU-Xray** | 1,034 radiology retriever pairs; 590 test images; 2,573 VQA | 🟢 Public via Google Drive link shared by R2GenGPT | ~1.7 GB `[U]` | Fine, but shares a corpus with MIMIC |
| **Harvard-FairVLMed** | 7,000 ophthalmology retriever pairs; 713 test images; 4,285 VQA; 427 RG | 🟡 HF `harvardairobotics/FairVLMed`, **CC BY-NC-ND 4.0**, research-only | 10,000 NPZ (7k/1k/2k) `[V]` | The **ND** clause is a real issue: our GPT-generated QA pairs are arguably "derivatives". Shipping derived per-sample data publicly is risky |
| **PMC-OA** | 2,000 pathology retriever pairs; 800 test images; 1,994 VQA | 🟢 Public, HF `axiong/pmc_oa` | **28.8 GB** total `[V]` | Single archive → can't cherry-pick the 2,800 images we need |
| **Quilt-1M** | 3,000 pathology retriever pairs; 1,000 test images; 3,124 VQA | 🟡 **Gated** — Zenodo rescaled (512 px, **36 GB**) or Google-Form request for full (**110 GB**) `[V]` | as stated | Pathology corpus blocked on accepting terms |

**Non-obvious finding `[V]`:** the retriever annotation files reveal the true corpus composition, which the README does **not** make obvious:

```
radiology_train.json  (n=4034)  image_root ∈ {mimic-cxr-jpg (3000), iu_xray (1034)}
pathology_train.json  (n=5000)  image_root ∈ {quilt_1m (3000), pmc_oa (2000)}
harvard_train_7000.json (n=7000)
```

So *both* restricted datasets (MIMIC, Quilt-1M) are required for a faithful radiology/pathology corpus. Ophthalmology alone is restriction-free — which is exactly why the roadmap (§9) starts there.

**Also `[V]`:** every annotation file hardcodes the authors' workstation paths (`/home/wenhao/Datasets/med/rad/iu_xray/images`, `/home/wenhao/Project/intern/kangyu/datasets/quilt_1m/quilt_1m_images`, …). A path-remapping layer is mandatory before anything runs.

**Corpus/eval leakage policy `[V]`** (author, issue #34): *"the whole training set is split into two parts. One is for the training of retriever … the other is for DPO data selection. Only the retriever training data is used as the data source during the inference stage … So there is no overlap in these data."* This must be enforced as a hard invariant in our data layer (§8.6) — it is the single easiest way to accidentally inflate results.

### 2.6 Exact inference requirements

| Requirement | Paper/spec | Reality on our box |
|---|---|---|
| Weights in memory | 7B (Mistral) + ViT-L/14-336 ≈ 15.1 GB bf16 | 16 GB RAM total → only ≤8-bit fits on CPU, and only 4-bit has headroom |
| Image resolution | 336 px, `image_aspect_ratio = pad`, `mm_vision_select_layer = -2` → **576 visual tokens** | Fine |
| Context | `model_max_length 1024` in training; prompt = image + question + k retrieved reports | Reports are long → aggressive truncation; must replicate to be comparable |
| Retrieved-context k | adaptive, γ-tuned; "nearly top-9" in Fig. 2 | Fine |
| HF cache | 15.1 GB → needs ~30 GB free during download (blobs + symlinks) | Check disk before starting |
| Attention impl | `flash-attn 2.5.9` pinned | ✗ unnecessary/impossible-to-build cheaply; use SDPA/eager (`[A]`) |

### 2.7 Training requirements (paper-stated vs. ours)

| Stage | Paper statement | Our capability |
|---|---|---|
| Retriever | batch 512, lr 1e-4, AdamW, wd 1e-2, **360 epochs**; "20 hours on one A100 80G" (A.1.2) — but also "roughly 3 hours for fine-tuning CLIP" on 4×A6000 (§A.1.2) `[V: internally inconsistent]` | ≈89 M-param model, ≤7 k pairs/domain → batch 32 × accum 16. **Feasible in single-digit hours `[D]`** |
| RAG-PT | 4×RTX A6000 (48 GB each), DeepSpeed ZeRO-3, LoRA r=128, 3 epochs, "3–4 hours" `[V]` | ❌ 4 GB. QLoRA r=128 estimate ≥16 GB `[D]` |
| Domain ID | unspecified in paper | ✅ feasible (ViT-B/16, 3-class) |
| Data construction | needs GPT-4 (prohibited) + 7B inference ×3–4 per sample | ⚠️ unnecessary for released pairs; blocking for new domains |

---

## 3. Phase 2 — Model feasibility on RTX 2050 (4 GB) + i5-12450H + 16 GB

### 3.1 The target hardware, verified

| Item | Value | Source |
|---|---|---|
| GPU | RTX 2050 Mobile, **GA107**, Ampere, **sm_86**, 2,048 CUDA, 64 Tensor cores, 4 GB GDDR6, 64-bit | [NotebookCheck](https://www.notebookcheck.net/NVIDIA-GeForce-RTX-2050-Mobile-GPU-Benchmarks-and-Specs.586930.0.html), [VideoCardz](https://videocardz.net/nvidia-geforce-rtx-2050-mobile) `[V]` |
| Memory bandwidth | **112 GB/s** (14 Gbps × 64-bit) — the binding constraint for token generation | same `[V]` |
| FP32 | ~6.0 TFLOPS | `[V]` |
| CPU | i5-12450H, 8C/12T (4P+4E), dual-channel DDR4-3200/SODIMM | `[A: config]` |
| System memory bandwidth | ~51 GB/s theoretical, ~35–45 GB/s effective | `[D]` |
| bf16 compute | ✅ supported (Ampere) → `--bf16 True` is valid | `[V]` |
| int4 / NF4 | ✅ supported by bitsandbytes on sm_86 | `[V: bnb 0.43 supports sm_80+]` |

### 3.2 Per-model feasibility table

Sizes are exact file sizes from HF file listings `[V]`. RAM/VRAM columns are `[D]` arithmetic unless marked; **none are measured**.

| Model | Exact identifier | Params | Download | Disk | VRAM (16-bit) | VRAM (4-bit) | RAM (CPU) | Quant support | CPU offload | Realistic here? |
|---|---|---|---|---|---|---|---|---|---|---|
| **Med-LVLM backbone** | `microsoft/llava-med-v1.5-mistral-7b` | 8 B (7 B Mistral + 0.3 B ViT-L/14-336) | 4 shards, **15.1 GB** | 15.1 GB (+30 GB peak during DL) | ≈15–16.5 GB `[D]` | ≈4.5–5.5 GB `[D]` | 8-bit ≈8.5 GB / 4-bit ≈4.5 GB `[D]` | ✅ bnb NF4 / GGUF k-quants | ✅ `accelerate` `device_map`, llama.cpp `-ngl` | ⚠️ **GPU: no. CPU 4-bit: yes, slow** |
| **Retriever init** | `hf-hub:thaottn/OpenCLIP-resnet50-CC12M` | ≈102 M (ResNet-50 + CLIP text-512×12) | 408 MB (`safetensors`) / 408 MB (`.bin`) | 0.41 GB | ≈0.25 GB | n/a | <1 GB | not needed | n/a | ✅ **Yes** |
| **Fine-tuned retrievers ×3** | *not released* — must train | ≈102 M each | — | 3 × 0.41 GB | ≈0.25 GB each | — | <1 GB | — | — | ✅ Trainable locally |
| **Domain-ID base** | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | ≈196 M (ViT-B/16 + PubMedBERT) | **784 MB** (repo 789 MB) | 0.79 GB | ≈1.5–2 GB @ batch 32 `[D]` | optional | ≈2 GB | ✅ | ✅ | ✅ **Yes** |
| **Domain-ID head** | ours (linear/MLP on image embedding) | <0.1 M | — | — | negligible | — | — | — | — | ✅ |
| **Vision tower** | `openai/clip-vit-large-patch14-336` | 303 M | ≈0.6 GB (bundled in backbone checkpoint `[U]`) | — | 0.6 GB | — | 0.6 GB | ✅ | ✅ | ✅ |
| **Baseline Med-LVLMs** (Med-Flamingo, RadFM, MedVInT, miniGPT-Med, Quilt-LLaVA, RetinaVLM) | various | 7 B+ | — | — | — | — | — | — | — | ❌ out of scope (§4, F17) |

### 3.3 The 4 GB VRAM budget, spelled out `[D]`

Assumes a Fedora/Wayland laptop where the **iGPU drives the display** (`[A]` — verify with `nvidia-smi`; if the dGPU drives the panel, subtract ~0.4–1.0 GB).

**Retriever / domain-ID workloads (the good news).** ResNet-50 @ 224 px, batch 32 with AMP: activations are dominated by the stem feature maps; a conservative ceiling is ~1.2–1.8 GB total including weights and optimizer (AdamW states for 102 M params ≈ 0.8 GB in fp32). Fits with margin. Batch 64 also fits; batch 512 (the paper's) does **not** — hence gradient accumulation.

**LLaVA-Med-1.5 (the bad news).**

```
NF4 weights          7.24e9 × ~0.5 B/param  ≈ 3.6 GB
+ quant constants / double-quant overhead  ≈ +0.3-0.5 GB
+ ViT-L/14-336 in fp16 (kept in 16-bit)     ≈ 0.6 GB
+ KV cache @ 1024 ctx, batch 1              ≈ 0.3-0.6 GB
+ activations for 576 visual tokens         ≈ 0.2-0.4 GB
----------------------------------------------------------
                                     total  ≈ 4.7-5.7 GB   > 4 GB  ✗
```

Even the most aggressive split (`device_map` with 4-bit LM + everything else on CPU) leaves too little for KV cache and vision activations, and bitsandbytes' CUDA kernels + PyTorch context alone consume several hundred MB before the model loads. `[A]` We should **verify empirically once** (a 5-minute test), but we must plan for "GPU cannot host the LM".

### 3.4 CPU inference throughput — order of magnitude `[D]`

Decoding is bandwidth-bound: time/token ≈ (bytes read per token) ÷ (effective bandwidth).

| Precision | Bytes/token-pass | Effective BW 40 GB/s | Bound | Realistic (30–50 % of bound) `[A]` |
|---|---|---|---|---|
| bf16 | ~14.5 GB | 40 GB/s | 0.36 s | **≈1–1.4 tok/s** |
| int8 | ~7.3 GB | 40 GB/s | 0.18 s | **≈1.8–2.8 tok/s** |
| **q4_K_M / NF4** | ~4.0 GB | 40 GB/s | 0.10 s | **≈3–5 tok/s** |

Extrapolated wall-clock for evaluation `[D]` (≈30 output tokens/item, ignoring prefill; prefill of 576 visual tokens adds measurable but smaller cost):

| Test set | QA items | q4 estimate |
|---|---|---|
| IU-Xray | 2,573 | ≈5–7 h |
| MIMIC-CXR | 3,470 | ≈7–10 h |
| Harvard-FairVLMed | 4,285 | ≈9–12 h |
| PMC-OA | 1,994 | ≈4–6 h |
| Quilt-1M | 3,124 | ≈6–9 h |
| **All five** | **15,446** | **≈1.5–2 days continuous, plus RAG variants ×2–3** |

So a *single* full pass over one test set is an overnight job; the paper's 10-row baseline × 5-dataset matrix is ~2–3 weeks of continuous laptop time. **This is why T1 must be a subset.**

### 3.5 Quantization & offload: what is truly supported

| Path | Support | Fidelity risk |
|---|---|---|
| `bitsandbytes` NF4/INT8 via the repo's own `builder.py` (`load_4bit=True`) | ✅ code already exists in-tree | 4-bit changes logits; AUROC via token probabilities becomes precision-sensitive. Must be *stated*, not hidden |
| GGUF via llama.cpp (`llava_surgery_v2.py` + `convert_image_encoder_to_gguf.py`, chat template = **vicuna** for llava-1.5) | ✅ documented path for `llava-1.5`+Mistral architectures; **no published LLaVA-Med GGUF** `[U]` | Conversion is our own surgery → a real correctness risk; also bypasses HF `LogitsProcessor`s, so any decoding-baseline reproduction (DoLa/VCD/OPERA) becomes harder |
| `accelerate` `device_map="auto"` + `max_memory={0:"3GiB","cpu":"12GiB"}` | ✅ | Layer-split offload over PCIe → throughput drops further (est. 0.5–1.5 tok/s) `[A]` |
| QLoRA **training** on 4 GB | ❌ | Weights 4-bit (~4 GB) leave nothing for activations/optimizer; LoRA r=128 adds ~0.16 B trainable params (~0.6 GB + Adam 2.4 GB fp32) `[D]` → needs ≥16 GB |
| `flash-attn` | ⚠️ compiles for sm_86 but needs nvcc + 20–60 min build `[A]`, and is pointless at 4 GB | Use SDPA |

### 3.6 Phase 2 conclusion

- **Fully realistic:** retriever base + fine-tuning, domain-ID module, FAISS index build/search, all retrieval-side evaluation, all CPU-side metric computation.
- **Realistic only as slow CPU quantized inference:** LLaVA-Med-1.5 forward passes.
- **Not realistic at all:** fp16 GPU serving, RAG-PT training, multi-baseline reproduction matrices, DICOM-scale storage.

---

## 4. Phase 3 — Feature-by-feature reproduction matrix

### 4.1 Feature matrix

Classification uses the requested five buckets. Where a feature is blocked for more than one reason, both are named — the primary blocker is listed first.

| ID | Feature (paper location) | Classification | Why — and the gap that forces it |
|---|---|---|---|
| **F1** | Domain identification module (BiomedCLIP fine-tune) §3.1 | **Reproducible with optimization** | Recipe is stated but **no code, no labels, no reported accuracy**. We must define the label set (3 classes from the retriever corpora), the head, and the split. Model is small (196 M) → fits 4 GB. Reproducible *in intent*, not bit-exact |
| **F2** | Domain-aware retriever routing at inference §3.1 | **Reproducible with optimization** | Pure glue code; depends on F1 quality |
| **F3** | Radiology retriever fine-tune (Eq. 2) | **Reproducible with optimization** + **Requires restricted dataset access** | Code ✅, data annotations ✅, but 3,000/4,034 pairs are MIMIC → PhysioNet credentialing. Batch 512→32 + accum |
| **F4** | Ophthalmology retriever fine-tune | **Reproducible with optimization** | 7,000 Harvard pairs; only licence (NC-ND) applies. **Best first target** |
| **F5** | Pathology retriever fine-tune | **Requires restricted dataset access** | 3,000/5,000 pairs are Quilt-1M → gated terms. PMC-OA half is public |
| **F6** | Adaptive context selection (§3.2, Fig. 2) | **Reproducible with optimization** | Released code implements a *different* rule (F6 in §2.2). Must implement paper's `log(S_i/S_{i+1}) > γ`; γ must be re-tuned (paper never gives its value) |
| **F7** | Preference-pair construction (Alg. 1, Eq. 3) | **Requires external compute** | Needs 3–4 seven-billion-param inference passes per training sample **plus** the lowest-similarity-image lookup **plus** diffusion noise. On CPU this is ~10⁴ GPU-hours-equivalent `[D]`; code absent anyway |
| **F8** | Released preference datasets (𝒟_cm, 𝒟_oa¹, 𝒟_oa²) as shipped | **Directly reproducible** (with a caveat) | Files exist and load. **Caveat:** counts disagree with Table 6 (see §4.2), and `image_root` must be remapped |
| **F9** | Two-stage RAG-PT / DPO LoRA r=128 (Eq. 4) | **Requires external compute** | Paper used 4×A6000 48 GB; ZeRO-3 across 4 ranks; est. ≥16 GB even with QLoRA `[D]`. Single biggest blocker |
| **F10** | LLaVA-Med-1.5 no-RAG baseline | **Reproducible with optimization** | 4-bit CPU; slow but possible on subsets |
| **F11** | End-to-end MMed-RAG inference (RAG + RAG-PT model) | **Requires external compute** → then **Not currently reproducible** for exact scores | Needs F9's output; **no checkpoint exists**, so the paper's trained policy cannot be obtained, only approximated |
| **F12** | Metrics: Acc, F1, AUROC, BLEU, ROUGE-L, METEOR (§5.1) | **Reproducible with optimization** | Libraries are trivial (sklearn/sacrebleu/rouge-score/nltk). **Undefined conventions** are the real problem: how is AUROC obtained from a generative yes/no model (token probability? verbalized? string match)? Paper silent → we must publish our protocol and a sensitivity analysis |
| **F13** | Copy-Reference (CR) & Over-Reliance (OR) rates (§3.3, Fig. 3, Table 14) | **Reproducible with optimization** | No code; definitions are described qualitatively (swap image, add retrieval, count flips). Our reconstruction will be an *interpretation* → must be stated as such |
| **F14** | Attention-map analysis (Fig. 4) | **Reproducible with optimization** | Needs attention weights (eager/SDPA, not flash-attn) and 576 visual-token bookkeeping; CPU-heavy but possible |
| **F15** | MIMIC-CXR test set (700 imgs / 3,470 QA) | **Requires restricted dataset access** | Credentialed + DUA; no redistribution of derived samples |
| **F16** | Quilt-1M corpus & test | **Requires restricted dataset access** | Gated form / Zenodo terms |
| **F17** | Baselines: Med-Flamingo, MedVInT, RadFM, miniGPT-Med, Quilt-LLaVA, RetinaVLM, MedDr, FactMM-RAG | **Not currently reproducible** | Require their own large checkpoints/data; several are ≥7 B and cannot be served here; reproducing the full matrix is a multi-GPU programme, not a feasibility step |
| **F18** | Decoding baselines: greedy, beam, DoLa, VCD, OPERA | **Reproducible with optimization** | All are logits manipulations on the same backbone; feasible in principle, but interacting badly with 4-bit/GGUF paths (`[A]`) |
| **F19** | RULE baseline (most important RAG baseline) | **Reproducible with optimization** | Sibling repo `richard-peng-xia/RULE` is public and shares authorship/code lineage; its DPO part hits the same compute wall as F9 |
| **F20** | Theoretical analysis, Thm 4.1/4.2 (Def. 4.1 weight) | **Directly reproducible** | Toy linear/Gaussian experiments on CPU can verify the qualitative claims; the proofs are analytic |
| **F21** | Cross-domain transfer to LITE / CRW (Table 13) | **Not currently reproducible** | Different model, different data, outside medical scope; drop from scope |
| **F22** | External validation on PubMedVision (Table 16) | **Requires restricted dataset access** | Large public-but-heavy corpus; low marginal value here |
| **F23** | QA generation from reports via GPT-4 (Table 9 prompts) | **Not currently reproducible** | Paid API prohibited. **Mitigation:** the paper's QA sets are already released — we never need to regenerate them for reproduction |

### 4.2 Paper ↔ code ↔ data discrepancies (fidelity ledger)

These are not nitpicks; each one changes what a "successful reproduction" means. All `[V]`.

| # | Item | Paper | Code / data | Impact |
|---|---|---|---|---|
| D1 | Retriever text encoder | BioClinicalBERT (A.1.2, §5.1) | vanilla CLIP text transformer, ctx 77 (`open_clip_config.json`) | Long reports truncated at 77 tokens; retriever ≠ paper's |
| D2 | Adaptive-k rule | `u_i = log(S_i/S_{i+1}) > γ` | `S_1/S_i < threshold` (`--clip_threshold 1.5`) | Different selection statistics; must implement both |
| D3 | Unrelated-image noise | lowest-similarity image + diffusion (Eq. 3) | Gaussian noise σ=1 on the **same** image; `add_diffusion_noise` defined but **never called** | The released RAG-PT data/code does not implement the paper's cross-modality objective as written |
| D4 | Retriever lr / batch | lr 1e-3, batch 32 (§5.1) **vs** lr 1e-4, batch 512 (A.1.2, script) | script = 1e-4 / 512 | Paper internally inconsistent; follow the script |
| D5 | Retriever training time | "20 hours on one A100 80G" **and** "roughly 3 hours" on 4×A6000, same appendix | — | Cannot be used to budget; measure ourselves |
| D6 | Ophthalmology RAG-PT size | Table 6/7: 3,247 (both VQA and RG rows — implausible) | released `harvard_vqa` 1,854 + `harvard_report` 427 = **2,281** | ~30 % of the claimed ophthalmology preference data is missing *or* the table is wrong |
| D7 | PMC-OA vs Quilt-1M counts | Table 8: images 530/559, QA 3,124/1,994 | released: VQA **1,994** (PMC) / **3,124** (Quilt); report images **800** / **1,000** | Columns appear swapped, and report-task image counts exceed the table. Verify before trusting Table 8 |
| D8 | "Whole data released" (README, 10/20/2024) | — | `data/` = 56 MB of annotations; **no images**, no QA-generation code, no domain labels | Datasets must be re-fetched and re-aligned by us |
| D9 | Stage schedule | "first phase 3 epochs, second phase 1 epoch" (A.1.2) | one optimizer run, `--num_train_epochs 3`, subsets concatenated | Training-dynamics claim unverified; decide explicitly in our implementation |
| D10 | Repo hygiene | — | `train_dpo_2stages.py` contains a **hardcoded W&B API key**; local absolute paths in every JSON | Never reuse that key; treat as leaked. Path remapping is mandatory |

### 4.3 What "reproducible" therefore means, precisely

We can credibly claim:
1. **Architectural reproduction** — same three modules, same base models, same losses, same data.
2. **Directional reproduction** — DR/RCS/RAG-PT each improving factuality, with effect sizes in the paper's ballpark `[A]`.
3. **Retrieval-level reproduction with new, sharper metrics** — Recall@k, MRR, domain-ID accuracy, γ-sweep behaviour — where we can actually beat the paper's reporting granularity.

We cannot credibly claim **absolute-score reproduction of Tables 1–3**, and should say so in any write-up.

---

## 5. Proposed technology stack

| Layer | Choice | Version pin | Rationale |
|---|---|---|---|
| Frontend | React 18 + TypeScript 5, Vite, TanStack Query, Tailwind, Recharts/visx, `react-plotly` for embedding views | — | Fast dev; no SSR needed for an internal research UI |
| Backend | Python 3.10 + FastAPI + Pydantic v2 + Uvicorn | py3.10 (matches repo) | The ML stack is Python; 3.10 avoids wheel gaps for the pinned torch |
| DB | PostgreSQL 15 | — | Relational fits runs/artifacts/provenance; `JSONB` for flexible payloads |
| Vector | FAISS (`IndexFlatIP`, + optional `IVF-Flat` for scale tests) | faiss-cpu | See §7.2 — **note:** the paper uses brute-force matmul, so `IndexFlatIP` is required for fidelity |
| ML | PyTorch 2.1.2+cu118 (legacy train env) / 2.x CPU (inference env), `open_clip_torch==2.29.0`, `transformers==4.33.0`, `peft`, `bitsandbytes` | two isolated envs | Version conflicts: repo pins transformers 4.33; modern bnb wants newer torch. Isolate (§8.5) |
| Eval | `scikit-learn`, `sacrebleu`, `rouge-score`, `nltk` (METEOR), `scipy`, `statsmodels` | — | Exact libraries behind the paper's six metrics |
| Serving infra | `docker compose` (postgres, api, worker, web), `prometheus` + `grafana`, `structlog` | — | Reproducible local stack, no cloud |
| Tooling | `uv`/`pip-tools`, `pnpm`, `pytest`, `vitest`, `ruff`, `mypy`, `pre-commit`, `Makefile` | — | — |

**Two-environment rule** (important, `[A]`): the *training* environment must be the repo's pinned legacy stack (torch 2.1.2/cu118, transformers 4.33) so DeepSpeed/LLaVA code runs unmodified; the *serving* environment should be a modern CPU-capable stack for quantized inference. Do not try to satisfy both in one env — that is the classic way to lose a week.

---

## 6. Phase 4 — Proposed software architecture

### 6.1 Architecture diagram

```mermaid
flowchart TB
    subgraph UI["Frontend — React + TypeScript"]
        A1[Case Workspace<br/>upload image + question]
        A2[Evidence Inspector<br/>retrieved reports, CLIP scores,<br/>adaptive-k truncation point]
        A3[Explainability Panel<br/>attention over patches,<br/>leave-one-evidence-out deltas]
        A4[Eval Dashboard<br/>runs, metrics, ablations, drift]
        A5[Embedding Explorer<br/>UMAP of joint space]
    end

    subgraph API["FastAPI Gateway"]
        B1[REST /v1<br/>queries, retrieval, evals, admin]
        B2[SSE stream<br/>token-by-token answers]
        B3[Artifact & provenance service]
    end

    subgraph ORCH["Pipeline Orchestrator"]
        C1[Domain Identification<br/>BiomedCLIP + head]
        C2[Retriever Router]
        C3[Adaptive-k Selector<br/>paper rule + code rule]
        C4[Prompt Assembler<br/>templates from Appendix A]
        C5[Generation Client]
        C6[Post-hoc Explanation<br/>LOME, attention capture]
    end

    subgraph MODELS["Model Workers — isolated processes"]
        M1[domainid-worker<br/>GPU fp16, ~0.4 GB]
        M2[retriever-worker x3<br/>radiology / pathology / ophthalmology<br/>GPU fp16, ~0.25 GB each]
        M3[llm-worker<br/>LLaVA-Med-1.5 4-bit<br/>CPU (GPU if available)]
    end

    subgraph DATA["Storage"]
        D1[(PostgreSQL<br/>provenance, runs, metrics)]
        D2[(FAISS IndexFlatIP<br/>per-domain embeddings)]
        D3[Artifact Store<br/>images, manifests, checkpoints,<br/>predictions, eval outputs]
    end

    subgraph EVAL["Evaluation Module — Python"]
        E1[Held-out runners<br/>VQA / RG]
        E2[Metric engines<br/>Acc/F1/AUROC, BLEU/ROUGE/METEOR]
        E3[Misalignment probes<br/>CR-rate, OR-rate, confidence]
        E4[Statistics<br/>paired bootstrap, CIs]
    end

    A1 --> B1
    A2 --> B1
    A3 --> B1
    A4 --> B1
    A5 --> B1
    B1 --> ORCH
    B2 --> ORCH
    ORCH --> M1 --> C2 --> M2 --> C3 --> C4 --> C5 --> M3
    C5 --> C6 --> B2
    ORCH <--> D1
    C2 <--> D2
    C6 <--> D3
    E1 --> ORCH
    E1 --> E2 --> E3 --> E4 --> D1
    B3 <--> D3
```

ASCII fallback (for terminals/PDF):

```
React SPA ──HTTP/SSE──> FastAPI ──> Orchestrator ──> [domainid] → [retriever x3] → [adaptive-k] → [prompt] → [llm] → [explain]
                            │                │                                                    │
                            ├──> PostgreSQL (provenance, runs, metrics)                          │
                            ├──> FAISS IndexFlatIP (per-domain)                                  │
                            └──> Artifact store (images, ckpts, predictions, eval JSON)
Evaluation module: runners → metrics → misalignment probes → statistics → PostgreSQL
```

### 6.2 Component responsibilities

| Component | Owns | Must never do |
|---|---|---|
| **API gateway** | Auth, request validation, SSE streaming, rate limits, OpenAPI schema | Load models in-process |
| **Orchestrator** | Pipeline DAG, timeouts, retries, per-stage telemetry, deterministic prompt assembly | Contain model weights |
| **Model workers** | Exactly one model each; chunked batching; health/readiness; graceful OOM fallback | Share a CUDA context with another model |
| **Retriever router** | Domain label → checkpoint → correct FAISS shard; enforces corpus/eval disjointness | Read the test corpus for retrieval |
| **Adaptive-k selector** | Implements **both** γ-rule (paper) and threshold-rule (code) behind one interface | Hardcode k |
| **Explanation service** | LOME ablation, attention capture, score decomposition, persisted artifacts | Re-run generation silently (must be tied to `generation_id`) |
| **Evaluation module** | Dataset pinning, metric protocols, bootstrap CIs, run manifests | Mutate ground truth |
| **Artifact store** | Content-addressed blobs + `sha256` manifests | Serve mutable paths |

### 6.3 API design

```
# ── Inference ─────────────────────────────────────────────────────────────
POST /v1/sessions                                   -> {session_id}
POST /v1/query                                      # multipart: image + JSON body
     body: {session_id, question, domain: "auto"|"radiology"|..., k_policy: "adaptive"|"fixed"|"paper-log",
            k: int?, gamma: float?, temperature: 0.0, max_new_tokens: 256, explain: bool}
     200:  {answer_id, answer, domain:{label,confidence,probs},
            evidence:[{rank, report_id, score, ratio_to_top1, log_ratio_prev, kept}],
            k_selected:int, truncated_at:int|null, citations:[{evidence_rank, spans:[[s,e]]}],
            confidence:{mean_logprob, verbalized|null, self_consistency},
            timings:{domain_ms, retrieve_ms, prefill_ms, decode_ms, tokens_out},
            model:{llm_id, llm_quant, retriever_id, git_sha, seed}}
POST /v1/answer/{answer_id}/explain                  -> {attention_over_patches, lome:[{rank, delta_prob}], score_decomposition}
GET  /v1/answers?session_id=...                      -> list

# ── Retrieval ─────────────────────────────────────────────────────────────
POST /v1/retrieve        {image, domain?, k, k_policy, gamma?} -> evidence[]  (no LLM call)
GET  /v1/domains                                             -> [{label, checkpoint_id, corpus_size, index_sha}]
POST /v1/index/build     {domain, retriever_id, force:bool}   -> {job_id}
GET  /v1/index/status/{job_id}

# ── Evaluation ────────────────────────────────────────────────────────────
POST /v1/eval/runs       {name, dataset, split, task:"vqa"|"rg", n_samples?, sample_ids?,
                          variant: "no_rag"|"fixed_k"|"adaptive"|"paper_log"|"dpo", seed, model_ids}
GET  /v1/eval/runs/{id}                     -> {status, metrics:{acc,f1,auroc,bleu,none...}, ci:{...}, cr_rate, or_rate}
GET  /v1/eval/runs/{id}/samples?limit=      -> per-sample predictions + evidence + confidences
GET  /v1/eval/compare?runs=a,b              -> {paired_bootstrap:{metric, delta, p, ci}}

# ── Admin / ops ───────────────────────────────────────────────────────────
GET  /v1/models            -> registry with sizes, precision, device, loaded_at, vram_rss
POST /v1/models/{id}/load  |  /unload
GET  /v1/datasets          -> manifests: license, sha256, access_class, n_items, split hashes
GET  /v1/capabilities      -> {gpu, vram_free, llm_precision, est_tok_per_s}
GET  /healthz  /readyz  /metrics (Prometheus)
```

Design rules: **the retrieval path is a first-class endpoint** (so T0 is fully exercisable without the LLM); every response is signed with a provenance block (model ids, git SHA, index SHA, seed, decode params) so any number can be traced to an artifact; `k_policy` makes the paper/code discrepancy a *runtime switch*, not a fork.

### 6.4 Database schema (PostgreSQL)

```sql
-- ── provenance & registry ────────────────────────────────────────────────
CREATE TABLE model_registry (
  id                 TEXT PRIMARY KEY,              -- e.g. 'llava-med-1.5__nf4'
  family             TEXT NOT NULL,                 -- llm | retriever | domain_id
  hf_id              TEXT NOT NULL,
  revision           TEXT,                          -- git/hub revision
  precision          TEXT NOT NULL,                 -- bf16 | int8 | nf4 | gguf_q4km
  params             BIGINT,
  disk_bytes         BIGINT,
  license            TEXT,
  metadata           JSONB NOT NULL DEFAULT '{}',
  created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE datasets (
  id                 SERIAL PRIMARY KEY,
  name               TEXT NOT NULL,                 -- mimic_cxr_jpg | iu_xray | fairvlmed | pmc_oa | quilt_1m
  version            TEXT NOT NULL,
  access_class       TEXT NOT NULL CHECK (access_class IN ('public','licensed','gated','credentialed')),
  license            TEXT,
  n_images           INT,
  sha256_manifest    TEXT,
  root_path          TEXT NOT NULL,
  onboarding_notes   TEXT,
  UNIQUE (name, version)
);

CREATE TABLE dataset_splits (
  id                 SERIAL PRIMARY KEY,
  dataset_id         INT NOT NULL REFERENCES datasets(id),
  name               TEXT NOT NULL,                 -- train | val | test | retriever_corpus | dpo_pool
  role               TEXT NOT NULL CHECK (role IN ('retriever_corpus','dpo_pool','test')),
  n_items            INT NOT NULL,
  id_list_sha256     TEXT NOT NULL,                 -- guarantees corpus/eval disjointness
  UNIQUE (dataset_id, name)
);

CREATE TABLE images (
  id                 BIGSERIAL PRIMARY KEY,
  dataset_id         INT NOT NULL REFERENCES datasets(id),
  rel_path           TEXT NOT NULL,                 -- relative to datasets.root_path
  sha256             TEXT,
  width              INT, height INT,
  meta               JSONB,
  UNIQUE (dataset_id, rel_path)
);

CREATE TABLE reports (
  id                 BIGSERIAL PRIMARY KEY,
  dataset_id         INT NOT NULL REFERENCES datasets(id),
  image_id           BIGINT REFERENCES images(id),
  text               TEXT NOT NULL,
  split_id           INT REFERENCES dataset_splits(id),
  meta               JSONB
);

-- ── retrieval subsystem ──────────────────────────────────────────────────
CREATE TABLE retrievers (
  id                 TEXT PRIMARY KEY,              -- 'ret__ophthalmology__v1'
  domain             TEXT NOT NULL CHECK (domain IN ('radiology','pathology','ophthalmology')),
  model_registry_id  TEXT NOT NULL REFERENCES model_registry(id),
  base_hf_id         TEXT NOT NULL,
  train_json_sha256  TEXT NOT NULL,
  metrics            JSONB,                         -- recall@1/5/10, mrr, val loss
  trained_at         TIMESTAMPTZ
);

CREATE TABLE faiss_indexes (
  id                 TEXT PRIMARY KEY,
  domain             TEXT NOT NULL,
  retriever_id       TEXT NOT NULL REFERENCES retrievers(id),
  index_type         TEXT NOT NULL,                 -- IndexFlatIP (exact)
  dim                INT NOT NULL,
  n_vectors          INT NOT NULL,
  file_path          TEXT NOT NULL,
  sha256             TEXT NOT NULL,
  built_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE corpus_entries (        -- one row per retrievable report
  id                 BIGSERIAL PRIMARY KEY,
  domain             TEXT NOT NULL,
  report_id          BIGINT NOT NULL REFERENCES reports(id),
  embedding_ref      BIGINT NOT NULL,               -- row offset into FAISS index
  UNIQUE (domain, report_id)
);

-- ── inference ────────────────────────────────────────────────────────────
CREATE TABLE queries (
  id                 UUID PRIMARY KEY,
  session_id         UUID,
  image_id           BIGINT REFERENCES images(id),
  question           TEXT NOT NULL,
  task               TEXT NOT NULL DEFAULT 'vqa',   -- vqa | report_generation
  created_at         TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE domain_predictions (
  query_id           UUID PRIMARY KEY REFERENCES queries(id),
  domain_id_model    TEXT NOT NULL REFERENCES model_registry(id),
  label              TEXT NOT NULL,
  confidence         DOUBLE PRECISION NOT NULL,
  probs              JSONB NOT NULL
);

CREATE TABLE retrievals (
  id                 BIGSERIAL PRIMARY KEY,
  query_id           UUID NOT NULL REFERENCES queries(id),
  domain             TEXT NOT NULL,
  k_policy           TEXT NOT NULL,                 -- adaptive | fixed | paper_log
  k_requested        INT,
  k_selected         INT,
  gamma              DOUBLE PRECISION,
  truncated_at       INT,
  index_id           TEXT NOT NULL REFERENCES faiss_indexes(id),
  latency_ms         INT
);

CREATE TABLE retrieval_hits (
  retrieval_id       BIGINT NOT NULL REFERENCES retrievals(id) ON DELETE CASCADE,
  rank               INT NOT NULL,
  corpus_entry_id    BIGINT NOT NULL REFERENCES corpus_entries(id),
  score              DOUBLE PRECISION NOT NULL,
  ratio_to_top1      DOUBLE PRECISION,
  log_ratio_prev     DOUBLE PRECISION,
  kept               BOOLEAN NOT NULL,
  PRIMARY KEY (retrieval_id, rank)
);

CREATE TABLE generations (
  id                 UUID PRIMARY KEY,
  query_id           UUID NOT NULL REFERENCES queries(id),
  retrieval_id       BIGINT REFERENCES retrievals(id),
  variant            TEXT NOT NULL,                 -- no_rag | rag | rag_dpo
  llm_model_id       TEXT NOT NULL REFERENCES model_registry(id),
  answer             TEXT NOT NULL,
  decode_params      JSONB NOT NULL,
  mean_logprob       DOUBLE PRECISION,
  tokens_out         INT,
  prefill_ms         INT, decode_ms INT,
  seed               BIGINT,
  created_at         TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE evidence_citations (
  generation_id      UUID NOT NULL REFERENCES generations(id) ON DELETE CASCADE,
  retrieval_rank     INT NOT NULL,
  span_start         INT, span_end INT,
  PRIMARY KEY (generation_id, retrieval_rank, span_start)
);

CREATE TABLE explanations (
  id                 BIGSERIAL PRIMARY KEY,
  generation_id      UUID NOT NULL REFERENCES generations(id),
  kind               TEXT NOT NULL,                 -- attention | lome | score_decomp
  payload_path       TEXT NOT NULL,                 -- artifact store
  created_at         TIMESTAMPTZ DEFAULT now()
);

-- ── evaluation ───────────────────────────────────────────────────────────
CREATE TABLE eval_runs (
  id                 UUID PRIMARY KEY,
  name               TEXT NOT NULL,
  dataset_id         INT NOT NULL REFERENCES datasets(id),
  split_id           INT NOT NULL REFERENCES dataset_splits(id),
  task               TEXT NOT NULL,
  variant            TEXT NOT NULL,
  config             JSONB NOT NULL,                -- models, k policy, gamma, seed, n_samples
  git_sha            TEXT,
  status             TEXT NOT NULL DEFAULT 'queued',
  started_at         TIMESTAMPTZ, finished_at TIMESTAMPTZ
);

CREATE TABLE eval_samples (
  run_id             UUID NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
  sample_key         TEXT NOT NULL,                 -- dataset-stable id
  prediction         TEXT,
  reference          TEXT NOT NULL,
  correct            BOOLEAN,
  confidence         DOUBLE PRECISION,
  domain_label       TEXT,
  evidence_ranks     INT[],
  latency_ms         INT,
  PRIMARY KEY (run_id, sample_key)
);

CREATE TABLE eval_metrics (
  run_id             UUID NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
  metric             TEXT NOT NULL,
  value              DOUBLE PRECISION NOT NULL,
  ci_low             DOUBLE PRECISION, ci_high DOUBLE PRECISION,
  n                  INT,
  protocol           TEXT,                          -- e.g. 'auroc=token_prob_yes'
  PRIMARY KEY (run_id, metric)
);

CREATE TABLE system_metrics (      -- monitoring, also mirrored to Prometheus
  ts                 TIMESTAMPTZ NOT NULL DEFAULT now(),
  host               TEXT, component TEXT,
  vram_used_mb       INT, rss_mb INT,
  tokens_per_s       DOUBLE PRECISION,
  latency_ms         INT,
  detail             JSONB
);

CREATE INDEX ON retrieval_hits (retrieval_id, kept);
CREATE INDEX ON eval_samples (run_id, correct);
CREATE INDEX ON system_metrics (ts);
```

### 6.5 Model loading strategy

Non-negotiable rules, driven by the 4 GB constraint:

1. **One model per process.** CLIP/ResNet + a 7 B LM in one process will fragment VRAM; workers are separate OS processes behind a small RPC/HTTP pool.
2. **Tiered placement policy** (config-driven, so the same code runs on the laptop and on a rented GPU):

```yaml
devices:
  domain_id:  { device: cuda, precision: fp16, max_bytes: 700MB }
  retriever:  { device: cuda, precision: fp16, max_bytes: 400MB, max_live: 1 }   # LRU across 3 domains
  llm:        { device: cpu,  precision: nf4,  max_bytes: 6GB,  allow_gpu_offload: 3GB }
budgets:
  gpu_total: 4GB            # overridden by capability probe
  reserve_headroom: 512MB   # never allocate the last 512 MB
```
3. **Capability probe at startup** (`/v1/capabilities`): query free VRAM, pick precision, publish estimated tok/s. Refuse to start the LLM worker on CUDA if the probe says it won't fit — fail loudly, not with an OOM mid-request.
4. **Lazy + warm**: retriever checkpoints load on first use per domain and are LRU-evicted; the LLM is optionally pre-warmed (`--warm-llm`) because a cold 4-bit CPU load costs tens of seconds `[A]`.
5. **Determinism:** greedy decoding by default; seeds recorded; no request-time network access (all weights local, `HF_HUB_OFFLINE=1`).
6. **LoRA handling:** if/when we obtain RAG-PT adapters, merge to the base with the repo's `scripts/merge_lora_weights.py` **once**, then treat the merged model as an immutable registry artifact — never load PEFT adapters at request time.
7. **Graceful degradation:** if GPU is busy (e.g. an eval running), route the retriever to CPU rather than queueing indefinitely; surface this in the response provenance.

### 6.6 Dataset handling strategy

1. **Manifests, not paths.** Each dataset gets `datasets/<name>/manifest.yaml`: source URL, licence, `access_class`, expected file counts, `sha256` of the annotation file, and a `path_map` (regex) that rewrites the authors' `/home/wenhao/...` prefixes to local roots.
2. **Annotation is the source of truth.** We never regenerate `data/`; we copy the upstream JSONs into an immutable, checksummed `data/annotations@<commit>/` directory and diff counts against Table 6–8 automatically (this is how D6/D7 get caught in CI rather than after a week of training).
3. **Access-class gate.** `credentialed` (MIMIC) and `gated` (Quilt-1M) datasets require an explicit `ACK_ACCESS=1` plus a recorded attestation row (who/when/agreement id) before any ingest job runs.
4. **Disjointness invariant.** `dataset_splits.id_list_sha256` for `retriever_corpus`, `dpo_pool`, and `test` are asserted pairwise-disjoint at ingest; a violation aborts the build. (Paper/appendix require exactly this — issue #34.)
5. **Image normalisation.** Harvard arrives as `.npz` (`slo_fundus` array) → convert once to JPEG and record the conversion hash; retrieval uses 224 px/CLIP normalisation, the LVLM uses 336 px + `pad` to square with the processor's mean, exactly as in the repo.
6. **Cherry-picking to control storage.** MIMIC and Quilt are huge; we only need 3,000 + 700 (MIMIC) and 3,000 + 1,000 (Quilt) images. MIMIC is organised per subject (`pXX/pXXXXXXXX/sXXXXXXXX/…`), so per-subject partial download is practical; Quilt and PMC-OA ship as single archives, so partial fetch is **not** practical → budget the full 36 GB / 28.8 GB. `[A]`
7. **No derived-data redistribution.** Predictions, per-sample outputs and any GPT-free QA derivatives from MIMIC/FairVLMed stay in a gated artifact store; public artifacts are code + aggregate metrics only (§11 R7).
8. **Open-data-first ordering:** ophthalmology (Harvard only) is fully exercisable before MIMIC/Quilt arrive — this drives the roadmap.

### 6.7 Local development strategy

| Concern | Approach |
|---|---|
| Envs | `envs/train.legacy` (repo pins: py3.10, torch 2.1.2+cu118, transformers 4.33) and `envs/serve` (py3.10, torch-cpu or cu12x, bnb, pydantic 2). `uv pip compile` from two lock files; never mix |
| Services | `docker compose up` for postgres + api + worker + web + prometheus; models mounted read-only from `~/.cache/mmarag/` |
| Data root | `$MMARAG_DATA=/mnt/ssd/mmarag` (512 GB SSD, ext4/btrfs), `$MMARAG_ARTIFACTS` separate so a full disk can't corrupt the DB |
| GPU hygiene | `prime-run` / `__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia` on Fedora Optimus; pin one GPU at a time; `CUDA_VISIBLE_DEVICES=0` in workers |
| Tests | `pytest` unit tests on **tiny fixtures** (2 images per domain, frozen expected logits) so CI never needs a GPU; golden-file tests for prompt assembly and for the two adaptive-k rules |
| Reproducibility | Every artifact keyed by `(git_sha, dataset manifest sha, model revision, config sha)`; `make reproduce RUN=<id>` re-executes from that key |
| Smoke ladder | `make smoke-retrieval` (minutes, CPU) → `make smoke-llm` (1 image, 4-bit, ~1 min) → `make eval-subset N=50` → full runs |
| Observability | structured JSON logs, Prometheus counters/histograms per stage, `/metrics`, and an `eval_runs` row for every batch job so nothing runs unrecorded |

---

## 7. Phase 5 — Additional contributions (extensions beyond the paper)

The rule applied here: **anything the paper already does is not an extension.** The CR/OR rates, the score-gap figure and the attention maps are *paper artifacts*; our contribution is to turn them into first-class, per-sample, statistically-quantified, interactive system features.

### 7.1 Extension ledger

| # | Extension | Paper baseline (what exists) | Our delta | Why it matters | Local feasibility |
|---|---|---|---|---|---|
| **X1** | **Retrieval explainability** | Paper reports only k and aggregate gains; Fig. 2 shows a score plot | Per-answer **evidence ledger**: score, ratio-to-top-1, consecutive log-ratio, keep/drop decision per rank; **leave-one-evidence-out (LOME)** ablation giving ΔP(answer) per retrieved report; cross-attention rollout over 576 patches; citation spans in the output | Turns "RAG helped by 17.9 %" into "this sentence rests on evidence #2, and removing it flips the answer" — the first thing a clinician or reviewer asks | ✅ fully local (extra forward passes only) |
| **X2** | **Confidence-aware responses** | Paper: none (accuracy only) | Calibrated confidence = f(mean token logprob, self-consistency over N samples, verbalized confidence, retrieval margin `S_1−S_k`); **reliability diagrams + ECE**; **conformal yes/no prediction sets** with a guaranteed coverage level; abstention policy when `confidence < τ` or `domain-ID confidence < τ_d` | The paper maximizes factuality; we make the system *know when it doesn't know* — the difference between a benchmark result and a triage aid | ✅ local (N× inference; N=3–5 on subsets) |
| **X3** | **Hallucination evaluation** | Paper: single CR-rate (28.19 %) and OR-rate (8.38 %) aggregates (Fig. 3, Table 14) | Per-sample CR/OR with **bootstrap CIs**, stratified by domain/dataset/answer-type; **entailment-based factuality** (NLI cross-encoder: does the answer contradict the image's reference report?); contradiction-vs-omission breakdown; hallucination rate vs. retrieval quality correlation | Single aggregates hide catastrophic per-slice failure; CIs make "43.8 % improvement" falsifiable | ✅ local (CPU NLI is cheap) |
| **X4** | **Retrieval visualization** | Paper: static Fig. 2 (score-gap) and t-SNE absent | Interactive **joint-embedding explorer** (image/text vectors, per-domain), **k-NN neighbourhood cards** with the retrieved images themselves, **γ-sweep simulator** showing k-selected vs accuracy, **domain-ID confusion matrix** and its errors | Makes the domain-aware mechanism auditable, and exposes the D2 rule discrepancy visually | ✅ local (FAISS + UMAP) |
| **X5** | **Baseline vs MMed-RAG comparison harness** | Paper: fixed table, one config per row | Config-driven **ablation matrix** (`no_rag` / `fixed_k` / `adaptive_threshold` / `adaptive_loggamma` / `+domain_router` / `+DPO`), **paired bootstrap significance** across shared samples, per-domain breakdown, cost columns (latency, tokens, VRAM), immutable run registry | Converts a table into a *reproducible experiment engine*; also lets us quantify the D2/D3 discrepancies | ✅ local for retrieval + no-RAG rows; DPO row needs external compute |
| **X6** | **Performance monitoring** | Paper: none (reports one training time) | Per-stage latency (p50/p95), tokens/s, VRAM/RSS, thermal-throttle detection, index staleness, **retrieval drift** (PSI on score distributions, corpus coverage), answer-drift on a frozen regression set | On a 4 GB laptop, *performance is a correctness concern*: a silent fallback to CPU or int8 changes results | ✅ local (Prometheus/Grafana) |
| **X7** | **Reproducibility infrastructure** | README + 4 shell scripts with `/path/to/...` placeholders | Manifested datasets, checksummed annotations, provenance-signed responses, `make reproduce RUN=…`, CI that diffs annotation counts against the paper's tables | Directly targets the audit's biggest finding (nothing is pinnable in the release) | ✅ local |

### 7.2 Clear separation of contributions

| Claim | Whose |
|---|---|
| Domain-aware retrieval (domain-ID + per-domain retrievers) | **Paper (C1, C2)** |
| Adaptive retrieved-context selection | **Paper (C3)** — we implement two variants and quantify the divergence |
| RAG-based preference fine-tuning (𝒟_cm, 𝒟_oa, Eq. 4) | **Paper (C4, C5)** |
| CR-rate / OR-rate misalignment analysis; attention maps; Fig. 2 score plot | **Paper (as aggregate/static artifacts)** |
| Per-sample evidence ledger, LOME ablation, citation spans | **Ours (X1)** |
| Calibration, conformal sets, abstention | **Ours (X2)** |
| Statistical hallucination evaluation (CIs, NLI entailment, strata) | **Ours (X3)** |
| Interactive embedding/k-NN/γ-sweep explorer | **Ours (X4)** |
| Ablation engine with paired significance and cost accounting | **Ours (X5)** |
| Ops monitoring, drift detection | **Ours (X6)** |
| Manifested, provenance-signed reproducibility layer | **Ours (X7)** |

Honest framing for a paper: our contribution is **measurement and interpretability of a reproduced system on constrained hardware**, not a new RAG algorithm. Claiming otherwise would be misrepresentation.

---

## 8. Phase 6 — Final deliverable sections

### 8.1 Original research architecture (condensed, faithful)

**Three modules, one loop.**

1. **Domain-aware retrieval (§3.1).** `d = ℱ(x_v)` from a BiomedCLIP-derived classifier; route to `ℛ_d`, a contrastively fine-tuned two-tower retriever (ResNet-50 vision, CLIP-text encoder in the released code); return top-k reports `x_r` with scores `S_k`. InfoNCE over image/text similarity matrix `S = V_img/‖V_img‖ · (V_txt/‖V_txt‖)ᵀ` (Eq. 2).
2. **Adaptive context selection (§3.2).** Retrieve up to k, then truncate at the first index where the consecutive log-ratio `u_i = log(S_i/S_{i+1})` exceeds γ (gap-statistic-inspired). Rationale: Fig. 2 shows a sharp score cliff ("nearly top-9"). Fixed-k is the baseline it replaces.
3. **RAG-based preference fine-tuning (§3.3).** Build three preference subsets — `𝒟_cm` (cross-modality: prefer the answer conditioned on the *real* image over the answer conditioned on a corrupted image, given the same retrieval), `𝒟_oa¹` (learn to use retrieval when the model is wrong without it), `𝒟_oa²` (learn *not* to be misled when retrieval is wrong) — then DPO (Eq. 4) with a LoRA-adapted policy, where the negative branch is evaluated on the noisy input `x*`.
4. **Theory (§4).** Defines an image-weight `wt(x_v,π_θ)`, then proves the cross-modality loss *increases* the image's weight (Thm 4.1) and the overall loss increases the weight of useful retrieved text while decreasing it for useless text (Thm 4.2).
5. **Reported results.** VQA: Acc/F1/AUROC on 5 datasets; RG: BLEU/ROUGE-L/METEOR on 3; average +43.8 % factual accuracy (abstract) / +18.5 % VQA, +69.1 % RG (body); CR-rate 55.08 %→28.19 %, OR-rate 43.31 %→8.38 % after MMed-RAG.

### 8.2 Available pretrained resources (the usable half)

| Resource | Size | Access | Use |
|---|---|---|---|
| `microsoft/llava-med-v1.5-mistral-7b` | 15.1 GB | Public (Mistral licence, research-only intent) | Backbone; must be quantized here |
| `hf-hub:thaottn/OpenCLIP-resnet50-CC12M` | 408 MB | Public | Retriever init |
| `microsoft/BiomedCLIP-...-vit_base_patch16_224` | 784 MB | Public | Domain-ID init |
| `openai/clip-vit-large-patch14-336` | ~0.6 GB | Public | Vision tower |
| Released annotations (`data/`) | 56 MB | MIT (repo) | Test sets, retriever pairs, **RAG-PT preference pairs** |
| Public datasets: IU-Xray, PMC-OA | ~1.7 GB `[U]`, 28.8 GB | Public | Radiology (partly), pathology |
| Licensed/gated: Harvard-FairVLMed, Quilt-1M | ~GB-scale `[U]`, 36 GB | CC BY-NC-ND / gated | Ophthalmology; pathology corpus |
| Credentialed: MIMIC-CXR-JPG | very large | PhysioNet DUA | Radiology corpus + test |
| **MMed-RAG trained artefacts** | — | ❌ **do not exist publicly** | — |

### 8.3 Hardware compatibility analysis

| Workload | Requirement `[D]` | 4 GB GPU | 16 GB RAM | Verdict |
|---|---|---|---|---|
| Retriever fine-tune (batch 32, AMP) | ~1.2–1.8 GB | ✅ | ~6 GB | ✅ feasible, hours |
| Domain-ID fine-tune (ViT-B/16, frozen text tower) | ~1.5–2.5 GB | ✅ at batch 16–32 | ~5 GB | ✅ feasible |
| FAISS exact search (16 k × 1024) | <0.1 GB | — | tiny | ✅ trivially |
| LLaVA-Med fp16 inference | ~16 GB | ❌ | ❌ (14–15 GB + overhead) | ✗ |
| LLaVA-Med int8 CPU | ~8.5 GB | — | ✅ tight | ⚠️ 2–3 tok/s `[D]` |
| LLaVA-Med NF4 CPU | ~4.5 GB | — | ✅ | ⚠️ **3–5 tok/s; chosen path** |
| LLaVA-Med 4-bit on GPU | ~4.7–5.7 GB | ❌ | — | ✗ (verify once, then move on) |
| RAG-PT QLoRA r=128 | ≥16 GB `[D]` | ❌ | ❌ | ✗ external compute |
| Full metric computation (all 5 sets) | CPU-only | — | <2 GB | ✅ |
| Full 10-baseline × 5-dataset matrix | ≥24 GB GPU + days | ❌ | — | ✗ out of scope |

### 8.4 Missing dependencies (to be built, not downloaded)

| # | Missing artefact | Blocking what | Build effort `[A]` | Risk |
|---|---|---|---|---|
| M1 | Domain-identification training set (labels from the 3 corpora) + head + trainer | C1, F1, F2 | 2–3 d | Low |
| M2 | Domain-routing glue at inference | F2 | 0.5 d | Low |
| M3 | Paper-faithful adaptive-k (`log(S_i/S_{i+1})`) | F6, X4 | 0.5 d | Low |
| M4 | Preference-pair construction (Alg. 1, Eq. 3) — *only if we want new pairs* | F7 | 3–5 d + external compute | Medium |
| M5 | Inference harness (prompt assembly from Appendix A, batching, streaming) | F10, F11, all evals | 4–6 d | Medium |
| M6 | Evaluation harness + metric protocol definitions (esp. AUROC) | F12, F13 | 4–6 d | **High** (definitions are ambiguous) |
| M7 | Three fine-tuned retriever checkpoints | F3–F5, everything downstream | compute-bound | Medium (users report recall ≈1 % `[V]` issue #37) |
| M8 | RAG-PT LoRA weights | F9, F11 | external compute | High |
| M9 | Path-remap + manifest layer for authors' hardcoded absolute paths | everything | 1 d | Low |
| M10 | CR/OR probe protocol (noisy-image swap) | F13, X3 | 2 d | Medium |

### 8.5 Reproduction limitations (explicit, non-negotiable)

1. **No reference checkpoints ⇒ no reference numbers.** Absolute parity with Tables 1–3 is not achievable. Target = *relative* effects (Table 4 style).
2. **Two documented algorithmic divergences** (D2 adaptive-k rule, D3 noise mechanism) mean the "released" system is not the paper's system. We must decide, per experiment, which one we are reproducing — and say so.
3. **Retriever ≠ paper's retriever** (D1: CLIP text tower, 77-token context vs BioClinicalBERT).
4. **Quantization changes results.** 4-bit CPU inference is our only local path; logit-based metrics (AUROC, DoLa/VCD) are precision-sensitive.
5. **Subset evaluation only, locally.** Full 15,446-item sweeps × 3 variants ≈ weeks of laptop time `[D]`.
6. **GPT-4 unavailable** ⇒ we cannot in principle regenerate QA pairs; we depend on the released ones (fine for reproduction, blocking for new domains).
7. **Data gaps:** ~30 % of claimed ophthalmology preference data is absent (D6); PMC/Quilt table counts disagree with the release (D7).
8. **Baseline reproduction is out of scope** (F17) — the paper's comparisons to Med-Flamingo/RadFM/MedVInT/miniGPT-Med/MedDr/FactMM-RAG cannot be re-derived here.
9. **Legal:** MIMIC DUA forbids redistribution; FairVLMed is NC-ND → derived QA is legally uncomfortable to publish. Only code + aggregates can go public.
10. **Reproducibility statement in the paper is misleading** (it claims all details are in §3 and the appendix) — the domain-ID size, γ value, k value, AUROC protocol and both preprocessing details are absent.

### 8.6 Development roadmap

Compute classes: **L** = local (laptop), **E** = external GPU (rented), **D** = data access lead time.

| M | Milestone | Deliverable / exit criteria | Compute | Est. effort `[A]` |
|---|---|---|---|---|
| **M0** | Foundations & access | Repo scaffold; manifest layer; annotation count-diff vs Tables 6–8 (catches D6/D7 in CI); **start MIMIC credentialing + Quilt terms immediately** | L / D | 1 wk |
| **M1** | Reproducible retriever, ophthalmology | Fine-tuned Harvard retriever + FAISS index; Recall@1/5/10, MRR vs base; ablations on batch/lr/epochs | L | 1.5–2 wk |
| **M2** | Domain-ID + adaptive-k | 3-class classifier (Harvard+IU+PMC-OA images, no gated data needed for a first pass); confusion matrix; both k-rules implemented and compared; γ-sweep | L | 1.5–2 wk |
| **M3** | T0 exit: retrieval benchmark | End-to-end retrieval-only eval on all releaseable test sets; X4 explorer; T0 write-up | L | 1 wk |
| **M4** | Inference harness + T1 subset | LLaVA-Med 1.5 in 4-bit CPU; prompt assembly verified against Appendix A templates; no-RAG vs +RAG on a stratified 300–600-item subset; full metric engines + CIs; CR/OR probes | L | 2–3 wk |
| **M5** | Radiology/pathology completion | MIMIC + Quilt ingested; radiology & pathology retrievers trained; T0 matrix complete | L + D | 2 wk (after access) |
| **M6** | RAG-PT (RAG-PT weights) | Two-stage DPO on released preference data, LoRA r=128 (QLoRA fallback r=16 documented as deviation); merged checkpoint exported | **E** | 3–5 d compute + 1 wk |
| **M7** | T2 evaluation | Full 5-dataset eval, ablations, comparison table with paper, CIs | **E** (or L for weeks) | 1–2 wk |
| **M8** | Extensions & write-up | X1–X6 shipped; monitoring live; reproducibility report; risk register closed | L | 2–3 wk |

**Critical path:** M1 → M2 → M4 (T1) is fully local and delivers the honest deliverable; **M6 is the only gate that requires money**, and MIMIC credentialing is the only gate that requires paperwork — both should be started in M0.

### 8.7 Estimated storage requirements

| Item | Size | Notes |
|---|---|---|
| LLaVA-Med-1.5 (bf16) | 15.1 GB | +~15 GB transient during download |
| Retriever: base + 3 fine-tuned | 0.41 + 3×0.41 ≈ **1.6 GB** | tiny |
| BiomedCLIP + domain-ID head | 0.79 GB + <10 MB | |
| Vision tower (if separate) | ~0.6 GB | may be bundled `[U]` |
| FAISS indexes (16 k × 1024 fp32) | ~0.07 GB | exact `IndexFlatIP` |
| Annotation snapshots (checksummed) | ~0.06 GB | repo `data/` |
| **PMC-OA** (full archive) | **28.8 GB** | single zip; can't cherry-pick |
| **Quilt-1M** (rescaled 512 px) | **36 GB** | full-size = 110 GB (avoid) |
| Harvard-FairVLMed | ~3–6 GB `[U]` | 10 k NPZ |
| IU-Xray | ~1.7 GB `[U]` | |
| MIMIC-CXR-JPG (subset only: 3,000 + 700 imgs) | ~1–2 GB `[D]` | **do not** download the full corpus |
| Derived: predictions, attention maps, eval artifacts | 5–20 GB | attention maps dominate; store float16 + prune |
| PostgreSQL | 1–5 GB | per-sample rows across many runs |
| **Total (rescaled Quilt)** | **≈95–120 GB** (+ ~15 GB transient during model download) | comfortable on 512 GB SSD |
| Total if Quilt full-size + full MIMIC | 100s of GB → **not advised** | |

Note: attention-map artifacts are the silent disk eater (576 patches × layers × tokens). Budget X1's storage separately and default to storing only aggregated maps.

### 8.8 Risks and mitigation

| # | Risk | P | Impact | Mitigation |
|---|---|---|---|---|
| R1 | No reference checkpoints → cannot validate absolute numbers | **Certain** | High | Reframe target as *relative* ablation parity; publish deltas + CIs; state limitation prominently |
| R2 | MIMIC credentialing refused/delayed | Medium | High | Start in M0; ophthalmology-first plan is restriction-free; degrade radiology to IU-Xray-only (documented deviation) |
| R3 | Quilt-1M terms not granted | Medium | Medium | Pathology re-trievable from PMC-OA alone (2,000 pairs) — corpus shrinks, deviation documented |
| R4 | 4-bit CPU throughput too slow to finish evals | High | High | Stratified subsets + power analysis up front; cache predictions; consider one rented GPU for the final sweep |
| R5 | Retriever fine-tune doesn't converge (users report Recall@1 <1 % — issue #37) | Medium | High | Reproduce their exact recipe first; monitor Recall@1 not just loss; sanity-check the 77-token truncation (D1) as the likely culprit |
| R6 | Metric definitions (AUROC) wrong → incomparable numbers | **High** | High | Pre-register the protocol; report 2–3 variants (token-prob, verbalized, string-match) side by side; sensitivity analysis |
| R7 | Licence violations (MIMIC redistribution; FairVLMed ND) | Medium | High (legal) | Public: code + aggregates only; derived per-sample data in a gated store; legal review before any release |
| R8 | Dependency drift (torch 2.1.2/transformers 4.33 vs modern bnb; flash-attn build) | High | Medium | Two isolated envs; skip flash-attn (use SDPA); pin everything; never upgrade mid-project |
| R9 | Silent precision fallback changes results | Medium | Medium | Provenance block in every response; monitoring alert on precision/device change (X6) |
| R10 | Data leakage between retriever corpus and eval | Low | High | SHA-level disjointness assertion at ingest (§6.6.4) |
| R11 | Optimus/driver pain on Fedora (dGPU not used, or display on dGPU eating VRAM) | Medium | Low | `prime-run`, `nvidia-smi` probe at startup, capability endpoint |
| R12 | Scope creep into "generic medical RAG chatbot" | Medium | High (fidelity) | Every feature must map to a row in §4 or §7 tables; reviewer gate on new endpoints |
| R13 | Leaked W&B key in upstream repo misused | Low | Medium | Never reuse; scrub from any vendored copy; treat as compromised |

---

## 9. Decision points (what I need from you before implementation)

1. **Budget for one external GPU run** (M6, RAG-PT). This single decision moves us from T1 (directional) to T2 (closest possible to the paper). Estimate: one 24–48 GB GPU for 3–5 h `[A]`.
2. **Domain priority.** Ophthalmology is restriction-free and exercises the full pipeline; radiology needs MIMIC paperwork. Recommendation: ophthalmology-first, apply for MIMIC in parallel.
3. **Metric strictness.** Do we accept 4-bit CPU inference as our headline evaluation basis (fast, local, quantized), or reserve exactness for a rented GPU? Recommendation: 4-bit for iteration, one fp16 pass on a rented GPU for the final table.
4. **Publication intent.** If the goal is a *reproduction study*, T0+T1 is already publishable (with the discrepancy ledger). If the goal is *beating the paper*, that is a different, much larger programme and not feasible on this hardware.

---

## Appendix A — Recovered inference prompt templates `[V]`

The paper never prints its inference prompt; these were reconstructed verbatim from the released preference data (`data/training/alignment/**`). They are the exact strings the model was trained to consume, so **any inference harness must use them** or the reproduction is invalid.

**Report generation (radiology example):**
```
<image>
You are a professional radiologist. You are provided with an X-ray image and {k} reference report(s): 1. {report_1} ... k. {report_k}
Please generate a report based on the image. It should be noted that the diagnostic information in the reference reports cannot be directly used as the basis for diagnosis, but should only be used for reference and comparison. Please only include the content of the report in your response.
```

**VQA (radiology example):**
```
<image>
You are provided with an X-ray image, a image-related question and {k} reference report(s): 1. {report_1} ...
Please answer the question based on the image and report and choose from the following two options: [yes, no]. It should be noted that the diagnostic information in the reference reports cannot be directly used as the basis for diagnosis, but should only be used for reference and comparison. Question: {question}
```

Domain-specific role strings observed: `professional radiologist` (X-ray image), `pathological image`, `fundus image` (ophthalmology). The `{k}` in released data is `1`, which is a strong hint that the released pairs were built with k=1 — **do not** assume k=1 at inference; the paper's Fig. 2 discusses "nearly top-9".

## Appendix B — Annotation inventory (upstream `data/`, verified counts)

| File | n | Notes |
|---|---|---|
| `test/report/harvard_test.json` | 713 | paper Table 8: 713 ✔ |
| `test/report/iuxray_test.json` | 590 | paper: 589 (~✔) |
| `test/report/mimic_test.json` | 700 | paper: 700 ✔ |
| `test/report/pmc-oa_test.json` | 800 | paper: 530 ✘ |
| `test/report/quilt-1m_test.json` | 1,000 | paper: 559 ✘ |
| `test/vqa/harvard_test.jsonl` | 4,285 | ✔ |
| `test/vqa/iuxray_test.jsonl` | 2,573 | ✔ |
| `test/vqa/mimic_test.jsonl` | 3,470 | ✔ |
| `test/vqa/pmc-oa_test.jsonl` | 1,994 | paper's Quilt column value (apparent swap) |
| `test/vqa/quilt-1m_test.jsonl` | 3,124 | paper's PMC-OA column value (apparent swap) |
| `training/retriever/ophthalmology/harvard_train_7000.json` | 7,000 | ✔ Table 6 |
| `training/retriever/ophthalmology/harvard_val_1000.json` | 1,000 | |
| `training/retriever/radiology/radiology_train.json` | 4,034 | 3,000 MIMIC + 1,034 IU-Xray |
| `training/retriever/radiology/radiology_val.json` | 2,035 | |
| `training/retriever/pathology/pathology_train.json` | 5,000 | 3,000 Quilt + 2,000 PMC-OA |
| `training/retriever/pathology/pathology_val.json` | 2,000 | |
| `training/alignment/radiology/radiology_vqa.json` | 4,836 | ✔ Table 6 |
| `training/alignment/radiology/radiology_report.json` | 701 | |
| `training/alignment/pathology/pathology_vqa.json` | 1,990 | ✔ Table 6 |
| `training/alignment/ophthalmology/harvard_vqa.json` | 1,854 | +427 RG = 2,281 vs 3,247 claimed ✘ |

Fields per alignment record: `id, image, conversations[{from,value}], rejected_conversations[{from,value}], rejected_noised (0|1), image_root`.

## Appendix C — Pre-flight checklist before any download

```
[ ] Free disk ≥ 120 GB on the model/data volume; 200 GB on the HF cache volume
[ ] nvidia-smi confirms 4 GB and which GPU drives the display
[ ] MIMIC credentialling started (CITI + DUA) — long pole
[ ] Quilt-1M terms request submitted
[ ] FairVLMed licence accepted + recorded attestation
[ ] Two isolated environments defined (train.legacy / serve)
[ ] HF_HUB_OFFLINE=1 set for all serving processes
[ ] Upstream W&B key recorded as compromised; never used
[ ] Annotation snapshot copied + sha256 pinned; count-diff report generated (expect D6/D7)
[ ] Decision recorded: k_policy default = paper_log (fidelity) or adaptive_threshold (code parity)
[ ] Decision recorded: AUROC protocol (token-prob primary, verbalized secondary)
```

---

## References (primary sources consulted)

1. Xia et al., *MMed-RAG*, arXiv:2410.13085v2 — https://arxiv.org/html/2410.13085v2 ; ICLR 2025 proceedings PDF.
2. Official repository — https://github.com/richard-peng-xia/MMed-RAG (commit `45ceed3`, 2025-01-23); issues #10, #17, #21, #24, #33, #34, #37, #41, #46, #48.
3. LLaVA-Med v1.5 model card — https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b (15.1 GB, Mistral-7B-Instruct-v0.2 base, research-only intent).
4. Retriever base — https://huggingface.co/thaottn/OpenCLIP-resnet50-CC12M (408 MB; `open_clip_config.json` text cfg 77/49408/512/8/12).
5. BiomedCLIP — https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 (789 MB; ViT-B/16 + PubMedBERT, ctx 256).
6. MIMIC-CXR-JPG v2.0.0 — https://physionet.org/content/mimic-cxr-jpg/2.0.0/ (377,110 images; credentialed + DUA).
7. Harvard-FairVLMed — https://huggingface.co/datasets/harvardairobotics/FairVLMed and https://github.com/Harvard-Ophthalmology-AI-Lab/FairCLIP (CC BY-NC-ND 4.0; 10 k subjects, 7 k/1 k/2 k).
8. PMC-OA — https://huggingface.co/datasets/axiong/pmc_oa (28.8 GB).
9. Quilt-1M — https://github.com/wisdomikezogwo/quilt1m (gated; 36 GB rescaled / 110 GB full).
10. RTX 2050 Mobile specs — https://www.notebookcheck.net/NVIDIA-GeForce-RTX-2050-Mobile-GPU-Benchmarks-and-Specs.586930.0.html ; https://videocardz.net/nvidia-geforce-rtx-2050-mobile (sm_86, 4 GB, 112 GB/s).
11. llama.cpp multimodal (llava-1.5 conversion path) — https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/llava.md.
12. RULE (sibling work, same authors) — https://github.com/richard-peng-xia/RULE ; CARES — https://github.com/richard-peng-xia/CARES.

---

*Scope compliance: no model checkpoint or dataset was downloaded; no dependency was installed; no implementation code was written. The only file created by this audit is this report.*
