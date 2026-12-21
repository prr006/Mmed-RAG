# M1 — Decision Record & S0–S11 Execution Checklist

**Supersedes:** the open items in `M1_RETRIEVAL_SPEC.md` §13, and amends three methodological points in that spec (§2 of this document).
**Status:** **FINAL — revision 3, awaiting authorization.** No implementation performed; nothing downloaded, installed or modified. Only this file exists, untracked.
**Date:** 2025-12-19 · **Branch:** `arena/8160ba4f-mmed-rag`

---

## 0. Revision 2 — rulings received and applied

| Ruling | Your answer | Applied in |
|---|---|---|
| **Y1** | **Lean** — X1 (P1 leakage correction) accepted; **A2 and A3 dropped** | D10, D27, §7 S9/S10, §8 |
| **Y2** | **2,000-image test set is confirmatory**; the 713 becomes the author-annotation subset | D02, D17, D18, X-C2, X-C7, K09 |
| **Y3** | **Hard block** if `data_summary.csv` has no split column — stop at S1 and escalate | D28, X-C3, G-DATA, §7 S1 |

**Net effect:** the plan is now **6 training runs** (18–48 h GPU, +1 only if D27 triggers), confirmatory power tightens from 4.7 pp to **2.8 pp**, the id-range approximation is **withdrawn**, and **S1 can halt the project** pending your decision. Sections 1–3, 5–7 (other than the listed rows) and the module design are unchanged from revision 1.

### Revision 3 (2025-12-19) — after S5-core and S8-core

| ID | Change | Where |
|---|---|---|
| **D30** | **ACCEPTED.** `G-INDEX` parity is **stdlib reference ↔ FAISS**, not "FAISS ↔ numpy oracle"; tolerances `atol = 1e-5` (score) and `tie_tol = 1e-4` (rank swap), and a swap is excused only for candidates the reference itself considers tied | §4.2, `m1/retrieval/backends.py`, ledger entry preserved in `PROVENANCE.md` §4 |
| **D31** | **NEW.** The fold-assignment rule, which X1 and D04 never specified: **label-stratified**, seed `20251219`, round-robin deal, deterministic rebalance to ±1. `strategy="hash"` retained as the label-free control | §4.2, `m1/eval/partition.py` |

Neither change touches a scientific endpoint: D30 alters how a backend is *certified*, D31 alters *which items* land in which fold while leaving every count (1,400 / 5,600) and every evaluation untouched.

---

## 1. Purpose and how to read this

Stage-1 review resolved the eight decisions you issued. Stage-2 (this document) does four things:

1. **Reports three corrections to the spec** found while reviewing your decisions — including **one real error in my own earlier design** that would have produced inflated numbers (§2, X1).
2. **Resolves every remaining open item in §13**, including the ones that were not yet listed (§4).
3. **Registers contradictions, methodological risks and the controls that neutralise them** (§3, §5, §6).
4. **Freezes the S0–S11 checklist** with objective pass/fail gates (§7) and a budget (§8).

Legend for decision status: **LOCKED** = decided, do not revisit · **LOCKED-C** = locked but conditional on an S1 verification · **YOUR CALL** = needs your sign-off (retired in rev 2 — all three items answered in §4.3).

---

## 2. Corrections to the spec found in this review

### X1 — **P1 as specified would have measured memorisation, not retrieval** *(error in the spec; must fix before S8)*

The spec (§9.2) claimed: *"embeddings computed once for all 7,000 … 5 folds cost ~0 extra compute."* That argument is only valid for a model that never trained on the corpus — i.e. **A0 (zero-shot)**. For a fine-tuned arm, querying a 1,400-item subset that was part of its own 7,000-item training set is **train-on-test leakage**: the model has already seen those image–report pairs, so R@1 would be inflated and uninterpretable.

**Corrected P1 protocol (v2).**

```
Candidates (index) : TEXT embeddings of ALL 7,000 corpus reports        # the target must be present
Queries            : IMAGE embeddings of the 1,400 images HELD OUT of that fold's training
Training           : the complementary 5,600 images only
Relevant           : the query image's own paired report (rank of that text vector)
Chance             : 1 / 7000 = 0.014 %
Note               : this is image->text cross-modal retrieval, so the query image vector is never
                     compared with itself; there is no self-match artefact.
```

Consequences: (a) **each fold needs its own fine-tuned model → 5 training runs**, not 1; (b) after CV, a **final model trained on all 7,000** is refit once and used *only* for the test-set protocols (P2/P3), which is the standard "CV → refit → test" separation; (c) A0 needs 0 runs and can be evaluated on all five folds' query sets, giving a paired A0-vs-A1 comparison pooled over **n = 7,000** queries.

This does not change your decision 4 (five-fold); it changes its *cost* and its *meaning*, which is why it is surfaced here rather than absorbed silently.

### X2 — The majority-class problem I flagged belongs to M2, not to P2
In the spec §3.5 I put "all-Yes baseline = 86.0 %" and the 23 non-canonical answers next to the glaucoma statistics. That conflates two different things:

| Quantity | Distribution | Implication for M1 |
|---|---|---|
| **Glaucoma label** (P2 target) | test 358 yes / 355 no (**50.2 % majority**) | near-balanced → accuracy, balanced accuracy, macro-F1 and AUROC are all meaningful. Your decision 8 is directly applicable |
| **VQA answers** (713 test, 4,285 items) | `Yes.` 86.0 % / `No.` 13.5 % / 23 others | **not used in M1 at all** (no LLM). The 86 % trap belongs to M2's VQA scoring |

M1 still enumerates and normalises the non-canonical answers at S2, as data hygiene for M2 — it just has no effect on any M1 number.

### X3 — Fixed-K vs adaptive-K is not a fair comparison without controlling for cost
A policy that returns `k=1` will usually show *higher* `consistency@k` than one returning `k=9`, purely because fewer neighbours are harder to match. Comparing raw utility across policies with different mean `k` would let a degenerate strategy "win".

**Fix — the primary adaptive-k claim is cost-matched:**
```
primary   : paired Δutility of adaptive vs the fixed-K frontier INTERPOLATED at adaptive's mean k̄
            (adaptive "wins" only if its point lies ABOVE the fixed-K frontier)
secondary : oracle_gap = max_k utility_fixed(k) − utility_adaptive
tertiary  : cost saving = 1 − k̄/K_max, reported but never traded against utility silently
```

---

## 3. Contradiction register

| # | Contradiction | Resolution | Cost / risk |
|---|---|---|---|
| **X-C1** | **Decision 4 (five-fold) × decision 5 (batch 128) × X1** ⇒ 5 training runs for the main arm, not 1. At 3–8 h/run that is 15–40 h of GPU for A1 alone | **Accepted and scoped**: A1 = 5 CV runs + 1 refit = **6 runs**; ablations A2/A3 = fold-0 only (**+2 runs**) | 18–48 h GPU, ≈1 week of nights. Budget in §8 |
| **X-C2** | **Decision 1 (2,000 test where valid) × decision 2 (713 for glaucoma eval)** — do labels exist for the other 1,287? | **Verified**: FairCLIP's NPZ schema carries `glaucoma` (0/1) in **every** file, so all 2,000 test images are labelled `[V]`. **Y2** resolves the tension: 2,000 confirmatory, 713 = author-annotation subset | Resolved — see D02/D17. What remains is a *representativeness* question (K09), not a labels question |
| **X-C3** | **Decision 1's "official 2,000 test split"** assumes a split definition we can read | FairCLIP README names `split_files.csv` and `meta_all.csv`, but **neither is in the HF release** `[V]`; only `data_description.txt`, `data_summary.csv` (12.3 MB), `gpt-4_summarized_notes.csv` (11.6 MB). Split membership must be recovered from `data_summary.csv` (likely the source of the authors' `use` field) and **cross-checked against the observed id ranges** | **BLOCKING** (Y3/D28): if `data_summary.csv` has no split column, **S1 halts and escalates**. The id-range approximation is withdrawn and may return only by written amendment |
| **X-C4** | **Decision 3 (val_1000 untouched) × S1 ingest** builds all 10,000 images including val | Ingest ≠ use. Rule: val images may exist on disk; **no val embedding, no val loader, no val metric** in M1 (`allow_val=False` guard, CI-tested) | Low |
| **X-C5** | **Decision 7's "fixed top-K"** needs a K; the spec's `k_max=9` came from the paper's Fig. 2, measured on *their* retriever | Do not assume the cliff is at 9. Sweep K_max ∈ {5, 9, 15} on CV data, report the empirical cliff, and keep **K=9 fixed as the pre-registered comparison arm** (paper parity) with the sweep as secondary | Extra evaluation only, no extra training |
| **X-C6** | **Decision 7's "released implementation"** uses `S₁/Sᵢ < τ` with τ=1.5 from the shell scripts, but on signed scores this is degenerate (negative ratios always pass) | Report **two** released variants: **B1 literal** (raw scores — expected to pass almost everything; documents the failure mode) and **B2 positivity-corrected** (same τ, applied to `S⁺`, for a fair fight). Paper arm = **A** (§4, D16) | Evaluation only |
| **X-C7** | Spec §9.3 promised P2 power at n=713 (~4.7 pp); decision 1 wants 2,000 (~2.8 pp) | **Y2 resolved it**: confirmatory = **2,000** (MWDE 2.8 pp), the **713** is a pre-declared secondary (4.7 pp). Both pre-registered; Holm within the family | None — power improved |
| **X-C8** | P1's paired test pools 5 *different* fold models against one A0 | Inference must respect the fold block structure: **primary = mean ΔR@1 across folds with a t-interval on 5 fold estimates**; pooled query-level McNemar (n=7,000) reported as **secondary** with clustering acknowledged | None, but the wording in the report matters |

---

## 4. Final decision record

### 4.1 Your eight decisions, restated as binding constraints

| ID | Decision | Status |
|---|---|---|
| **D01** | Primary test population = **full official 2,000-image test split** wherever annotations are valid | LOCKED-C (validity = X-C3 split check + X-C2 label check) |
| **D02** | Glaucoma evaluation = **2,000 test images** (confirmatory, **amended by Y2**); the **713** retained as the *author-annotation subset* for pre-declared secondary analysis and as M2's report bridge; subgroup analysis limited to available metadata | LOCKED |
| **D03** | `harvard_val_1000` **reserved** — excluded from training, tuning and model selection | LOCKED (code-enforced) |
| **D04** | **Five-fold cross-validation** inside the 7,000-image corpus | LOCKED (redefined per X1: folds partition *training*) |
| **D05** | Retriever training starts at **batch size 128** | LOCKED (with VRAM calibration & fallback order, D20) |
| **D06** | Record **effective negatives, memory, training time, retrieval metrics** | LOCKED (schema in §6, K04) |
| **D07** | Compare **three adaptive strategies**: paper equation + positive transform · released implementation · fixed top-K | LOCKED (expanded to 5 arms per X-C5/X-C6, D16) |
| **D08** | Report **majority-class baseline, balanced accuracy, macro-F1, AUROC** wherever applicable | LOCKED (applies to P2; N/A to P1 — see X2) |

### 4.2 Resolutions of all remaining open items (§13 of the spec + ones not previously listed)

| ID | Item | Decision | Rationale |
|---|---|---|---|
| **D09** | §13.2 fold count | **5 folds** (D04) | 1,400 queries/fold; pooled n=7,000 |
| **D10** | §13.3 ablation scope (A2 lr-scaled, A3 90-epoch) | **DROPPED — not run** (Y1, lean). lr = 1e-4 and 360 epochs are therefore inherited from the paper **without local validation**; registered as a known gap, not a silent choice | Budget −2 runs (−6 to −16 h). Only D27 may run an alternative lr, and only after a negative fold-0 result |
| **D11** | Model used for test-set protocols | **A1-refit** (trained on all 7,000, fold-free), used **once** | Standard CV→refit→test; prevents test data influencing model selection |
| **D12** | γ (adaptive threshold) tuning data | Tuned **only** on CV held-out folds (in-corpus); **frozen**; applied to test unchanged | D03 forbids val; test must never tune |
| **D13** | γ grid | `{0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00}` on `S⁺`; selection rule = maximise cost-matched utility on CV; full curve always reported | Paper gives no γ |
| **D14** | k_max | **9** pre-registered (paper parity); empirical cliff sweep over {5,9,15} as secondary (X-C5) | Avoid inheriting their retriever's cliff |
| **D15** | Similarity transform for the paper equation | `S⁺ = (1+cos)/2`, `ε=1e-6` (spec C1) | log() needs positivity; map is rank-preserving so R@K unaffected |
| **D16** | Adaptive comparison arms | **A** paper eq. on `S⁺`; **B1** released rule literal; **B2** released rule on `S⁺`; **C** fixed K∈{1,3,5,9} (C9 = primary fixed arm); **D** no truncation (≡ fixed 9) | Honest three-way + the degenerate control |
| **D17** | Primary endpoint (confirmatory) | **P2 kNN-AUROC@5 on the full 2,000-image test set, A1-refit vs A0** (Y2) | n = 2,000 ⇒ MWDE 2.8 pp; labels come from NPZ, so report-text provenance cannot contaminate it |
| **D18** | Secondary endpoints | P1: R@1 (mean Δ across folds), R@5, R@10, MRR@10 · P2 @713 author-annotation subset: AUROC / bal-acc / macro-F1 · P2 @2,000: subgroup gaps (K07) · P3: cost-matched utility, k̄, oracle gap | Holm-corrected within family |
| **D19** | Training config | lr **1e-4**, wd 1e-2, cosine, warmup 200, **360 epochs**, AMP, workers 4, `accum_freq=1` | Paper A.1.2 / released script |
| **D20** | Batch fallback order | 128 → 96 → 64; if dropped, **scale lr linearly** (1e-4 → 7.5e-5 → 5e-5) and record both | Prevents post-hoc lr fiddling |
| **D21** | Seeds | Fold *f* uses seed `1000+f` for data order; eval/bootstrap seeds fixed (`12345`); **no seed tuning** | Fold spread is the variance estimate; K10 |
| **D22** | JPEG vs NPZ | Build the JPEG cache (needed for throughput) + **Δcos audit on 200 images**; no dual full pipeline | D-IMG, bounded cost |
| **D23** | Embedding batch size | **Fixed at 64 for every extraction**, `cudnn.benchmark=False`; never re-embed mid-experiment | K03; batch changes fp16 results |
| **D24** | Test-set usage | **One evaluation per frozen configuration**, gated by the "test unlock" protocol (K02) | Protects the only untouched data we have |
| **D25** | Non-ophthalmology domains | Registered as `Unavailable`, typed error, never a silent fallback | Prevents corpus cross-contamination |
| **D26** | Report of negative results | Pre-registered: if A1 ≤ A0 on P1 R@1, publish the negative result with the diagnostic ladder (data path → lr → epochs) instead of iterating silently | R1 in spec |
| **D27** | Contingency run replacing the dropped A2 | **Trigger only**: if fold-0 P1 R@1 ≤ A0, **one** run at lr 2.5e-5 (batch 128, 360 ep) is permitted **before** declaring a negative result. Frozen now; disclosed as a fold-0-selected lr if it replaces A1 | Without it, "lr too high" and "data too weak" are indistinguishable — the whole cost of dropping A2 |
| **D28** | S1 split gate (Y3) | If `data_summary.csv` has **no** split column, S1 **halts**: no S3/S4/S9. I deliver an evidence pack (column inventory, `use`-field cross-tab against the id ranges, candidate reconstructions) and wait | Protects D01 from resting on an approximation; accepted cost is a possible stall at S1 |
| **D30** | `G-INDEX` parity oracle | **stdlib reference ↔ FAISS** (D30, accepted); score `atol 1e-5`, tie `tie_tol 1e-4`, ID-SET equality required so "right scores, wrong ids" cannot pass as a tie | numpy and FAISS are absent and may not be installed; the stdlib index defines the semantics FAISS must reproduce |
| **D31** | Fold-assignment rule (**accepted 2025-12-19** on two conditions: the construction must be documented, and labels must not reach training or tuning outside the pre-registered protocol) | **Label-stratified**, `PARTITION_SEED = 20251219`, round-robin deal + deterministic rebalance (±1); `hash` strategy as the label-free control | X1/D04 fix the fold *count*, not *membership*. Stratification guarantees both classes per fold, which a per-fold AUROC needs |

### 4.3 Rulings received and closed (2025-12-19)

| # | Ruling | Effect on the record |
|---|---|---|
| **Y1** | **Lean**: X1 accepted, **A2 and A3 dropped**; A1 = 5 CV runs + 1 refit | D10 amended (ablations out of scope, recorded as *not run*); D27 added as the only permitted contingency; §8 budget reduced to 6 runs |
| **Y2** | **2,000 confirmatory**; 713 becomes the author-annotation subset | D02, D17, D18 amended; MWDE tightens 4.7 pp → **2.8 pp**; K09 reframed from "is 713 enough" to "is 713 representative" |
| **Y3** | **Hard block** on a missing split column | D28 added; G-DATA becomes **blocking**; the id-range fallback is **withdrawn** and may return only by written amendment |

D30 accepted on review. **D31 accepted on review with two conditions, both implemented at S9-core:** (a) the stratified construction is documented in `m1/eval/partition.py` and §4.2; (b) labels are structurally prevented from reaching training — `TrainingSplit` carries ids only, `assert_label_free` refuses label-bearing payloads, and `ExperimentRunner` refuses any `LABEL_FREE_STAGES` run declaring `uses_labels=True`. S1 may still halt on the split gate (D28).

**D34 (Phase 2 Stage 1 — dataset-fact ownership).** Dataset-specific facts (`SPLIT_ALIASES`, `RESERVED_SPLITS`, `EXPECTED_COUNTS`, `SUBGROUP_KEYS`, `EMBED_DIM`, `EMBED_DTYPE`, `EMBED_TOL`, `TEXT_COUNT`, `TEXT_CONTEXT_LEN`, `SUBSET_713`) now live in `m1/dataset/fairvlmed.py` as the frozen `FAIRVLMED: DatasetSpec`; `m1/config.py` re-exports them under their historical names with **identical values**, so every existing `from m1.config import …` keeps working and no call site changed. Protocol constants (K grid, γ/τ, α, seeds, fold counts, `PRIMARY_K`, training/evaluation constants) remain owned by `m1/config.py`. FairVLMed is the only registered dataset; `m1.dataset.REGISTRY` refuses unknown dataset ids by name (no silent default). Recorded because `m1/config.py`'s own rule requires an amendment for any diff to that file; pinned by gate `G-DATASET` (`m1/tests/test_dataset_spec.py`).

---

## 5. Missing controls identified in this review (all new, all cheap)

| ID | Control | Why it is needed | Implementation |
|---|---|---|---|
| **K01** | **Duplicate/near-duplicate report audit** | FairVLMed notes reuse clinic templates; a held-out report near-identical to a training report inflates R@1 via template matching, not semantics | At S1: exact-duplicate rate + MinHash/5-gram Jaccard ≥ 0.9 pairs (corpus↔corpus, held-out↔corpus). Report R@1 with duplicates removed as a sensitivity analysis |
| **K02** | **Test-unlock protocol** | The 2,000-image test set is the only data that never influences design; a single peek destroys it | Test evaluation only runs after configs are frozen and committed (git tag `m1-freeze-vN`); each unlock writes an append-only log row `{tag, arms, timestamp, operator}`; CI refuses test-eval if the tree is dirty |
| **K03** | **Embedding determinism gate** | fp16 + cuDNN make embeddings batch-dependent; re-embedding mid-experiment silently changes all metrics | Fixed batch 64 (D23), `cudnn.benchmark=False`, re-run diff < 1e-6 on 200 images, recorded in the manifest |
| **K04** | **Run-manifest schema** (decision 6) | "Record memory/time" is unactionable without fields | Mandatory per run: `peak_tensor_mem_mb` (`torch.cuda.max_memory_allocated`), `peak_device_mem_mb` (`nvidia-smi` 1 Hz sampling), `batch_size`, `effective_negatives`, `lr`, `epochs`, `steps`, `wall_clock_s`, `s_per_epoch`, `gpu_clocks`, `throttle_flags`, `seed`, `git_sha`, `effective_negatives_note` |
| **K05** | **Cost-matched utility** (X3) | Otherwise a degenerate k can win | Interpolate the fixed-K frontier at adaptive's k̄; report dominance |
| **K06** | **Pre-registration + multiplicity** | 5 arms × several metrics invites cherry-picking | Pre-registration file committed before S9; one confirmatory endpoint (D17); Holm within families |
| **K07** | **Subgroup minimum cell size** | Race/ethnicity/language cells can be tiny → unstable AUROC | Cells with n ≥ 30 get CIs and tests; n < 30 reported descriptively only, with coverage printed; `unknown` levels excluded from gap metrics |
| **K08** | **Trivial baselines printed everywhere** | Decision 8, generalised | P2: majority-class accuracy, prevalence, and a random-neighbour consistency floor. P1: analytic chance (1/7000) and A0 |
| **K09** | **Representativeness check: 713 vs the other 1,287** | Under Y2 the confirmatory set is the 2,000, so the 713 can no longer bias it; what still matters is whether the 713 — the only subset with author GPT-4 reports — is typical of the 2,000, i.e. whether M2's report bridge generalises | At S1: glaucoma prevalence + demographic composition (χ²/standardised differences) between the two groups; report and interpret |
| **K10** | **Fold-variance reporting** | A single run's advantage may be seed/data luck | All fine-tuned claims carry the 5-fold spread; no claim from a single run |
| **K11** | **Val-access guard** | D03 is easy to violate "just for a quick check" | `load_split("val")` raises unless `allow_val=True`; M1 configs must not set it; CI test asserts refusal |
| **K12** | **Duplicate-seed / repeat guard on γ** | Tuning γ then re-tuning after seeing test = leakage | γ frozen at S8's end; its value and curve committed before any test run |
| **K13** | **Annotation-provenance join** | We assumed the authors' `gpt4_summary` == FairCLIP's `gpt-4_summarized_notes.csv` | At S1: join on `data_XXXXX.npz`; require 100 % string match on the 7,713 covered records; if matched, it is safe to extend report text to all 2,000 |
| **K14** | **Numerical footgun audit** (NaN/Inf) | `log(S⁺)` and AUROC with degenerate scores silently produce NaN | Property tests over 10⁵ random score vectors; assert finite `u`, finite AUROC, and that ties never truncate |

---

## 6. Verification gates summary (what "passes" means)

| Gate | Objective criterion |
|---|---|
| G-DATA | 10,000 images · **splits 7,000 / 1,000 / 2,000 recovered from a split column, else HALT (D28)** · all 2,000 test images carry `glaucoma` · K13 join = 100 % · K01 duplicates quantified |
| G-MODEL | `embed_dim=1024` · ctx 77 · `logit_scale` finite & recorded · identical embeddings on reload (exact) |
| G-EMBED | shapes (7,713 / 7,000 × 1024) · `‖v‖=1±1e-5` · rerun diff < 1e-6 (K03) |
| G-INDEX | FAISS ≡ numpy oracle (top-10 sets identical, `max|Δ|<1e-5`) · save/load bit-identical |
| G-ADAPT | scale-invariance of `u` · `γ=∞ ⇒ K_max` · paper ≠ released on the D2 fixture · no NaN (K14) |
| G-METRICS | perfect/random/worst fixtures reproduce closed-form values · our AUROC vs sklearn < 1e-9 |
| G-TRAIN | no NaN · val loss ↓ · `peak_device_mem` ≤ 3.6 GB · `effective_negatives` recorded · reload reproduces embeddings |
| G-SPLIT | `allow_val=False` refuses `val` · corpus/test id disjointness asserted · 5-fold train sets exclude their query fold (X1) |
| G-FREEZE | pre-registration committed · γ frozen · configs tagged before any test unlock |

---

## 7. S0–S11 execution checklist

Format: **step · purpose · inputs → outputs · gate · effort · dependency**. Nothing below is authorized yet.

### S0 — Scaffolding, vendoring, provenance *(no data, no GPU)*
- **Do:** create `m1/` skeleton, `vendor/` submodule pinned to `45ceed3`, `patches/` (empty), `PROVENANCE.md`, Makefile with the 8 targets, `pyproject.toml` (declared, **not installed**), pre-registration stub, CI skeleton (CPU-only).
- **Outputs:** tree, `make m1-verify` (green on fixtures), `PROVENANCE.md` v1.
- **Gate:** `git submodule status` == `45ceed3…`; `git -C vendor diff --stat` empty; licence files present; CI green.
- **Effort:** 0.5 d. **Depends on:** nothing. **Authorized-tier: A** (can start immediately).

### S1 — Ingest FairVLMed + integrity audit *(needs the dataset present; no downloads in this phase)*
- **Do:** extract `dataset.zip`; build 512 px JPEG cache; `manifest.parquet`; **recover split membership from a split column in `data_summary.csv`** (X-C3); verify `glaucoma` present for all 10,000 (X-C2); K13 provenance join; K01 duplicate audit; K09 713-vs-1,287 representativeness check; extract per-image demographics for all 10,000.
- **Outputs:** `images/`, `manifest.parquet`, `audit/ingest_report.md`, `audit/duplicates.json`, `audit/representativeness.json`.
- **Gate:** **G-DATA**. **First sub-gate is the split column:** if absent, stop immediately, write `audit/split_escalation.md` (column inventory, `use`-field cross-tab vs id ranges, candidate reconstructions, size of each), and wait for a ruling — do **not** proceed to S3.
- **Effort:** 1 d (or ~0.5 d to the halt point). **Depends on:** S0, dataset on disk. **Tier: B.**

### S2 — Annotation adapter + reconciliation
- **Do:** map the 6 released JSONs to the canonical schema; count reconciliation vs paper Tables 6–8; enumerate the 23 non-canonical VQA answers (M2 hygiene, X2); assert `report == gpt4_summary`; assert id-range structure (§3.3 of spec).
- **Gate:** counts 7000/1000/713/4285/1854/427; string equality 100 %; variant inventory written.
- **Effort:** 0.5 d. **Depends on:** S0 (code), S1 (data). **Tier: A** (adapter can be written and tested on synthetic fixtures first).

### S3 — Model loader + fingerprint
- **Do:** load `hf-hub:thaottn/OpenCLIP-resnet50-CC12M`; record `logit_scale`, param count, tokenizer ctx; determinism test.
- **Gate:** **G-MODEL**.
- **Effort:** 0.5 d. **Depends on:** S0, checkpoint present. **Tier: B.**

### S4 — Embedding pipeline
- **Do:** embed **9,000 images** (7,000 corpus + 2,000 test — up from 7,713 when the test set was 713, because D01 admits the full split) + 7,000 corpus texts; val excluded; store fp32 `.npy` + manifests; Δcos audit (D22).
- **Gate:** **G-EMBED**; Δcos(JPEG vs NPZ) reported.
- **Effort:** 1 d. **Depends on:** S1, S3. **Tier: B.**

### S5 — FAISS index + oracle parity
- **Do:** `IndexFlatIP`, id map, persistence + checksums, numpy oracle cross-check, stable tie-break (C8).
- **Gate:** **G-INDEX**.
- **Effort:** 0.5 d. **Depends on:** S4. **Tier: B.**

### S6 — Ranking + adaptive strategies (5 arms)
- **Do:** `S⁺` transform (D15); `truncate_paper`; `truncate_released` with variants **B1** (literal) and **B2** (corrected); fixed-K; no-truncation; property tests (K14).
- **Gate:** **G-ADAPT**, including a regression test that B1 degenerates on signed scores while B2 does not.
- **Effort:** 1 d. **Depends on:** S5. **Tier: A** (pure functions; testable on synthetic data).

### S7 — Metrics + statistics
- **Do:** R@K, MRR, P@K, consistency@K, kNN-AUROC, balanced accuracy, macro-F1, majority baseline; cluster bootstrap; McNemar; fold-level t-interval (X-C8); DeLong/paired-bootstrap AUROC; Holm.
- **Gate:** **G-METRICS**.
- **Effort:** 1.5 d. **Depends on:** S0. **Tier: A** (fully testable on fixtures, no GPU).

### S8 — P1 harness + A0 baseline + **γ tuning**
- **Do:** five-fold *training* partitions (X1); evaluate A0 on all five query sets; run the γ sweep on CV data and **freeze γ** (D12/D13/K12); commit pre-registration + `m1-freeze-v1`.
- **Gate:** **G-SPLIT**; γ frozen and committed; A0's R@1 lies strictly between chance and 1.0 (sanity interval, not a target).
- **Effort:** 1 d. **Depends on:** S4–S7. **Tier: B.**

### S9 — A1 five-fold training (core GPU work)
- **Do:** 5 runs, 5,600 images each, seed `1000+f`, batch 128 (fallback per D20), 360 epochs; log K04 manifest per run.
- **Gate:** **G-TRAIN** per fold; **STOP-RULE** (D26 → D27) evaluated after fold 0: if A1 ≤ A0, the single contingency run precedes any negative conclusion.
- **Effort:** 5 × 3–8 h compute. **Depends on:** S8. **Tier: C** (GPU nights).

### S10 — A1 refit + single test unlock
- **Do:** A1-refit on all 7,000 (1 run); then **one** test unlock per frozen arm (K02): A0 and A1-refit — **P2 on all 2,000** (D17) plus the 713 subset (D18). A2/A3 are **not** run (D10). If D27 fired and its lr was selected, the refit uses that lr and the selection is disclosed as fold-0-derived.
- **Gate:** **G-TRAIN**; G-FREEZE verified before each unlock; P2 metrics with D08 baselines; prevalence and majority baseline printed beside every AUROC.
- **Effort:** 1 d code + 1–2 GPU nights. **Depends on:** S9. **Tier: C.**

### S11 — P3, latency, report
- **Do:** cost-matched adaptive comparison (X3/K05), Pareto figure, latency protocol (spec §8.4), full metric table with CIs, deviations register (C1–C8, D-IMG, D-VAL, X1, X2, X3, and D27 if it fired), `make m1-eval` reproducibility check.
- **Gate:** one command regenerates every number from artefacts; provenance block complete; every claim maps to a pre-registered endpoint or is labelled exploratory.
- **Effort:** 1.5 d. **Depends on:** S10. **Tier: C.**

**Critical path:** S0 → S1 → S3 → S4 → S5 → S6/S7 (parallelisable) → S8 → S9 → S10 → S11.
**Tiers:** A = start on authorization without any data · B = needs the dataset/model present · C = GPU-bound.

---

## 8. Budget for the frozen plan

| Item | Estimate |
|---|---|
| Training runs | **6** = A1 CV ×5 + A1 refit ×1; **+1 only if D27 fires** |
| GPU wall-clock | 6 × (3–8 h) ≈ **18–48 h** (+3–8 h if D27) ≈ 1 week of nights `[D]` |
| Embedding compute | 9,000 images + 7,000 texts per model variant: minutes `[D]` |
| Peak VRAM | ≤ 3.6 GB at batch 128 (calibrate before S9) `[D]` |
| Disk | archive 2.67 GB + JPEG cache ~0.8 GB + checkpoints 6 × ~0.35 GB ≈ 2.1 GB (trim to ~0.7 GB once a fold is scored) + embeddings ~0.09 GB + run logs ~0.2 GB ≈ **6–7 GB peak** `[D]` |
| Human effort | ~9–10 working days (spec §10) |

---

## 9. Authorization block

**On your authorization I will build, in this order:** S0 → S2 (fixture-tested) → S6 + S7 (pure functions, fully unit-tested), because those three are **testable with zero data and zero GPU** and they lock the science (gates G-ADAPT, G-METRICS). S1 then runs as soon as you place the FairVLMed archive on disk — and **S1 may halt at the split gate (D28)**, in which case I stop and bring you the evidence pack rather than improvising a split. S3/S4 follow only once G-DATA is green.

**What is frozen once you authorize:** D01–D28, X1 (P1 v2), the 5 adaptive arms (D16), the confirmatory endpoint (D17), γ's tuning regime (D12), the test-unlock protocol (K02), and the decision not to run A2/A3 (D10).

**What can still change, and only with a written amendment:** the fold count, and the split definition if S1 halts on it. Ablation scope (D10) and P2 size (Y2) are now closed.

**Not authorized by this document:** any download, any package installation, any GPU run, any modification of the vendored tree.

---

## 10. Residual risks that survive all controls

| Risk | Why it cannot be fully mitigated | Pre-committed response |
|---|---|---|
| A1 does not beat A0 | 7,000 pairs is small; CC12M features are generic | D26 negative-result path with a diagnostic ladder |
| `data_summary.csv` has no split column | Upstream release gap | X-C3 fallback: id-range definition, labelled approximate |
| Duplicates make R@1 optimistic even with K01 | Template reuse is pervasive in clinical notes | Report R@1 both with and without near-duplicates; the *comparison* between A0 and A1 remains valid even if both are inflated |
| 2,000-test label balance differs from the 713 subset | Selection unknown until S1 | K09 check; if divergent, D17 stays on 713 and the 2,000 is reported as a powered sensitivity analysis |
| Laptop thermals distort latency numbers | 30–45 W TGP, shared chassis | Latency reported with clocks + throttle flags, and explicitly excluded from scientific claims |
| **lr and epoch budget are locally unvalidated** (A2/A3 dropped, Y1) | No ablation can separate "wrong lr" from "weak data" | D27's single pre-declared contingency run; the negative-result report must state the gap in its own sentence |
| **S1 may halt** on a missing split column (Y3) | Upstream release gap we cannot fix | Evidence pack + explicit wait; no approximation adopted without written amendment |
