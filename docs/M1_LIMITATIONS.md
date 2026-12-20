# M1 Limitations — what this implementation does *not* claim

> Companion to `docs/MMED_RAG_REPRODUCTION_GAP_ANALYSIS.md` (paper/code audit)
> and `docs/EXECUTION_READINESS_REPORT.md` (component status). Nothing in this
> file is a result; it is a boundary.

## 1. Scope of verified claims

* **Verified** means: a test in `python tools/m1_verify.py` (519 tests, 9 gates)
  exercises the behaviour on this machine, or a bounded benchmark produced the
  numbers quoted. The suite is stdlib-first and also passes with numpy
  force-blocked.
* **Not verified** means the code exists and its refusal paths are tested, but
  the *happy path* has never executed with real data, real weights, or a GPU.
  Every component in this state is listed as such in the readiness report.
* **No trained checkpoint, no evaluation number, and no paper result is claimed
  anywhere in this repository.** Nothing here has been trained or evaluated on
  real data.

## 2. Data and artifacts that are not here

* The frozen P1 artifacts (`runs/prepare/p1/`: plan, pairs, embeddings,
  digests) live on the operator machine. They are never modified, never
  fabricated here, and every fixture in the suite is explicitly synthetic.
* The FairVLMed dataset (images + annotations) is an external download; this
  repository does not ship it. The 7,000-row records file, the annotations CSV
  and the embedding `.npy` payloads are operator-side inputs verified by digest
  (K15), not by trust.
* The paper's released repository ships code + annotations only: no fine-tuned
  retriever weights, no DPO weights, no inference code (issues #41, #46, #48).

## 3. Compute limits of the target machine (i5-12450H / RTX 2050 4 GB / 16 GB)

* **Exact retrieval is fine.** Measured on production shape (7,000 × 1,024,
  30 synthetic queries): stdlib 0.378 s/query (≈ 44 min for the full P1 pass),
  NumPy/BLAS 0.035 s/query (≈ 4 min), parity ok, 10.8× speedup. The pure-Python
  path is practical; the NumPy path is opt-in and confirmed by parity tests.
* **LLaVA-Med-1.5 7B in NF4 ≈ 4.7–5.7 GB > 4 GB VRAM.** RAG/no-RAG generation
  cannot run unmodified on this card. This is a hardware blocker, not a code
  gap: the harness refuses by name instead of substituting a smaller model.
* **Retriever fine-tuning** (RN50, batch 128, 360 epochs) needs the S3 stack
  (torch + open-clip + CUDA). The protocol, pairs, checkpoint manifests and
  CLI are implemented and refusal-tested; the loop itself has never run here.

## 4. Methodology decisions that are *ours*, not the paper's

The paper is internally inconsistent in places; every substitution is recorded
rather than silently applied:

| Topic | Paper | This repo | Where recorded |
|---|---|---|---|
| Retriever text tower | "BioClinicalBERT" (Sec. A.1.2) vs released code (RN50 + CLIP text tower) | released-code path; no BERT tower implemented | gap analysis D1 |
| Training batch/lr | A.1.2 states both 32/1e-3 and 512/1e-4 | approved constants: batch 128 (D05), lr 1e-4 with linear ladder (D20) | `m1/config.py`, `TrainSpec.validate` |
| InfoNCE temperature | Eq. 2 uses τ; no consistently stated value | **required spec field — never defaulted** | `m1.train.protocol.TrainSpec` |
| Domain-ID classifier | fine-tuned BiomedCLIP, 99.83% acc (A.7) | structure + evaluation interface only; weights never released → not trained | `m1.routing` |
| Adaptive-k | γ vs τ ambiguity in text (D2) | both the paper arm and the released rule are implemented and tested | `m1/retrieval/adaptive.py`, `m1/eval/gamma.py` |
| 713 endpoint | paper defines a test-set endpoint | refused, never scored | `m1/config.py` |

## 5. Label firewall — what it does and does not cover

* Label firewall = glaucoma 0/1 labels may only enter the pre-registered
  evaluation protocol. Enforced structurally (`TrainingSplit` carries ids
  only, `TrainPairs` carries (filename, text) only, `assert_label_free` at the
  boundary) and by tests (`G-SPLIT`, `G-TRAIN`).
* It does **not** make the partition label-free: stratification uses labels by
  design (D31 accepts this on the condition that they never reach training or
  tuning). The CSV reader for training texts never copies the label column.
* It does not cover dataset-level biases, annotation quality, or the
  `report == gpt4_summary` identity (checked separately in S2).

## 6. Statistical claims

* CIs, McNemar, Holm, bootstrap are implemented and unit-tested with pinned
  seeds — but no ablation table in this repository contains real numbers.
  Producing one requires runs that have not been authorized or executed.
* The benchmark projections (44.2 min / 12.6 min stdlib) are extrapolations
  from 30 synthetic queries; treat them as planning figures, not measurements
  of the full pass.

## 7. Service layer (app/)

* Groundwork only: SQLite history, content-addressed artifacts, FastAPI
  factory with refusal-safe optional imports, evidence/retrieval endpoint
  contracts. FastAPI and psycopg are optional extras; their happy paths are
  not exercised in this sandbox (absence refusals are).
* PostgreSQL schema parity is written but not run against a live server.

## 8. What was deliberately not built

* **DPO training** (paper Sec. 3.3): needs trl, preference pairs derived from
  a trained SFT model, and the unreleased reference policy — a research
  decision, not an engineering gap.
* **Multi-dataset domain training** (MIMIC-CXR, IU-Xray, PMC-OA, Quilt-1M):
  out of scope for the ophthalmology-first experiment; the router models the
  structure without pretending those corpora are present.
* **Any rented GPU, paid service, or downloaded weight** — none were used.
