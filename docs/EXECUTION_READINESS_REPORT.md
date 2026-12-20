# Execution-Readiness Report — MMed-RAG M1

**Date:** 2026-12-20 · **Branch:** `arena/b49dfdf7-mmed-rag` (base `49caae6`, working tree uncommitted by standing instruction — no commits, no push) · **Machine class:** i5-12450H / RTX 2050 4 GB / 16 GB / Win11

**Verification snapshot (both runs in this sandbox):**

```text
python3 tools/m1_verify.py
G-ADAPT 16 · G-APP 8 · G-DATA 96 · G-FREEZE 40 · G-INDEX 34 · G-METRICS 17
G-RETR 223 · G-SPLIT 32 · G-TRAIN 53
GATE RESULT: PASS — 519 tests, 9 gates, 0 failures        (~6 s)

numpy force-blocked rerun: PASS — 519 tests, 9 gates, 0 failures
```

**Benchmark (item 5, production shape, bounded synthetic):**
`bench --synthetic --corpus 7000 --queries 30 --dim 1024 --chunk-rows 16`
→ stdlib 0.378479 s/query (11.35 s total) · numpy 0.034977 s/query (1.05 s) ·
speedup **10.82×** · parity ok · boundary ties 0 · projections: full P1
**44.2 min** stdlib / **≈ 4.1 min** numpy; P2 12.6 min / ≈ 1.2 min.

---

## 1. Files changed (reviewable inventory)

**Added (21 paths):**

| Path | What it is |
|---|---|
| `tools/m1_s4.py` (1,218 L) | production CLI: preflight, verify, plan, bench, rank, score, record, report, labels, verify-results |
| `tools/train_retriever.py` (291 L) | training entrypoint: `--dry-run` / `--execute --authorize …` |
| `m1/experiment/p1_manifest.py` | frozen pair-manifest adapter + `reconstruct_p1_plan` (digest-checked) |
| `m1/experiment/p2_plan.py` | P2 builder with structural label firewall |
| `m1/retrieval/numpy_backend.py` | BLAS exact search + parity + dispatch |
| `m1/train/` (`protocol.py`, `contrastive.py`) | TrainSpec/fold-pairs/checkpoints/preflight; InfoNCE loop (lazy torch) |
| `m1/routing/domain.py` | registry/router/classifier-eval/per-domain endpoints |
| `m1/inference/harness.py` | RAG/no-RAG packets, prompts, backend/judge refusals |
| `m1/eval/ablation.py` | paired arms + bootstrap CI + McNemar + Holm + markdown table |
| `app/` (`settings`, `artifacts`, `db`, `api`) | service groundwork (stdlib core, optional FastAPI/psycopg) |
| `m1/tests/` ×10 new files | `test_p1_manifest`, `test_p2_plan`, `test_numpy_backend`, `test_m1_s4_cli`, `test_train_protocol`, `test_train_retriever`, `test_routing_domain`, `test_inference_harness`, `test_ablation`, `test_app_groundwork` |
| `docs/MMED_RAG_REPRODUCTION_GAP_ANALYSIS.md` | audit (untracked, by instruction) |
| `docs/EXECUTION_GUIDE.md`, `docs/EXECUTION_READINESS_REPORT.md`, `docs/M1_LIMITATIONS.md` | this guide + report + limitations |

**Modified (6):** `m1/eval/retrieval_metrics.py` (miss semantics, duplicate-pair guard) · `m1/experiment/s4_driver.py` (score_p1/score_p2 hardening, `rank(backend=)`) · `m1/retrieval/rank_run.py` (backend stamping, status-only runner, mixed-backend refusal) · `m1/tests/test_s4_driver.py` + `m1/tests/test_s4_metrics.py` (repaired circular test, new cases) · `pyproject.toml` (optional `app` extra; package list).

**Tests added:** 426 → **519** (+93), gates 8 → 9. No existing test was removed or weakened; the only test *logic* change is the repaired circular relevance fixture (its tautology made R@1 unfalsifiable).

## 2. Component classification

### ✅ IMPLEMENTED AND VERIFIED
| Component | Evidence |
|---|---|
| P1 miss semantics (rank None → all-zero, denominator kept, `beyond10`) | `test_s4_metrics`, driver e2e (ranks 1/4/absent → R@1=1/3, R@5=R@10=2/3, MRR=(1+0.25)/3) |
| Frozen pair-manifest adapter (7,000-row contract, namespace/filename/swap refusals) | `test_p1_manifest` (numeric-ID integration, shuffled→plan order, duplicates/missing/invalid rows) |
| `reconstruct_p1_plan` (ids never stored in plan file; digest re-checked) | plan tests + CLI `plan` refuse-mini/accept-production |
| `score_p1` coverage/one-pair-per-query/validated mapping | `test_s4_driver` |
| P2 train/test separation + label firewall (labels opened only in `score`) | `test_p2_plan`, CLI P2 rank→score + ghost-label refusal |
| Full CLI (10 subcommands; exit 0/2; `REFUSED:`; authorization gate; resume; tamper refusals) | `test_m1_s4_cli` (11 tests) |
| NumPy/BLAS backend with exact semantics + deterministic ties + parity ≤1e-12 + backend stamping + mixed-backend resume refusal | `test_numpy_backend` (8), parity in rank tests |
| Pure-Python ranking practicality (measured) | benchmark table above |
| Training **protocol**: TrainSpec validation/deviation gate/temperature-required, label-free fold pairs, checkpoint manifests, env preflight | `test_train_protocol` (18) |
| Training **CLI** dry-run + all execute refusals (unpinned/wrong-digest base checkpoint K15, no authorize, missing stack) | `test_train_retriever` (8) |
| Domain registry/router (no silent fallback), classifier eval (accuracy, OvR AUROC, confusion, argmax/coverage refusals), per-domain endpoints sharing pooled code | `test_routing_domain` (8) |
| RAG/no-RAG harness (packet alignment, evidence firewall per condition, prompt digest, backend/judge refusal, no fabricated scores) | `test_inference_harness` (6) |
| Ablation reporting (paired-item enforcement, kind discipline, bootstrap CI, exact McNemar, Holm, markdown render) | `test_ablation` (5) |
| App groundwork: settings, content-addressed artifacts (tamper/collision refusal), SQLite history with digest-verified rows, API refusal surface | `test_app_groundwork` (8, G-APP) |
| Adaptive-k, γ sweep/freeze (D12/D13), stats (CI/McNemar/Holm), AUROC | pre-existing gates, still green (G-ADAPT/G-FREEZE/G-METRICS) |

### ⚠️ IMPLEMENTED BUT NOT FULLY VERIFIED
| Component | Why |
|---|---|
| `m1/train/contrastive.py` InfoNCE loop | never executed: no torch/CUDA/dataset here; only its refusal paths are tested. Honest status: **no checkpoint exists** |
| CLI paths against **real** `runs/prepare/p1` artifacts | sandbox has no `runs/`; all CLI verification is fixture/production-shape synthetic (real files are on the operator machine) |
| FastAPI route handlers (happy path) | `fastapi` not installed in this sandbox; absence-refusal + route wiring (when present) tested. Install `m1[app]` to exercise |
| `PostgresResultStore.record/get/list` | **stubs by design at this stage**: `connect()` + portable schema DDL are written and the absent-driver/unreachable-server refusals are tested; the three row methods raise until they are implemented against a live server (SQLite is the working store) |

### ⛔ BLOCKED BY COMPUTE
| Component | Why |
|---|---|
| RAG/no-RAG **generation** (LLaVA-Med-1.5 7B) | NF4 ≈ 4.7–5.7 GB > 4 GB VRAM; paper's own config won't fit the target card |
| Full retriever training execution | GPU-hours on the RTX 2050 + S3 stack; protocol ready, loop unverified |
| Full P1 ranking pass | 44 min stdlib / ~4 min numpy — runnable but **expensive; authorization required** (not executed) |

### 📦 BLOCKED BY EXTERNAL DATA OR ACCESS
| Item | Needed for | Notes |
|---|---|---|
| `runs/prepare/p1/*` frozen artifacts | stages 1–4 | live on operator machine; never fabricated here |
| FairVLMed images + annotations CSV + records.json | stages 1–6 | external dataset download (out of scope for this work) |
| `image_embeddings.npy` (frozen digest `F0BC7F10…4C0D`) / `text_embeddings.npy` (digest recorded in the prepare report) | rank/score | produced by S3 embedding stage |
| RN50-CC12M base checkpoint (safetensors) | training execute | external download; digest must be pinned in the spec (K15) |
| torch + open-clip + pillow + safetensors | training | `pip install` of the S3 extra |
| LLaVA-Med-1.5 weights | RAG stage | **never released by the authors** (issues #41/#46); Meta access + ~14 GB bf16 |
| Domain-ID classifier weights | paper Sec. 3.1 replication | never released; training them needs the other four datasets |
| fastapi/uvicorn/psycopg | app happy paths | `pip install "m1[app]"` |

**Disk/RAM feasibility (16 GB / 4 GB):** retrieval is chunked and bounded —
embeddings ≈ 2 × 10000 × 1024 × 4 B ≈ 80 MB, rankings small, numpy GEMM
matrices ≈ tens of MB; **fine**. Training RN50 at batch 128 fits 4 GB if the
text tower stays off-card (preflight prints the D20 ladder note). Generation
does **not** fit (above).

### 🧭 REQUIRES A RESEARCH DECISION
1. **Factual-accuracy judge** for RAG/no-RAG (no default judge exists — a stand-in would silently become the metric).
2. **InfoNCE temperature** value for `TrainSpec` (not an approved constant; must come from the released training config).
3. **Scope of DPO** (paper Sec. 3.3): implement later vs out of scope (trl, preference pairs, unreleased reference policy).
4. **Domain-ID strategy**: single-domain ophthalmology-first (current structure) vs training a classifier on the other four datasets.
5. **Authorization to run the full P1/P2 passes and training** (A5-style; phrases in the guide).

### ❌ NOT IMPLEMENTED
- DPO preference training stage (decision 3) · paper's LLaVA-Med SFT/LoRA stage · multi-dataset domain retrievers · production deployment (auth/TLS/migrations) · W&B tracking (deliberately: the released script leaks a key).

## 3. Exact commands per experiment

All commands, with cost class and expected outputs, are in
**`docs/EXECUTION_GUIDE.md`** (Stages 0–8). Summary:

| Experiment | Command (PowerShell) | Cost | Output |
|---|---|---|---|
| Environment gate | `python tools\m1_verify.py` | 🟩 | PASS line |
| Artifact readiness | `python tools\m1_s4.py preflight --prepare runs\prepare\p1` (+`verify`, `plan` §Stage 1) | 🟩 | JSON, exit 0 |
| Backend benchmark | `python tools\m1_s4.py bench --synthetic --corpus 7000 --queries 30 --dim 1024 --chunk-rows 16` | 🟨 ~12 s | JSON + projections |
| Bounded rank smoke | `… rank … --max-shards 2` (Stage 3) | 🟩 | partial shards |
| **Full P1 rank** | `… rank … --backend numpy --authorize "I UNDERSTAND THIS RANKS THE FULL EXPERIMENT"` | 🟥 ~4 min numpy / 44 min stdlib | `runs\p1\rankings.jsonl` |
| Score/record/report | `… score` → `record` → `verify-results` → `report` (Stage 4) | 🟩 | `summary.json`, `per_query.jsonl`, ledger row, `report.md` |
| P2 (labels→rank→score) | Stage 5 | 🟩/🟥 | `summary.json` with `auroc` |
| Training plan | `python tools\train_retriever.py --spec spec.json --dry-run` | 🟩 | JSON plan + preflight |
| **Training execute** | `… --execute --authorize "I UNDERSTAND THIS TRAINS A RETRIEVER"` | 🟥 GPU-hours | `fold0.pt` + manifest |
| RAG/no-RAG | none until decisions 1 + weights exist | ⛔ | — |
| Service layer | `uvicorn app.api:create_app --factory --host 0.0.0.0 --port 8000` | 🟩 | HTTP API |

Expensive/authorization-gated: **full rank**, **training execute**, any
7,000 × 7,000 pass. Everything else is bounded and safe.

## 4. Remaining blockers, in order of resolution

1. Move/verify frozen artifacts + dataset onto the operator machine (Stage 1 commands).
2. Install S3 stack + download RN50 checkpoint → `train_retriever --dry-run` → decide temperature (decision 2) → execute with authorization.
3. Decide judge + LLaVA path (decisions 1, and hardware: 4 GB limit) before any RAG number is attempted.
4. Optional: `pip install "m1[app]"` to exercise the FastAPI/psycopg happy paths.

**Nothing in this report claims a trained model, a paper result, or a real-data
evaluation.** See `docs/M1_LIMITATIONS.md`.
