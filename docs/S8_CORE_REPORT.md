# Stage report — S8-core (partitioning · γ sweep · run manifest)

**Date:** 2025-12-19 · **Branch:** `arena/8160ba4f-mmed-rag` · **Nothing committed, pushed, installed, downloaded or run on a GPU.**
**Verdict:** **139 tests / 6 gates / 0 failures.** `make m1-verify` exits 0.
`docs/M1_DECISION_RECORD.md` updated to **revision 3** (D30 accepted, D31 added).

---

## 1. Constraint compliance

| # | Requirement | Status |
|---|---|---|
| 1 | Deterministic five-fold partitioning per X1 | **Met.** `m1/eval/partition.py` — stratified, seeded, order-independent |
| 2 | Disjointness, coverage, reproducibility, leakage prevention | **Met.** 17 tests; §4 adds an out-of-band audit across `PYTHONHASHSEED` values |
| 3 | γ-sweep harness | **Met.** `m1/eval/gamma.py` — grid sweep, cost-matched selection, fixed-K frontier alongside |
| 4 | γ chosen on CV only, frozen before test evaluation | **Met.** provenance guard + digest-verified `GammaFreeze` + ledger precondition |
| 5 | K04 run-manifest schema implemented and validated | **Met.** `m1/eval/manifest.py` — 22 fields, 20+ rules, warnings separated from violations |
| 6 | Invalid configurations and incomplete states tested | **Met.** 27 manifest tests, including the four stage-ordering refusals |
| 7 | No dataset access, downloads, installations, GPU runs | **Met.** every input is `random.Random`-generated; `make m1-env` unchanged |
| 8 | No change to frozen scientific decisions or constants | **Met** — see §2.1: `config.py` is **append-only** this turn |
| 9 | Preserve all tests; `make m1-verify` passes | **Met.** 77 → 139 tests, no test removed or weakened |
| 10 | Report files, results, limitations, gates | this document |

---

## 2. What was built

### 2.1 `config.py` — append-only (requirement 8)

A new `S8` block adds `PARTITION_SEED = 20251219`, `PARTITION_STRATEGY`,
`SWEEP_PROVENANCE`, `FORBIDDEN_SWEEP_PROVENANCE`, `STAGES`, `VRAM_LIMIT_MB`,
`VRAM_WARN_MB`. **No existing value was touched** — re-asserted at runtime:

```
K_MAX 9 · GAMMA_GRID (0.05…1.0) · TAU 1.5 · PRIMARY_K 5 · N_FOLDS 5 · LR 1e-4 · EPOCHS 360 · BATCH 128
```

### 2.2 `m1/eval/partition.py` (254 L) — **D31**

X1 and D04 fix how *many* folds (5) and how big (1,400 query / 5,600 train), but not
*which items*. That was unspecified, so it is now decided and flagged:

> **D31 — label-stratified assignment.** Group by glaucoma label → shuffle each
> stratum with a seed derived from `sha256(PARTITION_SEED, label)` → deal round-robin
> → deterministic rebalance until sizes differ by ≤ 1.

Two consequences: every fold contains both classes, so a per-fold AUROC is defined at
all (contiguous id blocks give no such guarantee and would confound fold variance with
acquisition order); and the strategy is **not** silently substituted — asking for
stratification without complete labels raises rather than falling back to hashing.

The API: `Fold(query_ids, train_ids).leakage()`, `FoldPlan.assert_valid()`,
`digest()`, `assert_no_overlap()` for corpus↔test.

### 2.3 `m1/eval/gamma.py` (309 L)

* `sweep_gamma(cases, grid, utility=…)` — evaluates the pre-registered grid, reports
  `mean_k`, `mean_utility`, and `excess = utility − frontier_at(mean_k)`.
* **Selection is cost-matched, not raw-utility.** A test proves the two rules disagree
  on the same table and that the cost-matched row is the one chosen.
* The utility function is **pluggable** (`consistency_utility` is the default), so M2
  can sweep γ against answer accuracy without editing the module.
* `freeze_gamma(...)` → `GammaFreeze` carrying a SHA-256 over its own payload;
  `verify_freeze` detects edits; `assert_test_allowed(None)` refuses.

### 2.4 `m1/eval/manifest.py` (299 L)

22 fields per run (K04), `validate_manifest` returning **all** violations in one pass,
`warnings_for` keeping non-fatal observations separate, and `RunLedger` enforcing the
protocol order.

---

## 3. Test results

```
GATE            TESTS   PASS   FAIL
G-ADAPT            16     16      0
G-FREEZE           18     18      0      γ sweep, selection, freeze
G-INDEX            34     34      0
G-METRICS          12     12      0
G-SPLIT            32     32      0      15 annotation + 17 partition
G-TRAIN            27     27      0      K04 manifest + state machine
GATE RESULT: PASS — 139 tests, 6 gates, 0 failures
```

---

## 4. Evidence beyond the suite

### 4.1 Reproducibility is not an artefact of the interpreter

`hash()` is salted per process, so a partition built on it would look reproducible
inside one process and differ between two. The digests were compared across three
interpreter instances:

```
PYTHONHASHSEED=0     -> a8a7244a7e6d522b9d02   sizes [1400,1400,1400,1400,1400]
PYTHONHASHSEED=1     -> a8a7244a7e6d522b9d02   sizes [1400,1400,1400,1400,1400]
PYTHONHASHSEED=12345 -> a8a7244a7e6d522b9d02   sizes [1400,1400,1400,1400,1400]
```

### 4.2 X1 leakage audit on the real corpus shape

7,000 ids, 5 folds: **0** items in common between any fold's query and train halves;
positives per fold `[700, 700, 700, 700, 700]`; train size `[5600] × 5`. This is the
property the whole five-fold design rests on, so it is checked outside the suite too.

### 4.3 What the validator says about a realistic misconceived run

A run at batch 128, 4× accumulation, `lr=1e-3`, 100 epochs:

```
- lr 0.001 does not match the linear-scaling table for batch 128 (0.0001) …
- epochs 100 != 360 without a declared deviation
- effective_negatives 512 > batch_size 128: gradient accumulation does not add InfoNCE negatives
- accum_freq > 1 requires effective_negatives_note …
- effective_negatives was multiplied by accum_freq — that is the misconception K04 exists to catch
- steps 15840 matches neither floor(4300) nor ceil(4400) …
- s_per_epoch × epochs = 1000.0s disagrees with wall_clock_s = 3600.0s
```

Seven independent catches, none of which required looking at a GPU.

### 4.4 The test set cannot be opened early

```
after 3 folds -> ["requires all folds; missing [3, 4]",
                  "refused: gamma has not been frozen on cross-validation data (D12/K12)"]
after 5 folds -> ["refused: gamma has not been frozen …"]
with freeze   -> []
second unlock -> ["this freeze (08ce4188251b…) already has a test evaluation;
                   the test set opens once per frozen configuration (K02)"]
```

---

## 5. Defects caught by the gates

| # | Defect | Signal |
|---|---|---|
| 1 | Test fixture set `effective_negatives=128` for `batch_size=96` — a manifest that could not physically exist | the validator refused it; fixture corrected |
| 2 | `cv_manifest(fold=None)` crashed computing `seed=1000+fold` before validation could report anything | `test_fold_and_seed_rules` |
| 3 | Three timing/`steps` expectations were internally inconsistent (`wall_clock_s` held fixed while `epochs` changed) | `test_epoch_budget…`, `test_lr_must_follow…` |
| 4 | A "invalid QueryCase" test constructed the bad object *before* the `try`, so it could never reach its own assertion | `test_query_case_validation` |

Also corrected in review: the sweep's utility was hard-coded to neighbour consistency,
which would have blocked an M2 sweep over answer accuracy — now a public parameter with
the same default.

---

## 6. Unresolved limitations

| # | Limitation | Why it matters | When |
|---|---|---|---|
| S1 | **The freeze digest proves integrity, not good faith.** It detects an edited freeze; it cannot stop someone deleting it and re-tuning after seeing test numbers | discipline + K02 logging, not cryptography | process |
| S2 | **`RunLedger` is a library, not a checkpoint.** A run executed outside it bypasses every precondition | the guards bind only the code path that uses them | S9: make the runner call `assert_can_run` |
| S3 | The manifest records what was *claimed*; it cannot verify `wall_clock_s` or `peak_device_mem_mb` are true | it is a schema, not an instrument | S9 (instrumentation writes the fields) |
| S4 | Stratification **uses the label** for partitioning | standard for k-fold classification, but it must be stated in the report; it also makes folds slightly more balanced than the true test prevalence | report |
| S5 | No real 5,600-image run has exercised the ledger | synthetic fixtures only | S9 |
| S6 | The ledger is in-memory; no on-disk journal | a restart loses the record | S9 (write JSONL) |
| S7 | `diversity`: `PARTITION_SEED` is a fixed literal, so a *different* partition can only be obtained by editing config | deliberate (reproducibility), but it means no seed-sensitivity analysis of the fold split | optional |
| S8 | Timing/`steps` conventions accept both `floor` and `ceil` dataloader semantics | a run using `drop_last` and one not are indistinguishable in the manifest | S9 notes |

---

## 7. Files changed

**New (7):**

```
m1/eval/partition.py            254 L   five-fold split, leakage guards (D31)
m1/eval/gamma.py                309 L   γ sweep, cost-matched selection, freeze
m1/eval/manifest.py             299 L   K04 schema + experiment state machine
m1/tests/test_s8_partition.py   219 L   17 tests  (G-SPLIT)
m1/tests/test_s8_gamma.py       243 L   18 tests  (G-FREEZE)
m1/tests/test_s8_manifest.py    247 L   27 tests  (G-TRAIN)
m1/tests/s8_fixtures.py         105 L   shared synthetic cases + manifests
docs/S8_CORE_REPORT.md                  this document
```

**Updated (5):** `m1/config.py` (append-only S8 block, 133 → 153 L) ·
`docs/M1_DECISION_RECORD.md` (revision 3: D30 accepted, D31 added) ·
`PROVENANCE.md` (D31 ledger entry) · `m1/README.md` (3 modules, 139 tests, provisional
cost label) · `m1/retrieval/index.py` + `docs/S5_CORE_REPORT.md` (**12-minute estimate
labelled PROVISIONAL**, with new limitation L8).

**Explicitly untouched:** every existing constant's value; `docs/M1_RETRIEVAL_SPEC.md`;
the vendored upstream (still declared, not checked out).

---

## 8. Remaining gates

| Gate | Status |
|---|---|
| G-SPLIT | **green** (annotation adapter + partition) |
| G-ADAPT | **green** |
| G-METRICS | **green** |
| G-INDEX | **half** — FAISS agreement pending an environment that can import it |
| G-FREEZE | **green** for γ freezing; config tagging lands at S9 |
| G-TRAIN | **green for the schema**; the actual training evidence needs S9 |
| G-DATA | **not started** — needs the dataset; may **halt** (D28) |
| G-EMBED | not started — needs S4 |
| G-MODEL | not started — needs the checkpoint |

## 9. Recommendation

**S1 — ingest + integrity audit** remains the critical path, and it is the only
remaining step that can *halt* the project. It needs the 2.67 GB FairVLMed archive on
disk.

If the archive is still unavailable, the highest-value remaining no-data work is
**S9-core**: the runner that writes manifests and calls `assert_can_run` (closing S2 and
S3 above), plus the synthetic full-size indexing benchmark that would settle the
**provisional 12-minute figure** (closing L8) — both needable without a dataset or a GPU.

**D31 needs your acknowledgment.** Stopping here.
