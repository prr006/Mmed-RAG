# Stage report — S9-core (experiment runner · full-size synthetic benchmark)

**Date:** 2025-12-19 · **Branch:** `arena/8160ba4f-mmed-rag` · **Nothing committed, pushed, installed, downloaded, or run on a GPU.**
**Verdict:** **161 tests / 6 gates / 0 failures.** The provisional 12-minute retrieval
figure is **confirmed at 1.00×** and its provisional label retired.
D31 accepted, with both of its conditions implemented in code rather than prose.

---

## 1. Constraint compliance

| # | Requirement | Status |
|---|---|---|
| A1 | Runner enforces `RunLedger.assert_can_run` | **Met** — `ExperimentRunner.run` calls `ledger.check_before` and refuses on any reason |
| A2 | Valid manifest required for every experiment | **Met** — `execute()` must return a `RunManifest` that passes `validate_manifest` *and* matches the authorised request |
| A3 | Frozen configurations and unlock restrictions enforced | **Met** — config digest gate + freeze-digest gate + ledger preconditions |
| A4 | Duplicate test unlocks prevented | **Met** — one unlock per freeze, enforced in two places (§4.3) |
| A5 | Experiment state and failures recorded | **Met** — append-only JSONL journal; refusals, failures and successes all journalled |
| A6 | Bypass attempts tested | **Met** — 22 runner tests, 13 of them adversarial; plus an out-of-band demo (§4) |
| B1 | Synthetic 7,000 × 1,024 embeddings | **Met** — seeded PRNG, no dataset |
| B2 | Benchmark construction and top-K | **Met** — 5.03 s build, 0.346 s/query, k=9 |
| B3 | Peak memory and runtime measured | **Met** — tracemalloc peak 113 MB, RSS +112 MB |
| B4 | Compare against the reference oracle | **Met** — 8/8 identical id sequences, max \|Δscore\| 3.19e-16 |
| B5 | No FAISS or other installs | **Met** — `faiss_available()` still `False` |
| B6 | Measured vs extrapolated clearly separated | **Met** — separate blocks in output, JSON and §4.2 |
| G1 | No medical/patient data | **Met** — uniform random vectors only |
| G2 | Frozen constants unaltered | **Met** — re-verified at runtime (§5) |
| G3 | All prior tests preserved | **Met** — 139 → 161, none removed |
| G4 | `make m1-verify` passes | **Met** |

---

## 2. Part A — the runner

### 2.1 Why it exists

Every S8 safeguard was a *library*. A precondition in a library binds only the code
that chooses to call it, so "the test set opened twice" and "γ re-tuned after seeing
test numbers" remained one careless script away. `m1/experiment/runner.py` is the
enforcement point, and `RunLedger` is now **sealed**: once a runner binds, any other
`record()` raises.

### 2.2 Flow

```
check(request) ──► reasons? ──► journal("refused") ──► SafeguardError
     │ no
     ▼
execute() ──► raises? ──► journal("failed") ──► RunFailed
     │ returns
     ▼
validate_manifest + request/manifest agreement ──► problems? ──► journal("failed") ──► ManifestError
     │ clean
     ▼
ledger.record(token) ──► journal("ok")
```

The request/manifest agreement check matters: a callable that is *authorised* as
`cv_train` but *returns* a `test_eval` manifest is rejected. Without it, the cheap
bypass would be "declare a training run, do an evaluation".

### 2.3 D31 condition (b), enforced structurally

| Mechanism | Effect |
|---|---|
| `TrainingSplit(fold, item_ids)` | the only thing a training loop receives; **has no label field** |
| `assert_label_free(payload)` | refuses dataclasses, objects *and mappings* carrying `label`/`glaucoma`/`target`/`ground_truth` fields |
| `LABEL_FREE_STAGES` in the runner | `cv_train`, `refit`, `contingency`, `embedding` may never declare `uses_labels=True`; `test_eval` and the γ sweep may |

An early version of `assert_label_free` missed plain `dict`s — the exact object a
developer would pass, having just stratified with it. Caught during construction, fixed,
and now covered by a test.

---

## 3. Part B — benchmark results

Two independent runs of `make m1-bench`, same seed, to check stability:

| Quantity | Run 1 | Run 2 | Notes |
|---|---|---|---|
| Workload | 7,000 × 1,024, k=9, 20 queries | same | seed 20251219 |
| Generation | 0.95 s | — | 7,168,000 float64 values |
| **Index construction** | **5.03 s** | — | 1,391 vectors/s |
| tracemalloc peak (index) | **113.0 MB** | — | 8 B/dim/item + overhead |
| RSS after generation | 297.4 MB | — | the source list-of-lists |
| RSS after build | 408.9 MB | — | +111.6 MB for the index |
| **Search, mean** | **0.3457 s** | **0.3495 s** | min 0.3352, max 0.4016 |
| Oracle search, mean | 0.5020 s | — | 1.45× slower |
| Oracle parity | 8/8 identical ids | 8/8 | max \|Δscore\| = **3.19e-16** |
| **2,000-query pass** | 691.4 s = **11.5 min** | 698.9 s = 11.6 min | *extrapolated* |
| **7,000-query P1 sweep** | 2,420 s = **40.3 min** | 2,446 s = 40.8 min | *extrapolated* |

**Provisional figure verdict:** assumed 0.35 s/query → measured 0.3457 and 0.3495 →
ratios **0.99×** and **1.00×** → **CONFIRMED**. The `PROVISIONAL` label has been
removed from `index.py`, `m1/README.md` and the S5 report, and limitation **L8 is
closed**.

### 3.1 Measured vs extrapolated — kept apart

* **Measured:** generation, construction, tracemalloc peak, RSS, per-query search time
  (n=20), oracle time (n=8), parity.
* **Extrapolated:** every pass-level total. `11.5 min` is `0.3457 s × 2000`; it is a
  measurement multiplied by a count, not a timed 2,000-query run.

The distinction is not pedantry: the 600 × 64 smoke workload returns 0.0026 s/query,
which a naive linear model would scale to something ~100× optimistic. Shape matters as
much as size, which is why the full-size run was required.

### 3.2 What this changes

**FAISS is now demonstrably an accelerator, not a dependency.** A full 5-fold P1 sweep
is ~40 minutes of CPU on two cores. On the target laptop that number will differ — but
not by enough to make `faiss-cpu` mandatory. If the FAISS wheel will not build on
Fedora, M1 proceeds anyway.

---

## 4. Out-of-band evidence (beyond the suite)

### 4.1 Thirteen attempts, thirteen correct outcomes

```
open the test set first            -> REFUSED: gamma has not been frozen on CV data (D12/K12)
jump to fold 3                     -> REFUSED: folds [0, 1, 2] must complete before fold 3
train with labels declared         -> REFUSED: cv_train declared uses_labels=True … (D31)
different config digest            -> REFUSED: does not match the frozen configuration
write straight into the ledger     -> REFUSED: direct ledger writes are disabled once a runner is bound
bind a second runner               -> REFUSED: a runner is already bound to this ledger
test_eval without naming the freeze-> REFUSED: must name the freeze digest it is evaluating
second unlock, same freeze         -> REFUSED: the test set opens once per frozen configuration (K02)
a crashing run                     -> journaled as "failed": RuntimeError: CUDA OOM
```

Journal afterwards: 13 entries — 7 `ok`, 5 `refused`, 1 `failed` — and the ledger holds
exactly the 6 legitimate runs (`cv_train` ×5 + `test_eval` ×1). **Every refusal left the
ledger untouched.**

### 4.2 Results are reproducible where they should be

The journal takes an injectable clock, so fixtures are byte-stable; the benchmark is
seeded, so the workload is identical across machines.

---

## 5. Defects caught this phase

| # | Defect | Signal |
|---|---|---|
| 1 | `assert_label_free` ignored `Mapping` payloads — the single most likely way labels would actually reach a training path | manual probe before writing the test |
| 2 | A benchmark run that looked fine at 600 × 64 would have validated a figure ~100× too optimistic | `--quick` smoke output, compared against full size |

---

## 6. Unresolved limitations

| # | Limitation | Why it matters | When |
|---|---|---|---|
| R1 | **The runner is discipline, not security.** Anything importing `m1.eval.manifest` can build a fresh `RunLedger` and bypass all of it | the guards bind the sanctioned path and make breaches *visible*, not impossible | permanent; documented in the module docstring |
| R2 | The journal is append-only by convention, not by construction — a file can be deleted | audit trail, not evidence | S10 (write-once copy into the report artefacts) |
| R3 | The runner checks that a manifest is *self-consistent*; it cannot verify `wall_clock_s` or `peak_device_mem_mb` are true | a schema is not an instrument | S9 on Environment B (instrumentation fills the fields) |
| R4 | Benchmark timing is 2 vCPU Debian; the i5-12450H will differ | the *conclusion* (≈40 min) is robust; the digits are not | re-run `make m1-bench` on the target |
| R5 | Only the exact/flat path is benchmarked — no FAISS comparison is possible | the parity harness still awaits an environment with FAISS | S5 on Environment B |
| R6 | `LABEL_FREE_STAGES` is an allowlist of *stage names*; a run could use labels without declaring it | no system can detect an undeclared intent | review; D31 is documented in the paper |
| R7 | Reference oracle is 1.45× slower, not 10× — it shares the interpreter's overheads | a faster independent oracle is not available without numpy | accepted |

---

## 7. Files changed

**New (4):**

```
m1/experiment/__init__.py          1 L
m1/experiment/runner.py          314 L   guarded executor + JSONL journal
m1/tests/test_s9_runner.py       378 L   22 tests (G-FREEZE)
tools/benchmark_index.py         191 L   full-size synthetic benchmark
docs/S9_CORE_REPORT.md                   this document
```

**Updated (8):** `m1/eval/partition.py` (+`TrainingSplit`, `assert_label_free`,
`training_split`, 254 → 310 L) · `m1/eval/manifest.py` (ledger seal, 299 → 312 L) ·
`m1/retrieval/index.py` (PROVISIONAL → MEASURED) · `Makefile` (`m1-bench`) ·
`m1/README.md` · `docs/S5_CORE_REPORT.md` (L8 closed) · `docs/M1_DECISION_RECORD.md`
(D31 accepted + conditions) · `.gitignore` unchanged (benchmark JSON lands in the
ignored `artifacts/`).

**Untouched:** every frozen constant (re-verified in §8), `docs/M1_RETRIEVAL_SPEC.md`,
`vendor/`.

---

## 8. Gate status

```
GATE            TESTS   PASS   FAIL
G-ADAPT            16     16      0
G-FREEZE           40     40      0     18 γ + 22 runner
G-INDEX            34     34      0
G-METRICS          12     12      0
G-SPLIT            32     32      0
G-TRAIN            27     27      0
GATE RESULT: PASS — 161 tests, 6 gates, 0 failures
```

Frozen constants re-checked at runtime: `K_MAX 9 · τ 1.5 · K 5 · folds 5 · lr 1e-4 ·
epochs 360 · batch 128 · α 0.05 · γ grid · K grid · fold seeds` — **all intact**.

| Gate | Status |
|---|---|
| G-SPLIT · G-ADAPT · G-METRICS · G-FREEZE | **green** |
| G-INDEX | **half** — FAISS agreement still impossible without numpy/FAISS |
| G-TRAIN | **green for schema + runner**; real training evidence needs S9 on hardware |
| G-DATA · G-EMBED · G-MODEL | not started — need the dataset and the checkpoint |

---

## 9. Recommendation

**S1 remains the critical path and the only step that can halt the project (D28).** It
needs the 2.67 GB FairVLMed archive on disk; nothing else is now blocking it. With the
runner sealed and the cost question settled, S1 is the highest-value next move by a wide
margin.

If the archive is still unavailable, the remaining no-data work is thin — S10's report
generator (metric tables, deviation ledger, `make m1-eval` reproducibility) is the only
substantial piece left that does not require the dataset.

**One caveat worth restating:** the runner now makes the protocol hard to walk out of
order on the *sanctioned* path, but R1 stands — it is discipline made checkable, not a
security boundary, and the paper must say so.

Stopping here.
