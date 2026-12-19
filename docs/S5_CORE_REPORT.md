# Stage report — S5-core (exact search + FAISS parity harness)

**Date:** 2025-12-19 · **Branch:** `arena/8160ba4f-mmed-rag` · **Nothing committed, pushed, installed or downloaded.**
**Verdict:** **G-INDEX 34/34 PASS**, total suite **77 tests / 4 gates / 0 failures**.

---

## 1. Constraint compliance

| # | Requirement | Status |
|---|---|---|
| 1 | Synthetic embeddings only; no medical images or datasets | **Met.** Every vector is `random.uniform`-generated in the test; no dataset path appears anywhere |
| 2 | Implement and test exact nearest-neighbour retrieval | **Met.** `m1/retrieval/index.py`, 20 tests |
| 3 | Deterministic ranking, ties, cosine, invalid inputs, edge cases | **Met.** 20 index tests + 14 harness tests; enumerated in §6 |
| 4 | Prepare FAISS-vs-stdlib parity, do not install FAISS | **Met.** `m1/retrieval/backends.py`; `faiss_available() is False`, asserted by test |
| 5 | Do not modify frozen scientific decisions or constants | **Met.** `m1/config.py` **not touched**. Tolerances live in `backends.py` and are labelled verification tolerances, not scientific constants (§7) |
| 6 | No downloads, installations, GPU runs, dataset access | **Met.** `make m1-env` still reports every package ABSENT |
| 7 | All tests reproducible through `make m1-verify` | **Met.** 77 tests, exit 0 |
| 8 | Report changed files, results, limitations, next gate | this document |

---

## 2. What was built

**`m1/retrieval/index.py` — `ExactIndex`.** Brute-force float64 search with:

* `metric="cosine"` (score `q·v / (‖q‖‖v‖)`) and `metric="ip"` (raw inner product,
  the `faiss.IndexFlatIP` semantics). Building with `"ip"` **asserts unit norm**, so
  the one condition under which IP and cosine agree cannot be assumed silently.
* id-stable tie-breaking reused from `ranking.rank_candidates` — one implementation
  of the ordering rule, not two.
* `exclude_ids`, so a query that is itself in the index cannot pollute a kNN score.
* persistence: JSON header + little-endian float64 payload + SHA-256 over
  **both** the metadata and the payload.

**`m1/retrieval/backends.py` — protocol, adapters, parity harness.**

* `StdlibBackend`, `FaissBackend` (declared; raises `BackendUnavailable` with an
  actionable message), `compare_topk`, `assert_parity`, `ParityResult`.

---

## 3. The measurement that changed a risk

The module's first draft claimed the stdlib index "is not what runs the full
experiments". That claim was untested and **it was wrong**:

| Scale | Measured | Extrapolated |
|---|---|---|
| 1,000 × 1,024, one query | **0.049 s** | — |
| 7,000 × 1,024, one query | — | **≈ 0.35 s** (linear in `n`) |
| 2,000-query pass | — | ≈ 12 min → **11.5 min measured at S9** |
| full 5-fold P1 sweep (7,000 queries) | — | **≈ 41 min** *(provisional)* |

Consequences, now recorded in the code and in `PROVENANCE.md`:

1. **FAISS is an accelerator, not a dependency.** If `faiss-cpu` will not install on
   the target laptop, M1 still runs end-to-end — ~41 min per P1 sweep instead of
   seconds, which is entirely acceptable on a night-by-night schedule.
   **Provisional:** both figures are one 1,000-row measurement extrapolated linearly;
   a full-size 7,000 × 1,024 synthetic benchmark is still owed (tracked as L8 below).
   The *conclusion* survives a 3× correction; the *number* does not yet deserve to.
2. The 4 GB VRAM budget therefore does **not** gate the retrieval evaluation at all;
   it only gates the *retriever training* (S9). This de-risks S5/S6/S8 materially.
3. Memory: 8 B/dim/item in an `array('d')` → 57 MB resident at 7,000 × 1,024.

Caveat, stated as such: measured on **Environment A** (2 vCPU, Debian), extrapolated
linearly from 1,000 rows. It is an estimate with a stated model, not a benchmark of
your i5.

---

## 4. Correctness evidence (not self-agreement)

| Check | Result |
|---|---|
| Hand arithmetic on a **non-unit** vector: ids `[10,20,30]`, `v₁=(3,4)` (‖v‖=5), query `(0.6,0.8)` | index `[1.0, 0.8, 0.98995]` = hand `[1.0, 0.8, 0.98995]` |
| Independent O(n) brute-force oracle, 200 vectors × 20 queries, top-5 | identical id sequences, plain `sum()` not `fsum` |
| Permuted index rows (120 ids, 9 dims) | **bitwise** identical scores — `math.fsum` is correctly rounded, so summation order cannot move a bit |
| `logit_scale` ∈ {14.28, 100} | identical ranking, as a positive scalar must give |
| save → load → search | bit-identical scores, ids, dim, metric |
| payload byte flipped / id table edited | both refused: `checksum mismatch — file is corrupt or was edited` |

---

## 5. The parity harness rejects what it should

Verified by mutants, with the **actual verdict text** printed by the harness:

| Mutant | Harness verdict |
|---|---|
| score +1e-3 on one neighbour | `ok=False` — `score for a shared id differs by 1.000e-03 > atol` |
| swap two well-separated neighbours | `ok=False` — `rank disagreement among ids 2.637e-02 apart (> tie_tol)` |
| return k−1 neighbours | `ok=False` — `returned 4 of 5 neighbours` |
| correct scores, **ids shifted by +7** | `ok=False` — `different id sets (missing [4,9,13], extra [16,18,20])` |
| duplicate id in result | `ok=False` — `duplicate ids in candidate result` |
| backend raises | `ok=False` — `raised: RuntimeError: backend exploded` |
| swap two candidates the reference itself ties | `ok=True`, `strict_ok=False`, `tie_count=1` — tolerated, as designed |

The fourth row is why `compare_topk` was rewritten mid-implementation: the first
version compared position-wise scores only, so a backend returning **right scores
against wrong ids** would have been excused as a legitimate tie. The id-set equality
check plus per-id score comparison closes that hole.

---

## 6. Edge cases covered

`k > n` · `k < 1` · `k == n` · single-item index · empty index (builds, search
refuses) · ragged vectors · id/vector count mismatch · duplicate ids · zero vector
in the index · zero-length query · `NaN`/`±Inf` in index **and** in query · unknown
metric · wrong query dimension · `exclude_ids` consuming slots · `search_many`
equality with per-query search · cosine range ∈ [−1, 1] · negative cosines ranked
below positives · three-way exact tie ordered by ascending id.

---

## 7. Tolerances (documented, not tuned)

| Constant | Value | Justification |
|---|---|---|
| `PARITY_SCORE_ATOL` | `1e-5` | fp32 vs fp64 over ~10³ dims |
| `PARITY_TIE_TOL` | `1e-4` | a swap is excused only for genuinely tied candidates; deliberately 10× the score tolerance |

Both are **verification** tolerances: changing them cannot change a reported metric,
only whether a backend is declared trustworthy. **They are reasoned, not calibrated**
— the first real FAISS run (S5, Environment B) must confirm that `1e-5` is not too
tight for fp32 at 1,024 dims. If it is, the right response is to *measure* the actual
fp32 spread and record it, not to widen the constant until green.

---

## 8. Deviation needing acknowledgment — **D30**

The decision record words `G-INDEX` as "FAISS ↔ numpy oracle". numpy and FAISS are
both absent and may not be installed, so the gate is now **stdlib reference ↔
FAISS**, with the stdlib index *as* the oracle. For the half that can be executed
today the comparison is still between two independent implementations (rank-based
vs pairwise AUROC has a sibling here: exact brute force vs whatever FAISS does).

`docs/M1_DECISION_RECORD.md` is **left unmodified** — D30 is recorded in
`PROVENANCE.md` §4, which is the deviation ledger's purpose. Say the word if you
would rather see it amended in the decision record itself.

---

## 9. Unresolved limitations

| # | Limitation | Consequence | Resolved at |
|---|---|---|---|
| L1 | **`FaissBackend` has never executed** — no numpy, no FAISS | The adapter is ~10 lines and unvalidated by running code | S5 on Environment B, via this harness, before any result depends on it |
| L2 | `atol=1e-5` is reasoned, not measured against real fp32 output | Could be too tight (false alarms) or too loose (masking) | first FAISS run |
| L3 | No test at true 1,024 dims with fp32 | The fp32/fp64 divergence is modelled, not observed | S4/S5 |
| L4 | Persistence validated at 274 B, not at 57 MB | Format is fine in principle; disk behaviour at scale untested | S4/S5 |
| L5 | Build holds each row as a Python list before flattening | transient peak ≈ 3× resident for a very large index | S4 (stream from `.npy`) |
| L6 | Big-endian path written but untested | cannot be exercised on this hardware | never, unless a big-endian host appears |
| L7 | Timing measured on 2 vCPU | extrapolation to the i5 is a model, not a benchmark | S5/S9 |
| ~~L8~~ | ~~The 12-minute figure is PROVISIONAL~~ **CLOSED at S9-core**: measured 0.3457 s/query at 7,000 × 1,024, confirming the extrapolation at 0.99× | — | done, see `docs/S9_CORE_REPORT.md` |

---

## 10. Files changed

**New (4 + 1 report):**

```
m1/retrieval/index.py           299 L   ExactIndex: search, ties, persistence
m1/retrieval/backends.py        265 L   protocol, FAISS adapter, parity harness
m1/tests/test_s5_index.py       315 L   20 tests   (G-INDEX)
m1/tests/test_s5_parity.py      233 L   14 tests   (G-INDEX)
docs/S5_CORE_REPORT.md                  this document
```

**Updated (2):** `m1/README.md` (module map, invariants, FAISS status, measured cost),
`PROVENANCE.md` (D30, G-INDEX status, two new unverified rows).

**Untouched:** `m1/config.py` — every frozen constant (`K_MAX`, γ grid, τ, K=5, α,
seeds, batch) is exactly as accepted. `docs/M1_DECISION_RECORD.md` unmodified.

---

## 11. Gate status

```
GATE            TESTS   PASS   FAIL
G-ADAPT            16     16      0
G-INDEX            34     34      0     <- 20 index + 14 harness
G-METRICS          12     12      0
G-SPLIT            15     15      0
GATE RESULT: PASS — 77 tests, 4 gates, 0 failures
```

`G-INDEX` is **half-discharged**: the reference semantics and the certification
apparatus are done; FAISS agreement awaits an environment that can import it.

---

## 12. Next gate

Two candidates, in preference order:

1. **S1 — ingest + integrity audit.** The real blocker, and it can *halt* on the
   split column (D28). Needs the 2.67 GB archive on disk.
2. If the archive is still unavailable: **S8-core**, which is data-free — the
   five-fold partition logic (X1: folds partition *training*, queries are held out),
   the γ-sweep harness over CV folds with freeze-at-the-end semantics (D12/K12), and
   the K04 run-manifest schema. That would close `G-SPLIT`'s remaining half and the
   freezing half of `G-FREEZE` without touching a single image.

I recommend S1 if the dataset is present, S8-core otherwise. Stopping here.
