# `m1/` — retrieval subsystem (S0–S7 surface)

Pure Python 3.11+, **no third-party dependencies** (see `PROVENANCE.md` §3, D29).
Every module here is importable and testable with nothing installed.

```
make m1-verify     # 257 tests, 7 gates, exit 0 required
make m1-bench      # full-size synthetic index benchmark (~17 s)
make m1-preflight  # S1 read-only: source, licence, disk, presence, split evidence (ZIP= / DATASET=)
make m1-fingerprint ZIP=dataset.zip   # S1 conditions 4-9: size, sha256, CRC-32, split, mapping
make m1-audit      # S1 dataset audit: 8 checks, CSV vs tree, NPZ structure/labels (needs the data)
make m1-synthetic  # build a 10k-record synthetic tree to rehearse the audit (SYNTH=...)
make m1-env        # what S0 certified about this machine
```

## Module map

| Path | Responsibility | Gate |
|---|---|---|
| `config.py` | Every scientific constant, with `[P]/[V]/[D]/[H]` provenance tags. A diff here **is** a protocol change. | — |
| `data/schema.py` | Frozen record types + the errors M1 is allowed to raise | G-SPLIT |
| `data/annotations.py` | S2 adapter: released JSON/JSONL → canonical records; reconciliation counts | G-SPLIT |
| `retrieval/similarity.py` | `S⁺ = (1+cos)/2` (C1), guarded `log` gaps, finiteness assertions | G-ADAPT |
| `retrieval/adaptive.py` | The five arms of D16 + fixed-width controls | G-ADAPT |
| `retrieval/ranking.py` | Deterministic ordering with `id`-stable tie-breaks (C8) | G-ADAPT |
| `retrieval/index.py` | S5-core exact nearest-neighbour search, float64, checksummed persistence | G-INDEX |
| `retrieval/backends.py` | Backend protocol + FAISS adapter (declared) + parity harness | G-INDEX |
| `eval/partition.py` | S8 deterministic five-fold split, leakage guards (X1/D31) | G-SPLIT |
| `eval/gamma.py` | γ sweep, cost-matched selection, digest-verified freeze (D12/D13) | G-FREEZE |
| `eval/manifest.py` | K04 run manifest + experiment state machine (D19/D20/D21) | G-TRAIN |
| `experiment/runner.py` | Guarded executor: preconditions → validate → record → journal | G-FREEZE |
| `eval/metrics.py` | Recall@K, MRR, precision@K, consistency@K, kNN-AUROC, balanced accuracy, macro-F1, baselines | G-METRICS |
| `eval/stats.py` | Percentile + fold-block bootstrap, exact McNemar, fold t-interval, Holm | G-METRICS |
| `tests/` | Data-free fixtures and the three gate suites | — |

## The five arms (D16)

| Arm | Rule | Source |
|---|---|---|
| **A** | paper eq.: keep the prefix until the first *consecutive* gap `log(S⁺ᵢ/S⁺ᵢ₊₁) > γ` | paper §3.2 |
| **B1** | released rule on **raw signed** scores: keep while `S₁/Sᵢ < τ = 1.5` | released code |
| **B2** | released rule on `S⁺` — the fair version of B1 | ours |
| **C** | fixed top-K, `K ∈ {1,3,5,9}` | ours (the paper never reports it) |
| **D** | no truncation (≡ C at `K_max = 9`) | ours |

A and B are **different estimators**, not two spellings of one: A asks "is there a
cliff *here*?", B asks "how far has this fallen from the *top*?". That is why both
are run. B1 additionally demonstrates a documented pathology — a negative ratio is
always `< τ`, so on signed scores the rule keeps descending into negative
similarity; the test suite asserts that behaviour numerically.

## Invariants the suite enforces

* every arm returns a **prefix** of the descending order, with `1 ≤ k ≤ K_max`;
* `S⁺` is strictly increasing, so order-only metrics (Recall@K, MRR) cannot be
  flattered by the transform;
* no arm may emit `NaN`/`Inf` (K14), fuzzed over 1,500 random score vectors;
* `k > K_max` raises, never clamps;
* the reserved `validation` split cannot be loaded without an explicit opt-in (K11);
* `AUROC` (rank) and `AUROC` (pairwise) agree to `< 1e-12` on 200 tie-heavy cases;
* permuting the index rows cannot change a score **by one bit** (`math.fsum` is
  correctly rounded), and the top-k survives a save/reload cycle bit-identically;
* a saved index whose payload *or* its id table was edited is refused by checksum;
* the parity harness rejects wrong scores, wrong order, truncated results, duplicate
  ids, and — the subtle one — perfect scores attached to shifted ids;
* the five folds cover the corpus exactly once, leak nothing into their own training
  half, and produce an identical digest across input orders *and* across
  `PYTHONHASHSEED` values;
* `test_eval` is refused without a verified γ freeze, without all five folds, and a
  second time under the same freeze;
* the sealed ledger refuses direct writes, and a training stage declaring label use is
  refused outright (D31 condition b).

## Deliberately absent here

No embedding, no model loading, no dataset path: those are S3/S4 and they need
Environment B and the dataset on disk. Nothing here fakes them.

**FAISS is not installed** and nothing pretends otherwise: `FaissBackend` raises
`BackendUnavailable` with an actionable message, and the parity harness is certified
against seven deliberately broken backends instead. Cost of the stdlib path at production
shape, **measured** at 7,000 × 1,024 (`make m1-bench`): 0.346 s/query, 5.0 s to build,
113 MB peak, so ≈ 11.5 min per 2,000-query pass. The earlier 12-minute figure was an
extrapolation; it is now confirmed at 0.99× and no longer provisional. FAISS remains
an accelerator rather than a dependency.
