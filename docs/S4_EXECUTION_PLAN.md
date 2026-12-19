# S4.1–S4.8 — consolidated execution plan (planning only)

**Status:** plan, not implementation. No source modified, no data or embedding accessed, no extraction,
no GPU work, no install, no commit, no push. S4.0 is closed and accepted (299 tests, 8 gates, 0
failures).

**Goal:** finish the remaining stages faster **without** dropping a check. Every optimisation below is
either (a) work that does not depend on a blocked input, run while the block is open, or (b) a single
artefact reused by several consumers instead of recomputed. Nothing removes a test, gate, control or
endpoint.

---

## 1. What S4.0 already banked (so the remaining plan does not re-do it)

| Landed | Consequence for what remains |
|---|---|
| `config.py` eleven constants (D32) | no constant work left; nothing to re-approve |
| K15/K16 artefact validation, `.npy` header parsing, `struct` fallback, `NumpyRequired` | S4.1 is *wiring*, not validation logic |
| Filename alignment with distinct error kinds, no id arithmetic | S4.1 has no remaining join logic |
| Split-guarded store, `SplitForbidden` (a `ConfigError`) vs `SplitAbsent` | D03 enforcement already testable |
| Chunked float64 search, canonical tie rule, exclusions, boundary-tie counting, parity helper | S4.2 is a *streaming runner*, not a search rewrite |
| P1/P2 set construction, collision report, pooled-vs-fold identity, `RankingFreeze`, glaucoma fraction, filename-joined AUROC, 713 refusal | S4.4's mathematics already exists and is tested |
| `RetrievalRunRecord`, validator, `CLAIM_SCOPES` allowlist, `RetrievalLedger` | S4.5 is driver plumbing, not schema design |
| 42 G-RETR tests | new tests only for new surfaces; the 42 stay untouched |

**Consequence:** S4.1 and S4.5 are ~70 % done, S4.2 and S4.4 are ~40 % done. The critical path is no
longer code volume — it is the operator's text extraction and the two long ranking passes.

---

## 2. Stage-by-stage specification

Legend — **Agent**: my active work in this sandbox (stdlib, synthetic fixtures). **Machine**: your HP
Victus. Times marked `[E]` are estimates, `[D]` derived from arithmetic or a measured number. The one
measured reference is **0.3457 s/query** for the float64 stdlib path (S9, measured on an Arena vCPU —
*not* on your laptop; see §9).

### S4.1 — real-artefact bundle and provenance wiring

| | |
|---|---|
| Deliverables | `m1/embedding/bundle.py` (`EmbeddingBundle`: spec → `inspect()` → `Alignment` → `EmbeddingStore` → `provenance.json`); `m1/tests/test_s4_bundle.py` (~6 tests: digest chain, records reconciliation, forbidden-present reporting, JSON schema round-trip, refusal when the checkpoint digest is absent, refusal when image/text dims disagree) |
| Inputs | verified digests already held: image `F0BC7F10…4C0D`, checkpoint `3c35fde8…6972`, records `84be486b…b12`; text digest arrives from S4.3b |
| Parallel with | S4.3a (extraction script), S4.3 (metrics) — no shared files |
| Needs | Agent: yes. Machine: **only** for the final live bundle build (~5 s: 41 MB hash + header) |
| Agent time | ~40–60 min `[E]` |
| Machine time | < 10 s `[D]` |
| Acceptance | bundle builds from synthetic fixtures in tests; live build prints every digest and refuses if any is missing; `make m1-verify` green |
| Blocks | S4.6 (first real run) |

### S4.2 — streaming ranking runner and the parity sample

| | |
|---|---|
| Deliverables | `m1/retrieval/rank_run.py`: rank N queries in chunks, **persist top-`RETR_STORE_K`=15** per query as JSONL with id, score and rank, plus `boundary_tie_count`, corpus digest, tie rule and `chunk_rows`; `tools/s4_parity_sample.py` (200-query parity vs `ExactIndex`); tests (~5: determinism of the JSONL, top-15 cap recorded, boundary-tie flag, digest stamped into the header, refusal when k exceeds the cap) |
| Inputs | S4.1 bundle; S4.0 `corpus.search` |
| Parallel with | S4.3a, S4.3, S4.4 |
| Needs | Agent: yes. Machine: yes for real runs (parity sample 69 s `[D]`) |
| Agent time | ~50–70 min `[E]` |
| Machine time | parity sample 69 s `[D]`; the long passes belong to S4.7/S4.8 |
| Acceptance | identical JSONL on rerun; parity exact on 200 real queries, any boundary-tie flips classified and counted, never tuned away |
| Blocks | S4.7, S4.8 |

**Reuse decision that carries the biggest saving:** the runner stores the **top-15** per query, not the
full ranking. 15 is the maximum any approved consumer needs (`K_MAX_SWEEP` tops out at 15, D18 needs
R@10/MRR@10, D16 arm C uses `K_GRID` ≤ 9). That makes every metric, every arm and every γ re-derivable
**without re-ranking**. Storage: 308 KiB for P1, 35 KiB for P2 `[D]`.

### S4.3 — metrics assembly (endpoints) and diagnostics

| | |
|---|---|
| Deliverables | `m1/eval/ndcg.py` (binary-gain nDCG with `IDCG=0 ⇒ null` + reason, pure stdlib); `m1/eval/retrieval_metrics.py` (rankings → R@1/5/10, MRR@10 from D18; P@K and nDCG@K emitted only into a diagnostics block; fold dispersion from the same rankings); tests (~6, including the fold-mean identity on real-shaped data and the "diagnostics never reach a confirmatory table" separation) |
| Inputs | S4.2 JSONL format (settled in S4.2) |
| Parallel with | S4.1, S4.3a, S4.4 |
| Needs | Agent only. No machine, no data |
| Agent time | ~50–70 min `[E]` |
| Machine time | 0 |
| Acceptance | closed-form fixtures (hand-computable R@K, MRR, nDCG); U3 boundary honoured; D18 set unchanged |
| Blocks | S4.4 |

### S4.3a — text-embedding preflight (script + operator run)

| | |
|---|---|
| Deliverables | `tools/s4_extract_text.py` with `--preflight N=8`: assert tokenizer present → `context_length == TEXT_CONTEXT_LEN` → equals the image run's recorded value → `encode_text(normalize=True)` → `‖v‖ = 1 ± 1e-5` → write `preflight.json` (dims, norms, token stats, timings, checkpoint digests). Abort on any mismatch, no pad/truncate fallback. Tests: tokenizer-assertion logic against a stub tokenizer with context 76, 77 and missing attribute (~4 tests, no torch needed) |
| Inputs | checkpoint file on the Victus, tokenizer files, the CSV (7,000 train rows' `gpt4_summary`) |
| Parallel with | S4.1, S4.2, S4.3, S4.4 — **the script can be written and unit-tested now** |
| Needs | Agent: yes. **Machine: yes — GPU or CPU, checkpoint, CSV** |
| Agent time | ~40–50 min `[E]` |
| Machine time | minutes; exact throughput **unknown until the 8-text pilot** `[E]` |
| Acceptance | `preflight.json` shows context 77, dims 1024, norms within tolerance, and a per-batch timing that lets the full run be predicted before it is authorised |
| Blocks | **S4.3b — this is the critical path head** |

### S4.3b — full 7,000-text extraction (operator run)

| | |
|---|---|
| Deliverables | `text_embeddings.npy` `(7000,1024)` float32 + `token_stats.json` (truncation count, max tokens, histogram) + `manifest.json` with file **and** array SHA-256, checkpoint/tokenizer digests, code SHA |
| Inputs | S4.3a evidence + explicit approval; same script, `--full` |
| Parallel with | nothing on the machine (see §9); agent can meanwhile finish S4.4 |
| Needs | **Machine only** |
| Machine time | pilot-scaled: 110 batches of 64 `[D]`; if the pilot batch takes T s, total ≈ 110·T + startup. At T = 0.1 s ⇒ ~11 s; at T = 1 s ⇒ ~2 min `[E]` |
| Acceptance | shape/dtype/norm checks pass; rerun diff < 1e-6 on the pilot rows; digest recorded; no unapproved dependency was installed |
| Blocks | S4.6 (P1 needs the text payload) |

### S4.4 — evaluation driver, end-to-end on fixtures

| | |
|---|---|
| Deliverables | `m1/experiment/s4_driver.py`: bundle → rank (or load frozen JSONL) → freeze → metrics → `RetrievalRunRecord` → `RetrievalLedger` → `summary.json`; `--fixtures` mode running the whole path on synthetic data; tests (~6: byte-identical rerun, label access refused before freeze, 713 refusal, record validates, summary carries `claim_scope`, ledger append-only) |
| Inputs | S4.1, S4.2, S4.3 |
| Parallel with | nothing after S4.3 (this is the join point) |
| Needs | Agent only in fixture mode |
| Agent time | ~60–80 min `[E]` |
| Machine time | 0 in fixture mode |
| Acceptance | fixture end-to-end twice → identical bytes; every refusal path exercised |
| Blocks | S4.6 |

### S4.5 — record, ledger and report plumbing

| | |
|---|---|
| Deliverables | driver wiring (above), `m1/eval/report.py` writer that renders a summary from `summary.json` + provenance without recomputing anything; the report skeleton for S4.7/S4.8 prepared empty (placeholders for numbers, all provenance filled in) |
| Inputs | S4.4 |
| Parallel with | S4.3b (machine-side extraction) |
| Needs | Agent only |
| Agent time | ~30–40 min `[E]` |
| Acceptance | report generated from a fixture summary; no number appears that is not traceable to a digest-carrying file |
| Blocks | S4.7 (report format), S4.9-style write-up |

### S4.6 — first real run, 10 queries, both tracks

| | |
|---|---|
| Deliverables | two live runs (P1: 10 image→text queries; P2: 10 image→image queries) with full manifests; a wiring verdict |
| Inputs | S4.1 live bundle, S4.2 runner, S4.3b text payload, S4.5 driver |
| Needs | Machine |
| Machine time | ~7 s `[D]` (10 × 0.3457 s × 2 tracks) |
| Acceptance | scores are plausible (P1 top-1 near 1.0 for paired reports; P2 fractions in {0, .2, .4, .6, .8, 1}), digests recorded, no exception paths hit |
| Blocks | S4.7, S4.8 |

### S4.7 — P1 confirmatory pass + γ sweep + freeze

| | |
|---|---|
| Deliverables | one ranking pass over all 7,000 queries (top-15 stored) → R@1/5/10, MRR@10 pooled + fold dispersion; the D16 arms evaluated **from the stored rankings** per fold; γ sweep over `GAMMA_GRID`; frozen γ with digest in the ledger |
| Inputs | S4.6 verdict |
| Needs | Machine |
| Machine time | **40.3 min** `[D]` for the ranking pass; arm/γ evaluation is post-processing over 308 KiB, seconds. Laptop variance: 60–80 min at 1.5–2× `[E]` |
| Acceptance | pooled = mean of fold means exactly; γ freeze emitted with `SWEEP_PROVENANCE="cv"` and no test provenance; ledger records the freeze |
| Blocks | S4.8 (label unlock needs the freeze) |

**Reuse decision:** the γ sweep and all five arms read the *same* stored rankings. One 40-minute pass
serves P1's endpoint, the fold dispersion and the whole γ freeze. Running five arms as five ranking
passes would cost 3.4 h for identical numbers.

### S4.8 — P2 confirmatory endpoint (713 stays deferred)

| | |
|---|---|
| Deliverables | 2,000-query ranking pass → top-6 stored → freeze → **then** label access → top-5 glaucoma fraction per query → AUROC; `knn_confirmatory` record; separate summary. No `secondary_713` artefact |
| Inputs | S4.7 freeze digest |
| Needs | Machine |
| Machine time | **11.5 min** `[D]` |
| Acceptance | label access provably after freeze (freeze digest in the record, `RankingFreeze` asserted); AUROC joined by filename; 713 endpoint absent, not approximated |
| Blocks | final report |

---

## 3. Dependency graph

```
                 ┌─────────────────────────── agent work (sandbox, no data) ───────────────────────────┐
                 │                                                                                     │
  S4.0 ✔ ──┬── S4.1 bundle ─────────────────────────────┐                                             │
           ├── S4.2 rank runner (JSONL top-15) ─────────┤                                             │
           ├── S4.3a extraction script ──[machine]──> preflight.json ──approval──> S4.3b ──┐            │
           ├── S4.3 ndcg + metrics ──────────────────────┤                                  │            │
           └── (S4.4 needs 1,2,3) ──> S4.4 driver ──> S4.5 report ──┐                        │            │
                                                                     │                        │            │
                                              S4.6 first real run ◄─┴────────────────────────┘            │
                                                     │                                                  │
                                        ┌────────────┴────────────┐                                     │
                                        ▼                         ▼                                     │
                              S4.7 P1 pass + γ freeze       (waits for freeze)                          │
                                        │                         │                                     │
                                        └────────► S4.8 P2 pass + unlock ──► final report               │
                 └─────────────────────────────────────────────────────────────────────────────────────┘
```

**Critical path:** `S4.3a script (agent) → operator preflight → S4.3b extraction → S4.6 smoke →
S4.7 P1 pass (40 min) → S4.8 P2 pass (11.5 min) → report`.

Everything else — S4.1, S4.2, S4.3, S4.4, S4.5 — is **off** the critical path and can all be finished
before the operator's preflight evidence arrives. That is the whole acceleration: the machine-bound tail
(~55 min) is the only thing that cannot be compressed by working harder, so we make sure it starts as
early as possible and runs exactly once.

---

## 4. Evaluation of the proposed acceleration opportunities

| Opportunity | Verdict | Reasoning |
|---|---|---|
| Prepare evaluation infrastructure while the text preflight is reviewed | **Yes, do it** | S4.1–S4.5 need no real embedding; fixtures are synthetic. This is the main off-critical-path win |
| Develop P1/P2 integration on synthetic fixtures before real embeddings exist | **Yes** | already the pattern of S4.0; `--fixtures` mode makes the whole driver runnable today |
| Independent manifest/digest/alignment validation in parallel | **Yes** | separate modules, separate tests, no shared files |
| Batch verification at checkpoints | **Yes, with care** | the suite costs ~3 s, so batching it saves little; the expensive thing is *real-data* runs, and those are already only three (smoke 7 s, P1 40 min, P2 11.5 min) |
| Reuse the verified 10,000 image embeddings | **Yes, mandatory** | never regenerate; verify by digest only (41 MB hash, seconds) |
| Avoid repeated dataset scans | **Yes** | one bundle build; the CSV is parsed once per run, not per query |
| Reporting/reproducibility infrastructure before results | **Yes** | S4.5's report writer produces the skeleton with provenance filled and numbers blank |
| **Additional:** store top-15 per query, derive every metric/arm/γ from it | **Yes — largest win** | turns a per-metric ranking cost into a per-dataset one; 308 KiB serves P1 + five arms + γ |
| **Additional:** run the γ sweep from the P1 rankings instead of re-ranking per arm | **Yes** | 40 min instead of ~3.4 h, identical numbers |
| **Additional:** use fold partitions as pure post-processing | **Yes** | each query appears once, so fold means are free; no second pass |
| **Additional:** skip building a BLAS/vectorised path | **Yes, recommended** | see below |
| **Additional:** parity on a 200-query sample instead of the full corpus | **Yes** | 69 s instead of 40 min; a parity bug at query 3,000 would be a systematic bug, not a rare one |
| **Additional:** freeze rankings to disk before any label access | **Yes** | makes the D17 ordering auditable rather than asserted |

### The BLAS question — a real decision, not a shortcut

The pure-Python float64 path is bit-identical to `ExactIndex` (same `math.fsum`, same norm product),
which is *why* parity is exact. A BLAS path would be much faster but could differ in the last bits and
flip near-ties. Since the whole confirmatory tail costs ~52 minutes, **the recommendation is not to
build the vectorised path at all**: it buys ~50 minutes of machine time and costs an exactness argument.
If speed ever matters, the vectorised path can be added behind the same interface *for exploration
only*, with the confirmatory numbers still produced by the frozen stdlib path.

---

## 5. Parallel workstream schedule

| Lane | Content | Runs on | Can start |
|---|---|---|---|
| **L1** | S4.1 bundle → S4.2 runner → S4.3 metrics → S4.4 driver → S4.5 report | Agent | immediately (each step sequential within the lane) |
| **L2** | S4.3a extraction script + stub-tokenizer tests → operator preflight | Agent, then Victus | immediately |
| **L3** | operator preflight (8 texts) → approval → S4.3b full extraction | Victus | as soon as L2's script is delivered |
| **L4** | S4.6 smoke → S4.7 P1 pass → S4.8 P2 pass | Victus | after L1 + L3 finish |
| **L5** | report skeleton, provenance tables, reproducibility appendix | Agent | immediately, filled in at the end |

L1 and L2 run in the same agent session, interleaved. L3 sits idle only while I finish L2. L4 is the
only strictly serial, machine-bound lane.

---

## 6. Authorization boundaries

| Boundary | Authorises | Does **not** authorise |
|---|---|---|
| **A1 — off-path code** | S4.1, S4.2, S4.3, S4.4 (fixture mode), S4.5: modules + ~23 new tests | any real artefact access, any run against the dataset |
| **A2 — extraction script** | `tools/s4_extract_text.py` + its unit tests; delivery of the preflight command | executing it, installing anything, touching the checkpoint |
| **A3 — preflight run** (you) | running `--preflight 8` on the Victus and returning `preflight.json` | authorising the full extraction |
| **A4 — full extraction** (after A3 evidence) | `--full` producing `text_embeddings.npy` + manifest | any evaluation |
| **A5 — confirmatory runs** | S4.6 smoke, S4.7 P1 pass + γ freeze, S4.8 P2 pass with the single label unlock | the 713 endpoint, any re-tuning, any second unlock |

Each boundary ends with a report and a stop; no boundary silently rolls into the next.

---

## 7. Verification checkpoints (batched, no redundant full runs)

| Checkpoint | After | Runs |
|---|---|---|
| **CP1** | L1 complete (S4.1–S4.5) | one full suite; fixture end-to-end twice for byte-identity |
| **CP2** | preflight evidence | suite (unaffected, but cheap); review `preflight.json` |
| **CP3** | full extraction | suite; artefact checks (shape, dtype, norm, digest, rerun diff) |
| **CP4** | S4.6 smoke | suite; wiring verdict |
| **CP5** | S4.7 + S4.8 | final suite; pooled/fold identity; freeze-before-label audit; report |

Four code-touching checkpoints and one final audit. The suite runs ~3 s; the reason not to run it more
often is not cost but noise — a run per micro-edit tells you nothing new.

---

## 8. Time budget

| | Agent (sandbox) | Victus machine |
|---|---|---|
| S4.1 bundle | 40–60 min `[E]` | < 10 s |
| S4.2 runner + parity | 50–70 min `[E]` | 69 s (sample) |
| S4.3 metrics | 50–70 min `[E]` | 0 |
| S4.3a script + tests | 40–50 min `[E]` | minutes (preflight) |
| S4.3b extraction | 0 | ~11 s – 2 min `[E]`, pilot-scaled |
| S4.4 driver | 60–80 min `[E]` | 0 |
| S4.5 report | 30–40 min `[E]` | 0 |
| S4.6 smoke | 10 min to review | ~7 s |
| S4.7 P1 + γ | 20 min to review | 40 min `[D]` (60–80 min at 1.5–2× laptop penalty `[E]`) |
| S4.8 P2 | 20 min to review | 11.5 min `[D]` |
| **Total** | **~5 h `[E]`** | **~55 min `[D]`, up to ~95 min `[E]` with laptop variance** |

Calendar estimate with review gates: two working cycles. Cycle 1 — L1+L2 delivered, CP1, extraction
script handed over. Cycle 2 — preflight, extraction, then one machine session of ~1 h for the
confirmatory tail, then CP5 and the final report.

**What is genuinely uncertain:** the extraction throughput (only the pilot can tell), and the laptop's
single-core speed relative to the 0.3457 s/query measured on an Arena vCPU. Both are measured before
they matter — the pilot sizes the extraction, and the 69 s parity sample calibrates the ranking rate
before the 40-minute pass is launched.

---

## 9. Contention risks on the HP Victus (i5-12450H, RTX 2050 4 GB, 16 GB RAM)

| Resource | Risk | Mitigation |
|---|---|---|
| **VRAM 4 GB** | loading both towers, or a batch too large, OOMs | text tower only; batch 64 at 77 tokens is small; if OOM, drop to 32 and record it as a deviation — never silently |
| **RAM 16 GB** | a full 7,000×7,000 float64 score matrix would be 392 MB — survivable but pointless | chunking already caps the peak at 28.7 MB `[D]`; corpus held once at 57 MB |
| **CPU** | the 40-min pass is single-threaded and GIL-bound; Windows background tasks steal cores and a laptop thermal-throttles | run the pass plugged in, on a cool surface, with updates paused; expect 1.5–2× slowdown vs the vCPU measurement |
| **Concurrent runs** | extraction (GPU/CPU) + ranking (CPU) at once → thermal throttle and shared memory bandwidth | sequence them: extraction finishes in minutes, so do it first, then the passes |
| **Disk** | ~70 MB artefacts, ~350 KiB rankings — no risk | but keep `runs/` out of OneDrive sync, which would upload while written |
| **GPU/CPU contention with my sandbox** | none — different machines; my work never touches your hardware | — |

---

## 10. Non-negotiables, restated as enforced controls

| Requirement | Where it is enforced |
|---|---|
| No test or gate removed | 42 G-RETR + 257 pre-existing stay; new tests are additive |
| Split isolation unchanged | `SplitForbidden` is a `ConfigError`; test C1/C2/C4 |
| Artefact validation unchanged | K15/K16 in `inspect`; tests A1–A8 |
| Label access restricted | `RankingFreeze` + `assert_test_allowed`; tests G2, H1 |
| P1/P2 definitions unchanged | Option A corpus includes the paired report (F1); P2 = 7,000 train corpus / 2,000 test queries (G1) |
| γ frozen before unlock | S4.7 emits the freeze digest; S4.8 records it |
| 713 untouched | `request_subset_713` can only raise; G5; no `secondary_713` directory |
| Image embeddings not regenerated | digest `F0BC7F10…4C0D` verified, never recomputed |
| No reproduction/generalisation claim without evidence | `claim_scope` allowlist; P1 is a frozen alignment evaluation |
| D32/D33/K15/K16 and the D6 correction preserved | unchanged by this plan; no stage edits them |

---

## 11. Open questions for you before A1 starts

1. **A1 approval** — proceed with S4.1–S4.5 off-critical-path code now?
2. **A2 approval** — deliver the extraction script for your machine next?
3. **BLAS** — confirm the recommendation to skip the vectorised path (≈50 min saved vs an exactness argument).
4. **Machine session** — do you want the 40-min P1 pass run overnight, or shall I prepare a resumable chunked runner so it can be stopped and continued?
5. **Report language** — should the S4 report follow the S5/S8/S9 report structure exactly, for consistency?
