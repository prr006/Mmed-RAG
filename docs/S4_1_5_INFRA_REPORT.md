# S4.1–S4.5 — off-path infrastructure report

**Date:** 2026-12-19 · **Branch:** `arena/8160ba4f-mmed-rag` (HEAD `49caae6`, nothing committed)
**Status:** infrastructure **complete and verified**; every real-data operation **not executed** and still behind its authorization gate.

This report covers the five off-path deliverables approved under Option A1/A2, plus the two
supporting tools. It is the S4.0 report format applied to this stage: every gate, every
`G-RETR` test, individual results, the changed-file list, and the blocked items.

---

## 1. Gate result

```
$ make m1-verify
GATE            TESTS   PASS   FAIL      TIME
G-ADAPT            16     16      0     0.04s
G-DATA             96     96      0     0.54s
G-FREEZE           40     40      0     0.02s
G-INDEX            34     34      0     0.03s
G-METRICS          12     12      0     0.02s
G-RETR             86     86      0     1.36s
G-SPLIT            32     32      0     0.61s
G-TRAIN            27     27      0     0.00s
------------------------------------------------------------------------------
GATE RESULT: PASS — 343 tests, 8 gates, 0 failures
```

Run **three times consecutively**, identical output each time.

| gate | S4.0 baseline | now | delta |
|---|---|---|---|
| G-ADAPT | 16 | 16 | — |
| G-DATA | 96 | 96 | — |
| G-FREEZE | 40 | 40 | — |
| G-INDEX | 34 | 34 | — |
| G-METRICS | 12 | 12 | — |
| **G-RETR** | **42** | **86** | **+44** |
| G-SPLIT | 32 | 32 | — |
| G-TRAIN | 27 | 27 | — |
| **total** | **299** | **343** | **+44** |

No existing test was edited, renamed, removed or weakened. `m1/config.py` is unchanged (170
lines, 11 S4 constants, no append). No approved endpoint, D32/D33/K15/K16 binding, D6
correction or the 713 endpoint was touched.

### New `G-RETR` tests — 44, all passing

`test_s4_bundle` (6):
`test_bundle_carries_every_digest` · `test_bundle_refuses_missing_records_digest` ·
`test_bundle_refuses_alignment_mismatch` · `test_bundle_reports_forbidden_split_as_present` ·
`test_bundle_refuses_short_text_payload` · `test_provenance_json_is_stable_and_round_trips`

`test_s4_rank_run` (10):
`test_resume_matches_uninterrupted_run` · `test_finalize_refuses_partial` ·
`test_resume_refuses_changed_plan` · `test_corrupted_shard_refused` ·
`test_gap_in_shards_refused` · `test_k_store_covers_every_consumer` ·
`test_truncated_depth_is_equivalent_for_every_arm_and_metric` ·
`test_boundary_tie_is_recorded_per_query` · `test_meta_records_plan_and_reload_verifies_digest` ·
`test_p1_and_p2_rankings_are_separate_artifacts`

`test_s4_metrics` (8):
`test_recall_and_mrr_match_hand_computation` ·
`test_top15_equals_deeper_ranking_for_every_endpoint` · `test_diagnostics_separated_from_endpoints` ·
`test_ndcg_known_values_and_undefined_case` · `test_fold_dispersion_identity_holds_on_real_shaped_data` ·
`test_p2_fractions_use_corpus_labels_only` · `test_rank_of_and_missing_ranking` ·
`test_diagnostics_cover_every_configured_depth`

`test_s4_driver` (8):
`test_p1_track_runs_rank_score_end_to_end` · `test_p2_track_scores_frozen_auroc` ·
`test_driver_refuses_the_wrong_track` · `test_partial_run_is_reported_as_partial` ·
`test_production_record_validates_and_lands_in_ledger` · `test_p1_record_without_text_payload_is_refused` ·
`test_record_rejects_an_out_of_scope_claim` · `test_config_digest_is_stable`

`test_s4_report` (6):
`test_report_carries_digests_scope_and_the_713_note` · `test_report_refuses_missing_digest` ·
`test_report_refuses_diagnostic_among_endpoints` · `test_report_refuses_scope_track_mismatch` ·
`test_report_requires_verification_evidence` · `test_report_is_deterministic`

`test_s4_text_extract` (6):
`test_context_length_is_asserted_not_guessed` · `test_batches_cover_every_text_once` ·
`test_extraction_rejects_unnormalised_or_short_rows` · `test_token_stats_count_truncation_at_the_window` ·
`test_manifest_requires_digests_and_a_written_payload` · `test_npy_writer_round_trips_header_and_bytes`

Every module declares `GATE = "G-RETR"`; an AST audit confirms 86/86 `G-RETR` test functions
are discovered, uniquely named, and gated (14 modules, no duplicates, no orphans).

---

## 2. What each deliverable actually does

### S4.1 — bundle and provenance (`m1/embedding/bundle.py`, 168 lines)
`build_bundle(...)` refuses to exist unless the image payload digest, the records digest and
the checkpoint digest are all present (K15), the record count equals the payload count, the
annotations reconcile with the records (a `use`/`split` disagreement aborts on the
alignment error, not later), and — for P1 — the text payload is exactly `TEXT_COUNT` rows at
`EMBED_DIM` in shared precision (K16). Validation rows are reported as **present and
forbidden** (`forbidden_present()` → `{val: 2}` in the fixture), never silently dropped (R18).
`provenance()` is a deterministic JSON block that the driver and the report both consume;
`write_provenance()` writes exactly that string.

### S4.2 — resumable chunked ranking (`m1/retrieval/rank_run.py`, 391 lines)
`RankingPlan` (track, corpus/query ids, both fingerprints, artifact digest, config digest,
`k_store`, `chunk_queries`) has a content digest. `ChunkedRankRunner` writes one shard per
chunk with a per-shard content digest and the plan digest; it refuses a non-contiguous shard
sequence, a shard from another plan, a shard whose bytes no longer match its digest, and
`finalize()` on partial coverage (`"partial results are never accepted"` → no
`rankings.jsonl` is written). The reload path re-verifies the whole-file digest.
**Resume equivalence is tested, not assumed**: shard-by-shard resumption produces a
byte-identical `rankings.jsonl` and identical `content_sha256` to an uninterrupted run.
The runner reads `k_store + 1` scores from `corpus.search` and stores `[:k_store]`; the extra
row exists only to detect a tie straddling the cut, and it is never stored. Ties are flagged
per query (`"bt"`), and the count lands in the meta block.

### S4.3 — metrics and nDCG (`m1/eval/retrieval_metrics.py` 193, `m1/eval/ndcg.py` 54)
Endpoints are exactly `recall@1`, `recall@5`, `recall@10`, `mrr@10` (D18). `split_summary()`
now enforces both directions — a diagnostic among the endpoints is refused, an endpoint
missing is refused, and an undeclared metric key is refused. `p1_endpoints()` also returns
the rank distribution and, when folds are supplied, the fold dispersion with the identity
check (pooled == mean of fold means). `p2_knn_scores()` reads **corpus labels only** and
raises on a missing label or a short neighbour list rather than scoring a zero. nDCG is
binary-gain, diagnostic-only, and returns `None` with a reason when the ideal DCG is zero.

### S4.4 — driver (`m1/experiment/s4_driver.py`, 333 lines)
The order is code: rank → load → (P2) mark rankings frozen → `require_frozen()` → read test
labels → score → build a record that must pass `validate_retrieval_record` → append to the
retrieval ledger. Cross-track calls raise. A production-shaped provenance block produces a
record the real validator accepts, with `k_max = RETR_KMAX = 10` (the approved retrieval
depth) and `text_emb.count = 7,000`; a P1 record without the text payload is refused; a
`claim_scope` outside `("frozen_alignment", "knn_confirmatory")` is refused at build time.
`config_digest()` hashes the constants a run depends on, so a config edit is visible in the
record.

### S4.5 — report generator (`m1/eval/report.py`, 250 lines)
Renders the S5/S8/S9 structure (scope, provenance, endpoints, diagnostics, fold dispersion,
deviations, decisions in force, verification, artefacts) and refuses to render without the
payload/records/checkpoint digests, without verification evidence, with a diagnostic among
the endpoints, with a P1 report carrying the P2 scope, or with any scope outside the
allowlist. The rendered text states that P1 is a frozen pretrained image-text alignment
evaluation — **not** cross-validation, **not** a held-out evaluation, **not** a
generalization estimate — and records that the 713 endpoint is inactive, without citing its
name. Rendering is byte-deterministic, so a report can be diffed or regenerated from its
evidence.

### Operator tools (not executed here)
`tools/s4_extract_text.py` (226 lines): `preflight` (8 texts, writes `preflight.json`, no
final artefact) and `full` (writes `text_embeddings.npy` + `manifest.json` + `token_stats.json`,
exit 2 on refusal). The three-part context assertion runs before any encode; `torch` and
`open_clip` are imported lazily so the module is importable without them.
`tools/s4_benchmark.py` (114 lines): the machine calibration required *before* a full pass —
times a query sample, projects P1/P2 duration, and checks `ExactIndex` parity on a sub-sample
(exits 3 on any mismatch).

---

## 3. Top-15 sufficiency — proven, not assumed

Read from source: `adaptive._walk_paper` uses `limit = min(k_max, len(values))` and iterates
`range(limit - 1)`; `_walk_released` iterates `range(1, limit)` with the same `limit`. Both
consume **at most `k_max`** descending scores, with no `k+1` lookahead. Consumers:
`K_MAX_SWEEP` max 15, `K_MAX`, `K_GRID` ≤ 9, `RETR_KMAX` 10, `PRIMARY_K` 5 → `K_STORE = 15`,
tracked to the deepest consumer and refused if a plan asks for less
(`test_k_store_covers_every_consumer`).

Encoded as an executable proof rather than a comment
(`test_truncated_depth_is_equivalent_for_every_arm_and_metric`): over 40 random score vectors,
for both `k_max` values and all D16 arm/γ combinations, `adaptive.select` on a `K_STORE`
prefix yields the same `k`, `gaps` and `cut_index` as on the full 60-item list; R@1/5/10,
rank lookup and nDCG are identical on the prefix. A separate test
(`test_top15_equals_deeper_ranking_for_every_endpoint`) confirms that a top-15 ranking and a
top-100 ranking give identical endpoint values.

## 4. P1/P2 kept separate

The track is part of the plan digest, so the two plans have different digests even with
identical ids, and a P2 runner refuses a P1 shard
(`test_p1_and_p2_rankings_are_separate_artifacts`). P1 queries are the 7,000 training pairs
(`query_split = train`); P2 queries are the 2,000 test images (`query_split = test`) against
the 7,000-image corpus. No ranking pass is shared between constructions.

---

## 5. Deviations and corrections found while implementing

1. **`k_max` in the retrieval record is `RETR_KMAX` (10), not the storage depth (15).** The
   validator requires the approved retrieval depth, and it is right to: the record documents
   which `k` the endpoints were computed at. The storage depth is a runner property
   (`K_STORE`, asserted ≥ 15) and never widens an endpoint.
2. **`split_summary()` was too lenient.** It refused a diagnostic *in the diagnostics block*
   that duplicated an endpoint, but accepted an unknown key sitting among the endpoints. The
   test caught it; the function now refuses both directions plus undeclared keys. This is a
   strengthening, not a weakening.
3. **`RankingPlan` interchange.** The driver accepts either stored rows `(item, score)` or
   bare id lists, so a caller cannot silently pass scores where ids are expected (the first
   draft raised a `TypeError` on a tuple).
4. **Diagnostic relevance for P1** is derived from the paired report id only when it parses
   as an integer id; otherwise the query takes part in the endpoints only, rather than having
   a relevance set invented for it. Diagnostics are exploratory (U3) and carry no claim.
5. Sandbox is CPU-only, Python 3.11.2, no numpy/torch, no `D:`. Every one of the 44 new tests
   runs on synthetic fixtures; the numpy-dependent parts are imported inside the functions
   that need them and are exercised only on the operator machine.

## 6. Blocked / not done (deliberately)

| item | state |
|---|---|
| Text extraction (`tools/s4_extract_text.py full`) | **not executed** — awaits authorization; requires the 4 GB-VRAM machine, checkpoint + tokenizer present |
| Text payload digest (`text_embeddings.npy` SHA-256) | **still absent** — produced by extraction, required by S4.1 |
| Real P1 ranking (7,000 queries) | **not run** |
| Real P2 ranking (2,000 queries) | **not run** |
| Representative-sample benchmark on the operator machine | **not run** — `tools/s4_benchmark.py` is ready; the 0.3457 s/query figure has not been confirmed on the laptop |
| Parity sample (200 queries, `ExactIndex`) | **not run** |
| 713 secondary endpoint | **inactive**, per plan §17 |
| Commit / push | **none** — no commits, nothing pushed, no PR |

## 7. Confirmations

- No dataset file was read, copied or regenerated; `D:\data\FairVLMed\derived\RN50_CC12M_FP32`
  was not accessed. No PHI, embedding, index or ranking artefact was created.
- No GPU was used; no `torch` or `open_clip` was imported in this session.
- No text extraction, no ranking pass, no retrieval evaluation was launched.
- No training or fine-tuning.
- `vendor/` and `m1/data/` untouched; BLAS path not added (pure-Python float64 reference
  path, `ExactIndex` parity, existing tie handling preserved).
- `m1/config.py` unchanged; D01–D31/K01–K14 unchanged; D32/D33/K15/K16, D6 and the approved
  endpoints unchanged.

## 8. Changed files (uncommitted)

| file | lines | change |
|---|---|---|
| `m1/embedding/bundle.py` | 168 | new — S4.1 |
| `m1/retrieval/rank_run.py` | 391 | new — S4.2 |
| `m1/eval/retrieval_metrics.py` | 193 | new — S4.3 (`split_summary` tightened) |
| `m1/eval/ndcg.py` | 54 | new — S4.3 |
| `m1/experiment/s4_driver.py` | 333 | new — S4.4 |
| `m1/eval/report.py` | 250 | new — S4.5 |
| `m1/embedding/text_extract.py` | 235 | new — extraction core (A2) |
| `m1/embedding/writer.py` | 42 | new — numpy-free `.npy` writer |
| `tools/s4_extract_text.py` | 226 | new — operator extraction CLI (not executed) |
| `tools/s4_benchmark.py` | 114 | new — operator calibration CLI (not executed) |
| `m1/tests/test_s4_bundle.py` | 144 | new — 6 tests |
| `m1/tests/test_s4_rank_run.py` | 249 | new — 10 tests |
| `m1/tests/test_s4_metrics.py` | 147 | new — 8 tests |
| `m1/tests/test_s4_driver.py` | 242 | new — 8 tests |
| `m1/tests/test_s4_report.py` | 125 | new — 6 tests |
| `m1/tests/test_s4_text_extract.py` | 201 | new — 6 tests |
| **total** | **3,114** | 2,006 production, 1,108 test |

No other file was modified. `docs/S4_EXECUTION_PLAN.md` and `docs/S4_RETRIEVAL_PLAN.md` are
unchanged; this report is the only new document.

## 9. Next gate (operator machine, after authorization)

1. `tools/s4_extract_text.py preflight` → check the three-part context assertion and the
   token statistics, then `full` → `text_embeddings.npy` + manifest; record the SHA-256.
2. `tools/s4_benchmark.py --queries 50 --parity 20` → confirm the rate and exactness; only
   then authorise a full P1 pass. **Never run extraction and ranking at the same time.**
3. P1 pass (expect 40–80 min), then P2, each finalised only on complete coverage.
4. Build the bundle, build the records, render the report from evidence.

Awaiting approval before any commit.
