# S4 — Retrieval subsystem: design and validation plan (rev 3, updated after review)

**Status:** planning and documentation only. No source modified, nothing installed, nothing downloaded,
no dataset or embedding file opened, no GPU workload, no index built, no embedding generated, no decision
record changed, nothing committed or pushed.

**This update incorporates:** P1 **Option A approved** (§5); the reporting clarification is binding (§5.4);
`TEXT_CONTEXT_LEN = 77` **approved as the eleventh constant** (§7.1, §13); the **713 endpoint deferred**
and left blocked (§17); the four review deliverables finalised (§13 diff, §14 decision rows, §15 gate
inventory); P2 unchanged from rev 3 except for the 713 deferral.

**Accepted baseline:** `make m1-verify` → **PASS — 257 tests, 7 gates, 0 failures** (§21).

---

## 1. What changed in this update

| Change | Where |
|---|---|
| `TEXT_CONTEXT_LEN: Final = 77` approved; used in the S4.3a assertion and the manifest; no buried literal, no override | §7.1, §13, §14 |
| Constants block grows from 10 to **11**; diff re-verified by application (17 added lines, 0 removed) | §13 |
| P1 Option A approved and frozen; folds demoted to reporting partitions | §5.2–5.4 |
| Reporting discipline: frozen-alignment evaluation, **not** CV or generalization; `claim_scope` field | §5.4, §12.1 |
| **713 endpoint deferred**, kept blocked, no substitute subset invented | §6, §17, §18 |
| `G-RETR`: **42** named tests with assertion and failure condition; two P2 label/alignment tests added | §15 |
| F4 strengthened: `claim_scope` enforced by a closed allowlist, not by word scanning | §5.4, §15 |
| Text payload fixed: `text_embeddings.npy`, `(7000,1024)`, float32 | §7 |
| P2 otherwise unchanged | §6 |

---

## 2. Repository state

Branch `arena/8160ba4f-mmed-rag`. Local `.git` sits at the base commit `49caae6` (sandbox reset); the
remote branch head is `812fae9`, verified with `git ls-remote` — unchanged, nothing pushed. The only
repository file written in this and the preceding planning sessions is this document.

Gate suite: **PASS — 257 tests, 7 gates, 0 failures** (G-ADAPT 16 · G-DATA 96 · G-FREEZE 40 ·
G-INDEX 34 · G-METRICS 12 · G-SPLIT 32 · G-TRAIN 27).

Reused, never rebuilt: `retrieval/{similarity,adaptive,ranking,index,backends}.py`,
`eval/{metrics,gamma,partition,manifest,stats}.py`, `experiment/runner.py`, `config.py`.

---

## 3. Gap register

| # | Gap | State |
|---|---|---|
| G1 | embedding artefact loader | to implement (S4.0) |
| G2 | records↔row alignment | settled (§8), to implement (S4.1) |
| G3 | Precision@K / nDCG@K | settled as exploratory diagnostics (U3) |
| G4 | retrieval evaluation driver | to implement (S4.4) |
| G5 | chunked exact search | settled (§10) |
| G6 | retrieval manifest + ledger | settled (§12), to implement (S4.5) |
| G7 | payload digests | image settled (§8.2); text pending extraction (§7) |
| G8 | split guard at artefact boundary | settled (§9) |
| G9 | NumPy containment | settled (§11) |
| G10 | text embeddings | extraction S4.3a/b (§7) |
| G11 | 713 secondary endpoint | **deferred and blocked** (§17) |

---

## 4. Settled decisions carried forward

- **S1** both tracks in scope, kept strictly separate.
- **S2** join strictly by `filename`; uniqueness, missing/extra, `use`↔`split` agreement; no row-order
  assumption; no filename-range inference.
- **S3** pre-registered protocol preserved: 2,000 confirmatory (D17), 713 secondary (D18, now deferred),
  validation excluded (D03/K11), five-fold training protocol (D04/D31), frozen γ (D12/D13) unchanged.

---

## 5. P1 — image→report retrieval (Option A, approved)

### 5.1 What is measured

A **frozen pretrained image-text alignment evaluation** on the 7,000 training pairs of RN50-CC12M. The
encoder is fixed; nothing is fitted; no parameter is estimated from these pairs.

### 5.2 Approved construction (frozen; do not re-derive)

| Element | Value |
|---|---|
| Queries | the 7,000 training image embeddings |
| Candidates | the 7,000 text embeddings of `gpt4_summary` (training rows) |
| Paired report | **present in the corpus, by design** — no exclusion of paired targets |
| Relevance (primary) | paired-only, singleton, joined strictly by `filename` |
| Relevance (sensitivity) | paired-or-text-identical, separately labelled exploratory block |
| Score | cosine; float64 accumulation over FP32 storage |
| Tie rule | **score descending, then document ID ascending** |
| Ranking depth | `RETR_KMAX = 10` (distinct from `K_MAX = 9`, the D14 arm cap) |
| Metrics | R@1, R@5, R@10, MRR@10 — the D18 set, unchanged |
| Primary result | **pooled over all 7,000 queries** |
| Validation / test data | never used, never embedded, never opened |

Rev 2's construction (candidates = the other four folds) is withdrawn permanently: it removed the
relevant document from the corpus, so the best achievable Recall@1 was exactly 0.

### 5.3 Folds are reporting partitions, nothing more

The five folds (`make_folds`, seed `20251219`) are retained only so fold-level means can show dispersion.
For per-query-averaged metrics, **the mean of the five fold means is identically equal to the pooled
mean**, because each image is a query exactly once. Fold numbers are not independent estimates, not
generalization evaluations, and not a leakage control.

### 5.4 Reporting discipline (binding)

| Permitted | Forbidden |
|---|---|
| "frozen image-text alignment on the 7,000 training pairs" | "cross-validation of the retriever" |
| "pooled R@1 over 7,000 queries against a 7,000-report corpus" | "held-out retrieval performance" |
| "fold-level dispersion" | "performance on unseen reports" |
| "the pretrained encoder aligns these pairs at rate X" | "the model generalises to new reports" |
| "intrinsic alignment diagnostic" | "independent estimates from five folds" |

*Cross-validation* stays reserved for the S8 training protocol (D04/D31). The run record carries
`claim_scope = "frozen_alignment"` (§12.1) so the claim cannot drift downstream.

**Enforcement is a closed allowlist, not prose.** `CLAIM_SCOPES = ("frozen_alignment", "knn_confirmatory")`
is a frozen tuple beside the record validator; any value outside it fails validation, and a P1 record must
carry `"frozen_alignment"` specifically. The permitted/forbidden table above is documentation for humans;
a forbidden-word scan is kept only as a secondary lint, never as the primary check, because a scan can be
evaded by paraphrase while an enum cannot. Test F4 asserts the allowlist behaviour.

### 5.5 Duplicates (U1)

Primary relevance = **paired-only**, never revised in response to observed counts. Collision accounting:
per query, count corpus entries whose `gpt4_summary` is byte-identical to the paired report but whose
`filename` differs; report the count and multiplicity histogram. Sensitivity = paired-or-text-identical,
own block, labelled exploratory, never in the confirmatory table.

### 5.6 Truncation

Tokenizer context `TEXT_CONTEXT_LEN = 77`; `n_truncated`, `max_tokens` and the full token-length
histogram are recorded at extraction and echoed in every P1 run record.

### 5.7 Validity condition and non-claims

P1 is valid only for a frozen encoder not trained on FairVLMed pairs. If a later stage fine-tunes on these
pairs, P1 becomes a memorisation measure and needs re-approval against a corpus never used in fitting
(R17). P1 is an intrinsic encoder diagnostic, not a RAG performance claim, and trains nothing.

---

## 6. P2 — image→image glaucoma kNN

**Corpus** — the 7,000 training image embeddings only; split asserted at load; validation and test rows
never selectable.

**Queries** — the 2,000 official test images (confirmatory, D17).

**Deferred** — the 713-image report-bridge subset (D18 secondary) is **not part of the current evaluation
plan**. It stays pre-registered in the decision record but is blocked on documented provenance (§17) and
must not be executed, substituted or approximated. No replacement subset will be constructed.

**Scoring** — cosine; float64 accumulation over FP32; tie rule score descending, then document ID
ascending.

**Neighbour rule (D17)** — top 5 neighbours; `p_i` = fraction with `glaucoma = 1`; `p_i` is the query
score; AUROC computed over the 2,000 scores against query labels **after** retrieval. No threshold search
on test; no `k` sweep reported as a result (X-C5 stays secondary and labelled).

**Leakage protection** — corpus `split=train` only; labels read only post-ranking and only after
`assert_test_allowed`; no tuning on test; validation untouched; frozen γ gates the single unlock;
self-exclusion impossible by construction, but `exclude_ids` is threaded and tested for in-corpus
diagnostics.

---

## 7. Text embeddings (P1 input) — finalised artefact

| Item | Requirement |
|---|---|
| Path | `D:\data\FairVLMed\derived\RN50_CC12M_FP32\text_embeddings.npy` |
| Shape / dtype | `(7000, 1024)` / `float32` (mixed precision refused, K16) |
| Git | **outside** Git; hashed after extraction |
| Model | same checkpoint `hf-hub:thaottn/OpenCLIP-resnet50-CC12M`, SHA-256 `3c35fde8…6972` |
| Tokenizer | `open_clip.get_tokenizer(<same model id>)`; vocab **and** context length must match the image run |
| Context length | asserted against `TEXT_CONTEXT_LEN` (§7.1) |
| Truncation | the tokenizer's native behaviour; no hand-rolled cut |
| Encoding | `model.encode_text(tokens, normalize=True)` |
| Batch | 64 |
| Alignment | per-record `filename`; row order from the records file |
| Statistics | `n_truncated`, `max_tokens`, full token-length histogram |
| Digests | file SHA-256 + array SHA-256 + shape + dtype + byte count |
| Provenance | checkpoint SHA, tokenizer id + vocab digest, context length, precision, batch, seed, extraction code SHA |

### 7.1 The context-length assertion (approved: constant, no literal, no override)

`TEXT_CONTEXT_LEN: Final = 77` is the eleventh scientific constant (§13). At S4.3a, before any text is
encoded:

1. read the tokenizer's reported context length; **abort** if the attribute is absent;
2. assert it equals `config.TEXT_CONTEXT_LEN`; **abort on mismatch** — no clamping, no padding override,
   no retry, no literal `77` anywhere in code;
3. assert it equals the context length the image-side run recorded; a mismatch means the tokenizer and
   model are not the pair that produced the image embeddings, which would make every cosine meaningless;
4. record all three values in the manifest (`tokenizer.context_length`, `expected_context_length`).

**Stop condition:** if loading the checkpoint demands `transformers` or any unapproved dependency, stop
and report. Never install it, never substitute a model or tokenizer.

---

## 8. Alignment and hash validation

### 8.1 Join (both tracks)

1. CSV via `csv.reader` (`utf-8-sig`, `newline=""`), S1 parser, no PHI in errors.
2. `by_filename`; abort on duplicate `filename`.
3. Records: abort on duplicate; abort on extra (record without CSV row) or missing (CSV row without
   record); counts reconcile 10,000 = 10,000.
4. `use` → canonical split via `resolve_split`; unknown token aborts naming the token.
5. Abort if `resolve(use) != record.split` for any row.
6. Row position from the records file only; no id or filename-range arithmetic anywhere.

### 8.2 Verified image payload

| Field | Value |
|---|---|
| Path | `D:\data\FairVLMed\derived\RN50_CC12M_FP32\embeddings.npy` |
| Shape / dtype | `(10000, 1024)` / `float32` |
| File SHA-256 | `F0BC7F10427EF73B6FCDB30E7A5594A7D3ADA46E3712781829C585F2407E4C0D` |
| Data bytes | 40,960,128 (checked against the `.npy` header) |
| Checkpoint SHA-256 | `3c35fde8157cb414d4c6d04be39c69d16077b4ba8c604d1549f1f7511df16972` |
| Records SHA-256 | `84be486b2b919331e10b5578f84b7fe17e1e76955c74d56e694f62a7ff6f2b12` |

Single-file layout retained; no split-specific copies. **Honest consequence (R18):** validation rows are
physically present in memory once the file is loaded, so D03 is enforced at *selection*: no code path may
return a validation row, and test C2 asserts no corpus or query set ever contains one.

### 8.3 Digest semantics

`file_sha256` over the file as stored; `array_sha256` over the raw C-order buffer. Missing or mismatched
required digest ⇒ **abort. No override flag exists** (K15).

---

## 9. Split isolation

| Guard | Mechanism |
|---|---|
| validation never selected | `config.guard_split` raises; test C1 |
| test labels pre-unlock | `ExperimentRunner.check` + `GammaFreeze.assert_test_allowed` |
| labels after ranking | `vectors_for` / `labels_for` separate; retrieval sees vectors only |
| corpus purity | P2 corpus `train`; P1 corpus and queries `train`; tests C3, C4 |
| no row-order assumption | §8.1 step 6 |
| no id-range inference | no id parameter in any loader signature; test B8 |

---

## 10. Chunked exact search

**Tie rule (canonical, implemented once in `ranking.rank_candidates`): score descending, then document ID
ascending.**

```python
search(matrix, queries, k, *, exclude_ids=(), chunk_rows=CHUNK_ROWS, metric="cosine")
```

float64 accumulation over FP32 storage; peak score block `512 × N × 8 B` = 28.7 MB; `exclude_ids` applied
after over-fetching so exactly `k` return; threads pinned to 1; parity against `ExactIndex.search_many`
on every fixture plus a 200-row operator sample; `assert_parity` classifies boundary ties; flips are
reported, never tuned away (`boundary_tie_count` in every record). FAISS not installed, not needed.

---

## 11. NumPy containment

Function-local imports only in `m1/embedding/store.py` and `m1/retrieval/corpus.py`; `ndcg.py`,
`alignment.py` and all metric code pure stdlib; no module-scope numpy in `m1/`. Without numpy: small
fixtures work via a `struct` fallback; bulk access raises a **named error**. Tests E1–E4 prove the
stdlib verification path survives, so `make m1-verify` keeps passing on a numpy-free machine.

---

## 12. Retrieval manifest and artefacts

### 12.1 `RetrievalRunRecord` (`m1.s4.run/1`)

```
schema "m1.s4.run/1"; run_id; track "P1"|"P2"; design "A"
claim_scope            ∈ CLAIM_SCOPES = ("frozen_alignment", "knn_confirmatory");
                       P1 must be "frozen_alignment"; anything else fails validation
stage; arm ∈ {A,B1,B2,C,D}; fold|null
corpus_split "train"; query_split "train"|"test"; subset null (713 deferred, §17)
k_max; k_grid; tau; gamma|null; transform; metric; tie_break
chunk_rows; threads
image_emb   {path, file_sha256, array_sha256|null, shape, dtype, nbytes, count}
text_emb    {path, file_sha256, array_sha256, shape, dtype, nbytes, count}      # P1
records     {path, file_sha256, count, unique_filenames}
checkpoint  {id, sha256, verified}
tokenizer   {id, vocab_sha256, context_length, expected_context_length}          # P1
code {sha, dirty}; config_digest
query_count; corpus_count; boundary_tie_count
duplicate_summary_collisions {n_queries, multiplicity_histogram}                 # P1
outputs {per_query_jsonl, summary_json} each with sha256
wall_clock_s; peak_rss_mb
```

`validate_retrieval_record` is its own function. `RunManifest`, `validate_manifest`, `RunLedger.record`
are **not modified**. The `RetrievalLedger` appends records, reads freeze state from the training ledger,
never writes to it.

### 12.2 Layout (outside Git)

```
runs/s4/p1/A/<arm>/fold<n>/<ts>/{per_query.jsonl, summary.json, manifest.json}
runs/s4/p2/<arm>/confirmatory_2000/<ts>/…
runs/emb/p1_text/<ts>/{text_embeddings.npy, token_stats.json, manifest.json}
```

No `secondary_713` directory exists while the endpoint is deferred.

---

## 13. Complete proposed `m1/config.py` append diff

Current file: 153 lines, ending `    return canonical`. The diff adds one block and touches nothing else.

```diff
--- a/m1/config.py
+++ b/m1/config.py
@@ -151,3 +151,20 @@ def guard_split(name: str, *, allow_val: bool = False) -> str:
             "set and must not be used for training, tuning or model selection"
         )
     return canonical
+
+# --------------------------------------------------------------------------- #
+# S4 retrieval — appended under amendment A1 (S4 rev 3, D32). No constant above
+# this block is modified or removed. See docs/M1_DECISION_RECORD.md D32/D33.
+# --------------------------------------------------------------------------- #
+RETRIEVAL_SCHEMA: Final = "m1.s4.run/1"   # retrieval manifest schema tag (§12)
+EMBED_DIM: Final = 1024                   # [V] both towers of RN50-CC12M
+EMBED_DTYPE: Final = "float32"            # image and text must agree (K16)
+EMBED_TOL: Final = 1e-5                   # |‖v‖ − 1| tolerance at load (spec S4)
+TEXT_COUNT: Final = 7000                  # P1 corpus = gpt4_summary of the train split
+TEXT_CONTEXT_LEN: Final = 77              # CLIP context window; asserted at S4.3a (§7.1)
+RETR_KMAX: Final = 10                     # D18 ranking depth for R@10 / MRR@10;
+                                          # distinct from K_MAX = 9 (D14 arm cap)
+RETR_DIAG_K: Final = (1, 5, 10)           # P@K / nDCG@K diagnostics (U3, non-endpoint)
+CHUNK_ROWS: Final = 512                   # peak score block 512 × N × 8 B (§10)
+RETR_THREADS: Final = 1                   # BLAS threads pinned for tie determinism
+SUBSET_713: Final = "report_bridge_713"   # D18 secondary key (U9); endpoint deferred (§17)
```

**Line accounting, verified by applying the block to a scratch copy outside the repository:** 17 lines
added, 0 removed, 0 modified; hunk header `@@ -151,3 +151,20 @@` (3 context + 17 added); `config.py` grows
153 → 170 lines; the result compiles; all **eleven** constants load with the intended values; `K_MAX` is
still 9 and `guard_split` is still callable.

### 13.1 The eleven resulting constants

| Constant | Value | Purpose |
|---|---|---|
| `RETRIEVAL_SCHEMA` | `"m1.s4.run/1"` | manifest schema tag (§12) |
| `EMBED_DIM` | `1024` | both towers |
| `EMBED_DTYPE` | `"float32"` | shared precision (K16) |
| `EMBED_TOL` | `1e-5` | unit-norm tolerance at load |
| `TEXT_COUNT` | `7000` | P1 corpus size |
| `TEXT_CONTEXT_LEN` | `77` | tokenizer window, asserted at S4.3a (§7.1) |
| `RETR_KMAX` | `10` | D18 ranking depth — not `K_MAX` |
| `RETR_DIAG_K` | `(1, 5, 10)` | diagnostic depths (U3, non-endpoint) |
| `CHUNK_ROWS` | `512` | score-block height |
| `RETR_THREADS` | `1` | BLAS threads pinned |
| `SUBSET_713` | `"report_bridge_713"` | deferred subset key (U9) |

### 13.2 How existing constants and guards remain unchanged

| Claim | Evidence |
|---|---|
| No existing constant altered | diff is pure addition; `git diff --numstat` = `17 0` |
| No existing line reordered or reformatted | hunk covers only the end of file |
| `K_MAX = 9` still the D14 arm cap | unchanged line; `RETR_KMAX` is a separate name, so D16 arm semantics cannot move |
| `RESERVED_SPLITS`, `EXPECTED_COUNTS`, `guard_split`, `resolve_split`, `ConfigError` untouched | not in the diff; `guard_split` still callable on the patched file |
| Module still imports standalone | patched copy compiles and executes |
| Locked tests unaffected | G-FREEZE (40) and G-TRAIN (27) re-run green; H2 asserts `RunManifest`/`RunLedger` behaviour identical |
| Constants cannot drift silently | a new test asserts every pre-existing constant keeps its exact value and type |

Not added deliberately: `EMBED_COUNTS` — `EXPECTED_COUNTS` already holds `train_images: 7000`,
`val_images: 1000`, `test_images: 2000`; a duplicate would create a second source of truth.

---

## 14. Decision-record additions (final wording, append only)

| Row | Text |
|---|---|
| **D32** | Retrieval constants, appended block A1 in `m1/config.py`: `RETRIEVAL_SCHEMA="m1.s4.run/1"`, `EMBED_DIM=1024`, `EMBED_DTYPE="float32"`, `EMBED_TOL=1e-5`, `TEXT_COUNT=7000`, `TEXT_CONTEXT_LEN=77`, `RETR_KMAX=10`, `RETR_DIAG_K=(1,5,10)`, `CHUNK_ROWS=512`, `RETR_THREADS=1`, `SUBSET_713="report_bridge_713"` — eleven constants, appended only, none of the pre-existing constants altered. `TEXT_CONTEXT_LEN=77` is the tokenizer context window asserted at S4.3a; no literal may substitute for it and no override path may exist. `RETR_KMAX=10` is deliberately distinct from `K_MAX=9`: D18 requires R@10 and MRR@10, while D14 caps the adaptive-K arms at 9, so the two numbers must not share a name. `SUBSET_713` names a deferred endpoint (§17) and does not authorise running it. |
| **D33** | `RetrievalRunRecord` (schema `m1.s4.run/1`) with its own validator, appended to a separate `RetrievalLedger`. The ledger may read training freeze state and must never mutate the training ledger. `RunManifest`, `validate_manifest` and `RunLedger.record` are unchanged; G-FREEZE and G-TRAIN behaviour is preserved and regression-tested. P1 runs carry `claim_scope="frozen_alignment"` from a closed allowlist `CLAIM_SCOPES=("frozen_alignment","knn_confirmatory")`; any value outside the allowlist fails validation, and a P1 record must carry the first. P1 is a frozen pretrained image-text alignment evaluation — not cross-validation, not a generalization estimate. |
| **K15** | Every retrieval run requires the payload, records and checkpoint digests it depends on. Missing or mismatched ⇒ abort the run. There is no override flag and no "assume ok" path. |
| **K16** | Image and text embeddings must share `EMBED_DIM` and precision. A mismatch is refused rather than silently converted. |

Not applied in this revision.

---

## 15. `G-RETR` — 42 named tests, with assertion and failure condition

A separate gate in `tools/m1_verify.py`; nothing folded into existing gates (U8). Each row names the
failure the test exists to catch. A 43rd test (strict-subset validation of the 713 list) is added only if
that endpoint is ever unblocked (§17).

### A. Artefact integrity and loader (8)

| # | Test | Assertion | Failure condition caught |
|---|---|---|---|
| A1 | `test_declared_shape_matches_npy_header` | loader refuses when declared shape ≠ `.npy` header shape ≠ `(EMBED_DIM, count)` | a silently transposed/reshaped array, where cosine scores are garbage yet nothing errors |
| A2 | `test_dtype_must_be_float32` | float16/float64 payloads raise | mixed precision between towers (K16) or a float16 re-export that shifts scores |
| A3 | `test_digest_mismatch_aborts` | recomputed SHA ≠ manifest SHA ⇒ abort before any row is read | a silent re-extraction or corrupted copy behind an unchanged manifest |
| A4 | `test_missing_digest_aborts` | absent digest key raises | an "assume ok" default path |
| A5 | `test_byte_count_matches_header` | data length == `prod(shape) × itemsize` | a truncated copy that still parses a valid header |
| A6 | `test_non_finite_payload_rejected` | any NaN/Inf raises | NaN scores, where every comparison is False and order becomes arbitrary without error |
| A7 | `test_row_norms_within_embed_tol` | every row satisfies `|‖v‖−1| ≤ EMBED_TOL` | an un-normalised export, where cosine silently degrades to dot product |
| A8 | `test_text_payload_count_matches_text_count` | text row count == `TEXT_COUNT` | a partial extraction (e.g. 6,912 rows) paired against 7,000 filenames |

### B. Alignment and join (8)

| # | Test | Assertion | Failure condition caught |
|---|---|---|---|
| B1 | `test_join_is_by_filename_not_row_order` | shuffling CSV order leaves every `filename → row` mapping identical | positional zip of CSV against records — the S2 contract violated |
| B2 | `test_duplicate_filename_in_records_aborts` | duplicate record filename raises, naming it | one image silently shadowing another's embeddings |
| B3 | `test_duplicate_filename_in_csv_aborts` | duplicate CSV filename raises | a many-to-one join that inflates or duplicates queries |
| B4 | `test_missing_record_aborts` | CSV filename with no record raises with counts | a query with no vector, silently dropped from the denominator |
| B5 | `test_extra_record_aborts` | record filename absent from CSV raises | a corpus row whose text is unknown, corrupting P1 candidate alignment |
| B6 | `test_use_and_record_split_must_agree` | `resolve(use) != record.split` raises, naming the filename | two sources silently disagreeing about which split a row belongs to |
| B7 | `test_unknown_use_token_aborts` | e.g. `"Valid"` raises, naming the token | defaulting an unrecognised `use` value into `train` |
| B8 | `test_no_id_parameter_in_public_api` | no loader/partition/corpus signature exposes an `id`/`start`/`end` range | reintroduction of filename-range split inference |

### C. Split isolation (4)

| # | Test | Assertion | Failure condition caught |
|---|---|---|---|
| C1 | `test_validation_view_raises` | `split_view("validation")` raises `ConfigError` | a bypassed D03 guard |
| C2 | `test_validation_rows_never_selected` | no corpus or query set built from the records fixture contains `split == "validation"` | R18: validation rows are in memory, so a missing selection guard would leak them silently |
| C3 | `test_test_rows_never_enter_p1` | P1 corpus and queries ⊆ train; no test filename present | test summaries entering the P1 corpus (U2 violation) |
| C4 | `test_p2_corpus_is_train_only` | injecting a test id into the corpus raises | test images used as their own neighbours, trivially inflating AUROC |

### D. Search and ranking (6)

| # | Test | Assertion | Failure condition caught |
|---|---|---|---|
| D1 | `test_tie_rule_score_desc_then_id_asc` | exact ties order by ascending document ID regardless of insertion order | unstable ordering that changes results between runs |
| D2 | `test_chunk_invariance` | `chunk_rows ∈ {1, 64, 512, 4096}` give identical ids and scores within 1e-12 | chunk-boundary artefacts masquerading as data |
| D3 | `test_exclusions_return_exactly_k` | with `exclude_ids`, `len(result) == k` and the excluded id is absent | self-exclusion silently shrinking the neighbour count |
| D4 | `test_parity_against_exactindex_on_fixtures` | ids equal `ExactIndex.search_many` whenever no boundary tie exists | a fast path that disagrees with the reference implementation |
| D5 | `test_boundary_tie_is_classified_not_hidden` | a flip at position *k* sets `boundary_tie_count` and is reported | parity failures quietly absorbed as "ties" |
| D6 | `test_empty_corpus_and_k_gt_n_edges` | `k > N` **raises** (corrected at S4.0, see note); empty corpus raises a named error | a silent clamp to a different K, changing the reported metric |

### E. NumPy absence (4)

| # | Test | Assertion | Failure condition caught |
|---|---|---|---|
| E1 | `test_all_modules_import_without_numpy` | with numpy blocked, every `m1` module imports | module-scope numpy creeping in and breaking the stdlib gate suite |
| E2 | `test_small_fixture_fallback_works` | a 50×8 fixture returns the same ids via the `struct` fallback | a fallback that exists but computes something else |
| E3 | `test_bulk_access_raises_named_error` | bulk access raises a named error with a remedy message | silent degradation to boxed floats (~290 MB for 10.24 M values) |
| E4 | `test_existing_gates_unaffected_without_numpy` | the other gate modules still pass with numpy blocked | a numpy dependency smuggled into an existing module |

### F. P1 construction (4)

| # | Test | Assertion | Failure condition caught |
|---|---|---|---|
| F1 | `test_paired_report_is_in_the_corpus` | for every query, its paired filename ∈ corpus ids | a regression to rev 2's construction, where R@1 was capped at 0 |
| F2 | `test_fold_mean_equals_pooled_mean` | mean of the five fold means == pooled mean within 1e-12 | fold reporting that quietly changes the primary number |
| F3 | `test_duplicate_collisions_counted_primary_unchanged` | injected duplicate summaries raise the collision count while the paired-only metric is unchanged | U1's "don't change the definition on observed counts" being silently violated |
| F4 | `test_claim_scope_is_permitted_enum_value` | `claim_scope` must be a member of the closed allowlist `CLAIM_SCOPES`; a P1 record must carry `"frozen_alignment"`; an unknown value is refused (the forbidden-word scan is a secondary lint only) | a scope label invented downstream, or a P1 result filed under a scope implying generalization |

### G. P2 construction (5)

| # | Test | Assertion | Failure condition caught |
|---|---|---|---|
| G1 | `test_p2_queries_are_the_2000_test_images` | the query set is exactly the 2,000 test filenames | a denominator drift (e.g. 1,987 after a silent drop) |
| G2 | `test_p2_labels_unavailable_until_ranking_frozen` | the ranking path receives no labels, and any `labels_for` call made before the ranking-freeze assertion raises | label access during ranking, making neighbour selection or the freeze decision label-dependent |
| G3 | `test_p2_glaucoma_fraction_and_auroc_alignment` | the top-5 glaucoma fraction is computed from the **training neighbours'** labels, and frozen predictions are joined to the 2,000 **test** labels by `filename` before AUROC | a fraction computed from the query's own label, or an AUROC pairing predictions to labels by position instead of by filename |
| G4 | `test_self_exclusion_in_corpus_diagnostic` | an in-corpus diagnostic returns *k* neighbours, none of them the query itself | self-match inflating a diagnostic |
| G5 | `test_subset_713_endpoint_refused_without_provenance` | requesting the 713 endpoint raises while §17 is open; no substitute subset is built | a well-meaning reconstruction of the 713 list |

### H. Manifest, ledger, regression (3)

| # | Test | Assertion | Failure condition caught |
|---|---|---|---|
| H1 | `test_retrieval_record_validates` | required fields, types and `claim_scope` enum enforced; unknown schema tag refused | a hand-edited or partially written manifest |
| H2 | `test_training_manifest_and_ledger_unchanged` | `RunManifest`/`validate_manifest`/`RunLedger` behave identically on recorded fixtures | S4 silently weakening the training contracts (D33) |
| H3 | `test_retrieval_ledger_never_writes_training_state` | training ledger bytes unchanged after a retrieval append; freeze state read-only | cross-ledger mutation corrupting the freeze record |

Total **42**: A 8 · B 8 · C 4 · D 6 · E 4 · F 4 · G 5 · H 3.

> **D6 correction (S4.0 implementation).** An earlier revision of this row said `k > N` returns `N`.
> That conflicts with the project-wide X-C5 invariant and with `ExactIndex`, which both refuse rather
> than clamp ("a short result looks like agreement and is not"). The stricter reading is implemented
> and asserted: `k > N` raises. Reported for sign-off rather than changed silently.

---

## 16. Metrics: endpoints vs diagnostics

| Metric | Status |
|---|---|
| R@1, R@5, R@10, MRR@10 (P1) | **pre-registered (D18)**, executed |
| kNN-AUROC@5, 2,000 (P2) | **pre-registered, confirmatory (D17)**, executed |
| AUROC / bal-acc / macro-F1, 713 (P2) | **pre-registered (D18), deferred and blocked** (§17) — not executed, not substituted |
| cost-matched utility, `k̄`, oracle gap (P3) | **pre-registered (X3)** |
| Precision@K, nDCG@K | **exploratory diagnostics (U3)** — never an endpoint, never an input to selection or primary conclusions |

---

## 17. The 713-image subset: deferred, blocked, not substituted

### 17.1 Status

The 713 endpoint is **excluded from the current evaluation plan**. It remains pre-registered in D18 — it
is not withdrawn — but it is not executed, not approximated and not replaced. No substitute subset will be
constructed, and no provenance will be invented.

### 17.2 Blocker, reported rather than filled in

**I cannot establish how the 713 images were selected.** What exists: the count 713 and its D18 role; the
split counts (7,000/1,000/2,000) verified at S1. What does not exist, anywhere I can reach: a filename
list or a documented selection criterion — the FairCLIP/HF descriptions that might state it are
TLS-blocked from this sandbox.

Recovery would require operator evidence: the original list and the criterion, or an authoritative
description of both.

### 17.3 Conditions for revival (schema held ready, unused)

If the list and criterion are recovered, these conditions apply before the endpoint may run:

- filenames only, never row indices or id ranges;
- sorted before hashing, `membership_sha256` over the sorted newline-joined list;
- validated at load as a **strict subset of the 2,000 test images**, abort otherwise;
- `selection.basis` recorded as documented, with criterion text and source;
- stored outside Git under the derived directory; digest echoed in the P2 secondary run record;
- results reported separately, never merged with the 2,000-image confirmatory result;
- a 43rd `G-RETR` test added for the strict-subset check.

Until then, `query_split` has no `test:713` value in force, no `secondary_713` directory exists, and test
G3 asserts the endpoint refuses to run.

---

## 18. U1–U9 resolution

| # | Decision | Status |
|---|---|---|
| U1 | paired-only primary; collisions counted; paired-or-identical as labelled sensitivity; primary never changes on counts | resolved (§5.5) |
| U2 | P1 strictly inside the 7,000; no test-time P1 endpoint; no test summaries | resolved (§5.2) |
| U3 | Precision@K / nDCG@K exploratory only; no influence on selection or conclusions | resolved (§16) |
| U4 | 10,000 records; validation present-but-forbidden; forbidden ≠ missing | resolved (§8.2, §9) |
| U5 | single-file layout; `embeddings.npy` with the given digest; file+array SHA, shape, dtype, bytes; abort on missing/mismatch, no override | resolved (§8.2–8.3) |
| U6 | separate `RetrievalLedger`; own validator; training manifest/ledger untouched; read-only freeze access | resolved (§12, D33) |
| U7 | constants approved **including `TEXT_CONTEXT_LEN=77`** (eleven total); diff presented in §13 for final review | **pending final review** (§13) |
| U8 | separate `G-RETR` gate; nothing folded in; **42** tests named individually (incl. the two P2 label/alignment tests) | resolved (§15); **approval of the 42 pending** |
| U9 | 713 kept blocked, excluded from the current plan, no substitute, no invented provenance | **deferred** (§17) |

---

## 19. Performance (arithmetic only — nothing executed)

| Quantity | Value |
|---|---|
| `embeddings.npy` 10,000 × 1,024 FP32 | 40.96 MB (40,960,128 B data) |
| `text_embeddings.npy` 7,000 × 1,024 FP32 | 28.67 MB |
| P1 full 7,000 × 7,000 float64 | 392 MB → **chunked 28.7 MB** |
| P1 FLOPs | 100.4 GFLOP |
| P2 2,000 × 7,000 float64 | 112 MB → **chunked 28.7 MB** |
| P2 FLOPs | 28.7 GFLOP |
| stdlib reference (S9 **measured** 0.3457 s/query) | P1 ≈ 40 min; P2 ≈ 11.5 min |

No GPU, no FAISS, no VRAM or timing claim.

---

## 20. Risks, dependencies, unresolved

### Risks

| # | Risk | Mitigation |
|---|---|---|
| R1–R10 | rev 1 register (near-ties, BLAS nondeterminism, substitute modules, …) | unchanged |
| R11 | checkpoint demands `transformers` | S4.3a stops and reports; never install |
| R12 | duplicate summaries deflate paired-only R@1 | counted; definition fixed by U1 |
| R13 | tokenizer truncation | measured and reported |
| R14 | precision mismatch | K16 refuses |
| R15 | folds misread as a leakage control | §5.3 identity; §5.4 phrasing table |
| R16 | validation rows present in records | forbidden-not-missing handling |
| R17 | encoder later fine-tuned ⇒ P1 becomes memorisation | condition in §5.7; re-approval required |
| R18 | single-file payload loads validation rows into memory | guard at selection; test C2; disclosed |
| R19 | fold numbers quoted as generalization | `claim_scope` + wording discipline; test F4 |
| R20 | 713 provenance undocumented ⇒ fabricated narrative | §17.2 blocker; §17.3 conditions; test G3 |
| **R21** | **a buried `77` literal creeping into code** | `TEXT_CONTEXT_LEN` constant (D32); assertion path only |
| **R22** | **`RETR_KMAX` conflated with `K_MAX`, moving D16 arm semantics** | separate names; §13.2; D32 wording |

### Dependencies

1. Text extraction on the operator machine (S4.3a/b) producing `text_embeddings.npy` + digests.
2. Tokenizer files for the same model id, available offline.
3. Approval of the §13 diff and the four §14 rows.
4. Approval of the 42-test `G-RETR` inventory.
5. *(Not on the critical path)* recovery of the 713 list and criterion.

### Unresolved

| # | Item | Blocks |
|---|---|---|
| 1 | Final approval of the §13 diff (11 constants) and §14 rows | any stage needing a constant |
| 2 | Approval of the 42 named `G-RETR` tests (§15) | S4.6 |
| 3 | Text payload filename/digest produced on the machine | S4.3b |
| 4 | 713 list + criterion, or acceptance that the endpoint stays deferred indefinitely | nothing current; secures §17 status |

---

## 21. Verification against the baseline

`make m1-verify`: **PASS — 257 tests, 7 gates, 0 failures**, identical to the accepted baseline.

Repository state, at the strength this environment supports:

- `git ls-remote origin` reports the branch head still at `812fae9` — nothing pushed.
- The only repository file written in these planning sessions is this document; `git status --short`
  shows the same pre-existing set as at session start (`README.md` modified, and the untracked
  `.gitignore`/`Makefile`/`m1/`/`docs/`/`tools/`/`vendor/` already present at `812fae9`).
- The earlier byte-for-byte comparison against `812fae9` (64/64 identical) **cannot be repeated here**:
  this sandbox's object store was reset to `49caae6` and no longer contains `812fae9`.

No install, no download, no dataset or embedding access, no GPU workload, no index, no embedding
generated, no decision record changed, nothing committed or pushed.

**Awaiting explicit approval before S4.0.** S4.0 requires §20 items 1 and 2 to clear.

---

## 22. S4.0 implementation record (2026-12-19)

Landed, all 42 G-RETR tests green with the 257 pre-existing tests unchanged (299 total, 8 gates):

| Artefact | Contents |
|---|---|
| `m1/config.py` | the eleven approved constants, appended (17 lines, 0 removed, 153 → 170) |
| `m1/embedding/artifacts.py` | K15 digests, K16 dtype/dim, shape/byte/finite/norm validation, `struct` fallback, `NumpyRequired` |
| `m1/embedding/alignment.py` | filename join, duplicate/missing/extra/mismatch error kinds, no id arithmetic |
| `m1/embedding/store.py` | split-guarded row access, `SplitForbidden` (a `ConfigError`) vs `SplitAbsent` |
| `m1/retrieval/corpus.py` | chunked float64 exact search, canonical tie rule, exclusions, boundary-tie counting, parity helper |
| `m1/eval/retrieval.py` | P1 Option A sets, collision report, pooled-vs-fold identity, P2 sets, `RankingFreeze`, fraction, filename-joined AUROC, 713 refusal |
| `m1/experiment/retrieval_run.py` | `CLAIM_SCOPES` allowlist, `RetrievalRunRecord`, validator, `RetrievalLedger` |
| `m1/tests/{s4_fixtures,test_s4_*}.py` | synthetic `.npy` writer, records/vectors, 42 tests |

Scope note: the alignment, search and task-construction modules were planned for S4.1/S4.2/S4.4 but are
required by the approved 42-test inventory, so their **library** surface landed here. No evaluation
driver, no artefact was opened, no index was built and no retrieval was run.

Not implemented, deliberately: the vectorised BLAS path (the pure-Python float64 path is the one that
exists and it is bit-identical to `ExactIndex`, which is what makes parity exact); the numpy branches in
`artifacts.py` (unexercised on this machine); the text embeddings and their digest; the 713 endpoint.
