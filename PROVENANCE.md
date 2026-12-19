# PROVENANCE — MMed-RAG reproduction, M1

Everything that produced a number in this repository is supposed to be traceable
from this file. If a claim is not listed here, it is not evidence.

---

## 1. Upstream implementation

| Field | Value |
|---|---|
| Repository | `https://github.com/richard-peng-xia/MMed-RAG` |
| Pinned commit | `45ceed33eef4c443e5af3313da391f5edf6c16db` |
| Pin record | `vendor/PIN` (machine-readable, one line) |
| How the pin was established | Shallow read-only clone inspected earlier this session; code findings (R1–R11 in the M1 spec) were read from that checkout **[V-prior]** |
| Status in this workspace | **Not vendored yet.** The clone lived in `/tmp`, outside the workspace, and did not persist. |
| How it will be re-established | `make m1-vendor` → `tools/m1_vendor.sh`: depth-1 clone into `vendor/upstream/`, then **hard-fail** if `HEAD != PIN` |

**Modification guard (condition 4).** Nothing under `vendor/upstream/` is ever
edited. Verify with `git -C vendor/upstream diff --stat`, which must be empty.
`vendor/upstream/` is git-ignored; only `vendor/PIN` is tracked.

---

## 2. Environments

Two different machines are in play. They are **not** interchangeable, and no claim
from one transfers to the other without re-running.

### Environment A — verification sandbox (**verified, this phase**)

| Field | Value |
|---|---|
| OS / kernel | Debian GNU/Linux 12 (bookworm), `Linux 6.1.158+ x86_64` |
| Python | 3.11.2 (`/usr/bin/python3`), system interpreter |
| vCPU / RAM | 2 / ~3 GB |
| Disk | 21 GB, 20 GB free |
| GPU | **none exposed** (`nvidia-smi` absent) |
| Third-party packages | **none** — `numpy`, `scipy`, `pandas`, `sklearn`, `pytest`, `torch`, `faiss`, `PIL` all ABSENT |
| Packages installed this phase | **0** (condition 1) |

### Environment B — declared target (**declared by the user, NOT verified**)

Fedora · Intel i5-12450H · 16 GB RAM · RTX 2050 **4 GB VRAM** · 512 GB SSD · no
cloud GPU, no paid APIs.

### What Environment A does and does not certify

* **Does:** every S2/S6/S7 gate, because those steps are dependency-free by
  construction (§3). Byte-identical behaviour on Environment B for the same
  interpreter version.
* **Does not:** anything about CUDA, VRAM, throughput, the 4 GB budget, FAISS, or
  image decoding. The 2.6 GB / 3.3 GB / 4.1 GB VRAM estimates in the spec remain
  **[D] derived, unverified** and are re-measured at S9 on Environment B.
* **Does not:** verify that either machine's Python is the version the retriever
  stack will need. `requires-python = ">=3.11"` is a floor, not a measurement.

---

## 3. Dependency policy (D29)

S0–S7 are **stdlib-only**. This is not minimalism for its own sake:

1. Condition 1 forbade installing anything, and Environment A has no packages, so
   a `numpy`-based implementation would have produced **no executable gate** — only
   code that *looks* testable.
2. `K03` requires embedding determinism. Fewer binary dependencies means fewer
   places for fp16/cuDNN/thread-count drift to enter the reference path.
3. The reference implementation now runs identically on both environments, so a
   green gate here is a green gate there.

Consequences, recorded honestly:

* **`G-METRICS` was re-worded.** The original gate compared our AUROC against
  `sklearn` to `< 1e-9`. `sklearn` is absent on *both* environments and will stay
  absent, so the gate now compares our O(n log n) rank statistic against an
  independent O(n²) implementation of the *definition* (`auroc_pairwise`), over
  200 randomised cases with forced ties. This is **stricter** than a
  same-library comparison: it tests the definition, not agreement with a
  third party.
* **`G-INDEX` is half-discharged.** The stdlib reference index and its full test
  suite run here (S5-core, 34 tests). The *other* half — FAISS agreement — cannot
  run without numpy and FAISS, so the harness is shipped certified against mutant
  backends and will be pointed at real FAISS at S5 on Environment B (D30).
* When accelerated paths are added (S4+), each must ship a **parity test** against
  the stdlib reference. A faster implementation that disagrees with the reference
  is a bug, not an optimisation.

---

## 4. Deviation register

Deviations from the *released implementation* or from the *original plan*. Each is
deliberate, and each appears in the final report.

| ID | Deviation | Why | Where |
|---|---|---|---|
| **D29** | Stdlib reference implementation; `sklearn` AUROC comparison replaced by a two-algorithm equivalence test | No packages may be installed; both environments lack `sklearn` | §3 above, `m1/eval/metrics.py` |
| **D-VENDOR** | Upstream vendoring **declared** (`vendor/PIN`, `make m1-vendor`) but not **performed** this phase | The clone did not persist, and writing a checkout into the tree was not authorised this turn | `vendor/PIN`, `tools/m1_vendor.sh` |
| **D-B1-GUARD** | The released rule `S₁/Sᵢ < τ` is guarded to stop when `Sᵢ == 0` instead of raising `ZeroDivisionError` | The original has no guard; an unguarded crash inside a sweep would abort the comparison | `m1/retrieval/adaptive.py::_walk_released` |
| **D-C1** | `S⁺ = (1 + cos)/2`, floored at `1e-6`, before any `log`/ratio | `S = logit_scale·cos` is signed, so `log(S)` is undefined (spec C1) | `m1/retrieval/similarity.py` |
| **D30** | `G-INDEX` parity is **stdlib reference ↔ FAISS**, not "FAISS ↔ numpy oracle" as the decision record words it; tolerances are two constants (`1e-5` score, `1e-4` tie), and a rank swap is excused only for genuinely tied candidates | numpy and FAISS are both absent and may not be installed in this phase; the stdlib index *is* the oracle, so the comparison is still two independent implementations | `m1/retrieval/backends.py` |
| **D31** | Fold membership is **label-stratified** rather than an arbitrary or contiguous split; the seed is the fixed literal `20251219` | Stratification guarantees both classes in every fold, so per-fold AUROC is defined; contiguity would confound fold variance with acquisition order | `m1/eval/partition.py` |

`D-B1-GUARD` is asserted by a test: the harness proves that
`guard_zero=False` **does** raise, so the guard can never be mistaken for part of
the released implementation.

---

## 5. Defects caught by the gates in this phase

Listed because a gate that never fails is not yet known to work.

| # | Defect | Detection signal | Fix |
|---|---|---|---|
| 1 | `normalise_answer` **removed** internal whitespace instead of collapsing it (`"cannot tell"` → `"cannottell"`), which would have silently reclassified non-canonical answers as garbage rather than reporting them | `test_answer_normalisation_is_lexical_only`, `test_vqa_loading_and_histogram` | collapse whitespace, strip trailing periods only |
| 2 | The reader test conflated *documents* with *records*: a JSON-array file yields 1 document holding 4 records | `test_reader_accepts_all_three_release_layouts` | added the public `read_records()` flattening step |
| 3 | Two hand-derived expectations in the S6 cliff test were arithmetically wrong | `test_selection_exceeded_flag` | fixture corrected to `[0.9, 0.8, −0.5]`, expectation re-derived in the docstring |
| 4 | `fixed` arm silently clamped `k` to `k_max`, which would hide a mis-specified comparison width | review, then `test_fixed_arm_refuses_to_clamp_silently` | raise instead of clamp |

No pre-registered constant (`K_MAX`, `γ` grid, `τ = 1.5`, `K = 5`, α) was changed
to make a gate pass.

---

## 6. What is still unverified

| Item | Status | Where it gets settled |
|---|---|---|
| `npz` filename ↔ annotation `id` mapping | **unknown, not guessed** | S1 |
| Whether `data_summary.csv` contains a split column | **unknown** | S1 — and a missing column **halts** the phase (D28) |
| Which text field is the retrieval target | **open** | S1 (affects M2 only; P1 uses corpus reports) |
| FP16 embedding determinism | designed, unmeasured | S3/S4 on Environment B |
| FAISS ↔ reference parity | **harness built and certified against 7 mutant backends; the FAISS adapter has never executed** | S5 on Environment B |
| fp32-vs-fp64 tolerance calibration | `atol=1e-5` is reasoned, not measured | S5 on Environment B (first real FAISS run) |
| VRAM at batch 128 | **[D] estimate only** | S9 on Environment B |
| Whether MMed-RAG-tuned retriever weights exist | **no** — only the base `thaottn/OpenCLIP-resnet50-CC12M` (408 MB) | settled, recorded in the spec |
