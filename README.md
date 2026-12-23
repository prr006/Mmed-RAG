# MMed-RAG — M1 retrieval milestone

An engineering workspace reproducing the **retrieval subsystem** and **evaluation methodology** of
*MMed-RAG: Versatile Multimodal RAG-Enhanced Framework for Medical Vision-Language Models*
([upstream](https://github.com/richard-peng-xia/MMed-RAG), pinned at `45ceed33`), on a laptop-class
machine with **no cloud, no paid APIs, and no GPU requirement for anything currently green**.

**This repository is not the upstream project, and it does not reproduce the paper's headline
numbers.** It is a staged, gated implementation of the parts that are reproducible locally, plus
the protocol, decision record and negative findings that explain what is not.

| | |
|---|---|
| Verification | **791 tests · 12 gates · 0 failures** (`python tools/m1_verify.py`) |
| Dependencies | the gates need **none** (D29); the four-domain pipeline needs the `mmed` extra |
| Dataset | **not included** — FairVLMed, CC BY-NC-ND 4.0; acquired and audited on the operator's machine |
| GPU | none required for the current tree; see [Hardware](#hardware-rtx-2050-4-gb) |
| Status | Four-domain pipeline written and tested on stand-in data; not yet run with a medical encoder or Qwen3-VL. No model has been trained |

## Four-domain MMed-RAG

Radiology, ophthalmology, pathology and dermatology with one shared image-text encoder,
domain detection, FAISS indexes, Qwen3-VL-4B answers with and without retrieval, and evaluation.
One command line (`tools/mmed.py`) and one page in the app (`/workbench`).
**Start with [docs/FOUR_DOMAIN_GUIDE.md](docs/FOUR_DOMAIN_GUIDE.md)**: Windows commands,
data and licences, methods, measured results and limits.

The sections below describe the earlier ophthalmology-only retrieval milestone (M1).

## Quick start

```bash
python3 tools/m1_verify.py          # 791 tests, 12 gates; exit 0 required
python3 tools/benchmark_index.py    # full-size synthetic index benchmark (~17 s)
python3 tools/preflight_dataset.py  # S1 read-only preflight (--zip / --dataset-root / --annotations)
python3 tools/audit_dataset.py     # S1 dataset audit: CSV vs tree, NPZ structure, labels
```

Windows: see **[WINDOWS_MIGRATION.md](WINDOWS_MIGRATION.md)** — `set PYTHONUTF8=1` first, or a
legacy console code page crashes the runner before it prints a result.

## Implementation status (M1 record of 2026-12-19)

Later work wrote S3 and S4 (`m1/embedding/`, `m1/train/`); the table is kept as it was then.

Stage labels follow `docs/M1_RETRIEVAL_SPEC.md` §10 (the S0–S11 ladder). "Core" stages are the
subset implemented here, with their gate.

| Stage | Deliverable | Gate | Status |
|---|---|---|---|
| S0 | Scaffolding, pin, provenance, environment audit | — | **done** |
| S1 | FairVLMed ingest + audit | G-DATA | **operator-verified evidence + instrument ready** — 10,000-file archive audited on the operator's machine (not here); the audit itself was hardened against a 19-area defect register on 2026-12-19 and proved on a synthetic 10k tree; canonical `images/`+manifest ingest not implemented |
| S2 | Annotation adapter, reconciliation | G-SPLIT | **done** |
| **S3** | **Model loader & fingerprint** | — | **NOT STARTED** — needs `torch` + `open-clip-torch` + weights |
| **S4** | **Embedding pipeline** | — | **NOT STARTED** — depends on S3 and on S1 data |
| S5 | Exact index + backend parity harness | G-INDEX | **done** (core); FAISS backend declared, not installed |
| S6 | Adaptive-*k* ranking, five arms | G-ADAPT | **done** |
| S7 | Metrics, statistics, baselines | G-METRICS | **done** |
| S8 | Partitioning, γ sweep, run manifest | G-SPLIT / G-FREEZE / G-TRAIN | **done** (core) |
| S9 | Experiment runner, label firewall, sealed ledger | G-FREEZE | **done** (core: the *runner*, not the fine-tune) |
| S9/S10 | **Fine-tune A1–A3 (needs GPU)** | — | **NOT STARTED** |
| S11 | End-to-end report regeneration | — | **NOT STARTED** |

### Incomplete training work — explicit

* **S3 (model loader) and S4 (embedding pipeline) are not written.** Both require
  `torch`/`open-clip-torch` and the BiomedCLIP weights, which are deliberately outside this
  tree: nothing is installed, nothing is downloaded. `m1/` contains no `train/`, no `models/`.
* **No training has ever been run.** Not a single gradient step, on any hardware.
* `pyproject.toml` declares optional groups `s1`, `s3`, `s5`, `dev`; **declared only, never installed**,
  and no green gate depends on them.
* The S9 label is easy to misread: **S9-core = the experiment runner** (preconditions → validate →
  record → journal, with a label firewall). It is *not* the S9 fine-tune from the spec's ladder.

## Dataset restrictions

FairVLMed is **not** in this repository, and must never be committed to it.

| | |
|---|---|
| Source of record | `https://huggingface.co/datasets/harvardairobotics/FairVLMed` |
| Licence | **CC BY-NC-ND 4.0** |
| Terms | Non-commercial research only. *"At no time shall the dataset be used for clinical decisions or patient care."* |
| Consequences | no redistribution, no published derivatives (embeddings/indices/checkpoints plausibly derivative), never clinical |

As a result: index dumps, embedding files, checkpoints and any data-derived artefact stay off this
repository (`.gitignore` blocks `artifacts/`, `data/`, `runs/`, `*.npy`, `*.npz`). The upstream code
is MIT, but **that licence covers code only and does not extend to the data**.

Acquisition status: **complete on the operator's machine, verified by audit, absent from this
repository.** 10,000 NPZ were extracted into `Training` / `Validation` / `Test` (7,000 / 1,000 /
2,000) with `data_summary.csv` kept in a separate `annotations` directory. `tools/audit_dataset.py`
verifies that layout against the CSV: unique filenames, exact set equality (zero missing, zero
extra), per-split counts, directory↔`use` agreement, NPZ member sets and image geometry, the
tolerated U1/U2 age-width variation, and per-file glaucoma agreement between the NPZ and the CSV.
See `docs/S1_DATASET_RESOLUTION.md` — including which numbers were measured here (none) and which
were reported by the operator (all of them).

The archive itself (≈2.67 GB, no upstream checksum published) still has no recorded fingerprint in
this repository, and could not be fetched from the build sandbox because `huggingface.co` was
unreachable. `make m1-fingerprint ZIP=…` records size, SHA-256 and per-entry CRC-32 without
extracting a byte. If the official split or mapping cannot be established from published artefacts,
**S1 halts** and D28 requires `audit/split_escalation.md` instead of a guess — the resolution now
written to that path **preserves** any prior escalation rather than deleting it.

## Paper methodology vs released implementation

The paper describes a pipeline the released code only half implements. Conflating the two is the
most common way a reproduction goes wrong, so this workspace keeps them separate at every step.

| Component | In the paper | Shipped as code | Shipped as weights |
|---|---|---|---|
| Domain identification | yes | ✗ | ✗ |
| Retriever fine-tuning (DR + InfoNCE) | yes | ✓ | ✗ |
| Retrieval (RCS + adaptive *k*) | yes | ✓ | — |
| Preference-pair construction (RAG-PT) | yes | ✗ | ✗ |
| Two-stage RAG-PT (DPO, LoRA r=128) | yes | ✓ | ✗ |
| Inference + evaluation harness | yes | ✗ | ✗ |

**No fine-tuned checkpoint is released** — not the retriever, not the domain classifier, not the
DPO/LoRA weights — and the authors have stated they will not provide evaluation code. What exists
here is therefore a **reference implementation of the method as described**, plus numbered
corrections (`C1`–`C8`, `D-IMG`, `D-VAL`) wherever the released code and the paper disagree. Every
deviation is numbered, tested, and traceable in `PROVENANCE.md`; our code is never presented as
upstream's, and upstream's is never edited (`vendor/upstream/` is read-only and git-ignored).

Two examples of why the distinction matters:
* the paper's adaptive rule and the released rule **disagree on a fixture** — both are implemented,
  and the difference is a test (G-ADAPT);
* upstream's `--dataset-type radiology` raises `KeyError`; the correct value is `Harvard` (R-series
  finding, recorded rather than patched upstream).

## Hardware: RTX 2050 4 GB

The target machine is an RTX 2050 Mobile (**4 GB VRAM**, sm_86) + i5-12450H + 16 GB RAM. Against
that budget, from `docs/MMED-RAG_FEASIBILITY_REPORT.md` §3.3 (**arithmetic, not a measurement**):

```
LLaVA-Med-1.5 in NF4:  3.6 GB weights + 0.3–0.5 GB quant overhead
                     + 0.6 GB fp16 ViT-L/14-336 + 0.3–0.6 GB KV cache
                     + 0.2–0.4 GB visual-token activations
                     ≈ 4.7–5.7 GB  >  4 GB          ✗
RAG-PT (DPO, LoRA r=128) on the paper's setup: 4×A6000 48 GB; QLoRA estimate ≥16 GB  ✗
```

**Full LLaVA-Med execution is not established on this hardware, and is not claimed.** The 7B
backbone cannot be served on the GPU at any reasonable precision; the best documented local path is
slow CPU quantized inference over small subsets, and even that has not been run here. Consequently
Tables 1–3 (absolute scores) are out of reach without external GPU compute and credentialed
MIMIC-CXR access.

What *is* established locally is the retrieval and evaluation half: on a 7,000×1,024 synthetic
index the **measured** cost is 0.346 s/query with a 5.0 s build (`make m1-bench`, 2 vCPU sandbox,
113 MB peak), which implies ≈11.5 min for a 2,000-query pass — an extrapolation, not a measurement.
That is why FAISS is treated as an accelerator rather than a dependency (D30).

**No number in this repository is a measurement on the RTX 2050.** Sandbox timings are labelled as
such wherever they appear; inventing a tok/s or VRAM figure would be the single most damaging thing
this project could do.

## Repository map

```
docs/        feasibility report · M1 retrieval spec · decision record (D01–D31, K01–K14)
             stage reports: S0/S2/S6/S7 · S5 · S8 · S9 · S1 preflight · S1 download
             S1_DATASET_RESOLUTION.md — the acquisition/audit resolution (D28 supersession)
             S1_HARDENING.md — 19-area defect register with dispositions, and the 10k rehearsal
m1/          config.py (every scientific constant) · data/ · eval/ · retrieval/ · experiment/
m1/multidomain/  the four-domain pipeline; tools/mmed.py is its command line
m1/tests/    791 tests across 12 gates
tools/       m1_verify (stdlib gate harness) · benchmark_index · preflight_dataset
             fingerprint_archive · audit_dataset · synthetic_dataset · m1_vendor.sh
vendor/PIN   upstream commit 45ceed33eef4c443e5af3313da391f5edf6c16db
Makefile     m1-verify · m1-bench · m1-preflight · m1-fingerprint · m1-audit · m1-synthetic
```

Start with `docs/M1_RETRIEVAL_SPEC.md` (what is being built and why),
then `docs/M1_DECISION_RECORD.md` (every choice, with its rationale and status), then
`PROVENANCE.md` (where each number came from).

## Gates (the seven of M1; `tools/m1_verify.py` lists all twelve)

| Gate | Tests | Covers |
|---|---|---|
| G-DATA | 96 | split/join resolution, archive fingerprinting, dataset audit (8 checks), NPY v1/v2/v3, member-scoped dtype-width policy, CSV parsing, adversarial archives, D28 escalation |
| G-SPLIT | 32 | canonical records, five-fold partitioning, leakage guards |
| G-TRAIN | 27 | run manifest, experiment state machine |
| G-METRICS | 12 | Recall@K, MRR, kNN-AUROC, balanced accuracy, macro-F1, baselines |
| G-INDEX | 34 | exact search, persistence, backend parity (stdlib vs oracle) |
| G-ADAPT | 16 | similarity mapping, five arms, deterministic ranking |
| G-FREEZE | 40 | γ sweep/freeze, experiment runner, label firewall, sealed ledger |

All gates run CPU-only on synthetic fixtures — no data, no GPU, no network. `m1/config.py` holds
every scientific constant and may only be appended to: a diff there **is** a protocol change.

## Environment

| Verified on | Result |
|---|---|
| Debian 12, Python 3.11.2, 2 vCPU, no packages | 257/257 (2026-12-19, S1 hardening pass) |
| Windows, Python 3.10.0 | 189/189 last full run, before the S1 audit and hardening (+68 tests since; **re-run required** to confirm 257) |

`pyproject.toml` still declares `requires-python = ">=3.11"`, which the 3.10.0 run contradicts. No
3.11-only syntax is used (scanned for `tomllib`, `Self`, `ExceptionGroup`, `TaskGroup`,
`datetime.UTC`, `StrEnum`), so this is a metadata inconsistency to resolve deliberately, not a bug
to paper over. Treat **3.11 as the supported floor** until it is.

## Browser application — Retinal Similarity Viewer

A read-only web experience over the frozen experiment with four destinations:
**Home** (first impression), **Explore** (image browser → recorded visually
similar images, each with its stored research label, similarity score, and
label agreement with the query), **Research Findings** (the P2 result
explained as a ranking-discrimination measure — not diagnostic accuracy —
with an AUROC consistency check and a technical appendix), and **About**.
Technical detail is progressive — digests, ids and raw reports only appear
when explicitly opened. Full guide: `docs/APP_GUIDE.md`.

```powershell
.venv-s4\Scripts\activate
pip install "m1[app]"          # fastapi + uvicorn (already the app extra)
$env:PYTHONUTF8 = "1"
python -m app.server           # → http://127.0.0.1:8000
```

Paths default to the documented Windows layout (`D:\data\FairVLMed`,
`runs\p2-full-20261220`, `provenance\p2_provenance.json`) and override via
`M1_APP_*` environment variables — no source edits. The app never trains,
embeds, ranks, or evaluates; it only reads recorded artifacts (verified
byte-for-byte by the test suite) and refuses to display a metric that fails
its consistency check. **Research demonstration only. Not intended for
diagnosis, clinical decisions, or patient care.**

## Standing limitations

* The experiment runner is a **workflow safeguard, not a security boundary** (R1). It enforces
  discipline; it does not and cannot defend against a determined operator.
* The run journal is append-only **by convention** (R2); the manifest records *claims*, not
  instruments (R3).
* Timings come from a 2 vCPU sandbox and are **not** representative of the target machine (R4).
* No FAISS: the G-INDEX faiss half is exercised by the oracle instead (R5).
* The corpus is 7,000 images; `harvard_val_1000` is **reserved** and never touched in M1 (D03).

---

**Provenance:** upstream `richard-peng-xia/MMed-RAG` @ `45ceed33eef4c443e5af3313da391f5edf6c16db`
(`vendor/PIN`). This workspace's own code carries no separate licence file; the upstream code is
MIT and the dataset is CC BY-NC-ND 4.0 — see `PROVENANCE.md`.
