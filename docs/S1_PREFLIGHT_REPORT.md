# S1 preflight report — FairVLMed acquisition readiness

**Date:** 2026-12-19 · **Milestone:** S1 (preparation only) · **Branch:** `arena/8160ba4f-mmed-rag`
**Status:** recon complete; **nothing downloaded, installed or extracted**. Awaiting approval.

This report answers the seven pre-download requirements. Two of them (2 and 3) cannot be
answered *exactly* from this sandbox, because `huggingface.co` is unreachable from it — that
is stated plainly below, and the procedure makes the local machine measure them before it
extracts anything.

---

## 1. Exact source and licensing terms

| Field | Value |
|---|---|
| Dataset | FairVLMed (Harvard-FairVLMed) |
| Source of record | `https://huggingface.co/datasets/harvardairobotics/FairVLMed` |
| Named by | FairCLIP `README.md` — "Our dataset FairVLMed is available at …" |
| Code repository | `https://github.com/Harvard-Ophthalmology-AI-Lab/FairCLIP` |
| Licence (data) | **CC BY-NC-ND 4.0** |
| Licence (code) | MIT — **code only**, does not extend to the data |
| Contact | `harvardophai@gmail.com`, `harvardairobotics@gmail.com` |

Verbatim from the FairCLIP README:

> This dataset can only be used for **non-commercial research purposes**. At no time shall
> the dataset be used for clinical decisions or patient care. Data use license is
> **CC BY-NC-ND 4.0**.

Consequences we accept and encode:

* **Non-commercial research only.** No product, no service, no clinical deployment.
* **Never clinical.** The dataset must not inform any diagnosis or patient-care decision;
  our artifacts are methodological, and every README/report states this.
* **ND (no derivatives) is the binding constraint on distribution.** Fundus photographs are
  personal health data. Derived artifacts — CLIP embeddings, retrieval indices, fine-tuned
  weights — are plausibly derivative. Therefore: **nothing data-derived leaves the machine.**
  No embedding files, no index dumps, no checkpoints, no sample images in this repository or
  anywhere public. `artifacts/` stays gitignored, and S1 output is local-only.
* Attribution: dataset credit and the licence text are recorded in `PROVENANCE.md`.

No registration/DUA/credential is indicated by the README. If the HF page turns out to be
gated, that gate is on the user's account, on the user's machine — not something this
sandbox can or should satisfy.

---

## 2. Archive size and checksum — **partly answerable**

| Question | Answer | Confidence |
|---|---|---|
| Archive filename | `dataset.zip` (as documented by FairCLIP) | high |
| Expected size | **≈ 2.67 GB** | **unverified prior** |
| Authoritative checksum published? | **No.** Neither the README nor the HF dataset card publishes MD5/SHA-256 (the README publishes SHA-256 only for *model weights*, which are out of scope) | high |
| Verifiable from this sandbox? | **No** — `huggingface.co` resolves but the TLS handshake fails (connection closed). `github.com` and `api.github.com` are reachable; HF is not. | certain |

Because no authoritative digest exists, we do **not** pretend to verify authenticity. We
establish a **trust-on-first-use integrity baseline** instead, recorded once at fetch time:

1. `stat -c %s dataset.zip` — byte size.
2. `sha256sum dataset.zip` — local digest, pinned in `PROVENANCE.md` and in the data manifest.
3. `unzip -t dataset.zip` — verifies every entry against the per-entry **CRC-32** stored in
   the ZIP central directory (this *is* an authoritative integrity check, just not a
   provenance one).
4. Entry count and per-split NPZ counts from `make m1-preflight --zip` — must match
   10,000 total and 7,000 / 1,000 / 2,000.

A mismatch at step 3 or 4 aborts ingestion; a different envelope size alone is only a warning.

---

## 3. Disk space and extraction estimate

Measured now, on the machine that will hold the dataset:

| Mount | Total | Free |
|---|---|---|
| `/` (includes `/home/user`) | **21.8 GB** | **20.7 GB** |
| Workspace `Mmed-RAG/` | 1.7 MB | — |

Extraction sizing, with the arithmetic shown:

* Fundus images are 1024×1024×3 `uint8` ⇒ **3.15 MB** per image raw.
* 10,000 images uncompressed ⇒ **31.5 GB** — **larger than the whole disk.** A naive
  "unzip everything" therefore cannot work if the NPZ payload is stored uncompressed or
  only lightly compressed.
* The archive itself is ~2.67 GB, implying the payload is compressed by roughly 10× if that
  figure is accurate. Whether that compression lives in the ZIP entries or inside each NPZ
  cannot be settled from here.

**This is exactly why the preflight reads the ZIP central directory instead of unpacking.**
`analyze_zip` sums `file_size` (uncompressed) and `compress_size` (stored) across all entries,
so the real extraction footprint is known **before** a single byte is written:

```
make m1-preflight ZIP=/path/to/dataset.zip     # read-only; nothing extracted
#   uncompressed   X.XX GB
#   compression    Y.Y%
#   npz per split  {'training': 7000, 'validation': 1000, 'test': 2000}
```

Decision rule to apply once that number exists:

| Uncompressed need | Plan |
|---|---|
| ≤ ~17 GB (leaves 3 GB headroom for indices/checkpoints) | extract in place, keep the archive |
| ~17–20 GB | extract one split at a time, delete the archive after `unzip -t` passes |
| > 20 GB | extract only `Training` first (7,000), derive embeddings, then stream the other splits |

Budget note: M1 needs ~6–7 GB for indices/artifacts on top of the data, and the sandbox
figure above is *not* the user's machine — the user's own `df` decides.

---

## 4. Presence check

`make m1-preflight` searches the usual names. Current result:

```
already present none of dataset.zip, data_summary.csv, split_files.csv, meta_all.csv
STATUS          no-dataset
```

Also absent: any `*.npz`, and any `Training/ Validation/ Test/` tree. **The dataset is not
present anywhere in this workspace.** The 2.67 GB thus still has to be fetched.

Note the deliberate distinction, newly enforced and tested: *absent* (`status: no-dataset`,
exit 3) is **not** *unresolvable* (`status: halted-split-unresolved`, exit 2). An unfetched
machine must not fabricate a D28 escalation document, and a fetched-but-unusable machine must.

---

## 5. No id-range split inference

Requirement 5 is enforced **structurally**, not by comment:

* `m1/data/source.py::resolve_split(directory_names, csv_header, split_file_rows, counts)`
  has no identifier, index, filename or numeric parameter. There is no code path that could
  infer a split from an id — the information is not in the signature.
* `SplitEvidence` refuses any `source` outside the published set; the constructor raises
  `SourceError: ... is not an authoritative artefact` for `"id_range"`.
* `m1/tests/test_s1_preflight.py::test_ids_are_never_a_split_source` asserts both facts, so a
  future contributor cannot reintroduce id arithmetic without failing G-DATA.

Accepted split evidence, in priority order (mirroring upstream `src/fundus_dataloader.py`,
which resolves splits by **directory membership** and nothing else):

1. **Directory membership** — all three of `Training/`, `Validation/`, `Test/`, case-folded,
   at any depth (the release nests them under a wrapper directory). Requires **all three**;
   two of three is not a split.
2. `split_files.csv` present.
3. A column in `data_summary.csv` named exactly one of `use`, `split`, `subset`, `set`,
   `partition` — exact match only, never fuzzy, never positional.

Counts, when available, are validated against 7,000 / 1,000 / 2,000 and a mismatch is an error.

Scope note: in archive-only mode (step 3) evidence sources 2 and 3 are not reachable — the
central directory gives paths, not file contents. So `--zip` decides on directory membership
alone; if that is absent the halt is provisional, and the CSV-based fallbacks are re-examined
in step 7 after extraction. The halt is never lifted by inference, only by a published
artefact.

---

## 6. No guessed NPZ→annotation mapping

The mapping is **published behaviour, not inference**: upstream `fundus_dataloader.py` joins
notes by name — `summary_file.loc[summary_file['filename'] == self.files[idx]]` — and reads
note text from column index 2 of the summary CSV.

Our resolver mirrors exactly that and refuses to improvise:

* `resolve_join_column(header)` accepts only `filename`, `file`, `npz`, `npz_name`
  (exact, case-insensitive).
* Anything else — `image_id`, a hardcoded `data_06691.npz`, an empty header — raises
  `JoinUnresolved: Refusing to derive ...`, and the run status becomes
  `halted-join-unresolved` (exit 2).
* The **header of the real `data_summary.csv` is still unverified.** It is checked on the
  user's machine, from the CSV itself, and a mismatch halts rather than guesses.

---

## 7. D28 preserved

D28 ("no official split column ⇒ HALT") is implemented as the default, not an option:

* `render_escalation(...)` writes `audit/split_escalation.md` containing the observed
  directories, the observed CSV header, whether `split_files.csv` exists, the specific
  reason for the halt, and an explicit list of the shortcuts that are **not** being taken
  (id ranges 1–7000 / 7001–8000 / 8001–10000, filename arithmetic, positional splits).
* `make m1-preflight` passes `--escalate audit/split_escalation.md` and returns non-zero, so
  S1 stops at the halt and cannot proceed to ingestion.
* The document is written **only** when a dataset was actually inspected; test
  `test_absent_dataset_is_not_a_d28_halt` pins that.

---

## Proposed ingestion procedure (not executed — awaits approval)

On the user's machine, in order, halting on any mismatch:

1. **Fetch** `dataset.zip` from the HF dataset page into `~/data/FairVLMed/`
   (~2.67 GB expected). Record the response `Content-Length`.
2. **Fingerprint** `sha256sum`, `stat -c %s`; pin both in `PROVENANCE.md` + data manifest.
3. **Inspect read-only**: `make m1-preflight ZIP=~/data/FairVLMed/dataset.zip`.
   Confirm 10,000 NPZ, split dirs present, 7,000/1,000/2,000, and the uncompressed footprint.
   *Resolve split / join key here — before extraction.*
4. **Halt check**: exit 2 ⇒ stop, `audit/split_escalation.md` is written, S1 ends there.
5. **Integrity**: `unzip -t dataset.zip` (CRC-32 per entry). Non-zero ⇒ discard, refetch.
6. **Extract** per the disk decision rule in §3, into `~/data/FairVLMed/`.
7. **Re-inspect** the tree: `make m1-preflight DATASET=~/data/FairVLMed` → expect
   `status: split-resolved`, `JOIN KEY ... -> 'filename'`.
8. **Freeze a data manifest**: archive digest, entry counts, per-split counts, join column,
   and the D31 five-fold partition (seed 20251219) over the 7,000 corpus images — recorded
   through `m1/eval/manifest.py`, so every later run can prove which bytes it saw.
9. Only then does training-dataset code exist (S3), reading through
   `m1/eval/partition.py::training_split()` which is label-free by construction.

Nothing in steps 1–9 is authorised yet. Steps 3, 7 and 8 are code that already exists.

---

## Gate result

```
make m1-verify → PASS — 180 tests, 7 gates, 0 failures
G-DATA 19 · G-SPLIT 32 · G-TRAIN 27 · G-METRICS 12 · G-INDEX 34 · G-ADAPT 16 · G-FREEZE 40
```

`G-DATA` (19) is new in this milestone: directory-membership resolution, `split_files`
fallback, exact-column detection, join-column mismatch, absence of any id-range path,
central-directory analysis without extraction, BOM/CRLF header parsing, the three exit codes,
and the absent-vs-halted separation.

Two defects were found by these tests and fixed during the milestone, rather than worked
around:

* `analyze_zip` matched split directories only at the archive's top level; the release nests
  them one level down (`Harvard-FairVLMed/Training/...`), so a good archive would have been
  reported as "no split". It now scans every path component — which also yields the
  per-split NPZ counts *before* extraction.
* The preflight reported an absent dataset as `halted-split-unresolved`, i.e. it would have
  written a false D28 escalation on a clean machine. Now `no-dataset` (exit 3) and
  `halted-split-unresolved` (exit 2) are distinct, and only the latter writes the document.

---

## Open items carried forward

| # | Item | Why still open |
|---|---|---|
| O1 | Archive size ≈ 2.67 GB unconfirmed | `huggingface.co` blocked from sandbox; confirmed by step 1–2 locally |
| O2 | No authoritative checksum exists | trust-on-first-use baseline (§2) is the mitigation |
| O3 | Real `data_summary.csv` header unknown | header-driven detection; mismatch halts (exit 2) |
| O4 | Extraction footprint unknown until `analyze_zip` runs on the real archive | decision rule in §3 |
| O5 | HF page may be gated / rate-limited | user's account, user's machine |
| O6 | Standing: the runner is a workflow safeguard, not a security boundary | unchanged |

## What I am asking for

Approval to proceed to **S1 proper**: download `dataset.zip`, fingerprint it, and run the
read-only preflight against it. Downloading is the only step that needs authorisation;
steps 3–4 are already implemented and read-only, and extraction (step 6) is gated on the
numbers in §3 and on the split resolving cleanly.

**S1 is paused here, pending review.**
