# S1 — dataset acquisition and audit resolution

**Date:** 2026-12-19 · **Supersedes:** the D28 escalation path (`audit/split_escalation.md`)
**Status:** dataset acquired and audited on the target machine; **S1 audit closed**. S3/S4 remain
unstarted, and no training has been run.

**Read this first — whose numbers are whose.**

| Claim | Verified by | Evidence class |
|---|---|---|
| 10,000 NPZ extracted; 7,000 / 1,000 / 2,000 per split | the operator, on Windows | **operator-reported**, re-provable by §4 |
| All 10,000 filenames match the CSV; zero missing, zero extra | operator, on Windows | operator-reported |
| Every file CRC-matches the original ZIP | operator, on Windows | operator-reported |
| 8 members per NPZ; `slo_fundus` is `(664, 512)` `|u1` | operator, on Windows | operator-reported |
| Age dtype `U1` for `data_04624` and `data_09450`, `U2` otherwise | operator, on Windows | operator-reported |
| Glaucoma: NPZ 0 ↔ CSV "no" (4,952), NPZ 1 ↔ CSV "yes" (5,048), 0 mismatches | operator, on Windows | operator-reported |
| The audit **code** performs these checks, fails on each defect class, and cannot infer a split from ids | Arena, on synthetic fixtures | **measured** (215 tests, §5) |

**No claim in this document was measured against the real dataset from Arena.** The archive was
never reachable from the build environment (see `S1_DOWNLOAD_REPORT.md`); the audit ran on the
operator's Windows machine. What Arena verified is the *instrument*, not the *measurement*.

---

## 1. What changed, and why

The preflight tooling could previously only resolve a split from artefacts **inside** the dataset
tree. On the acquisition machine the official annotation lives outside it:

```
D:\data\FairVLMed\extracted\       <- Training/ Validation/ Test/ + 10,000 .npz
D:\data\FairVLMed\annotations\     <- data_summary.csv
```

That layout was unsupported, and the only alternatives were bad: copy the CSV into the tree (dirtying
the extracted artefact), or guess the mapping (forbidden by D28 and by requirement 6 of the S1
brief). Both were refused. The tooling now takes `--annotations PATH` and reads the CSV where it
lives, in place, without copying it.

## 2. Resolution basis — what makes this authoritative

| Question | Answer | Why it is authoritative |
|---|---|---|
| Which split is a file in? | the CSV `use` column, cross-checked against the directory the file physically occupies | `use` is published by the release; the directory layout is what FairCLIP's own dataloader reads |
| How does an NPZ map to an annotation row? | the CSV `filename` column, matched verbatim | this is the join FairCLIP itself performs (`summary_file['filename'] == files[idx]`) |
| Is the label right? | the NPZ glaucoma member vs the CSV glaucoma column, per file | both are published; the audit compares all 10,000 |

**No identifier arithmetic was used anywhere.** `resolve_split()` has no id parameter, `SplitEvidence`
rejects an `id_range` provenance outright, and `audit()` takes no identifier argument — the shortcut
does not exist in the code, so it cannot have been taken (requirement 6, D01).

## 3. The eight checks

| # | Check | Passes when | Fails on |
|---|---|---|---|
| 1 | filenames unique | no duplicate or blank `filename` | two rows naming one file |
| 2 | file set matches CSV | disk set == annotated set | any ghost row or stray file (case-only differences named separately) |
| 3 | no stray NPZ outside the split directories | every `.npz` lives under Training/Validation/Test | a file at the root, in `Extra/`, or in any non-split folder |
| 4 | no duplicate filenames across splits | every basename appears once | the same name in two split directories |
| 5 | split counts | 7,000 / 1,000 / 2,000 exactly | any drift |
| 6 | directory vs CSV `use` | every file sits where its `use` says | displaced file, unknown `use` token, one token mapping to two splits, absent split column (D28), or nothing cross-checked |
| 7 | NPZ structure | constant member set and count; constant image geometry; dtype variation confined to the member-scoped width policy (unsigned anywhere, `<U1`/`<U2` for `age.npy` only); no duplicate members | member added/removed, image reshaped, a dtype changing between kinds, a repeated member name, an unreadable archive |
| 8 | glaucoma label agreement | NPZ scalar == CSV token, every file | any mismatch, any unrecognised token, any ambiguous label member |

Checks 3 and 4 exist because set comparisons hide things: two files with the same basename in
different splits collapse to one element, and a file outside the canonical directories never
enters the comparison at all. Both produced a clean-looking report on a tree that was not clean.

Two of these deserve a note.

**Check 6 and guessing.** Several members of these NPZs are 0/1-valued (flags, ethnicity, gender),
so "the member with values in {0,1}" is not enough to identify the label. Selection is: exactly one
candidate → use it; otherwise exactly one candidate whose *name* matches a published label column
(`glaucoma`, `label`, `glaucoma_label`) → use it and say so; otherwise **refuse** and demand
`--label-member`. The audit never picks a member because it looked plausible.

**Check 7 and the age width.** Age is stored as **Unicode decimal text**: `<U2` in 9,998 files and
`<U1` in two (`Training/data_04624.npz`, `Test/data_09450.npz`), both holding valid values. This is
a property of the release, not corruption. The tolerance is a narrow, printed policy, not an
exemption: unsigned integer widths may vary for any member, and **`age.npy` alone** may vary between
`<U1` and `<U2`. Every other member is strictly one dtype, a family change (`<U1` vs `|u1`, `<U2` vs
`<i2`) is always a failure, an unobserved age width (`<U4`) is a failure, and the exact widths seen
are printed in the report (`width-only variation: age.npy{U1,U2}`).

> The first real Windows audit (2026-12-19, against commit `497274a`) is what established this. The
> audit had assumed the age variation was unsigned integers and failed those two files with
> `dtype varies illegally for age.npy: ['U1', 'U2']`. The code was corrected; the dataset was not
> touched.

## 4. Reproduce (on the machine that holds the data)

```bat
set PYTHONUTF8=1
python tools\audit_dataset.py ^
  --dataset-root D:\data\FairVLMed\extracted ^
  --annotations  D:\data\FairVLMed\annotations\data_summary.csv ^
  --image-member slo_fundus.npy --image-shape 664x512 --image-dtype u1 --members 8 ^
  --json audit\s1_dataset_audit.json ^
  --resolution audit\split_escalation.md
```

Expected: eight `[PASS]` lines, `STATUS PASS`, exit 0. Any `[FAIL]` names the check and the offending
files; exit 2. Exit 3 means a path is wrong. `--limit N` audits a sample and says so, loudly —
a sampled run does not close S1.

## 5. What Arena verified (the instrument, not the data)

`make m1-verify` → **257 tests, 7 gates, 0 failures**. G-DATA grew from 28 to 96 tests and now
covers: NPY/NPZ header decoding without NumPy, the 64-element payload refusal, duplicate rows,
ghost rows, stray files, count drift, displaced files, unknown `use` tokens, an absent split column
(D28), width-only dtype tolerance, illegal dtype variation, member-count drift, image geometry
drift, label mismatch, unknown label tokens, ambiguous label members (and the explicit override),
the external-CSV workflow end to end, resolution supersession without duplication, CLI exit codes
0/2/3, and `--annotations` on both `preflight_dataset` and `fingerprint_archive`.

Every fixture is synthesised from `struct` and `zipfile`. **No real image, label or patient record
exists in this repository or in its test suite.**

### 5a. Defect found by the first real-dataset run

The first run against the actual CSV failed immediately:

```
audit could not run: ragged row (30 cells vs 11 columns): 'data_00001.npz,56.56,female,...
"ms. PERSON is a 5\''
```

The reader split on commas. The release's `data_summary.csv` carries a free-text clinical `note`
column — commas, apostrophes, doubled quotes and embedded newlines — so every row was shredded.
The fix is not a tolerance, it is a correct parser: `csv.reader` with `newline=""` and
`encoding="utf-8-sig"` (BOM + CRLF), in `audit.py`, `preflight_dataset.py` (header and record
count) and `fingerprint_archive.py` (external column read).

Two behaviours were deliberately kept and one tightened:

* **Kept:** a genuinely ragged row still fails — an unquoted comma in free text produces 12 cells
  against an 11-column header, and that is a defect in the file, not something to work around.
* **Kept:** duplicate-filename detection and every split/label check, unchanged.
* **Tightened:** error messages no longer echo row content. The file holds patient-facing clinical
  notes, and exception text lands in logs and CI output; the message now names the record number
  and the cell counts only. Header validation also rejects blank and duplicated column names.

## 5b. The hardening pass (2026-12-19)

After the first real run, fixes were being made one failure at a time — each real run found the
next avoidable assumption. That order was inverted: every S1 file was reviewed against a named list
of failure modes, each was given a disposition (fixed / supported / rejected / out of scope), and
the result was proved on a **10,000-record synthetic tree** before asking the operator for another
run.

The full register lives in [`S1_HARDENING.md`](S1_HARDENING.md). What it changed, in one line each:

* **NPY format v1, v2 and v3** are all read (v3 and any v2 header over 4 KiB were rejected outright;
  header length is now read, not guessed, and capped at 1 MiB).
* **Two new checks** (stray files, duplicate basenames) and three non-vacuous ones — an empty or
  mis-rooted tree can no longer report a clean result.
* The tree scan is **recursive**; a file nested inside `Training/` is a training file, not invisible.
* Structured, unicode and byte-string dtypes are **reported and refused**, never decoded as numbers.
* Duplicate members inside an archive and archives above 1,024 members are **refused** (the old
  reader silently truncated at 64, which mis-reported the member count).
* A corrupt file **fails its check instead of aborting the run**, and the CLI prints a message with
  no traceback.
* The preflight and in-archive CSV readers now use `csv` like the audit does — the same defect class
  the first real run exposed, still present in two tools nobody had pointed at a quoted row.

Measured on the synthetic 10k tree: **PASS in 5.5 s wall, 37 MB peak RSS**, byte-identical reports
across runs, tree hashes unchanged before and after, and single injected faults (flipped label,
stray file, truncated archive, one file rewritten as NPY v3) each caught — the v3 rewrite still
passes, as it should.

## 6. Escalation supersession (D28)

D28 requires that a missing authoritative split halts S1 and writes `audit/split_escalation.md`.
It never fired on this dataset — the split was resolvable — but the escalation must not simply
vanish, because a protocol that deletes its own failure records cannot be audited.

The tool writes the resolution **to that same path**, and if a prior escalation body is present it is
carried over verbatim under `## Historical record — prior escalation (preserved verbatim)`. Re-running
the tool replaces its own resolution rather than nesting it. `audit/` is git-ignored, so the document
stays on the machine that holds the data; this file is the versioned record of what it says.

## 7. What this does not prove

* **Licence compliance is a human act.** The audit proves the files are the published ones; it cannot
  prove you are using them within CC BY-NC-ND 4.0. Non-commercial research only; never clinical.
* **No ingest artefact exists.** Nothing writes `images/` or a `manifest.parquet`; the extracted tree
  is used in place. S1's *audit* is closed, its *canonical ingest* is not implemented.
* **S3 and S4 remain unstarted.** No embeddings exist, no model was loaded, no weights fetched.
* **No training, ever, so far.** Not one gradient step.
* The archive's own size and SHA-256 remain unrecorded here; the operator verified CRCs against the
  original ZIP, which is stronger for integrity but is not a published provenance value.
