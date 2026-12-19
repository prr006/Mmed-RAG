# S1 hardening pass — defect register and dispositions

Date: 2026-12-19 · Branch `arena/8160ba4f-mmed-rag` · Scope: `m1/data/audit.py`,
`m1/data/npz.py`, `tools/audit_dataset.py`, `tools/preflight_dataset.py`,
`tools/fingerprint_archive.py`, `tools/synthetic_dataset.py` (new), `m1/tests/test_s1_*.py`.

The first real-dataset run found defects one at a time — a missing `--annotations` flag, a CSV
ragged-row misparse, an unaligned NPY offset. Each was fixed, and each fix was followed by another
run that found the next one. That is a bad way to earn confidence: the instrument was being
debugged against the operator's time. This pass inverts the order. It reads the whole S1 path
against every failure mode we can name, decides a disposition for each, fixes what is real, and
proves the result on a 10,000-record synthetic tree before anyone touches the real archive again.

**Nothing here claims the real dataset is verified.** The real-data evidence in
[`S1_DATASET_RESOLUTION.md`](S1_DATASET_RESOLUTION.md) is operator-reported. The next real run is
still the only thing that can close S1.

---

## 1. What the audit now checks

Eight checks, all read-only, all reported in one pass:

| # | Check | Fails when |
|---|---|---|
| 1 | filenames unique | a filename repeats or is blank in the CSV |
| 2 | file set matches CSV | any file on disk is unannotated, or any annotated file is absent (case-only differences called out) |
| 3 | no stray NPZ outside the split directories | an `.npz` exists anywhere under the root but outside Training/Validation/Test |
| 4 | no duplicate filenames across splits | the same basename appears in two split directories |
| 5 | split counts | counts differ from the published 7,000 / 1,000 / 2,000 (or a `--expect-counts` value) |
| 6 | directory vs CSV use | a file sits in a different split than its `use` column says, a `use` token is unknown or maps to two splits, or nothing was cross-checked |
| 7 | NPZ structure | member set/count drift, image geometry or dtype drift, dtype variation outside the member-scoped width policy, duplicate members, unreadable archive |
| 8 | glaucoma label agreement | the NPZ label disagrees with the CSV, a label token is unknown, or a label member cannot be chosen uniquely |

Checks 3 and 4 are new. Four existing checks were made non-vacuous (6 requires having
cross-checked a file; 7 and 8 distinguish "nothing to inspect" from "clean").

---

## 2. Defect register — 19 areas, every hypothetical given a disposition

Legend: **FIXED** = confirmed defect, repaired and covered by a test ·
**SUPPORTED** = already handled, test added or existing ·
**REJECTED** = would weaken the audit or is not a defect ·
**OUT OF SCOPE** = real but belongs elsewhere, named so it is not mistaken for covered.

### CSV parsing

| Area | Disposition | Evidence |
|---|---|---|
| Quoted fields containing commas | **FIXED** (earlier commit `4d3cd22`) | `csv.reader`, `newline=""`; the note column is free text with commas and apostrophes |
| Embedded newlines in quoted notes | **FIXED** (earlier) | 103 multiline notes audited in the 10k fixture; `test_full_audit_passes_on_a_real_shaped_csv` |
| UTF-8 BOM | **FIXED** (earlier) | `encoding="utf-8-sig"`; fixture writes a BOM and CRLF |
| CRLF line endings | **FIXED** (earlier) | `newline=""` keeps `\r` inside fields, not in tokens; fixture uses CRLF |
| Doubled quotes inside notes | **SUPPORTED** | RFC 4180 doubling handled by `csv`; `test_note_text_never_appears_in_errors_or_reports` uses a quote-bearing note |
| Ragged rows (unescaped comma) | **FIXED** (earlier) | raises with the *record number* and no cell content: `test_ragged_row_error_never_echoes_the_note` |
| Duplicate or blank header names | **FIXED** (earlier) | `_validate_header` |
| Header row quoted (`"filename","note"`) | **FIXED** (this pass) | `tools/preflight_dataset.read_csv_header` and both in-archive CSV readers now parse with `csv`; previously they split on commas and would have mangled a quoted header |
| Non-UTF-8 annotation encoding | **REJECTED** | the release is documented UTF-8; `errors="replace"` keeps the audit running on a damaged byte and the join column is ASCII. Silently accepting latin-1 would hide genuine corruption |
| Positional column assumptions | **REJECTED** | columns are detected by name only (`detect_join_column`, `detect_split_column`, `LABEL_COLUMN_CANDIDATES`); a test asserts no identifier arithmetic |

### Filenames, splits, tree layout

| Area | Disposition | Evidence |
|---|---|---|
| Duplicate filenames in the CSV | **SUPPORTED** | check 1 |
| Duplicate basenames across split directories | **FIXED** (this pass) | check 4. Set comparisons had hidden it: two `data_00001.npz` collapse to one element, so checks 2 and 5 both passed while check 8 silently read one of them |
| Invalid / unknown `use` token | **SUPPORTED** | check 6 reports `unknown_values` rather than coercing |
| `use` token mapping to two splits | **SUPPORTED** | check 6 reports `inconsistent_values` |
| Case-insensitive split directory names (`training/`) | **SUPPORTED** | `match_split_directories` folds case |
| Case-only filename difference | **FIXED** (this pass) | still a failure — the join is verbatim — but now named as such (`case_only_count`) instead of appearing as two mystery lists. Deliberately not auto-matched: that would be inferring a mapping, which D28 forbids |
| Missing file / extra file | **SUPPORTED** | check 2, both directions |
| File in the wrong split | **SUPPORTED** | check 6 |
| **File outside every split directory** | **FIXED** (this pass) | check 3. Previously invisible: paths were built only inside canonical directories, so a file at the root or in `Extra/` was never counted as extra |
| **File nested inside a split directory** | **FIXED** (this pass) | `scan_tree_paths` now uses `rglob`, so `Training/nested/x.npz` counts as a training file instead of vanishing |
| **Empty / mis-rooted tree** | **FIXED** (this pass) | checks 6, 7 and 8 previously reported a vacuous PASS on an empty root; now each requires having inspected something |
| ZIP integrity (CRC) | **SUPPORTED** | `tools/fingerprint_archive.py` deep CRC pass; the audit deliberately does not duplicate it (10k CRC checks belong in one place) |
| Stray non-NPZ files (e.g. `__MACOSX/`) | **OUT OF SCOPE** | not data; check 3 is scoped to `.npz` so macOS metadata cannot produce a false failure |

### NPY / NPZ binary format

| Area | Disposition | Evidence |
|---|---|---|
| **NPY format v1, v2, v3** | **FIXED** (this pass) | v3 (and any v2 header over 4 KiB) was rejected outright by `if major >= 3: raise`. Now all three parse; v3 decodes as UTF-8, v1/v2 as latin-1. Covered by `test_format_version_2_header_parses`, `test_format_version_3_header_is_utf8`, and a 10k-scale run with one file rewritten to v3 |
| v2/v3 header longer than the fixed 4096-byte read | **FIXED** (this pass) | the declared length is now read first and exactly that many bytes fetched |
| **Absurd declared header length** | **FIXED** (this pass) | capped at 1 MiB (`MAX_HEADER_BYTES`); a 200 MB length is refused instead of allocated |
| Payload offset (64-byte alignment) | **FIXED** (earlier `08e3d4c`) | aligned offset with unaligned fallback; asserted by `test_npy_headers_and_small_values_are_decoded` |
| Structured (record) dtypes | **FIXED** (this pass) | reported as `kind="structured"`, never decoded as a number; `kind_width` returns 0 for non-numeric kinds instead of raising |
| Unicode (`<U5`) and byte-string (`S5`) members | **FIXED** (this pass) | reported structurally, refused for value reads with a named reason — never coerced to a label |
| **Unicode `<U1`/`<U2` age width variation** | **FIXED** (after the real run, §4a) | `kind_family` + member-scoped `WIDTH_VARIABLE_MEMBERS`: `age.npy` only, widths {1,2}; six regression tests (§4b) |
| float16 / float64 members | **FIXED** (this pass) | `f2` added to the struct code map; a float-encoded 0.0/1.0 label is accepted as a candidate (`test_a_float_encoded_label_is_accepted_as_a_candidate`) |
| Scalar members (shape `()`) | **FIXED** (this pass) | `size == 1`, decodable (`test_float16_float64_and_scalars_decode`) |
| Fortran order | **SUPPORTED** | parsed and reported; irrelevant for the 1-element members an audit reads |
| Endianness | **SUPPORTED** | `|`/`<`/`=`/`>` honoured when unpacking; `u1` has no order to get wrong |
| **Duplicate members inside one archive** | **FIXED** (this pass) | `NpzFile.duplicates`, surfaced as check 7 failure. ZIP permits it; reading it is ambiguous |
| Member count above the reader's cap | **FIXED** (this pass) | previously silently truncated at 64 (mis-reporting a 70-member file); now refuses above 1024 with a named error |
| Missing expected member | **SUPPORTED** | exact member-set comparison (check 7) |
| Unexpected extra member | **SUPPORTED** | same comparison |
| Ambiguous 0/1 members (two candidates) | **SUPPORTED** | refuses and demands `--label-member`; `test_ambiguous_label_member_is_refused_not_guessed` |
| Member name is not `glaucoma.npy` | **SUPPORTED** | unique 0/1 candidate, else unique name match, else refuse — never guessed |
| Non-ZIP file named `.npz` / empty file | **FIXED** (this pass) | clean `NpzError`, no traceback; `test_non_zip_and_empty_files_are_named` |
| Corrupt file mid-tree aborts the run | **FIXED** (this pass) | per-file errors are collected; a corrupt first file no longer aborts; CLI exits 2 with a message and no traceback (`test_cli_reports_a_corrupt_archive_without_a_traceback`) |

### Values, labels, resources, determinism

| Area | Disposition | Evidence |
|---|---|---|
| Label encoding normalisation | **SUPPORTED** | `yes/no/y/n/true/false/1/0`, case-folded, stripped; `unknown` is a failure, not a coercion |
| Label member being a large image array | **SUPPORTED** | candidates are limited to ≤ 64 elements; the image member is additionally excluded by name |
| Resource exhaustion (huge arrays, huge headers, huge member counts) | **FIXED** | `SMALL_ARRAY`, `MAX_HEADER_BYTES`, `MAX_MEMBERS`, `--limit`; payloads above the cap are refused with the reason |
| Memory at 10,000 files | **verified** | streaming manifests; peak RSS 37 MB on the 10k fixture (see §4) |
| Deterministic report | **SUPPORTED**, now asserted | sorted splits then names; `test_reports_are_deterministic_and_serialisable` and a byte-identical JSON comparison on the 10k tree |
| JSON report completeness | **SUPPORTED** | `as_dict()` serialises cleanly on pass *and* failure paths |
| Resolution document idempotence + escalation preservation | **FIXED** (earlier `f36d2c2`) | history section is re-extracted from the prior file, never dropped |
| Audit modifying the dataset | **REJECTED as impossible by construction**, now asserted | audit opens files read-only; a SHA-256 of the whole 10k tree is identical before and after a run (§4) |

---

## 3. Confirmed bugs fixed in this pass

1. **NPY v3 (and large v2) headers were rejected.** `parse_npy_header` raised on `major >= 3`;
   the header length was read from a fixed 4096-byte slice, truncating any longer header. Rewritten
   against the three on-disk versions, with a 1 MiB sanity cap.
2. **Layout blind spot: files outside the split directories were invisible.** Checks 2 and 5
   built their path list from canonical split directories only, so a file at the root, in
   `Extra/`, or in a nested folder inside `Training/` could never be counted as present. Added
   check 3, made the scan recursive.
3. **Duplicate basenames across splits were silently collapsed.** Added check 4.
4. **Vacuous passes on an empty tree.** Check 6 passed with zero files cross-checked; checks 7 and
   8 gave misleading messages. A wrong `--dataset-root` therefore looked like a clean dataset.
5. **Structured / unicode / byte-string dtypes could abort the structure check** via `kind_width`,
   and were reported as nonsense type strings. Now typed explicitly and refused for value reads.
6. **A 65th member was silently dropped** by `read_npz(max_members=64)`, producing a false member
   count; duplicate members were not detected at all.
7. **`read_small_array` leaked `BadZipFile`/`KeyError`** instead of `NpzError`, so a corrupt file
   could escape the per-file error collection and abort the audit.
8. **Preflight and in-archive CSV header readers split on commas** — the same defect class that
   broke the first real run, still present in two tools that nobody had pointed at a quoted row.
9. **A corrupt archive reached the CLI as a traceback.** Now a message and exit code 2.
10. **Quadratic set rebuild in the new cross-check counter.** The non-vacuous check 6 rebuilt the
    annotated-name set once per file — 10,000 times on the 10k tree. Found by re-reading the code
    after the tests passed, not by a test; hoisting it cut the full audit from 14.4 s to 5.5 s.

---

## 4. Proof: 10,000-record synthetic tree

Current suite: **257 tests, 7 gates, 0 failures** (`make m1-verify`), G-DATA 96.

`tools/synthetic_dataset.py` builds a tree with the structural characteristics the operator
verified on the release — 7,000/1,000/2,000, eight members, `(664, 512)` `|u1` image, age as
`<U2` in 9,998 records and `<U1` in two (Unicode decimal text), a 0/1 `glaucoma.npy` agreeing with a
`yes`/`no` column,
and an 11-column CSV with free-text notes containing commas, quotes, embedded newlines and
non-ASCII text, UTF-8 with BOM and CRLF. Image *pixels* are present for a 50-file sample and empty
for the rest, so the fixture is 34 MB rather than 3.4 GB; the audit reads headers and small
arrays only, never the image payload.

**This is synthetic.** It proves the instrument scales and is deterministic. It says nothing
about the real archive.

```
$ python3 tools/synthetic_dataset.py --dest /tmp/synth10k --records 10000
synthetic fixture: 10000 records in 2.9s
  tree        /tmp/synth10k/extracted  (33.7 MB)
  annotations /tmp/synth10k/annotations/data_summary.csv  (1247269 bytes)
  splits      {'Training': 7000, 'Validation': 1000, 'Test': 2000}
  notes       103 with embedded newlines; 2 narrow <U1 age records

$ python3 tools/audit_dataset.py --dataset-root /tmp/synth10k/extracted \
    --annotations /tmp/synth10k/annotations/data_summary.csv \
    --image-shape 664x512 --members 8 \
    --expect-counts training=7000,validation=1000,test=2000
  [PASS] filenames unique
         10000 rows, 10000 distinct names
  [PASS] file set matches CSV
         10000 files on disk, 10000 annotated, 0 missing, 0 extra
  [PASS] no stray NPZ outside the split directories
         0 stray files
  [PASS] no duplicate filenames across splits
         10000 distinct basenames, 0 repeated
  [PASS] split counts
         test:2000, training:7000, validation:1000 (as expected)
  [PASS] directory vs CSV use
         use values Test->test, Training->training, Validation->validation; 10000 files cross-checked, 0 displaced
  [PASS] NPZ structure
         10000 files, 8 members, image 664/512:u1; width-only variation: age.npy{U1,U2}
  [PASS] glaucoma label agreement
         member 'glaucoma.npy': 10000 files compared, 0 mismatch(es); CSV positives 5000, negatives 5000

  STATUS          PASS

exit 0 — 5.5 s wall, 37 MB peak RSS (2 vCPU, page cache warm)
```

Adversarial runs on the same 10k tree (each injected fault applied in place, then restored):

| Injected fault | Result |
|---|---|
| one file's NPZ label flipped to disagree with the CSV | check 8 fails: `1 mismatch(es)`, exit 2 — the specific file named |
| one file rewritten with NPY **format v3** headers | **PASS** — v3 is read, exit 0 |
| one `.npz` copied to the tree root | check 3 fails (`1 NPZ outside ...`), exit 2 |
| one `.npz` truncated to garbage | checks 7 and 8 fail (`1 unreadable file(s)`, `1 unreadable`), the other 9,999 files still audited, exit 2 |
| whole tree hashed before and after a full run | identical (`sha256` of the sorted per-file hashes) — the audit is read-only |
| two consecutive full runs, JSON compared | byte-identical reports |

---

## 4a. Correction from the real Windows audit (this supersedes one assumption above)

The rehearsal proved what I *believed* the data looked like. The real audit then proved what it
actually is — which is the whole reason a rehearsal is not a verification.

The first full run against all 10,000 files (Windows, commit `497274a`) passed seven checks and
failed check 7 with:

```
dtype varies illegally for age.npy: ['U1', 'U2']
```

**The audit was wrong, not the data.** I had recorded the age variation as *unsigned integers*
(`|u1`/`<u2`). It is **Unicode decimal text**: `<U2` in 9,998 arrays, `<U1` in two
(`Training/data_04624.npz`, `Test/data_09450.npz`), both valid. Three separate defects hid behind
one message:

1. `WIDTH_VARIABLE_KINDS` listed only lowercase unsigned kinds, so `U1`/`U2` could never qualify.
2. `kind_width()` returned 0 for anything non-numeric, so even listing the kinds would not have
   produced a comparable width — and `0` compares equal to itself, which would have made two
   *different* widths look identical had it been used naively.
3. The rule itself was member-blind: it asked "is this kind allowed?" when the honest question is
   "is this kind allowed *for this member*, at *these* widths?".

The fix keeps the narrowness the first audit was missing:

* `kind_family()` separates representation from width. `<U2` (text) and `<u2` (16-bit integer) are
  different families; mixing them is never a "width variation".
* `kind_width()` now returns real widths for Unicode (`U2` → 2 characters) and byte strings, and
  returns `0` for "not comparable", which the policy treats as a refusal rather than a value.
* `WIDTH_VARIABLE_MEMBERS` pins the exception to **`age.npy`**, family `unicode`, widths
  **{1, 2}** — only the widths actually observed. `<U4>` fails and needs justification.
* Unsigned-integer width variation keeps working for every member, exactly as before.
* The old global `WIDTH_VARIABLE_KINDS` check is now one branch of the policy, not the whole of it.

Six regression tests cover it (§4b). The dataset, the annotations and the escalation record were
not touched — the audit is read-only, and the failing run proved it.

## 4b. Tests added for the correction

| Test | Proves |
|---|---|
| `test_unicode_width_variation_is_accepted_for_age_only` | `<U1`/`<U2` age passes, is reported as `{"age.npy": ["U1", "U2"]}`, status PASS |
| `test_unicode_width_variation_in_another_member_is_refused` | the same variation in `race.npy` still fails |
| `test_an_unobserved_unicode_width_for_age_is_refused` | `<U4` age is rejected — the rule is not family-wide |
| `test_mixing_unicode_and_integer_age_is_not_width_variation` | `<U1` vs `|u1` is a family change and fails, with the families named |
| `test_unsigned_width_variation_still_works_anywhere` | the pre-existing unsigned rule is unchanged |
| `test_cli_end_to_end_with_the_release_age_representation` | the full CLI on an 8-member tree with `<U2`/`<U1` age: exit 0, eight `[PASS]` lines, widths printed |
| `test_the_width_policy_decision_table` | the policy itself, without a filesystem: nine cases including equal-width different-family (`u2`/`i2`) |

The 10k rehearsal now writes Unicode age exactly as the release does, and reports
`width-only variation: age.npy{U1,U2}` with `STATUS PASS` — 5.6 s, 37 MB, byte-identical across
runs, tree hashes unchanged.

## 5. What is still not covered

1. **The real archive has been audited once, and that run failed.** Seven of eight checks passed;
   check 7 failed on the Unicode age assumption (§4a). That is the expected shape of a first real
   run, and it is why the correction exists. It has **not** yet been re-run, so S1 is still not
   complete — one more Windows run, all eight checks, is the only thing that closes it.
2. **No CRC verification inside the audit.** It lives in `tools/fingerprint_archive.py`, which the
   operator already ran across all 10,000 members. Re-running CRC on every audit would double the
   wall time for a property that does not change once the archive is verified.
3. **ZIP64 / >4 GiB members** are handled by `zipfile` but never exercised by a fixture that size.
4. **The `--limit` sampling mode is weaker by design**: on a full tree it fails the membership
   check, because a sample is not the dataset. It exists for the small fixture only.
5. **Case-only filename differences are a failure, not an auto-match.** If the real release
   disagrees with its own CSV only by case, the fix belongs in the CSV or the tree, not in the
   audit.
6. **Windows/Python 3.10 has not run this suite.** The Debian 3.11 result is 257/257; the operator's
   machine last reported 189/189 before these 68 tests existed, and the real audit itself ran on
   Windows with the audit tool (not the test suite).

Next action is the real-data audit on Windows again, once, with this code — and if all eight checks
pass, S1 is complete. Not before.
