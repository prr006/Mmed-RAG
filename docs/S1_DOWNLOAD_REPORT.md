# S1 download report — blocked at the sandbox boundary

**Date:** 2026-12-19 · **Approval:** download `dataset.zip`, no extraction, no installs
**Outcome:** **the archive was not downloaded.** The sandbox cannot reach `huggingface.co`.
**Final archive size / SHA-256 / CRC / split / mapping:** *not obtained — see §2.*
**Gate:** `make m1-verify` → PASS — **189 tests, 7 gates, 0 failures**.

I did not substitute a mirror, a proxy, a re-upload or a partial file. Nothing was
downloaded, extracted, installed or modified within the archive.

---

## 1. What the approval covered

Download only; no extraction, no installs, no archive modification; then record size and
SHA-256, verify ZIP/CRC-32 integrity, run the read-only preflight, report uncompressed size
and per-split counts, verify the three split directories resolve, verify the annotation-to-NPZ
filename mapping, and halt under D28 if either is ambiguous.

Conditions 4–10 all presuppose the archive. Conditions 2, 3 (partly) and 10 are implemented
and gated; conditions 1, 4, 5, 6, 7, 8, 9 **could not be exercised, because step 0 failed**.

## 2. Why the download failed — evidence

| Probe | Result |
|---|---|
| `curl https://huggingface.co/` | `http=000 ip=99.86.101.36` |
| `curl -L .../resolve/main/dataset.zip` | `curl: (35) OpenSSL SSL_connect: SSL_ERROR_SYSCALL in connection to huggingface.co:443` |
| `curl https://hf.co/` | `http=000 ip=44.212.132.255` |
| `curl https://cdn-lfs.huggingface.co/` | `http=000` (no route) |
| Python `urllib` | `URLError: TLS/SSL connection has been closed (EOF)` |
| Proxy variables | none set |
| Control: `github.com`, `api.github.com` | `200` — so egress is *host*-filtered, not down |
| Official mirror on GitHub | **none**: `GET /repos/.../FairCLIP/releases` → `[]` |

DNS resolves and the TCP connect completes, then the TLS handshake is torn down at the egress
layer: `huggingface.co` is not on this sandbox's allowlist. This is the same failure recorded
during the preflight, now reproduced against the exact `resolve/main` URL.

`bytes downloaded = 0`; no partial file was created; `/tmp` was cleaned.

**Consequence:** the archive must be fetched from the user's machine (or the sandbox allowlist
must be extended to `huggingface.co`). The 2.67 GB figure therefore stays **unverified** — it
is a prior, and the first thing the fingerprint will settle.

## 3. What I built, so the approved scope runs in one command

`tools/fingerprint_archive.py` (new, 378 lines) + `make m1-fingerprint ZIP=...`, executed
**after** the user's download:

| Condition | How it is satisfied | Test |
|---|---|---|
| 4. Size + SHA-256 | `size_bytes`; SHA-256 streamed in 1 MiB blocks (no full-file load) | `test_sha256_streams_the_whole_file` |
| 5. ZIP + CRC-32 | `zipfile.testzip()` over every member; damaged members reported, never raised | `test_fingerprint_detects_crc_corruption` |
| 6. Read-only preflight | `analyze_zip` on the same handle: entries, compression, dirs, counts | `test_fingerprint_confirms_a_complete_archive` |
| 7. Uncompressed size + per-split counts | exact byte totals from the central directory; NPZ counts per split | idem |
| 8. Training/Validation/Test resolve | `resolve_split` on directory membership (nested-aware), requiring all three | preflight tests |
| 9. Annotation→NPZ mapping | published `filename` column vs archive basenames, **set equality**; per-split **coverage** | `test_a_member_without_a_row_is_a_hard_mismatch` |
| 10. Ambiguity ⇒ D28 | exit 2 + `audit/split_escalation.md`; stem-relative correspondence is *reported*, never normalised | `test_stem_relative_mapping_is_ambiguous_not_normalised` |

**One interpretation to flag:** condition 9 cannot be checked without reading
`gpt-4_summarized_notes.csv` and `data_summary.csv`. Both are decoded **in memory only** and
never written to disk; the only file the tool creates is its JSON report. If you consider
in-memory decoding to be "extraction", tell me and I will gate it behind a flag — but then
condition 9 is unanswerable.

Mapping can resolve three ways, and only one of them proceeds:

* `verified` — published set **equals** member set, every split fully annotated.
* `ambiguous-stem-relative` — perfect agreement only after ignoring `.npz`. Upstream compares
  verbatim, so this is **not** the published mapping; it halts for your ruling. It is never
  auto-repaired.
* `mismatch` / `incomplete-coverage` — halt.

## 4. Runbook on your machine (three commands)

```bash
# 1. Fetch (browser or CLI; ~2.67 GB expected, HF may need a token if gated)
mkdir -p ~/data/FairVLMed
curl -L -C - -o ~/data/FairVLMed/dataset.zip \
  "https://huggingface.co/datasets/harvardairobotics/FairVLMed/resolve/main/dataset.zip"

# 2. Fingerprint — read-only: no extraction, no installs, archive untouched
cd Mmed-RAG && make m1-fingerprint ZIP=~/data/FairVLMed/dataset.zip

# 3. (optional) machine-readable copy for me to read back
cat artifacts/data/archive_fingerprint.json
```

Expected on success — all of these must hold:

```
size            2.6-2.8 GB          sha256  <recorded, no published value to compare>
crc32 entries   all OK
npz per split   {'training': 7000, 'validation': 1000, 'test': 2000}
SPLIT           directories (Test, Training, Validation) [...]
MAPPING         verified via gpt-4_summarized_notes.csv::'filename'
  exact matches 10000 of 10000 published vs 10000 members
  npz no row    0   rows no npz 0
STATUS          split-resolved
```

Exit codes: `0` verified · `2` halt (integrity / split / mapping — escalation written) · `3`
archive missing. A non-zero exit means **stop**; S1 does not proceed to extraction.

## 5. Defects found and fixed while building this

Three real bugs, each caught by a test that would otherwise have passed silently:

1. **Category error in per-split mapping.** I first compared the *global* CSV filename set
   against each split's members — which can never be equal, so every healthy archive would
   have been reported as a mapping mismatch. Per-split is now a **coverage** relation
   (every member annotated), since the notes CSV carries no split column.
2. **Unreachable ambiguity branch.** `stem_exact == len(published)` compared a `set` to an
   `int` — always false. The stem-relative case was mislabelled a hard mismatch, i.e. the
   tool would have cried wolf instead of asking the question. Fixed to `len(stem_exact)`.
3. **Crash on a damaged member.** A corrupt CSV raised `BadZipFile` out of `archive.read()`
   and produced a traceback instead of an integrity verdict. Damaged members are now
   reported as `halted-integrity` with the offending entry named.

Also fixed: the preflight counted a missing-row archive as 12 CRC entries when the fixture has
11 (9 NPZ + 2 CSV) — a test-expectation error, corrected rather than the assertion loosened.

## 6. Still open

| # | Item | Resolved by |
|---|---|---|
| O1 | Archive size (2.67 GB prior) | `size` in the fingerprint |
| O2 | No authoritative checksum published | trust-on-first-use SHA-256 recorded in `PROVENANCE.md` |
| O3 | Real CSV headers unverified | fingerprint §9, header-driven |
| O4 | Extraction footprint | `uncompressed` figure from the central directory |
| O5 | HF page may be gated | your account, your machine |
| O6 | Runner is a workflow safeguard, not a security boundary | unchanged |

## What I need from you

1. Run commands 1–2 above **on your machine** and paste the fingerprint output (or the JSON);
   **or** have `huggingface.co` added to this sandbox's egress allowlist, and I will run the
   whole approved scope here.

Either way, **extraction remains unauthorised** and will wait for your explicit approval,
with the measured uncompressed size in hand.
