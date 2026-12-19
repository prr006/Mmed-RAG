# Windows setup and migration

Everything here runs on **Windows with a bare Python interpreter** — no packages, no CUDA, no
virtualenv, no WSL. Verified on Windows with Python 3.10.0 (189/189 before the S1 audit) and on Debian with
3.11.2. `pyproject.toml` still declares `>=3.11`; see [Troubleshooting](#troubleshooting).

---

## 1. Get the code

```bat
git clone --branch arena/8160ba4f-mmed-rag ^
  https://github.com/prr006/Mmed-RAG.git D:\Projects\MMed-RAG
cd D:\Projects\MMed-RAG
```

(The `^` is cmd's line continuation; in PowerShell put it on one line or use a backtick.)
Check you are on the right commit:

```bat
git log -1 --format=%H
```

Offline alternative: extract `MMed-RAG-2026-12-19.zip` into `D:\Projects\` — it already contains a
top-level `MMed-RAG\` folder, so do not nest it inside one you created yourself. The archive also
carries `.migration\mmed-rag-history.bundle` (base commit `49caae6`) for restoring history:

```bat
git clone .migration\mmed-rag-history.bundle D:\Projects\MMed-RAG-base
```

## 2. Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10 or 3.11, 64-bit | python.org installer; tick *Add python.exe to PATH* |
| `git` (optional) | only for cloning/updating; the code itself needs nothing |
| Everything else | **nothing** — stdlib only (D29). Do **not** `pip install` for the current tree |

Verify the interpreter and that the environment is genuinely clean:

```bat
python -VV
python -c "import importlib.util as u; print([m for m in ('numpy','torch','faiss','pytest','pandas') if u.find_spec(m)])"
```

Expect `[]`. Anything listed means the machine differs from the certified environment — harmless
for the gates, but worth knowing before you blame the code.

## 3. UTF-8 — do this first

The tools print `—`, `·`, `→`, `Δ`, `γ`. On a legacy console code page (`cp437` is common in
`cmd.exe`) Python raises `UnicodeEncodeError` and the runner **exits 1 without printing a result**.
Reproduced during packaging:

```
PYTHONIOENCODING=cp437   → exit 1   UnicodeEncodeError: '\u2014'
PYTHONIOENCODING=cp1252  → exit 0   (em dash exists in cp1252, so this happens to work)
PYTHONUTF8=1             → exit 0   PASS — all gates, 0 failures
```

Set it per session:

```bat
set PYTHONUTF8=1
```
```powershell
$env:PYTHONUTF8="1"
```

Or permanently: *System Properties → Environment Variables → New →* `PYTHONUTF8` = `1`.
Windows Terminal and PowerShell 7 default to UTF-8 and usually work without it.

## 4. Verify

```bat
cd D:\Projects\MMed-RAG
set PYTHONUTF8=1
python tools\m1_verify.py
```

Expected final line:

```
GATE RESULT: PASS — 257 tests, 7 gates, 0 failures
```

Per-gate counts: G-DATA 96 · G-SPLIT 32 · G-TRAIN 27 · G-METRICS 12 · G-INDEX 34 · G-ADAPT 16 ·
G-FREEZE 40. A failure here means the tree is incomplete or was edited — compare against a fresh
clone before changing anything.

## 5. Make targets on Windows

`make` is not part of Windows. The `Makefile` uses POSIX shell syntax (`;`, `$$?`), so it only runs
under Git Bash / MSYS2 / WSL. Every target has a direct Python equivalent:

| Make target | Windows equivalent |
|---|---|
| `make m1-verify` | `python tools\m1_verify.py` |
| `make m1-verify-v` | `python tools\m1_verify.py -v` |
| `make m1-bench` | `python tools\benchmark_index.py --json artifacts\bench\index_7000x1024.json` |
| `make m1-preflight` | `python tools\preflight_dataset.py` |
| `make m1-fingerprint ZIP=dataset.zip` | `python tools\fingerprint_archive.py --zip D:\data\FairVLMed\dataset.zip --out artifacts\data\archive_fingerprint.json` |
| `make m1-env` | `python -VV` + the one-liner in §2 |
| `make m1-vendor` | Git Bash/WSL only — clones upstream, needs network |

## 5a. Audit the acquired dataset

Once the tree exists (§6), the S1 audit re-derives every claim about it from the files themselves —
nothing is taken on trust, and nothing is written into the dataset:

```bat
set PYTHONUTF8=1
python tools\audit_dataset.py ^
  --dataset-root D:\data\FairVLMed\extracted ^
  --annotations  D:\data\FairVLMed\annotations\data_summary.csv ^
  --image-member slo_fundus.npy --image-shape 664x512 --image-dtype u1 --members 8 ^
  --json audit\s1_dataset_audit.json ^
  --resolution audit\split_escalation.md
```

Expected: eight `[PASS]` checks and `STATUS PASS` (exit 0) — unique filenames, file set equal to the
CSV, no stray NPZ outside the split directories, no duplicate filenames across splits, 7,000 /
1,000 / 2,000, directory↔`use` agreement, NPZ structure with the tolerated U1/U2 age width, and
per-file glaucoma agreement. Exit 2 lists the failing checks by name; exit 3 is a bad path.

The audit is read-only and version-proof: it reads NPY header format versions 1, 2 and 3, never
decodes an image payload, and a single corrupt file fails its check instead of aborting the run.

Before spending an hour on the real tree you can prove the instrument on a synthetic tree of the
same shape (34 MB, no patient data, no download):

```bat
python tools\synthetic_dataset.py --dest D:\tmp\synthetic-fairvlmed --records 10000
python tools\audit_dataset.py --dataset-root D:\tmp\synthetic-fairvlmed\extracted ^
  --annotations D:\tmp\synthetic-fairvlmed\annotations\data_summary.csv ^
  --image-shape 664x512 --members 8 --expect-counts training=7000,validation=1000,test=2000
```

A PASS there proves the audit handles 10,000 files, multiline notes, BOM/CRLF and the U1/U2 age
variation. It says nothing about the real archive — only the run above does.

The `--resolution` document **supersedes** `audit\split_escalation.md` while preserving any earlier
escalation verbatim underneath a `Historical record` heading. `audit/` stays out of Git.

## 6. Where the data goes

**Not in this repository.** FairVLMed is CC BY-NC-ND 4.0 (non-commercial research only, never
clinical) and is not yet downloaded. Keep it beside the repo and pass the path explicitly:

```bat
mkdir D:\data\FairVLMed
python tools\preflight_dataset.py --zip D:\data\FairVLMed\dataset.zip
python tools\preflight_dataset.py --dataset-root D:\data\FairVLMed
```

Expected on a good archive: 10,000 NPZ, splits 7,000 / 1,000 / 2,000, join key `filename`,
`STATUS split-resolved`. Exit codes: `0` resolved / `2` halt (D28 escalation written) / `3` archive
absent. Detail: `docs\S1_DOWNLOAD_REPORT.md` and `docs\S1_PREFLIGHT_REPORT.md`.

Never `git add` anything under `D:\data\`; `.gitignore` blocks `artifacts/`, `data/`, `runs/`,
`*.npy` and `*.npz` for exactly this reason.

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Audit: `no stray NPZ outside the split directories` | files sit in the root or an `Extra/` folder instead of `Training`/`Validation`/`Test` | move them, or point `--dataset-root` at the folder that *contains* the three split dirs |
| Audit: `NPZ structure … unreadable file(s)` | one archive is truncated/corrupt | re-extract that file; it is named, and the rest of the tree is still audited |
| Audit: `NPY format version 3` error | build predates 2026-12-19 | this build reads v1/v2/v3; update the branch |
| Audit: `dtype varies illegally for age.npy: ['U1', 'U2']` | build predates 2026-12-19 (Unicode age) | update the branch — `<U1`/`<U2` is accepted for `age.npy` only; any other member still fails |
| Audit: `differ only by case` | CSV and disk disagree on capitalisation | fix the CSV or rename the files; the audit will not infer a case-insensitive match |
| `UnicodeEncodeError: 'charmap' codec can't encode character '\u2014'` | legacy console code page | `set PYTHONUTF8=1` (§3) |
| Runner exits 1 with no gate table | same as above — the error is swallowed by the shell | re-run with `PYTHONUTF8=1` and look at the traceback |
| `'python' is not recognized` | installer did not add PATH | use `py -3` / `py -3.10`, or reinstall with *Add to PATH* |
| `'make' is not recognized` | make is not on Windows | use the Python equivalents (§5) |
| `make` fails with `syntax error near unexpected token ';'` | running in cmd/PowerShell | use Git Bash/WSL, or bypass make |
| `SyntaxError` on `match`/`except*`/`tomllib` | Python too old | 3.10+ required; 3.11 recommended |
| `m1/config.py` changed unintentionally | — | that file is the protocol; `git diff m1/config.py` must be empty unless a decision was formally revised |
| Tests pass but a file is missing from git | unanchored `.gitignore` rule | `git check-ignore -v <path>`; `data/` is anchored to `/data/` for this reason |
| `git status` shows every file modified | CRLF conversion | `git config core.autocrlf false` |
| Long path errors during clone | Windows MAX_PATH | enable long paths (`git config --global core.longpaths true`) |
| Audit: `no unique 0/1 member ... specify --label-member` | several NPZ members are 0/1 flags | pass the real one, e.g. `--label-member glaucoma.npy`; the audit refuses to guess |
| Audit: `illegal dtype` / `member counts` / `image member varies` | a file is corrupt or foreign | re-extract that file; the message names it |
| Audit: `unknown values ['holdout']` in the CSV `use` column | unexpected split token | inspect `data_summary.csv`; tokens are `Training`/`Validation`/`Test` (case-insensitive) |
| Slow test run / AV interference | Defender scanning `__pycache__` | exclude the repo folder, or accept it — runtime is ~1 s |

## 8. What not to expect

* **No GPU work happens here.** S3/S4 (model loader, embedding pipeline) and S9/S10 (fine-tuning)
  are not implemented. Nothing in this tree needs CUDA, and nothing has ever been trained.
* **Full LLaVA-Med execution is not established on the RTX 2050's 4 GB.** The 7B backbone needs
  ≈4.7–5.7 GB even at NF4 (arithmetic, not measured) — see `README.md` §Hardware.
* **No sandbox timing is a Windows timing.** Numbers in `docs/` came from a 2 vCPU Linux sandbox
  and are labelled as such; they are not predictions for your i5-12450H / RTX 2050.
* The runner is a workflow safeguard, not a security boundary.
