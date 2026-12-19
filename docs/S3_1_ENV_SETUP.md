# S3.1 — Environment setup runbook (Windows)

**Who runs this:** the operator, on `D:\Projects\MMed-RAG`. I cannot: this session's sandbox is
Debian 12 / Python 3.11.2 with no GPU, no access to `D:`, no Windows, and no ability to install
CUDA wheels or detect an RTX 2050. Nothing in this document was executed here.

**What this document is:** the exact, stop-on-error sequence authorised in the S3.1 request, plus
what I could verify from the pinned source before you run it.

---

## 1. Pre-install finding — your dependency list is missing one hard requirement

`import open_clip` **will fail** on the authorised list. Evidence, all from the pinned tree
(`45ceed33`):

| Evidence | Result |
|---|---|
| `train/open_clip/src/open_clip/tokenizer.py:14` | `import ftfy` — module scope, unconditional |
| AST scan of all 40 modules in the package (module-scope imports only) | hard set = `torch, torchvision, numpy, ftfy, regex, tqdm` |
| Same scan, `try/except ImportError` blocks | `timm` and `transformers` are genuinely optional, not needed |
| `open_clip_torch` 2.24.0's own `requires_dist` (PyPI) | `torch>=1.9.0, torchvision, regex, **ftfy**, tqdm, huggingface-hub, sentencepiece, protobuf, timm` |
| Authors' `requirements.txt` | `ftfy==6.2.0` (their own pin) |

Without it your check "`import open_clip`" produces exactly:

```
ModuleNotFoundError: No module named 'ftfy'
```

**Decision required:** add `ftfy==6.2.0` (≈100 KB, pure Python, the authors' own pin) or accept that
`import open_clip` fails by design. The script below takes `-InstallFtfy` as an explicit switch so the
choice is logged rather than assumed. `sentencepiece` and `protobuf` from the package's metadata are
**not** needed: they serve tokenizers this model does not use, and the source imports them lazily.

Also confirmed, so you do not install them: `timm` is inside `try/except ImportError`
(`timm_model.py`), `transformers` likewise (`hf_model.py`), `huggingface_hub` and `safetensors` are
imported inside the `hf-hub:` code path rather than at module scope — but both **are** needed at
runtime for this checkpoint, and both are already on your list.

---

## 2. One repository consequence of putting the venv inside the project

`D:\Projects\MMed-RAG\.venv-s3` is **not** covered by `.gitignore` (it ignores `vendor/upstream/`,
`artifacts/`, `runs/`, `data/`, `audit/` — not venvs). A venv holds tens of thousands of files, so
`git status` will become noise and an accidental `git add -A` would try to commit it.

I did not modify `.gitignore` (no source modifications). The clean fix needs no tracked change:

```powershell
Add-Content -Path "D:\Projects\MMed-RAG\.git\info\exclude" -Value ".venv-s3/"
```

`.git/info/exclude` is local-only and never committed. If you would rather have the venv outside the
repo, use `D:\venvs\mmed-rag-s3` and skip that line — the rest of the script only depends on
`$VENV`.

---

## 3. The sequence

Run in PowerShell. Every step checks `$LASTEXITCODE` and **stops**; nothing here upgrades a version,
substitutes a wheel, or retries with a different package. `$ErrorActionPreference = 'Stop'` plus
explicit `exit` codes.

```powershell
$ErrorActionPreference = 'Stop'
$PROJECT   = "D:\Projects\MMed-RAG"
$VENV      = "$PROJECT\.venv-s3"
$OPENCLIP  = "$PROJECT\vendor\upstream\train\open_clip\src"
$InstallFtfy = $true          # set $false to run the authorised list exactly as given

Set-Location $PROJECT

# --- 0. preflight ---------------------------------------------------------
py -0p
if ($LASTEXITCODE -ne 0) { throw "py launcher unavailable" }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if (-not (Test-Path "$OPENCLIP\open_clip\__init__.py")) {
  throw "vendored OpenCLIP not found at $OPENCLIP — run 'make m1-vendor' first (upstream HEAD == pinned 45ceed33 as of today)"
}
$before = Get-PSDrive D

# --- 1. venv (Python 3.10) ------------------------------------------------
py -3.10 -m venv $VENV
if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
& "$VENV\Scripts\python.exe" -VV
& "$VENV\Scripts\python.exe" -m pip install --upgrade "pip<25"
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

# --- 2. CUDA wheels from the official index (exact pins, no fallback) ------
& "$VENV\Scripts\python.exe" -m pip install `
    "torch==2.1.2+cu118" "torchvision==0.16.2+cu118" `
    --index-url https://download.pytorch.org/whl/cu118
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: torch wheel install failed — send the full output"; exit 2 }

# --- 3. the rest, from PyPI ----------------------------------------------
$pkgs = @("numpy==1.26.3","Pillow==10.3.0","huggingface-hub==0.23.4","safetensors==0.4.2","regex","tqdm")
if ($InstallFtfy) { $pkgs += "ftfy==6.2.0" }
& "$VENV\Scripts\python.exe" -m pip install @pkgs
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: support package install failed — send the full output"; exit 3 }

# --- 4. consistency ------------------------------------------------------
& "$VENV\Scripts\python.exe" -m pip check
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: pip check reported conflicts"; exit 4 }

# --- 5. verification (no checkpoint, no dataset, no GPU compute) ---------
$env:PYTHONUTF8  = "1"
$env:PYTHONPATH  = $OPENCLIP
& "$VENV\Scripts\python.exe" - <<'PY'
import json, platform, shutil, sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

def v(name):
    try: return version(name)
    except PackageNotFoundError: return "ABSENT"

report = {"python": sys.version, "platform": platform.platform(), "executable": sys.executable}
for p in ["torch","torchvision","numpy","Pillow","huggingface-hub","safetensors","regex","tqdm","ftfy"]:
    report[p] = v(p)

import torch, torchvision, open_clip
report["imports"] = "torch, torchvision, open_clip OK"
report["open_clip_version"] = getattr(open_clip, "__version__", "?")
report["open_clip_path"] = open_clip.__file__
report["cuda_available"] = torch.cuda.is_available()
report["cuda_runtime"] = torch.version.cuda
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    report["gpu"] = {"name": p.name, "capability": f"{p.major}.{p.minor}",
                     "total_gib": round(p.total_memory / 2**30, 2)}
report["disk"] = {}
for drive in ("C:/", "D:/"):
    try:
        u = shutil.disk_usage(drive)
        report["disk"][drive] = {"total_gb": round(u.total/1e9,1), "free_gb": round(u.free/1e9,1)}
    except OSError:
        pass
venv = Path(sys.executable).parents[1]
report["venv_bytes"] = sum(f.stat().st_size for f in venv.rglob("*") if f.is_file())
report["venv_gb"] = round(report["venv_bytes"] / 1e9, 2)

out = Path("artifacts/model"); out.mkdir(parents=True, exist_ok=True)
(out / "s3_1_env.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
PY
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: verification failed — send the traceback"; exit 5 }

# --- 6. disk after ------------------------------------------------------
$after = Get-PSDrive D
"venv installed: {0:N2} GB" -f (($after.Used - $before.Used)/1GB)
"D: free now:   {0:N2} GB"  -f ($after.Free/1GB)
```

Notes on the script:

- `pip<25` is capped because pip 25 drops some legacy resolver behaviour; it does not affect any
  installed package version.
- The two-index split is deliberate: PyTorch's cu118 index does not host numpy/Pillow, and PyPI's
  default index does not host `+cu118` builds. Mixing them in one command is what usually produces
  "Could not find a version that satisfies torch==2.1.2+cu118".
- No `--upgrade` on any pinned package, no `|| pip install torch` fallback. A failure exits with a
  distinct code (2/3/4/5) so the failing step is unambiguous.

---

## 4. Expected results

| Check | Expected |
|---|---|
| `python -VV` | `Python 3.10.x` |
| torch | `2.1.2+cu118` |
| torchvision | `0.16.2+cu118` |
| numpy | `1.26.3` |
| `torch.cuda.is_available()` | `True` |
| `torch.version.cuda` | `11.8` |
| GPU | `NVIDIA GeForce RTX 2050`, capability `8.6`, `4.0` GiB |
| `open_clip.__version__` | `2.24.0` |
| `open_clip.__file__` | `D:\Projects\MMed-RAG\vendor\upstream\train\open_clip\src\open_clip\__init__.py` — **must not** be inside `.venv-s3\Lib\site-packages` (that would mean a pip open_clip is shadowing the vendor) |
| `pip check` | `No broken requirements found.` |
| venv size | ≈3.0–3.8 GB `[E]` (torch + bundled CUDA 11.8 DLLs dominate) |
| D: free afterwards | ≈129–130 GB |

If `open_clip_path` points into site-packages, stop: the vendored tree is not on `PYTHONPATH` and the
run is not the pinned code.

---

## 5. Failure modes and their exact signatures

| Symptom | Meaning | Action |
|---|---|---|
| `ModuleNotFoundError: No module named 'ftfy'` | the omission in §1 | re-run step 3 with `ftfy==6.2.0` |
| `ERROR: Could not find a version that satisfies the requirement torch==2.1.2+cu118` | wrong index, or a non-3.10 interpreter | check `--index-url`, check `python -VV` |
| `AssertionError: Torch not compiled with CUDA enabled` | a CPU wheel got installed | the cu118 index was not used; uninstall and redo step 2 — do not "fix" by upgrading |
| `ImportError: cannot import name 'TensorType' from 'torch'` | a much newer torch than 2.1.2 (`hf_model.py:9` imports it unconditionally) | confirms the pin; reinstall 2.1.2+cu118 |
| `pip check` reports numpy conflict | numpy 2.x arrived from somewhere | reinstall `numpy==1.26.3` |
| `open_clip.__version__` is `4.x` | pip `open_clip_torch` shadowed the vendored tree | uninstall it; set `PYTHONPATH` as in step 5 |
| `venv creation failed` | no Python 3.10 registered with the `py` launcher | install 3.10, do not retarget to another version |

---

## 6. What to send back

1. The full console output of steps 0–6 (or the exact failing block).
2. `artifacts\model\s3_1_env.json` — this is the record, and it is git-ignored.
3. `pip check` output.
4. The two disk lines.

With those, S3.1 is closed and S3.2 can be the first forward pass: **one synthetic `(1,3,224,224)`
tensor**, no dataset, asserting `(1,1024)`, `‖v‖ = 1 ± 1e-5`, finiteness and determinism — the G-MODEL
preconditions, before any checkpoint is fetched.

**Not claimed anywhere above:** that fine-tuning fits in 4 GB. Only environment setup and (later)
single-image inference are in scope; training memory is measured when training is attempted, not
before.
