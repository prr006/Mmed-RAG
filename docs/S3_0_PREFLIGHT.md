# S3.0 — Environment and checkpoint preflight

**Scope:** read-only. No package installed, no checkpoint downloaded, no dataset accessed, no GPU
workload started, no source modified, nothing committed. Written after the S3 architecture
assessment (`S3_VISION_ENCODER_ASSESSMENT.md`), whose primary choice — upstream OpenCLIP RN50 /
CC12M — is treated as provisionally accepted here.

**Label key:** `[V]` verified from a source in this session · `[P]` published/known figure ·
`[E]` derived estimate · `[U]` unresolved, must be resolved on the target machine.

**The hard limitation of this document:** the sandbox is **not** the target. It is Debian 12 /
Python 3.11.2 with no GPU and no PyTorch; `huggingface.co`, `download.pytorch.org` and `arxiv.org`
are unreachable from it. Everything about the operator's Windows machine below is either a
procedure for them to run or an estimate. **No number in §5 or §7 is measured.**

---

## 1. Environment inspection

### 1.1 What the sandbox is (measured here)

| Item | Value |
|---|---|
| Interpreter | Python **3.11.2** (Debian 12, GCC 12.2.0) |
| pip | 23.0.1 (distro), no `pip.conf`, `PIP_INDEX_URL` and `PIP_EXTRA_INDEX_URL` both unset |
| numpy / pillow | **absent** (the S0–S9 stdlib-only suite does not need them) |
| torch / torchvision / open_clip / safetensors / huggingface_hub / transformers / timm / faiss | **absent** `[V]` |

This tells us two things and nothing else: the existing gate suite genuinely has no third-party
dependency, and the sandbox can neither validate nor invalidate a Windows CUDA install.

### 1.2 What the operator must run first (target machine, read-only)

```powershell
cd D:\path\to\Mmed-RAG
py -0p                                # every installed interpreter + path
python -VV
python -m pip --version
python -m pip config list             # any corporate proxy/index must show here
echo $env:PIP_INDEX_URL ; echo $env:PIP_EXTRA_INDEX_URL
python -c "import sys,platform;print(sys.version);print(platform.machine());print(sys.executable)"
nvidia-smi                            # driver version, CUDA runtime, 4096 MiB, sm_86
python -c "import torch" 2>&1 | Select-Object -First 1   # expect ModuleNotFoundError
```

Record the `nvidia-smi` **driver version**: a cu118 wheel (the authors' stack) needs a driver new
enough for CUDA 11.8 (≥ 522.xx); a cu121/124 wheel needs ≥ 527/551. Any current Windows 11 driver
satisfies both, but this is the one fact that decides which wheel index to use.

---

## 2. Dependency recommendation

### 2.1 The authors' own stack `[V]`

Upstream `requirements.txt` at `45ceed33` pins, verbatim:

```
torch==2.1.2+cu118   torchvision==0.16.2+cu118   torchaudio==2.1.2+cu118
numpy==1.26.3   pillow==10.3.0   transformers==4.33.0
huggingface-hub==0.23.4   safetensors==0.4.2   tokenizers==0.13.3   timm==1.0.12
# Editable install with no version control (open_clip_torch==2.29.0)
```

Note the last line: their *environment* carried `open_clip_torch==2.29.0`, but the **vendored source
in the repo reports `__version__ = '2.24.0'`** `[V]`. Only 2.24.0 is in the pinned tree, so 2.24.0 is
what a faithful reproduction must run. Do not `pip install open_clip_torch`.

### 2.2 Availability for Python 3.10 / Windows `[V]` (PyPI metadata, no downloads)

| Package | cp310 `win_amd64` wheels available | Latest overall |
|---|---|---|
| `torch` | 2.1.2 → **2.14.1** (2.16.0 requires ≥3.11) | 2.16.0 |
| `torchvision` | 0.16.2 → **0.29.1** | 0.29.2 |
| `open_clip_torch` | not used — vendored 2.24.0 | 4.3.0 |

PyPI's Windows wheels are **CPU-only**; the CUDA builds come from `download.pytorch.org`, which this
sandbox cannot reach `[U]` (assumed available on the operator's machine — it is the standard index).

### 2.3 Recommendation

**Option A — fidelity (recommended):** exactly the authors' stack.

```
torch==2.1.2+cu118
torchvision==0.16.2+cu118
numpy==1.26.3
pillow==10.3.0
huggingface-hub==0.23.4
safetensors==0.4.2
regex
tqdm
```

Reasons: it is the version the release was developed and run against; `sm_86` (RTX 2050) is fully
supported by cu118; and it sidesteps the `torch.load` change described below. `numpy==1.26.3` is
pinned deliberately — numpy 2.x breaks torch < 2.2 by ABI, and a later `pip install numpy` would
silently upgrade it.

**Option B — modern fallback:** `torch==2.5.1+cu121`, `torchvision==0.20.1`, `numpy==1.26.4`, rest as
above. 2.5.1 is the last release before the `weights_only` default flipped, so the same argument
applies with newer kernels.

**Why not the newest torch:** `factory.py:128` loads checkpoints with
`torch.load(checkpoint_path, map_location=...)` and no `weights_only` argument `[V]`. From torch 2.6
the default became `weights_only=True`; a `.bin` that contains anything other than plain tensors then
raises. We cannot inspect the checkpoint (§3), so either pin ≤2.5.1 or accept a possible patch —
and patching vendored code is exactly what we do not do. If Option B is ever needed on a newer torch,
the mitigation is a one-line `torch.serialization.add_safe_globals(...)` shim in **our** loader, not
an edit to `vendor/`.

**Do not install:** `transformers` (only needed for HF *text* encoders; the RN50 text tower is built
from `open_clip_config.json`), `timm`, `triton`, `deepspeed`, `flash-attn`, `bitsandbytes`, `faiss`,
`torchaudio`. None is on the retriever path.

### 2.4 How open_clip is loaded (no install)

`vendor/upstream/train/open_clip/src` on `PYTHONPATH`. The `hf-hub:` branch of `factory.py` downloads
`open_clip_config.json` first (line 77) and then the weights `[V]`; `huggingface_hub` is therefore
required, and `safetensors` is required if the repo ships `.safetensors` rather than `.bin` `[U]`.

---

## 3. Checkpoint: provenance, identity, verification

### 3.1 What it is

| Field | Value |
|---|---|
| Model id | `thaottn/OpenCLIP-resnet50-CC12M` |
| Referenced by upstream as | `--model hf-hub:thaottn/OpenCLIP-resnet50-CC12M` (`finetune_clip.sh`, `retrieve_clip_VQA.sh`) `[V]` |
| Architecture | OpenCLIP RN50 — `embed_dim 1024`, ResNet-50 `[3,4,6,3]`, width 64, attnpool, 224 px `[V]` |
| Training data (per name) | CC12M (Conceptual Captions 12M), a *general* image–text corpus — **not** medical `[P]` |
| Publisher | HF user `thaottn`; a **third-party community checkpoint**, not an OpenAI or Microsoft release `[V]` |
| Licence | **unresolved here** `[U]` — HuggingFace is unreachable from this sandbox |
| SHA-256 published by upstream | none in the repo `[V]`; HF exposes LFS digests (§3.3) |
| File names | `open_clip_config.json` + weights (`open_clip_pytorch_model.bin` or `.safetensors`) `[U]` until listed |
| Expected total size | whole CLIP ≈102 M params → **≈410 MB FP32 / ≈205 MB FP16** `[E]`; a file ≫600 MB implies extra state, treat as a red flag |

Provenance risk is real and must be recorded: this is not "the CLIP checkpoint", it is one
community-trained RN50 on a general corpus. Its licence and exact contents are part of what S3 must
pin, not assume.

### 3.2 Accessibility check **without downloading** (run on Windows)

```powershell
# 1. repo exists and is public? 200 = public, 401/403 = gated or private
curl.exe -sS -o NUL -w "%{http_code}`n" https://huggingface.co/api/models/thaottn/OpenCLIP-resnet50-CC12M

# 2. metadata only: file list, sizes, licence, LFS sha256 — no weights transferred
curl.exe -sS "https://huggingface.co/api/models/thaottn/OpenCLIP-resnet50-CC12M?blobs=true" -o D:\tmp\cc12m_meta.json
python -c "import json;d=json.load(open(r'D:\tmp\cc12m_meta.json'));print('license:',d.get('cardData',{}).get('license'));[print(s['rfilename'], s.get('size'), (s.get('lfs') or {}).get('sha256')) for s in d.get('siblings',[])]"

# 3. is the weight blob reachable, without pulling the body? expect 302 + x-linked-size + etag
curl.exe -sSI https://huggingface.co/models/thaottn/OpenCLIP-resnet50-CC12M/resolve/main/open_clip_pytorch_model.bin
```

`-I` / `-w %{http_code}` request headers only; no weight bytes are downloaded. If the weights file is
`.safetensors`, substitute the name from step 2.

### 3.3 Verification procedure (recorded, not trusted)

1. **Before download:** capture from step 2 the file list, each `size`, each `lfs.sha256`, and the
   licence string. Write them into `artifacts/model/checkpoint_manifest.json` (git-ignored).
2. **Download** (later stage): `huggingface-cli download thaottn/OpenCLIP-resnet50-CC12M --local-dir D:\models\cc12m-rn50`
3. **Hash:** `Get-FileHash D:\models\cc12m-rn50\open_clip_pytorch_model.bin -Algorithm SHA256`
4. **Compare** against the `lfs.sha256` from step 1. Mismatch → stop, do not train, re-download.
5. **Structural check** in the first inference run (§7): parameter count ≈ 102 M total, image tower
   output `(N, 1024)`, `logit_scale` finite and recorded — G-MODEL's requirements, which also detect
   a wrong or truncated checkpoint.
6. **Record** model id, sha256, size, licence, `open_clip_config.json` contents and the resolved
   preprocessing mean/std in the same manifest. If the checkpoint is ever re-fetched, the hash must
   match or the manifest is invalidated.

---

## 4. Is the existing RAM sufficient? (estimates)

Free RAM is **3.89 GB** of 16 GB. Available RAM on Windows includes standby/cache that is reclaimed
under pressure, so 3.89 GB is a workable figure, not a hard ceiling — but it is not generous either.

| Phase | Peak host RAM `[E]` | Verdict |
|---|---|---|
| `pip install` of the CUDA wheel (unpack + verify) | 1.2–2.0 GB | adequate |
| Import torch + CUDA init | 0.6–1.0 GB RSS | adequate |
| RN50 whole CLIP in FP32 on CPU | +410 MB (weights) | adequate |
| First inference, one image, FP32 (model on GPU) | 1.2–1.8 GB RSS | adequate |
| Retriever fine-tuning (later, if attempted) | not estimated — unmeasured | **not claimed** |

Rules that keep this honest: close the browser during install; `pip cache purge` after installing
(the cache duplicates ~2.5 GB); never hold the dataset in RAM (stream from NPZ); do not load torch
into more than one process.

---

## 5. Disk estimates

| Item | Size `[E]` |
|---|---|
| `torch==2.1.2+cu118` wheel (Windows) | ≈2.4–2.6 GB download |
| Installed torch (+ bundled CUDA 11.8 runtime DLLs) | ≈3.0–3.5 GB |
| torchvision + numpy + pillow + huggingface-hub + safetensors + regex + tqdm | ≈60–90 MB |
| pip cache during install | +2.4–2.6 GB until purged |
| Checkpoint (RN50 CLIP, FP32) | ≈0.4 GB |
| Embeddings for 10,000 images @1024-d | 20.5 MB FP16 / 41 MB FP32 |
| **Total, cache purged** | **≈4.0–4.5 GB** |

Against ~133 GB free on D:, disk is a non-issue. Install everything under D: anyway (venv, wheels,
HF cache via `HF_HOME=D:\models\hf`), so nothing lands on C:.

---

## 6. Inference memory expectation (single image)

Arithmetic only, restated from the S3 assessment: weights 410 MB FP32 / 205 MB FP16; activations for
one 224×224 image ≈24 MB FP32 (ResNet-50, four stages) — negligible at B=1; CUDA context + cuDNN
workspaces ≈0.4–0.6 GB on Windows. **Expected peak device memory: ≈0.8–1.1 GB FP32, ≈0.6–0.9 GB
FP16** `[E]`. Comfortably inside 4 GB. **Nothing about fine-tuning is claimed here**; S3.x measures
it, and until then the statement "full fine-tuning fits in 4 GB" remains unproven and untrusted.

---

## 7. Smallest reproducible first inference test

No dataset, no image file, no network beyond the checkpoint itself. Deterministic input.

```powershell
cd D:\path\to\Mmed-RAG
$env:PYTHONUTF8=1
$env:PYTHONPATH="D:\path\to\Mmed-RAG\vendor\upstream\train\open_clip\src"
$env:HF_HOME="D:\models\hf"

python - <<'PY'
import json, platform, torch, open_clip
from pathlib import Path

assert torch.cuda.is_available(), "no CUDA device"
dev = torch.device("cuda")
name, cap, total = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_device_properties(0).total_memory
print(f"{name} sm_{cap[0]}{cap[1]} total={total/2**30:.2f} GiB | torch {torch.__version__} | cuda {torch.version.cuda}")

model, _, preprocess = open_clip.create_model_and_transforms(
    "hf-hub:thaottn/OpenCLIP-resnet50-CC12M")
model = model.to(dev).eval()

n_params = sum(p.numel() for p in model.parameters())
print("params:", n_params)

g = torch.Generator(device="cpu").manual_seed(0)
x = torch.rand(1, 3, 224, 224, generator=g).to(dev)          # synthetic, no dataset
with torch.no_grad(), torch.autocast("cuda", enabled=False):
    img = model.encode_image(x, normalize=True)
print("shape:", tuple(img.shape), "dtype:", img.dtype)
print("norm:", float(img.norm(dim=-1)), "finite:", bool(torch.isfinite(img).all()))
assert tuple(img.shape) == (1, 1024)
assert abs(float(img.norm(dim=-1)) - 1.0) <= 1e-5
assert torch.isfinite(img).all()

# determinism: same input twice -> identical output
with torch.no_grad():
    img2 = model.encode_image(x, normalize=True)
assert torch.equal(img, img2), "not deterministic"

report = {
    "device": name, "capability": list(cap), "total_gib": round(total/2**30, 2),
    "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
    "params": n_params, "embed_dim": int(img.shape[1]),
    "logit_scale": float(model.logit_scale.exp().item()),
    "peak_alloc_mb": round(torch.cuda.max_memory_allocated()/2**20, 1),
    "peak_reserved_mb": round(torch.cuda.max_memory_reserved()/2**20, 1),
}
Path("artifacts/model").mkdir(parents=True, exist_ok=True)
Path("artifacts/model/s3_0_first_inference.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
PY
```

**Pass criteria (these are G-MODEL, not new inventions):** `(1, 1024)`; `‖v‖ = 1 ± 1e-5`; all finite;
identical tensor on a second call; `logit_scale` finite and recorded; and a peak reservation that
leaves room for the next batch — record it, do not gate on it. First run also downloads the
checkpoint (≈0.4 GB), so hash it per §3.3 before believing anything else.

**Failure signatures:** `ModuleNotFoundError: transformers` → the config uses an HF text encoder; stop
and report rather than installing it silently. `pickle`/`weights_only` error → the torch ≥2.6 problem
in §2.3; reinstall Option A. `norm ≈ 0` or NaNs → wrong preprocessing or an FP16 overflow; this run is
FP32, so it would be preprocessing.

---

## 8. Exact commands for the next stage

```powershell
# 0) preflight (this document) — read-only, no install
python -VV ; python -m pip config list ; nvidia-smi
curl.exe -sS -o NUL -w "%{http_code}`n" https://huggingface.co/api/models/thaottn/OpenCLIP-resnet50-CC12M
curl.exe -sS "https://huggingface.co/api/models/thaottn/OpenCLIP-resnet50-CC12M?blobs=true" -o D:\tmp\cc12m_meta.json

# 1) venv on D:, nothing on C:
py -3.10 -m venv D:\venvs\mmed-rag
D:\venvs\mmed-rag\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2) the authors' stack (Option A). 2.1.2+cu118 needs CUDA 11.8-capable driver (§1.2)
python -m pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.3 pillow==10.3.0 huggingface-hub==0.23.4 safetensors==0.4.2 regex tqdm
python -m pip cache purge

# 3) verify the runtime before touching the model
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability(0))"
#    expect: 2.1.2 11.8 True (8, 6)

# 4) the first inference test in §7 (downloads ≈0.4 GB checkpoint)
$env:PYTHONPATH="D:\path\to\Mmed-RAG\vendor\upstream\train\open_clip\src"
$env:HF_HOME="D:\models\hf"
# ... paste the §7 block, then:
Get-ChildItem D:\models\hf -Recurse -File | Where-Object Length -gt 100MB | ForEach-Object { Get-FileHash $_.FullName -Algorithm SHA256 }
```

Stop after step 4. Do not start training, do not fetch the dataset, and do not batch more than one
image until the §7 report exists and its hash is recorded.

---

## 9. Unresolved uncertainties and risks

| # | Item | Status |
|---|---|---|
| 1 | Checkpoint file names, exact size, LFS SHA-256, licence | `[U]` — HF unreachable here; §3.2 resolves it in one command |
| 2 | Whether the weights are `.bin` (needs the torch ≤2.5 argument) or `.safetensors` (avoids it) | `[U]` |
| 3 | `open_clip_config.json` contents, especially preprocessing mean/std and whether it defines an HF text encoder | `[U]` — decides the `transformers` question |
| 4 | Driver version → cu118 vs cu121 index | `[U]` — `nvidia-smi` |
| 5 | End-to-end install succeeds on this machine | `[U]` — no install attempted here |
| 6 | Real VRAM peak at B=1 (estimate 0.8–1.1 GB) | `[E]` — measured in S3.1 |
| 7 | **Whether fine-tuning fits in 4 GB** | **not claimed.** Only RN50's *inference* is argued to fit; training is measured later or not at all |

Risk that matters most: the checkpoint is a **third-party community model trained on a general
corpus**, with an unverified licence. Everything downstream inherits that provenance, so it goes in
the manifest before the first embedding is computed.
