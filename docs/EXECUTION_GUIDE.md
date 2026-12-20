# M1 Execution Guide — from a cold machine to recorded results

Single entry point for running everything that is runnable. Windows PowerShell
shown (operator machine: i5-12450H / RTX 2050 4 GB / 16 GB / Win11); on Linux
/macOS replace `python` with `python3` and `\` with `/`.

Legend for cost: 🟩 cheap (seconds) · 🟨 bounded (minutes) · 🟥 expensive
(40+ minutes or GPU-hours) · ⛔ blocked (see `docs/EXECUTION_READINESS_REPORT.md`).

---

## Stage 0 — verify the environment (run anywhere, 🟩)

```powershell
python -V                          # needs 3.11+
python tools\m1_verify.py          # 519 tests, 9 gates → must print PASS
```

Optional extras (none are required for the gates):

```powershell
pip install numpy                   # opt-in exact-search backend (~10.8x)
pip install "m1[app]"               # service layer (fastapi, uvicorn, psycopg)
pip install torch open-clip-torch pillow safetensors   # S3 training stack (GPU machine)
```

Re-run `python tools\m1_verify.py` after installing numpy — it must stay
**519/519 PASS** (the suite also passes with numpy blocked).

## Stage 1 — verify the frozen P1 artifacts (operator machine, 🟩)

Inputs expected on this machine: `runs\prepare\p1\` (plan, pairs, prepare
report — never modify them), the records file, the annotations CSV, and the
embedding payloads.

```powershell
python tools\m1_s4.py preflight --prepare runs\prepare\p1
python tools\m1_s4.py verify --prepare runs\prepare\p1 `
    --records data\records.json --annotations data\annotations.csv `
    --text-emb artifacts\text_embeddings.npy
python tools\m1_s4.py plan --track P1 --prepare runs\prepare\p1 `
    --records data\records.json --annotations data\annotations.csv
```

Expected: one JSON object per command, `"ok": true`, exit code 0. `plan`
re-derives the plan from records+annotations and checks it against the frozen
`plan_digest` — a mismatch prints `REFUSED:` and exits 2.

## Stage 2 — benchmark the search backend (🟩 / 🟨)

```powershell
# smoke (seconds, any machine):
python tools\m1_s4.py bench --synthetic --corpus 64 --queries 12 --dim 32 --chunk-rows 8

# production-shape bounded bench (≈ 12 s stdlib, authorized pattern):
python tools\m1_s4.py bench --synthetic --corpus 7000 --queries 30 --dim 1024 --chunk-rows 16
```

Measured reference (sandbox): stdlib 0.378479 s/query, numpy 0.034977 s/query,
speedup 10.82×, parity ok, 0 boundary ties; projections P1 44.2 min (stdlib) /
≈ 4.1 min (numpy), P2 12.6 min / ≈ 1.2 min.
**Do not run a full 7,000 × 7,000 pass without explicit approval.**

## Stage 3 — rank (🟨 smoke / 🟥 full)

```powershell
# status of an existing run dir (never computes):
python tools\m1_s4.py rank --track P1 --prepare runs\prepare\p1 --run-dir runs\p1 `
    --records data\records.json --annotations data\annotations.csv --status

# bounded smoke (first shards only — safe to run; exits 2 with state "partial"
# while shards remain, which is expected — exit 0 only when state is "complete"):
python tools\m1_s4.py rank --track P1 --prepare runs\prepare\p1 --run-dir runs\p1 `
    --records data\records.json --annotations data\annotations.csv `
    --image-emb artifacts\image_embeddings.npy --image-sha256 <image sha> `
    --text-emb artifacts\text_embeddings.npy `
    --backend numpy --max-shards 2

# FULL pass (🟥 ≈ 44 min stdlib / ≈ 4 min numpy) — requires the gate phrase:
python tools\m1_s4.py rank --track P1 --prepare runs\prepare\p1 --run-dir runs\p1 `
    --records data\records.json --annotations data\annotations.csv `
    --image-emb artifacts\image_embeddings.npy --image-sha256 <image sha> `
    --text-emb artifacts\text_embeddings.npy `
    --backend numpy `
    --authorize "I UNDERSTAND THIS RANKS THE FULL EXPERIMENT"
```

> The text payload's expected digest is **not** a flag: `rank` verifies `--text-emb` against `corpus_artifact_sha256` from the frozen plan file (K15). Only `--image-sha256` is supplied on the command line.

Interrupted? Re-run the same command — resume is shard-exact; switching
backends mid-run is refused. Exit codes: 0 = `state: complete`, 2 = `state:
partial` (bounded smoke) or a `REFUSED:` line. Output: `runs\p1\rankings.jsonl` + shard files +
meta (backend stamped).

## Stage 4 — score, record, verify, report (🟩)

```powershell
python tools\m1_s4.py score --track P1 --prepare runs\prepare\p1 --run-dir runs\p1 `
    --records data\records.json --annotations data\annotations.csv
#   → runs\p1\summary.json, runs\p1\per_query.jsonl

python tools\m1_s4.py record --track P1 --prepare runs\prepare\p1 --run-dir runs\p1 `
    --provenance provenance\p1_provenance.json `
    --claim-scope frozen_alignment --arm A --code-sha <git sha>
#   → appends runs\p1\records.jsonl (ledger row with digests)

python tools\m1_s4.py verify-results --run-dir runs\p1      # digests still match?
python tools\m1_s4.py report --track P1 --run-dir runs\p1 `
    --provenance provenance\p1_provenance.json `
    --verification "tools\m1_verify.py: 519 tests, 9 gates PASS" `
    --verification "preflight + verify + plan: ok on frozen artifacts"
#   → runs\p1\report.md (every number carries its digest; --verification is
#     REQUIRED — a report without verification evidence is refused)
```

## Stage 5 — P2 (glaucoma kNN-AUROC@5) (🟩 after Stage 3 pattern)

```powershell
python tools\m1_s4.py labels --dataset data\annotations --records data\records.json `
    --records-sha256 <records sha> --split train --out runs\p2\labels_train.json
python tools\m1_s4.py labels --dataset data\annotations --records data\records.json `
    --records-sha256 <records sha> --split test  --out runs\p2\labels_test.json

python tools\m1_s4.py rank --track P2 --prepare runs\prepare\p2 --run-dir runs\p2 `
    --records data\records.json --annotations data\annotations.csv `
    --image-emb artifacts\image_embeddings.npy --image-sha256 <image sha> `
    --text-emb artifacts\text_embeddings.npy `
    --backend numpy --max-shards 2        # then full with --authorize as in Stage 3

python tools\m1_s4.py score --track P2 --prepare runs\prepare\p2 --run-dir runs\p2 `
    --records data\records.json --annotations data\annotations.csv `
    --corpus-labels runs\p2\labels_train.json --test-labels runs\p2\labels_test.json
#   → runs\p2\summary.json (auroc + per_query.jsonl); label files are opened
#     only inside score — the ranking path never sees them (label firewall)
```

## Stage 6 — retriever training (🟨 dry-run anywhere / 🟥 execute on GPU box)

```powershell
# 1. write spec.json:
#    {"spec": {"fold": 0, "temperature": 0.07, "checkpoint_sha256": "<sha>"},
#     "records": "data\\records.json", "records_sha256": "<sha>",
#     "annotations": "data\\annotations.csv", "image_root": "data\\images",
#     "work_dir": "runs\\train", "base_checkpoint": "weights\\rn50_cc12m.safetensors"}

# 2. plan + preflight (no GPU, no torch needed — exits 0 and reports gaps):
python tools\train_retriever.py --spec spec.json --dry-run

# 3. execute (needs torch+open_clip+CUDA, base checkpoint digest pinned, phrase):
python tools\train_retriever.py --spec spec.json --execute `
    --authorize "I UNDERSTAND THIS TRAINS A RETRIEVER"
#   → runs\train\fold0.pt + fold0.pt.manifest.json (digest-bound to the spec)
```

Base checkpoint (`RN50-CC12M` safetensors) is an external download — see the
readiness report's download table. Never execute training without the phrase.

## Stage 7 — RAG/no-RAG evaluation (⛔ blocked; harness ready)

```powershell
# The harness (m1/inference) builds packets, prompts, digests and refuses
# without a supplied backend/judge. Generation is blocked on:
#   - LLaVA-Med-1.5 7B weights (never released by authors; ~5 GB VRAM > 4 GB card)
#   - a factual-accuracy judge (research decision — see readiness report)
# Nothing to run here until those are resolved; do not substitute a model.
```

## Stage 8 — optional service layer (🟩)

```powershell
pip install "m1[app]"
$env:M1_APP_DATABASE_URL = "sqlite:///runs.db"
uvicorn app.api:create_app --factory --host 0.0.0.0 --port 8000
# GET /health, GET /runs, GET /runs/{id}, GET /runs/{id}/evidence/{qid}, POST /retrieve
# (endpoints that need bound collaborators return an explicit 503 refusal)
```

---

## Cost summary

| Command | Cost | Notes |
|---|---|---|
| `m1_verify.py` | 🟩 ~6 s | run after every change |
| `preflight` / `verify` / `plan` | 🟩 seconds | digest checks only |
| `bench --synthetic …` | 🟩–🟨 s–min | never touches real data |
| `rank … --status` | 🟩 | read-only |
| `rank … --max-shards 2` | 🟩 seconds | bounded smoke |
| `rank` full P1 | 🟥 44 min stdlib / ~4 min numpy | gate phrase required |
| `score` / `record` / `verify-results` / `report` | 🟩 seconds | after ranking |
| `train_retriever --dry-run` | 🟩 seconds | anywhere |
| `train_retriever --execute` | 🟥 GPU-hours | phrase + S3 stack + checkpoint |
| RAG/no-RAG generation | ⛔ blocked | 4 GB VRAM, no weights |

## Rules that never change

1. Frozen artifacts and digests are read-only; every command verifies them.
2. No full ranking, no training, no RAG without the explicit authorization
   phrase for that command.
3. Labels never enter ranking or training paths (they are opened only inside
   `score` and the stratified partition builder).
4. A refusal is a `REFUSED:` line + exit 2 — fix the input, never the gate.
