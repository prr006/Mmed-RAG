# MMed-RAG Retrieval Explorer — Application Guide

A read-only browser application over the frozen M1/M2 retrieval experiment:
dashboard, retrieval explorer, recorded evaluation, dataset explorer, and
methodology — served by FastAPI + a dependency-free static frontend.

> **Research demonstration only. Not intended for diagnosis, clinical
> decisions, or patient care.** Retrieval label-transfer is a research proxy
> for ranking quality, never a clinical diagnosis.

---

## 1. Install and launch (Windows, PowerShell)

Prerequisites: Python 3.11.9 in `.venv-s4` (never touches `.venv-s3`),
the dataset at `D:\data\FairVLMed`, and the frozen run at
`runs\p2-full-20261220` + `provenance\p2_provenance.json`.

```powershell
cd D:\Projects\MMed-RAG
.venv-s4\Scripts\activate
pip install "m1[app]"          # fastapi + uvicorn (the only extra deps)
$env:PYTHONUTF8 = "1"
python -m app.server           # → http://127.0.0.1:8000
```

Open **<http://127.0.0.1:8000>** in Brave (or any modern browser).

If the assets live elsewhere, override without editing source:

```powershell
$env:M1_APP_DATASET_ROOT   = "D:\data\FairVLMed"
$env:M1_APP_RECORDS        = "D:\data\FairVLMed\derived\RN50_CC12M_FP32\records.json"
$env:M1_APP_EMBEDDINGS     = "D:\data\FairVLMed\derived\RN50_CC12M_FP32\embeddings.npy"
$env:M1_APP_P2_RUN         = "D:\Projects\MMed-RAG\runs\p2-full-20261220"
$env:M1_APP_P2_PROVENANCE  = "D:\Projects\MMed-RAG\provenance\p2_provenance.json"
$env:M1_APP_P1_RUN         = ""            # empty = auto-discover under artifact root
$env:M1_APP_ARTIFACT_ROOT  = "runs"        # where P1 discovery scans
$env:M1_APP_PORT           = "8000"
python -m app.server
```

All defaults already match the documented layout above, so on the operator's
machine **no environment variables are required**.

Alternative entry (uvicorn factory protocol):

```powershell
uvicorn app.server:create_app --factory --host 127.0.0.1 --port 8000
```

### Synthetic demo (interface testing without the real data)

```powershell
python -m app.demo --dest .demo --records 100
$env:M1_APP_DATASET_ROOT  = "$PWD\.demo"
$env:M1_APP_RECORDS       = "$PWD\.demo\records.json"
$env:M1_APP_P2_RUN        = "$PWD\.demo\p2-run"
$env:M1_APP_P2_PROVENANCE = "$PWD\provenance\p2_provenance.json"
$env:M1_APP_DEMO          = "1"
python -m app.server
```

`M1_APP_DEMO=1` shows a persistent "synthetic demo dataset" banner so a
fixture can never be mistaken for the real experiment.

---

**Ask** (`/workbench`) is the one page that computes: it searches the four-domain corpus for an
uploaded image and lets Qwen3-VL answer with and without the found records. It needs `mmed.toml`
and is described in [FOUR_DOMAIN_GUIDE.md](FOUR_DOMAIN_GUIDE.md). All other pages stay read-only.

## 2. Pages

Four primary destinations — plain language first, technical detail only on
request (expandable “More information” / “Technical details” sections):

| Route | Contents |
| --- | --- |
| `#/home` | First impression: hero with real fundus imagery and its five similarity satellites, one-paragraph explanation, **Explore Eye Images** call to action, dataset overview strip, three-step “how it works” |
| `#/explore` | The centerpiece: contact-sheet browser (held-out set or entire dataset, filename search, show-more), prominent selected image with zoom, the five visually similar training images from the frozen rankings. Each match explains **why it was retrieved** (nearest neighbour by frozen cosine similarity), its **similarity score**, its **stored research label** where one exists, and whether that label **agrees with the query image’s label** — with an explicit statement of what the comparison does and does not establish; demographics and technical fields behind disclosures; designed loading/empty/error states |
| `#/findings` | Research results for ordinary readers: the question, a four-step experiment diagram, the recorded AUROC (~0.643 on the real run, shown to 3 dp plus the full recorded precision) explained as a **ranking-discrimination measure** — approximately the probability that a randomly selected labelled image receives a higher similarity score than a randomly selected unlabelled one — with a chance-vs-result gauge, an explicit disavowal of the “correct 64% of the time” misreading (**not diagnostic accuracy**), label-balance context, limitations, completed-vs-not-performed status, and a technical appendix (raw summary, verification, report, provenance) behind disclosures. On demo instances (`/api/health` → `demo: true`) the result carries a prominent **synthetic-demo marker** so fixture numbers can never read as research findings |
| `#/about` | Purpose, dataset overview + CC BY-NC-ND attribution, high-level methodology, technology list, limitations and disclaimer — kept concise |

Older hashes (`#/dashboard`, `#/explorer`, `#/evaluation`, `#/dataset`)
redirect to the new destinations so existing bookmarks keep working.

The disclaimer is permanently visible in the top bar, the footer, the About
page, and `/api/health`.

---

## 3. API of the explorer (all `GET`, read-only)

| Endpoint | Purpose |
| --- | --- |
| `/api/health` | liveness + loaded counts + disclaimer |
| `/api/dashboard` | assembled overview payload |
| `/api/queries?search=&offset=&limit=` | test-query list (windowed, filename search) |
| `/api/queries/{row}?meta=0\|1` | query detail; `meta=1` adds demographics + label |
| `/api/queries/{row}/ranking?k=1..15&meta=` | frozen ranking for a test query |
| `/api/records/{row}?meta=0\|1` | any-record detail (neighbour/dataset modals) |
| `/api/images/{row}?size=full\|thumb` | PNG on demand (cached; full = 664×512, thumb = 332×256) |
| `/api/evaluation` | recorded P1/P2 artifacts + consistency verdict |
| `/api/dataset?split=&search=&offset=&limit=` | dataset listing |
| `/api/dataset/stats` | split counts + label distribution |

Error contract: `404` unknown row/file, `400` invalid parameter,
`422` malformed path integer, `503` missing/corrupt artifact or failed
verification. There are **no POST/PUT/DELETE routes** — the service cannot
write to the dataset, a run directory, or (by default) disk.

Legacy groundwork routes (`/health`, `/runs`, `/runs/{id}`, `/retrieve`)
remain unchanged.

### Metric verification (the only computation)

When `corpus_labels.json` + `test_labels.json` + `rankings.jsonl` are all
present, `/api/evaluation` recomputes the P2 AUROC with the pipeline's own
`m1.eval.retrieval.glaucoma_fraction` (k = `config.PRIMARY_K` = 5) +
`m1.eval.metrics.auroc` and requires it to equal `summary.json` within
1e-12. A mismatch returns **503 with the two values** — it never serves an
unverified number. Nothing else is computed; rankings are never re-run.

---

## 4. Architecture

```
app/
├── settings.py     env-backed Settings (M1_APP_*), Windows defaults
├── explorer.py     ExplorerService: lazy, thread-safe, read-only data layer
├── npz_image.py    stdlib NPZ member decoders (full image + <U text),
│                   reusing m1.data.npz header parsing
├── png.py          stdlib grayscale PNG encoder + nearest-neighbour thumb
├── routes.py       /api/* registration + error → HTTP mapping
├── server.py       create_app(): groundwork factory + explorer + static
├── demo.py         synthetic fixture builder (tests + local demo)
└── static/         index.html · styles.css · app.js  (no framework, no CDN)
```

Design rules enforced in code:

* **Lazy everything** — construction does no I/O; records, rankings, labels,
  and summary load on first use behind an `RLock` (reentrant because
  labels → records nesting is legal). A cold start is a settings read.
* **Verified mapping** — `rankings.jsonl` ids are checked to be test/train
  rows of *this* `records.json`; label filenames must exist in records; the
  embeddings header row count must equal `len(records)`; scores must be
  descending per query; duplicate `(q, r)` pairs are refused.
* **Path restriction** — every record path resolves inside
  `M1_APP_DATASET_ROOT` or the file set refuses to load.
* **Cached conversion** — PNG full/thumb results live in an `lru_cache`
  (512 entries); NPZs are read per image request, never at startup.
* **Frozen inputs** — every file is opened for reading only; a test asserts
  SHA-256 of the whole fixture tree is unchanged after a full exercise.

### Frontend

Single hash-routed page (`#/home`, `#/explore`, `#/findings`, `#/about`) with
a distinctive “Ocular Atlas” art direction: warm near-black canvas, editorial
serif display type, a coral accent drawn from fundus imagery, contact-sheet
image grids, and instrument-reticle details. Editorial serif display
(“Iowan Old Style”/Palatino/Georgia stack) over the native Windows sans;
WCAG-AA contrast, skip link, `aria-current` nav, keyboard-selectable image
cells, `Esc`-closable dialogs, click-to-zoom lightbox, explicit
skeleton/empty/error states, purposeful transitions (view entrance, hover
lift, gauge reveal) all disabled under `prefers-reduced-motion`. Query vs.
retrieved images are labelled in words, and similarity is captioned as
visual resemblance only — never as diagnosis. No CDN, no build step, no
third-party JS.

---

## 5. Dependencies

| Added | Why |
| --- | --- |
| *(none new)* | FastAPI + uvicorn were already the `m1[app]` extra; everything else is Python 3.11 stdlib (`zipfile`, `struct`, `zlib`, `json`, `threading`, `functools`) |

Deliberately **not** used: Pillow (hand-rolled PNG writer), numpy (app layer
is stdlib; numpy remains the *recorded* ranking backend), Docker, databases
(the result store defaults to in-memory unless `M1_APP_DATABASE_URL` is set).

---

## 6. Tests

```powershell
python tools\m1_verify.py          # gate table; G-APP includes the app tests
```

New coverage lives in `m1/tests/test_app_explorer.py` (GATE `G-APP`, 17
tests): image decode round-trip and refusals, PNG CRC/IDAT round-trip and
thumbnail size, fixture mapping (records↔rankings↔labels), query→ranking→
id→filename end-to-end, windowed list consistency, invalid rows/params,
path-traversal refusal, corrupt rankings refusal, metric-consistency
mismatch refusal, label-file mismatch refusal, dashboard/evaluation shapes,
metadata hidden by default, read-only byte-integrity, embeddings header
cross-check, HTTP endpoints + error statuses, frontend shell content.

The suite is stdlib-only (no pytest) and also passes with numpy blocked.

---

## 7. Known limitations

* The real dataset, embeddings, and `runs\p2-full-20261220` exist only on
  the operator's machine; without them the affected views show explicit
  "not found" states instead of numbers.
* Browser navigation is exercised at the data/API layer in tests; a live
  browser pass must be done manually (the server binds `0.0.0.0:8000`).
* P1 metrics appear only when a recorded P1 `summary.json` is discoverable —
  this app never computes them.
* Rankings are frozen: fixing a bad run means re-running the pipeline, not
  this application.
* No authentication — it is a local research viewer, not a service.
