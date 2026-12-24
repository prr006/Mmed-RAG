# Four-domain MMed-RAG

Radiology, ophthalmology, pathology and dermatology in one retrieval system. Research only; not
for diagnosis or patient care.

## State on 2026-12-23

| Part | State |
|---|---|
| Records, splits, leakage checks, embedding, indexes, search, domain detection | run on four small stand-in datasets with MobileCLIP-S0, a general-purpose encoder |
| MedSigLIP-448, BiomedCLIP, RN50-CC12M | loaders tested with small random weights; **the real weights have not been loaded** |
| Qwen3-VL-4B answers, answer evaluation, preference pairs | tested against a fake server; **the model has not been run** |
| IU-Xray, FairVLMed, PMC-OA pathology, HAM10000 | readers tested on made files in the published layout; **no real images read by this pipeline** |
| Retriever fine-tuning, DPO training | not run |

## Run it on the Windows laptop

In PowerShell. Each command can be stopped and started again; finished work is kept.

```powershell
cd D:\Projects\MMed-RAG-workflow
$env:PYTHONUTF8 = "1"
$py = "D:\Projects\MMed-RAG\.venv-s3\Scripts\python.exe"
Get-PSDrive D                                  # free space

# 1. Packages and settings. Check that PyTorch still sees the GPU.
& $py -m pip install "transformers>=4.51" sentencepiece faiss-cpu pillow timm ftfy fastapi uvicorn tomli
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $py tools\m1_verify.py
Copy-Item configs\mmed.windows.toml mmed.toml   # then correct the paths in it

# 2. The paper's annotation files (text only)
git clone https://github.com/richard-peng-xia/MMed-RAG vendor\upstream
git -C vendor\upstream checkout 45ceed33eef4c443e5af3313da391f5edf6c16db

# 3. Encoders. MedSigLIP: accept its terms on huggingface.co, then use a read token.
$env:HF_TOKEN = "hf_..."
& $py tools\mmed.py acquire medsiglip-448
Remove-Item Env:HF_TOKEN
& $py tools\mmed.py acquire biomedclip
& $py tools\mmed.py check-model rn50-cc12m D:\path\to\your\rn50\folder
& $py tools\mmed.py check-model qwen3-vl-4b D:\models\qwen3-vl-4b

# 4. Data. FairVLMed is used where it is.
& $py tools\iu_ingest.py --data-root D:\data\IU-Xray --annotations-root vendor\upstream\data
& $py tools\mmed.py acquire pmc-oa-pathology --limit 400
& $py tools\mmed.py acquire ham10000 --limit 400

# 5. Records and splits, then choose the encoder on the validation records
& $py tools\mmed.py prepare --limit 400
& $py tools\mmed.py --encoder medsiglip-448 benchmark
& $py tools\mmed.py --encoder biomedclip benchmark
& $py tools\mmed.py --encoder rn50-cc12m benchmark
& $py tools\mmed.py compare                   # write its choice into mmed.toml: encoder = '...'

# 6. Vectors, indexes, retrieval results
& $py tools\mmed.py embed
& $py tools\mmed.py index
& $py tools\mmed.py eval-retrieval

# 7. One real answer first, then the comparison
& $py tools\mmed.py answer --image D:\some\image.png --question "Is there a pleural effusion?"
& $py tools\mmed.py eval-answers --per-domain 25
& $py tools\mmed.py preference --per-domain 25

# 8. The app: http://127.0.0.1:8000/workbench
& $py -m app.server
```

If a file already has the name the check expects but lies elsewhere, change the path in
`mmed.toml`; nothing needs to be copied. `mmed.py status` shows which steps are done.

**If IU-Xray cannot be downloaded:** Open-i was under maintenance in December 2026. Remove the
`[datasets.iu-xray]` block and use the stand-in for now:
`acquire covid-cxr-substitute`, with `[datasets.covid-cxr-substitute]` and
`root = 'D:\data\mmed\raw\covid-cxr-substitute'`.

**If memory runs out:** close other programs before `answer` (the generator refuses to start when
too little RAM is free). Lower `gpu_layers` under `[generator]`, or use `--device cpu` for the
encoder. A full GPU during embedding halves the batch by itself.

### Space

| | GB |
|---|---|
| MedSigLIP-448 | 3.52 |
| BiomedCLIP | 0.78 |
| RN50-CC12M (you report having it) | 0.41 |
| Qwen3-VL-4B with projector (you report having it) | 2.95 |
| PMC-OA captions and 400 images (estimate; the 22.7 GB archive is not downloaded) | 0.75 |
| HAM10000, 400 images (estimate) | 0.15 |

IU-Xray is stored three times by `iu_ingest.py` (archive, extracted, by study). Downloads through
`mmed.py` check the free space first; `iu_ingest.py` does not.

## How it works

```
image, question
   |-- shared encoder --> domain (or chosen by hand) --> that domain's FAISS index
   |                                                        |
   |                              adaptive cut, minimum score, evidence check
   |-- encoder closed, Qwen3-VL-4B started
   |       same prompt with the records / without them
   '-- answers, cited records, warnings, everything saved in runs\
```

| File in `m1/multidomain/` | Does |
|---|---|
| `schema`, `adapters`, `acquire` | one record format, one reader per dataset, downloads with checksums |
| `splits`, `images`, `prepare` | groups, splits, near-duplicate check, leakage check |
| `duplicates` | fast near-duplicate search within and between datasets, see [DUPLICATE_DETECTION.md](DUPLICATE_DETECTION.md) |
| `encoders`, `embed`, `index` | one encoder interface, resumable vectors, per-domain and unified FAISS |
| `identify`, `retrieve` | domain detection, search in four directions, context selection |
| `generate`, `evaluate`, `preference` | Qwen3-VL, metrics, preference pairs |
| `project` | the stages; used by `tools/mmed.py` and `app/workbench.py` |

**Records.** Reports, captions, notes, labels and generated descriptions are marked as what they
are. A missing patient or article number stays empty. HAM10000 has labels only: no report is made up.

**Splits.** Made before embedding, 70/15/15, by patient, study, article and near-identical image.
IU-Xray keeps its published splits. FairVLMed keeps its test split, its validation split stays
unused (decision D03), and `val` is cut from its training split. Indexes hold training records
only; building one fails on any leak. An index over several datasets also leaves out training
pictures that another dataset holds back. A query never finds itself, its group or its own text.

**Context.** Up to 9 records; the list ends where the score drops (the paper's rule), and at a
minimum score per direction measured on validation records. If nothing is left, the evidence is
"insufficient" and the model gets the prompt without records. Records with different diagnoses
are reported as conflicting. A similarity score is not a probability or a confidence.

**Retrieval direction.** Image to text, as in the paper. For label-only datasets the default is
image to image, because there a text search returns one class whatever the image shows.

**Indexes and vectors** belong to one encoder, identified by its checkpoint, size and
preprocessing. Another encoder is refused.

## Differences from the paper

| Paper | Here | Why |
|---|---|---|
| Fine-tuned BiomedCLIP names the domain | linear classifier on the shared encoder's vectors; can refuse | no second model, no training on the GPU |
| Retriever fine-tuned per domain | frozen encoder, separate index and settings per domain | 4 GB VRAM |
| Always image to text | image to image for label-only data | see above |
| Cut at a score drop | the same, plus minimum score and evidence check | handle missing evidence |
| LLaVA-Med 1.5 | Qwen3-VL-4B, quantized | 4 GB VRAM |
| DPO training on preference pairs | pairs only | needs far more memory |
| Two descriptions of the cross-modality pairs | follows section 3.3's text, not Algorithm 1 line 7 | they differ slightly |
| Unrelated image for these pairs | must also have another diagnosis | otherwise its answer could be right |

## Encoders

| | Size | Vector | Licence | Note |
|---|---|---|---|---|
| MedSigLIP-448 | 3.51 GB | 1152 | Health AI Developer Foundations terms; accept first | marked legacy by Google on 2026-12-13, still available |
| BiomedCLIP | 0.78 GB | 512 | MIT | |
| RN50-CC12M | 0.41 GB | 1024 | not stated in this project's records | the project's existing encoder |

`compare` picks the encoder with the best mean over the domains (image to own text, reciprocal
rank, validation records). It says so when the lead is within chance. An encoder that could not
be measured cannot win. EmbeddingGemma-biomed, Google's successor to MedSigLIP, is not supported.

## Data and licences

| Domain | Dataset | Text | Licence |
|---|---|---|---|
| Radiology | IU-Xray (Open-i) | original reports | CC BY-NC-ND 4.0 |
| Ophthalmology | FairVLMed, the published 10,000-record release | GPT-4 summaries (`text_field = 'note'` for the notes) | CC BY-NC-ND 4.0 |
| Pathology | PMC-OA, histology captions | figure captions, divided by ChatGPT | per article, stored per record |
| Dermatology | HAM10000 (ISIC) | none; diagnosis labels | CC BY-NC 4.0 |

Stand-ins, used for the runs below: covid-chestxray (radiology), HEI-MED (ophthalmology), H&E
figures from ten articles (pathology), and a GitHub copy of HAM10000. Every address, commit,
checksum and licence is in [acquisition_manifest.json](acquisition_manifest.json). Data, weights
and vectors never go into Git.

## Measured so far

**Test of the pipeline, not of a medical encoder:** stand-in data, MobileCLIP-S0, CPU, Linux
sandbox. Nothing here says how the system does with the real datasets or on the laptop.

| Test records | Records (train/val/test) | Finds its own text: MRR (candidates) | Same diagnosis in the first 5, image to image (chance) |
|---|---|---|---|
| Radiology | 255 / 53 / 46 | 0.110 (35) | 0.291 (0.267) |
| Ophthalmology | 118 / 26 / 25 | 0.660 (2) | 0.728 (0.567) |
| Pathology | 128 / 22 / 21 | 0.263 (9) | no diagnoses |
| Dermatology | 280 / 63 / 57 | 0.455 (7) | 0.389 (0.143) |

- For radiology, this encoder's image search is hardly better than chance.
- Domain detection was right for all 149 test images. Each domain is one dataset here, so it may
  recognise the dataset and not the specialty.
- Encoder: 54 ms per image, 24 ms per text, 802 MB peak RAM in the benchmark.
- The unified index gave the same image-query results as the domain indexes. For text queries in
  radiology it was worse (0.174 against 0.239 for text to image).

Each evaluation is saved in `runs\` with its settings, retrieved records, predictions, errors
and manifest checksums.

## Reading the answer evaluation

- Yes/no and choice questions exist only where the dataset records a diagnosis. IU-Xray and PMC-OA
  get word overlap (ROUGE-L, F1) with the report or caption, never an accuracy.
- FairVLMed summaries are generated, so they are never a reference; its glaucoma label is.
- "Unsupported findings" counts terms from a fixed list that neither the reference nor a shown
  record contains. It is a word check, not a clinical review.
- Both conditions get the same image, question, prompt frame and settings.

## Limits

- 300 to 400 records per domain give wide error margins.
- Of the 590 IU-Xray test reports, 274 also occur word for word in training or validation. An own
  text is skipped in search, but such reports make text measures easier.
- IU-Xray's patient number is inferred from the report number; FairVLMed and HAM10000 have none.
- The near-duplicate threshold (0.4) was set on small samples. On other retina photos it ties many
  different patients, which can set aside many records. FairVLMed also forms one large group, not yet
  looked at. Check it before preparing all records:
  [DUPLICATE_DETECTION.md](DUPLICATE_DETECTION.md#read-this-before-preparing-fairvlmed).
- PMC-OA figures are chosen by words in the caption, so some will not be histology.
- The minimum scores are strict for some directions; `index` saves them in `retrievers\<encoder>\min_scores.json`.

## Tests

`python tools/m1_verify.py` runs all 809 tests. Of these, 60 (`m1/tests/test_multidomain.py`,
`test_duplicates.py` and `test_duplicate_report.py`) cover this pipeline. Tests that need NumPy, Pillow, FAISS or FastAPI print `NOT RUN` when a
package is missing. The encoder in them reads colours and the language model is a fake server, so
passing tests say nothing about answer quality.
