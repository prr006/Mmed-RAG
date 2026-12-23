# Finding the same picture twice, at scale

All datasets use this check. It keeps near-identical pictures from ending up on both sides of a
split. Code: `m1/multidomain/duplicates.py`. Reference: `near_duplicates()` in
`m1/multidomain/images.py`, unchanged.

**In short:** the fast search returned the same pairs and scores as comparing every pair, for
72.5 million pairs of real photos (611,502 of them at 0.4 or more). 9,000 skin photos take about
2 minutes instead of about 2 hours. The rule itself, likeness 0.4 or more, has a problem with some
retina photos: see [Read this before preparing FairVLMed](#read-this-before-preparing-fairvlmed).

## Why the old search was slow

Every pair needed its own 166 x 128 inverse FFT, about 0.18 ms. 9,000 images are 40.5 million
pairs. It used one processor core, and the outlines alone needed about 1.5 GB at 9,000 images.
Pictures were only compared inside one dataset.

## How the fast search works

The definition of "the same picture" has not changed: phase-correlation likeness of at least
`SAME_PICTURE = 0.4`. Two cheaper tests come first. Each computes an upper bound, so it can only
discard a pair that the reference would not report.

| Step | Cost per pair | Why nothing is lost |
|---|---|---|
| 1. Lag test | a few matrix products, no FFT | A likeness of 0.4 forces neighbouring waves to agree. `lag_floor()` derives the smallest total such a pair can have (0.067); a shift of the picture does not change the total |
| 2. Row test | FFT along one axis | The absolute values in a row add up to at least the row's largest correlation. The coarser grid is allowed for |
| 3. Decision | the original correlation | it is the reference's own calculation |

An outline that breaks the premise of step 1 (an almost blank picture) skips step 1. An entirely
blank picture has likeness 0 with everything, as in the reference; identical files are tied by
their checksum in any case.

It still looks at every pair, only much more cheaply, so the time grows with the square of the
number of images.

### Why not a perceptual hash or a nearest-neighbour index

They were measured, or considered, and rejected as filters because they lose pairs. 120 pictures of
each of four kinds, eleven alterations each, counting only pairs that the reference finds:

| Hash and largest distance | True pairs missed | Unrelated pairs let through |
|---|---|---|
| pHash, 10 bits | 15 to 19% | 0 to 1% |
| pHash, 16 bits | 8 to 13% | 0 to 7% |
| dHash, 10 bits | 8 to 18% | 0 to 20% |
| Either, far enough to miss none | 0% | 92 to 100% |

Such hashes change when a picture moves, and the likeness does not. A locality-sensitive or
approximate index gives a probability of finding a pair, not a guarantee.

## Measurements

Linux sandbox, 2 processor cores, no GPU. Not the laptop, and not FairVLMed.

**Same result as comparing every pair.** "Every pair" was a separate program without any filter,
with the same correlation.

| Real images | Pairs | At 0.4 or more | Missed | Invented |
|---|---|---|---|---|
| 9,000 of HAM10000 (skin) | 40,495,500 | 460 | 0 | 0 |
| 8,000 of ODIR-5K (retina photos) | 31,996,000 | 611,042 | 0 | 0 |
| 2,000 skin against 2,000 retina | 4,000,000 | 1 | 0 | 0 |
| Altered copies, four domains | 14,880 | 13,928 | 0 | 0 |

**Time and work.** The reference was run up to 1,000 images; its time for more is calculated from
that and marked with ~.

| Images | Correlated in full: skin / retina | Fast: skin / retina | Reference: skin / retina |
|---|---|---|---|
| 500 | 9 / 7,499 of 124,750 | 0.7 s / 2.0 s | 23 s / 22 s |
| 1,000 | 80 / 31,171 of 499,500 | 2.4 s / 8.0 s | 88 s / 89 s |
| 4,000 | 2,045 / 540,521 of 7,998,000 | 24 s / 114 s | ~23 min / ~24 min |
| 8,000 retina | 2,243,270 of 31,996,000 | 8.2 min | ~1.6 h |
| 9,000 skin | 10,060 of 40,495,500 | 1.9 min | ~2.0 h |

- About 60 times faster for skin and 11 times for retina photos. The fast search uses all processor
  cores, two here; the reference uses one. The retina set is slower because so
  many of its pairs are really close to 0.4 or above it.
- Between datasets: 9,000 skin against 8,000 retina images, 72 million pairs, 3.6 minutes.
- The search needs up to about 145 MB (measured to 4,000 images). It does not grow with the
  collection, apart from the list of pairs found. The old way needed about 205 MB at 500 images and
  3.6 GB at 9,000 (both calculated from the array sizes).
- Making the fingerprints comes on top, once per image: about 6 ms (HAM10000) to 60 ms (large X-rays).

**What the likeness itself recognises.** This is a property of the reference, and the fast search
shares it. Altered copies of 120 images from each of four domains:

| Alteration | Share recognised (range over domains) |
|---|---|
| Identical, JPEG quality 5 to 90, brightness 0.5 to 1.6, contrast 0.4 to 1.8, moved up to 12% | all |
| Resized to 0.15 to 1.5 times | 99 to 100% |
| Blur, noise | 96 to 100% |
| Small turn, shift, crop and JPEG together | 98 to 100% |
| **Turned by up to 5 degrees** | **67 to 91%** |
| **Cropped by up to 12%** | **51 to 63%** |

## Read this before preparing FairVLMed

On ODIR-5K the rule "0.4 or more is the same picture" fails. Photos of *different* patients are
tied; only 536 of the 611,042 pairs have the same patient number. In the examples looked at, what the
two photos share is the round black border.
Groups join through common members, so they grow with the sample:

| ODIR-5K images | 100 | 500 | 1,000 | 2,000 | 8,000 |
|---|---|---|---|---|---|
| Largest group | 27 | 147 | 389 | 790 | 3,756 |

This errs on the safe side for leakage, but it costs data: where a dataset has published splits,
every training record in a group with a test record is set aside.

FairVLMed uses laser scans, which should not have that border, so it may behave better. This has not been
measured. A 500-record preflight that keeps 406 records is a reason to look first. The check below
prepares nothing:

```powershell
& $py tools\mmed.py benchmark-duplicates fairvlmed --sizes 500 2000 9000 --reference-up-to 500
```

Look at the number of pairs and the largest group. If the group grows like the one above, the
threshold or the outline needs a decision of its own. It was deliberately not changed here.

## Using it for all datasets

`prepare` uses it by itself. Nothing is specific to one dataset; a new adapter gets it for free.

```powershell
& $py tools\mmed.py prepare                          # all datasets in mmed.toml
& $py tools\mmed.py duplicates                       # the same picture in two datasets
& $py tools\mmed.py prepare iu-xray --exhaustive     # with the slow reference instead
```

- **Fingerprints** of all datasets are in one file, `<home>\fingerprints\outlines.sqlite` (about
  13 KB per image), found by the image's checksum. Preparing more records later, or again, only
  computes what is new. Each entry has its own checksum and names the outline, NumPy and Pillow
  versions; after an update it is computed again. The file can be deleted at any time.
- **Within a dataset**, grouping, splits, quarantine and the split manifest are as before. On the
  four stand-in datasets the records and manifests are byte for byte those of the old code. The
  report has two new fields: `near_duplicate_search` and `largest_group`.
- **Between datasets**, `duplicates` compares the prepared records and writes
  `<home>\duplicates\across_datasets.json`. It works on datasets that are already prepared and
  changes none of their files.
- **New behaviour of `index`:** with more than one dataset it runs this check first. If a training
  picture is also a validation or test picture of another dataset, an index over several datasets
  leaves it out, together with its group. `index` says so, and `index.json` lists the records
  under `across_datasets`. The domain detector and the minimum scores do not use them either.
  An index over one dataset still has them. Rebuild indexes that were made before this check.

## Is it safe against leakage?

- The fast search does not lose pairs that the reference finds. That rests on the derivation in
  `lag_floor()` and on the comparison above, not on a sample alone. Rounding is allowed for with a
  margin at least ten times the error that the tests accept.
- The reference is not a complete leakage check. It misses many turned and cropped copies, and it
  does not recognise a second photo of the same patient or lesion. Of the 460 HAM10000 pairs, 246
  show the same lesion, but the full set of 10,015 has 3,207 same-lesion pairs. Patient, study and
  article numbers stay necessary; where a dataset has none (FairVLMed has no patient number), this
  remains a gap.
- A few pairs are ties by chance, also between domains: 9 of 72 million skin-retina pairs.
- FairVLMed, IU-Xray and PMC-OA have not been run. `benchmark-duplicates` repeats the comparison on
  your own images and returns an error code if the results differ.

## Larger collections

Four datasets with 9,000 images each are about 650 million pairs: roughly 30 minutes to 3 hours on
the two cores used here, depending on the images. 100,000 images would take many hours. The
matrix products would run well on a GPU, but that is not implemented. If the threshold is ever
raised, the search gets faster, because the tests then discard more.

Tests: `m1/tests/test_duplicates.py`. They include pairs built to lie exactly on the threshold, a
second derivation of the lag floor, and splits that must match the reference's byte for byte.

Test images: ODIR-5K from `github.com/saurabhr120/VisionCare` at `72cd36c` (no licence stated there)
and HAM10000 from the pinned copy in the acquisition manifest. Neither is in this repository.
