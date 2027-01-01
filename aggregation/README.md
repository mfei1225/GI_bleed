# GI-bleed aggregation

This folder turns the slice scores from `inference` into one score per study. It does not run the networks.

`aggregate.py` is the original NumPy-only baseline. For the physical replay
below, keep `preprocessing/` beside `aggregation/` and install:

```bash
pip install -r requirements.txt
```

Python 3.10+.

## Physical replay (research comparison)

Run the same code on both sites. Prefer fresh paired exports (`--models both`,
`--stride 1`, five folds). Old paired exports work if they contain **all**
boxes, in venous DICOM pixels, plus the complete slice scores. A patient score
spreadsheet cannot be used to reconstruct either. Keep `scores.csv` as the
historical baseline.

```bash
python rescore.py --results /data/site/results --data /data/site/preprocessed \
  --out /data/site/results/features.csv --steps 0 2 3
python blend.py --features /data/site/results/features.csv \
  --apply /data/reference/blend.json --out /data/site/results/comparison.csv
```

`rescore.py` requires the venous NIfTI, `seg/` (the default ROI set),
`gi_occupancy.json` and `slices/.../ipp_map.json`. It checks the study,
positions, box-to-slice maximum, and fold settings before scoring. It checks
the grid and resamples masks with nearest neighbors. It removes boxes with
**more than 50%** overlap with the union of solid organs, renal cysts, vessels,
thoracic organs and esophagus. This is the internal exclusion list, distinct
from the GI slice list. Raw exports are preserved. The old internal cache
was filtered in resized detector coordinates, so rounding and the historical
first filter can differ. For a direct comparison, re-export both sites from
the same shared inference version. `removed_here` is the number of boxes
excluded by this pass, not the historical filter.

Each study has one row per target step. `0` keeps native centers. `2` and
`3` select nearest acquired centers at those mm intervals, starting at the
first GI slice. No repeated slices or interpolation. The five input views
around each center are unchanged. `--cap N` additionally limits each stack
to at most N evenly distributed selected centers; shorter stacks remain
shorter. Do not choose N separately by label. `--temperature` controls
normalized log-sum-exp pooling (default 1). Frozen models must match all
three settings.

- `input_top10` vs `detector_top10`: before vs after exclusion at that step.
- `consensus_top10`: mean over folds of the best overlapping box per fold
  (IoU ≥ 0.3; absent folds vote zero), best anchor per slice, then top 10.
- `maxvit_noisy8`: historical classifier rule. `*_logit` averages the top
  10 detector or 8 classifier logits. `*_lse` uses temperature times the log
  of the mean of exponentiated scaled logits. Probabilities clip to
  [1e-6, 1−1e-6] before taking logits.
- `lesion`: best consecutive box track in a forward 10 mm window (at least
  two centers, ≤5.1 mm gap, consecutive IoU ≥0.2). `joint_lesion` weights
  detections by MaxViT on the same slices. `axial_agreement` averages the
  five largest per-slice score products. MaxViT does not localize in-plane.
- `logistic_score`: a cohort-independent experimental score, **not a
  calibrated clinical probability**. Never apply the old rank threshold.
  Fit using only paired training OOF predictions, never UW or the locked set.
  One model is fitted per step, with no selection based on test AUC.

## Equal slice count

The reported scores use one cap for every study. `--cap 33` was the locked test comparison, because 33 was the smallest GI count in that set. Fit any combination weights on training out-of-fold rows scored with that same cap. Do not fit on the locked test set.

```bash
python aggregate.py --results /data/site/results --gi /data/site/preprocessed/gi_occupancy.json --cap 33
python rescore.py --results /data/site/results --data /data/site/preprocessed \
  --out /data/site/results/equal.csv --steps 0 --cap 33
```

`--allow-missing-gi` keeps the full stack when a training mask is missing. Do not use it for the reported comparison. The reported comparison needs a GI mask and the same slice cap for every study.

## What it does

Inference writes one probability per axial slice. This step keeps the GI slices and turns that stack into one number per study.

`gi_occupancy.json` comes from preprocessing. A slice is GI when colon, small bowel, duodenum, stomach, or esophagus has at least 50 voxels. `gi_z` uses the same index as `0000.dcm`. A subject missing from the file keeps every slice. `--cap` then keeps the same number of evenly spaced GI slices in every study.

The locked patient rules, applied to those kept slices, are:

**MaxViT.** Noisy-OR of the top 8 slice probabilities:

```
1 - (1-p1)(1-p2)...(1-p8)
```

A few high slices raise the score. A long stack of low slices does not. If a study has fewer than 8 slices, every slice is used.

**Detector.** Mean of the 10 highest slice scores. If a study has fewer than 10 GI slices, every slice is used.

**Blend.** Rank both patient scores inside this file. Rank 1 is the lowest score and rank n is the highest.

```
blend_rank  = 0.4 * rank(MaxViT) + 0.6 * rank(detector)
blend_score = blend_rank / number of studies
```

`blend_score` is in (0, 1]. It depends on who else is in the file, so score a cohort in one run. Adding a study changes the blend of the studies already there.

There is no yes/no cutoff in this folder. Higher means the study ranks higher in this cohort.

## Input

`slices.csv` inside the results folder from `inference`:

| Column | Meaning |
|---|---|
| `Subject` | Patient id |
| `Accession` | Study |
| `nz` | Slices in the venous volume |
| `z` | Slice index |
| `maxvit_prob` | MaxViT extravasation probability |
| `detector_score` | Highest detector box score on that slice |

`gi_occupancy.json` from `preprocessing`:

```json
{
  "1001": {"acc": "ACC100", "nz": 320, "z0": 0, "gi_z": [40, 41], "n_gi": 2}
}
```

## How to run it

```bash
python aggregate.py \
  --results /data/site/results \
  --gi /data/site/preprocessed/gi_occupancy.json \
  --cap 33
```

## Output

`scores.csv` is written into that same results folder. One row per study:

| Column | Meaning |
|---|---|
| `Subject` | Patient id |
| `Accession` | Study |
| `nz` | Slices in the venous volume, copied from the slice file |
| `n_scored` | GI slices that entered the patient scores |
| `gi_z` | Those slice indexes, same index as `0000.dcm` |
| `maxvit_max_slice` | Highest MaxViT slice probability |
| `maxvit_score` | Noisy-OR of the top 8 |
| `detector_score` | Mean of the 10 highest detector slice scores |
| `blend_rank` | 0.4 MaxViT rank + 0.6 detector rank |
| `blend_score` | `blend_rank` divided by the number of studies |
