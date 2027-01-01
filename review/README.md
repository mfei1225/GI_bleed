# GI-bleed review

Browser page for a finished scoring run. It reads the CSVs the models already wrote. It does not run the networks and does not need a GPU.

```bash
pip install -r requirements.txt
python review.py \
  --results /data/site/results \
  --data /data/site/preprocessed \
  --cap 33
```

Open the URL it prints. Default address is `127.0.0.1` port `8765`. From another computer, add `--host 0.0.0.0`.

## Code to copy

Send this folder. Nothing else in the repository is required.

```
review/
  review.py            the server
  index.html           the page
  requirements.txt     numpy, pillow, pydicom
  README.md
```

## Files the page reads

`--results` is the inference output folder. `--data` is the preprocessing folder inference was given.

```
/data/site/results/
  slices.csv           required
  boxes.csv            optional, detector boxes on the scan
  scores.csv           optional, one score per study

/data/site/preprocessed/
  slices/              required to see the scan
    <Subject>/<Accession>/
      Venous/0000.dcm
      NonCon/0000.dcm
      Arterial/0000.dcm
  gi_occupancy.json    only if scores.csv is missing
```

`slices.csv` alone draws the scatter and the slice curves. `scores.csv` supplies the patient numbers when it is present. If it is missing, the page computes the same scores as aggregation: noisy-OR of the top 8 GI-slice MaxViT probabilities, mean of the top 10 GI-slice detector scores, and `0.4 * rank(MaxViT) + 0.6 * rank(detector)`. In that case it reads `gi_occupancy.json` from `--data`. A subject missing from that file keeps every slice.

Boxes are drawn in the pixel space of the venous DICOM. The three phases use the soft-tissue window, −160 to 240 HU.

NIfTI volumes, segmentation masks, and the volume cache are not read.

### slices.csv

One row per scored slice.

| Column | Meaning |
|---|---|
| `Subject` | Patient id. Must match the folder name under `slices/`. |
| `Accession` | Study id. Must match the folder name under that subject. |
| `nz` | Slices in the venous volume |
| `z` | Slice index. `2` is `0002.dcm`. |
| `maxvit_prob` | MaxViT extravasation probability |
| `detector_score` | Highest box score on that slice |

### boxes.csv

One row per detection. Omit the file and the page still runs, without overlays.

| Column | Meaning |
|---|---|
| `Subject`, `Accession`, `z` | Which slice |
| `fold` | Checkpoint, 0–4. The page draws the fold with the highest box on that slice. |
| `label` | Class id. 1 is the bleed class. |
| `score` | Box score |
| `x_min`, `y_min`, `x_max`, `y_max` | Corners in pixels of the venous DICOM. `x` runs across, `y` runs down. |

### scores.csv

One row per study. Written by aggregation.

| Column | Meaning |
|---|---|
| `Subject`, `Accession` | Study |
| `nz` | Slices in the venous volume |
| `n_scored` | GI slices that entered the patient score |
| `gi_z` | Those slice indexes, separated by spaces |
| `maxvit_max_slice` | Highest MaxViT slice probability |
| `maxvit_score` | Noisy-OR of the top 8 |
| `detector_score` | Mean of the top 10 detector slice scores |
| `blend_rank` | `0.4 * rank(MaxViT) + 0.6 * rank(detector)`. Rank 1 is the lowest study. |
| `blend_score` | `blend_rank` divided by the number of studies |

### gi_occupancy.json

Used only when `scores.csv` is absent. One entry per subject:

```json
{"1001": {"acc": "ACC100", "nz": 320, "z0": 0, "gi_z": [40, 41], "n_gi": 2}}
```

`gi_z` uses the same index as `0000.dcm`.

## Optional files

These are not model output. Skip them and every study is drawn the same color, with no report.

```bash
python review.py \
  --results /data/site/results \
  --data /data/site/preprocessed \
  --labels /data/site/labels.csv \
  --reports /data/site/reports.csv
```

`labels.csv`:

| Column | Meaning |
|---|---|
| `Subject` | Same id as `slices.csv` |
| `label` | `1` bleed, `0` control. Also accepts `bleed` / `control`. |
| `Accession` | Optional. Use it when one subject has more than one study. |

`reports.csv`:

| Column | Meaning |
|---|---|
| `Accession` | Same id as `slices.csv` |
| `report` | Report text. A column named `Report Text` is also accepted. |
