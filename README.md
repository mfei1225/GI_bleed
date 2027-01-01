# GI-bleed share, 1 mm neighbors, top-10 detector

This folder is the sendable pipeline for the 1 mm, 5-slice models. Copy the whole folder. The weights are not included.

The volumes are not resampled to 1 mm. Preprocessing keeps each study on the acquired axial grid and writes the slice position, in millimetres, to `ipp_map.json`. Inference and training pick the acquired slice nearest to −2, −1, 0, +1, and +2 mm. The ends of a volume repeat the last available slice. A missing position map falls back to neighboring slice indexes.

```
preprocessing/   register, segment, export slices, GI occupancy, optional volume cache
training/        the MaxViT and detector recipe that matches inference
inference/       MaxViT and detector slice scores
aggregation/     one score per study from every GI slice
metrics/         AUC for those study scores
review/          browser dashboard for those scores
protocol/        DICOM header extract, plus the train and test comparison
```

Run preprocessing, inference, aggregation, and metrics in that order. Training writes the checkpoints that inference loads. Review is optional and does not need a GPU. Each subfolder has its own README.

Use `--stride 1` and both models. `inference/infer.py` writes `inference.json` with the checkpoint hashes, channel order, offsets, stride, and precision.

To look at the scored studies:

```bash
python review/review.py --results /data/site/results --data /data/site/preprocessed
```

## Patient score

GI slices are those where colon, small bowel, duodenum, stomach, or esophagus has at least 50 voxels. A coarser organ mask is resampled onto the venous volume before that count, so the slice index matches `0000.dcm`. A subject with no mask keeps every slice.

The reported comparison scores every GI slice. A bleed can occupy only a few slices, so the patient score uses the whole GI stack. Inference stays on the acquired slice spacing.

- MaxViT: noisy-OR of the top 8 GI slice probabilities.
- Detector: mean of the 10 highest GI slice scores.
- Blend: `0.4 * rank(MaxViT) + 0.6 * rank(detector)`, then divided by the number of studies. Rank 1 is the lowest score in that file.

On the locked 38/38 test set, scoring every GI slice:

| Score | AUC |
|---|---:|
| Detector | 0.882 |
| MaxViT | 0.861 |
| 40/60 rank blend | 0.912 |

On that set, controls had a median of 190 GI slices and bleeds had 282. GI coverage length was similar. The slice-count difference follows thinner reconstructions in the bleed group.

The previous share used every GI slice, the mean of the 5 highest detector slices, and a 0.7 MaxViT weight. The original share used the mean of detector slices above 0.1.
