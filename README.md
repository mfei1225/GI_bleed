# GI-bleed share, 1 mm neighbors, top-10 detector

This folder is the sendable pipeline for the 1 mm, 5-slice models. Copy the whole folder. The weights are not included.

The volumes are not resampled to 1 mm. Preprocessing keeps each study on the acquired axial grid and writes the slice position, in millimetres, to `ipp_map.json`. Inference and training pick the acquired slice nearest to −2, −1, 0, +1, and +2 mm. The ends of a volume repeat the last available slice. A missing position map falls back to neighboring slice indexes.

```
preprocessing/   register, segment, export slices, GI occupancy, optional volume cache
training/        the MaxViT and detector recipe that matches inference
inference/       MaxViT and detector slice scores
aggregation/     one score per study, same GI slice count in every study
metrics/         AUC for those study scores
review/          browser dashboard for those scores
protocol/        DICOM header extract, plus the train and test comparison
```

Run preprocessing, inference, aggregation, and metrics in that order. Training writes the checkpoints that inference loads. Review is optional and does not need a GPU. Each subfolder has its own README.

Use `--stride 1` and both models. `inference/infer.py` writes `inference.json` with the checkpoint hashes, channel order, offsets, stride, and precision.

To look at the scored studies:

```bash
python review/review.py --results /data/site/results --data /data/site/preprocessed --cap 33
```

## Patient score

GI slices are those where colon, small bowel, duodenum, stomach, or esophagus has at least 50 voxels. A coarser organ mask is resampled onto the venous volume before that count, so the slice index matches `0000.dcm`. A subject with no mask keeps every slice.

The reported comparison keeps the same number of GI slices in every study. The locked test set used 33, the smallest GI count in that set. The same cap is applied to bleeds and controls. `--cap` selects evenly spaced GI slices. A study with fewer GI slices than the cap keeps the slices it has.

- MaxViT: noisy-OR of the top 8 kept slice probabilities.
- Detector: mean of the 10 highest kept slice scores.
- Blend: `0.4 * rank(MaxViT) + 0.6 * rank(detector)`, then divided by the number of studies. Rank 1 is the lowest score in that file.

On the locked 38/38 test set, with 33 GI slices in every study:

| Score | AUC |
|---|---:|
| Detector | 0.807 |
| MaxViT | 0.810 |
| 40/60 rank blend | 0.841 |

Slice count alone no longer separates the two groups. On the original stacks, where controls had a median of 190 GI slices and bleeds had 282, the same blend AUC was 0.912.

A correlation-regularized ensemble was fit on 139 training studies that had GI masks, each scored on 33 GI slices. The correlation matrix was rebuilt inside each fold. Combining the equal-slice detector and MaxViT scores gave test AUC 0.844, against 0.842 for the fixed 40/60 blend on that same test set. Adding the other equal-slice replay scores did not raise the test AUC.

The previous share used every GI slice, the mean of the 5 highest detector slices, and a 0.7 MaxViT weight. The original share used the mean of detector slices above 0.1.
