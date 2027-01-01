# GI-bleed training

This folder records the training recipe that matches `inference`. The checkpoints are not in the repository. Train on the preprocessed cache from `preprocessing`, then score with `inference`.

The volumes stay on the acquired slice spacing. Each training example is five views at the acquired slices nearest to −2, −1, 0, +1, and +2 mm, read from `ipp_map.json`. The ends of a volume repeat the last slice.

## MaxViT

`maxvit_tiny_tf_512` sees one 3-channel difference image per view:

- channel 0 = (venous − non-contrast + 1) / 2
- channel 1 = venous
- channel 2 = (arterial − non-contrast + 1) / 2

The five view logits are fused by a linear layer. The head stays the 11-class injury head, and the loss uses the extravasation class. Train five folds. A training study is scored only by the fold that held it out. The locked test study is the average of the five folds.

Pixel values use the soft-tissue window from −160 to 240 HU, scaled to [0, 1]. A missing phase contributes zeros on the channels that need it.

## Detector

Faster R-CNN with a ResNet-50 feature pyramid. The input is 15 channels: five slices for venous, non-contrast, and arterial, in that order. Train five folds on the same split as MaxViT. Boxes are written in the original venous slice pixels.

## After training

`inference` writes one score per slice. `aggregation` keeps the GI slices and, for the reported comparison, keeps the same number of those slices in every study. `metrics` then computes AUC. Do not choose the slice count from the labels, and do not fit a cutoff on the locked test set.
