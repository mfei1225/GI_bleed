# GI-bleed metrics

This folder scores a finished `scores.csv`. It does not train, and it does not choose a cutoff on the studies being scored.

```bash
pip install -r requirements.txt
python metrics.py --scores /data/site/results/scores.csv --labels labels.csv
```

`labels.csv` has `Subject` and `label`. `1` is a bleed and `0` is a control.

The reported comparison scores every GI slice. `n_scored` in the summary is the GI slice count of each study. `equal_slices` is true only when every study happened to have that same count.

AUC is the chance that a random bleed scores above a random control. Ties count as one half. The blend AUC uses `blend_score` from the same file.
