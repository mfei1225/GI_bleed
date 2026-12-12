"""MaxViT extravasation head for the 1 mm, 5-slice checkpoints.

The encoder still sees one 3-channel difference image. The checkpoints
run that encoder on five views (offsets −2, −1, 0, +1, +2 mm), optionally mix
their pooled features with self-attention, and combine their class-1 logits
with a learned Linear(5, 1). ``forward`` returns the sigmoid of the fused logit.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

if __package__:
    from .view_attention import ViewAttention
else:
    from view_attention import ViewAttention

N_VIEWS = 5


def _gem(x: torch.Tensor, p: float = 3.0, eps: float = 1e-6) -> torch.Tensor:
    return F.avg_pool2d(x.clamp(min=eps).pow(p), (x.size(-2), x.size(-1))).pow(1.0 / p)


class BleedModel(nn.Module):
    def __init__(self, n_views: int = N_VIEWS, view_attention: bool = False, channels_per_view: int = 3):
        super().__init__()
        self.n_views = int(n_views)
        self.channels_per_view = channels_per_view
        self.encoder = timm.create_model(
            "maxvit_tiny_tf_512",
            pretrained=False,
            num_classes=0,
            global_pool="",
            drop_path_rate=0.1,
            in_chans=channels_per_view,
        )
        self.dropout = nn.Dropout(0.1)
        self.logits = nn.Linear(self.encoder.num_features, 11)
        self.view_attention = ViewAttention(self.encoder.num_features, self.n_views) if view_attention else None
        self.fuse = nn.Linear(self.n_views, 1, bias=True)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)
        with torch.no_grad():
            self.fuse.weight[0, self.n_views // 2] = 1.0

    def view_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Class-1 logit for each of the ``n_views`` stacked difference images.

        ``x`` is (B, channels_per_view * n_views, H, W), views packed as
        ncdiff(z−2) ‖ ncdiff(z−1) ‖ ncdiff(z) ‖ ncdiff(z+1) ‖ ncdiff(z+2).
        """
        b, c, h, w = x.shape
        n = self.n_views
        channels = self.channels_per_view
        if c != channels * n:
            raise ValueError(f"expected {channels * n} channels ({n} views), got {c}")
        flat = x.reshape(b * n, channels, h, w)
        features = self.dropout(_gem(self.encoder(flat))[:, :, 0, 0])
        if self.view_attention is not None:
            features = self.view_attention(features.reshape(b, n, -1)).flatten(0, 1)
        return self.logits(features)[:, 1].view(b, n)

    def logit(self, x: torch.Tensor) -> torch.Tensor:
        return self.fuse(self.view_logits(x)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logit(x))


def load_bleed_model(path: str | Path, device: torch.device) -> BleedModel:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    view_attention = raw.get("view_attention") if isinstance(raw, dict) else None
    has_attention = view_attention is not None or "view_attention.position" in state
    stem_weight = state.get("encoder.stem.conv1.weight")
    channels = stem_weight.shape[1] if stem_weight is not None else 3
    if channels not in (3, 6):
        raise ValueError(f"{path}: expected 3 or 6 channels per view, got {channels}")
    model = BleedModel(view_attention=has_attention, channels_per_view=channels)
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [
        k for k in missing
        if not k.startswith("fuse.")
        and not (view_attention is not None and k.startswith("view_attention."))
        and not k.endswith("num_batches_tracked")
    ]
    if bad or unexpected:
        raise RuntimeError(f"{path}: missing={bad[:8]} unexpected={list(unexpected)[:8]}")
    fuse = raw.get("fuse") if isinstance(raw, dict) else None
    if fuse is not None:
        model.fuse.load_state_dict(fuse)
    if view_attention is not None:
        model.view_attention.load_state_dict(view_attention)
    model.eval().to(device)
    return model
