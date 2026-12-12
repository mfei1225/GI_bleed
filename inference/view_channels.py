"""Channel packing shared by five-view training and inference."""

import numpy as np


def pack_ncdiff(
    venous: np.ndarray,
    noncon: np.ndarray | None,
    arterial: np.ndarray | None,
    nc_ok: bool,
    art_ok: bool,
    six_channel_views: bool = False,
) -> np.ndarray:
    """Pack V−NC, V, A−NC, optionally followed by NC, A, V−A."""
    v = np.asarray(venous, dtype=np.float32)
    missing = np.zeros_like(v)
    nc = np.asarray(noncon, dtype=np.float32) if nc_ok else missing
    a = np.asarray(arterial, dtype=np.float32) if art_ok else missing

    vnc = np.clip((v - nc) * 0.5 + 0.5, 0.0, 1.0) if nc_ok else missing
    anc = np.clip((a - nc) * 0.5 + 0.5, 0.0, 1.0) if nc_ok and art_ok else missing
    channels = [vnc, v, anc]
    if six_channel_views:
        va = np.clip((v - a) * 0.5 + 0.5, 0.0, 1.0) if art_ok else missing
        channels.extend((nc, a, va))
    return np.stack(channels, axis=-1)
