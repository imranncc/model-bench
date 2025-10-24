"""Paired feature comparisons across controlled changes in a proxy."""
import json
import numpy as np
from boundary import score


def sample(seed, coupling):
    if not np.isfinite(coupling):
        raise ValueError("invalid coupling")
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=400)
    stable = latent + rng.normal(size=400)
    proxy = coupling*latent + rng.normal(scale=0.35, size=400)
    return np.column_stack([stable, proxy]), (latent > 0).astype(int)
