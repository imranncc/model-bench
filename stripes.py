"""Spatial generalization on generated monochrome tiles."""
import json
import numpy as np
from boundary import score


def images(seed, positions, noise=0.22):
    if not len(positions) or not set(positions) <= set(range(8)):
        raise ValueError("invalid positions")
    rng = np.random.default_rng(seed)
    labels = np.arange(240) % 2
    tiles = rng.normal(0, noise, (len(labels), 8, 8))
    for tile, label in zip(tiles, labels):
        view = tile.T if label else tile
        view[rng.choice(positions), :] += 1
    return tiles, labels


def split():
    return images(47, [1, 2, 3]), images(73, [1, 2, 3]), images(48, [4, 5, 6])
