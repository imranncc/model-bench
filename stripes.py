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


def pixels(x):
    return x.reshape(len(x), -1)


def dense(transform, alpha):
    from sklearn.neural_network import MLPClassifier
    (x, y), _, (u, truth) = split()
    net = MLPClassifier((8,), solver="lbfgs", alpha=alpha, random_state=49, max_iter=1000)
    net.fit(transform(x), y)
    return dict(train=score(y, net.predict(transform(x)))["tss"],
                unseen=score(truth, net.predict(transform(u)))["tss"])


def edges(tiles):
    return np.column_stack([np.abs(np.diff(tiles, axis=d)).mean(axis=(1, 2))
                            for d in (1, 2)])
