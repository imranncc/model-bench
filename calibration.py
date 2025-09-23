"""Measure calibration error in the original output units."""
import json
import numpy as np


def readings(seed=41):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, 240)
    return x, 8 + 2*x + 0.7*x**2 + rng.normal(0, 0.4, len(x))


def errors(y, prediction):
    y, p = np.asarray(y, float), np.asarray(prediction, float)
    if (y.ndim != 1 or not len(y) or y.shape != p.shape
            or not np.isfinite([y, p]).all()):
        raise ValueError("expected aligned finite vectors")
    delta = y - p
    return dict(rmse=float(np.sqrt(np.mean(delta**2))),
                mae=float(np.mean(abs(delta))))


def baseline(x, y):
    return errors(y[180:], np.full(len(x)-180, y[:180].mean()))
