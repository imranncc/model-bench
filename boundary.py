"""Audit decisions made under class imbalance."""
import json
import numpy as np


def counts(y, predicted):
    y, p = np.asarray(y), np.asarray(predicted)
    if (y.ndim != 1 or y.shape != p.shape or not len(y)
            or not set(y) <= {0, 1} or not set(p) <= {0, 1}):
        raise ValueError("expected aligned binary predictions")
    return dict(tp=int(((y == 1) & (p == 1)).sum()),
                fn=int(((y == 1) & (p == 0)).sum()),
                fp=int(((y == 0) & (p == 1)).sum()),
                tn=int(((y == 0) & (p == 0)).sum()))
