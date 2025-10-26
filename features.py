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


def folds(y, n=5):
    from sklearn.model_selection import StratifiedKFold
    if set(y) != {0, 1} or min(np.bincount(y)) < n:
        raise ValueError("each fold needs both classes")
    split = StratifiedKFold(n, shuffle=True, random_state=46)
    return list(split.split(np.zeros(len(y)), y))


def model():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return make_pipeline(StandardScaler(), SVC(kernel="linear", C=1))


def validate(x, y, partitions):
    results = []
    for train, valid in partitions:
        if np.intersect1d(train, valid).size:
            raise ValueError("training and validation overlap")
        fitted = model().fit(x[train], y[train])
        results.append(score(y[valid], fitted.predict(x[valid]))["tss"])
    return dict(folds=results, mean=float(np.mean(results)), sd=float(np.std(results)))


CHANNELS = {"stable": [0], "proxy": [1], "both": [0, 1]}


def leaders(results):
    best = max(row["mean"] for row in results.values())
    return sorted(k for k, row in results.items() if row["mean"] == best)


def compare(n=5):
    x, y = sample(44, 1)
    partitions = folds(y, n)
    return {name: validate(x[:, cols], y, partitions) for name, cols in CHANNELS.items()}


def sensitivity():
    reports = {}
    for n in (5, 10):
        rows = compare(n)
        reports[str(n)] = dict(models=rows, leaders=leaders(rows))
    return reports


def stress(seed):
    x, y = sample(44, 1)
    fitted = {k: model().fit(x[:, cols], y) for k, cols in CHANNELS.items()}
    result = {}
    for coupling in (1, 0, -1):
        shifted, truth = sample(seed, coupling)
        result[str(coupling)] = {
            k: score(truth, fitted[k].predict(shifted[:, cols]))["tss"]
            for k, cols in CHANNELS.items()}
    return result


def summarize(values):
    return dict(median=float(np.median(values)), wins=sum(v > 0 for v in values),
                ties=values.count(0), losses=sum(v < 0 for v in values))


def paired():
    by_seed = {str(i): stress(i) for i in range(50, 70)}
    report = {}
    for key in ("1", "0", "-1"):
        differences = {k: v[key]["both"] - v[key]["stable"] for k, v in by_seed.items()}
        report[key] = dict(delta=differences, **summarize(list(differences.values())))
    return report


def run():
    return dict(validation=sensitivity(), stress=stress(45), paired=paired())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
