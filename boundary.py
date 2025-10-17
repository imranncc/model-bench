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


def score(y, predicted):
    c = counts(y, predicted)
    positive = c["tp"] + c["fn"]
    negative = c["tn"] + c["fp"]
    if not positive or not negative:
        raise ValueError("both truth classes required")
    hit = c["tp"]/positive
    reject = c["tn"]/negative
    return dict(accuracy=(c["tp"]+c["tn"])/len(y), sensitivity=hit,
                specificity=reject, tss=hit + reject - 1)


def readings(seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(600, 2))
    y = (x[:, 0] + 0.7*x[:, 1] + rng.normal(size=len(x)) > 1).astype(int)
    return x, y


def split(x, y):
    from sklearn.preprocessing import StandardScaler
    if x.shape != (600, 2) or y.shape != (600,) or not np.isfinite(x).all():
        raise ValueError("expected 600 complete readings and targets")
    scale = StandardScaler().fit(x[:360])
    return np.split(scale.transform(x), [360, 480]), np.split(y, [360, 480])


def references(train, labels, test):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    fisher = LinearDiscriminantAnalysis().fit(train, labels)
    return dict(always_zero=np.zeros(len(test)), fisher=fisher.predict(test))


def predict(x, w):
    return (x @ w[:-1] + w[-1] >= 0).astype(int)


def epochs(x, y):
    w = np.zeros(x.shape[1]+1)
    rng = np.random.default_rng(43)
    for _ in range(40):
        for i in rng.permutation(len(x)):
            sign = 2*int(y[i])-1
            if sign * (x[i] @ w[:-1] + w[-1]) <= 0:
                w[:-1] += sign*x[i]
                w[-1] += sign
        yield w.copy()


def pocket(train, labels, valid, truth):
    history = list(epochs(train, labels))
    skills = [score(truth, predict(valid, w))["tss"] for w in history]
    best = int(np.argmax(skills))
    return best+1, history[best], history[-1]


def evaluate(x, y):
    (train, valid, test), (labels, validation, truth) = split(x, y)
    epoch, saved, last = pocket(train, labels, valid, validation)
    predictions = references(train, labels, test)
    predictions.update(last=predict(test, last), pocket=predict(test, saved))
    return dict(epoch=epoch, coefficients=saved.tolist(),
                scores={k: score(truth, v) for k, v in predictions.items()},
                counts={k: counts(truth, v) for k, v in predictions.items()})


def costs(results, miss):
    if not np.isfinite(miss) or miss < 0:
        raise ValueError("invalid miss cost")
    return {k: c["fp"] + miss*c["fn"] for k, c in results.items()}


def run():
    result = evaluate(*readings())
    result["cost"] = {str(m): costs(result["counts"], m) for m in (1, 5, 20)}
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
