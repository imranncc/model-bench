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


def design(x):
    x = np.asarray(x, float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or x.std() == 0:
        raise ValueError("need varying finite inputs")
    return np.column_stack([np.ones(len(x)), (x-x.mean())/x.std()])


def physical(x, b):
    slope = b[1]/np.std(x)
    return np.array([b[0] - slope*np.mean(x), slope])


def least_squares(x, y):
    errors(y, x)
    return physical(x, np.linalg.lstsq(design(x), y, rcond=None)[0])


def descent(x, y, rate=0.25, steps=120):
    errors(y, x)
    if not 0 < rate < 2 or not isinstance(steps, int) or steps < 1:
        raise ValueError("unstable rate or invalid iteration count")
    z = design(x)
    beta = np.zeros(2)
    for _ in range(steps):
        beta -= rate * z.T @ (z @ beta - y) / len(x)
    return physical(x, beta)


def grid(x, y):
    exact = least_squares(x, y)
    return {f"{rate}/{steps}": float(abs(descent(x, y, rate, steps)-exact).max())
            for rate in (0.01, 0.25, 1.5) for steps in (1, 120)}


def curve(x, y, query, penalty=0):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    errors(y, x)
    design(x)
    model = make_pipeline(PolynomialFeatures(2, include_bias=False),
                          StandardScaler(), Ridge(alpha=penalty))
    model.fit(np.asarray(x)[:, None], y)
    return model.predict(np.asarray(query)[:, None])


def compare(x, y):
    train, test = x[:180], x[180:]
    intercept, slope = descent(train, y[:180])
    forecasts = {"linear": intercept + slope*test}
    for k in (0, 10):
        forecasts[f"quadratic_{k}"] = curve(train, y[:180], test, k)
    return {key: errors(y[180:], pred) for key, pred in forecasts.items()}


def select(x, y):
    # Validation uses the last 40 development rows. Keep the final 60 hidden.
    losses = {k: errors(y[140:180], curve(x[:140], y[:140], x[140:180], k))["rmse"]
              for k in (0, 1, 10, 100)}
    chosen = min(losses, key=losses.get)
    prediction = curve(x[:180], y[:180], x[180:], chosen)
    return dict(penalty=chosen, validation={str(k): v for k, v in losses.items()},
                holdout=errors(y[180:], prediction))


def repetitions():
    gains = []
    for seed in range(50, 70):
        results = compare(*readings(seed))
        gains.append(results["quadratic_0"]["rmse"] - results["quadratic_10"]["rmse"])
    return dict(gains=gains, wins=sum(g > 0 for g in gains),
                median=float(np.median(gains)))


def run():
    x, y = readings()
    return dict(mean=baseline(x, y), gap=grid(x[:180], y[:180]),
                models=compare(x, y), selection=select(x, y), repeated=repetitions())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
