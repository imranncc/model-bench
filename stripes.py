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


def patches(x):
    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2))
    return windows.reshape(len(x), 36, 9)


def initial():
    rng = np.random.default_rng(75)
    return rng.normal(0, 0.3, 41)


def objective(theta, windows, y, mask=1, penalty=0):
    # Four shared filters, rectification, spatial mean and one logit per tile.
    kernels = theta[:36].reshape(9, 4)
    head = theta[36:40]
    raw = windows @ kernels
    pooled = np.maximum(raw, 0).mean(axis=1) * mask
    logits = pooled @ head + theta[-1]
    loss = np.mean(np.logaddexp(0, logits) - y*logits) + penalty*(theta[:-1] @ theta[:-1])/2
    residual = (np.exp(-np.logaddexp(0, -logits)) - y)/len(y)
    hidden = residual[:, None]*head*mask
    delta = (raw > 0)*hidden[:, None, :]/windows.shape[1]
    dw = windows.reshape(-1, 9).T @ delta.reshape(-1, 4)
    gradient = np.r_[dw.ravel(), pooled.T @ residual, residual.sum()]
    gradient[:-1] += penalty*theta[:-1]
    return float(loss), gradient, logits


def update(theta, windows, y, rng, dropout, penalty):
    if not 0 <= dropout < 1 or penalty < 0:
        raise ValueError("invalid regularization")
    for ids in np.split(rng.permutation(len(y)), 6):
        keep = (rng.random((len(ids), 4)) >= dropout)/(1-dropout)
        _, gradient, _ = objective(theta, windows[ids], y[ids], keep, penalty)
        theta -= 0.8*gradient
    return theta


def train(training, validation, dropout, penalty, epochs=40, extract=patches):
    x, y = training
    v, truth = validation
    w, u = extract(x), extract(v)
    state, rng = initial(), np.random.default_rng(76)
    losses = []
    best = np.inf
    for epoch in range(1, epochs+1):
        update(state, w, y, rng, dropout, penalty)
        loss = objective(state, u, truth)[0]
        losses.append(loss)
        if loss < best:
            saved, chosen, best = state.copy(), epoch, loss
    return saved, chosen, losses


def trial(dropout, penalty):
    training, validation, (x, y) = split()
    theta, chosen, losses = train(training, validation, dropout, penalty)
    _, _, logits = objective(theta, patches(x), y)
    return dict(epoch=chosen, validation_loss=losses[chosen-1],
                final_loss=losses[-1], unseen=score(y, logits >= 0)["tss"])


def positions(extract, seed):
    train_set, valid_set, _ = split()
    theta, _, _ = train(train_set, valid_set, 0, 0, extract=extract)
    result = {}
    for i in range(1, 7):
        x, y = images(seed, [i])
        logits = objective(theta, extract(x), y)[2]
        result[str(i)] = score(y, logits >= 0)["tss"]
    return result


def circular(x):
    extended = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="wrap")
    windows = np.lib.stride_tricks.sliding_window_view(extended, (3, 3), axis=(1, 2))
    return windows.reshape(len(x), 64, 9)


def boundary_study():
    return {str(seed): {"valid": positions(patches, seed), "circular": positions(circular, seed)}
            for seed in (81, 82, 83)}


def run():
    result = {f"{fn.__name__}_{a}": dense(fn, a) for fn in (pixels, edges) for a in (0.001, 1.0)}
    result["shared"] = {f"drop_{d}_l2_{p}": trial(d, p)
                        for d, p in [(0, 0), (0.25, 0), (0, 0.01), (0.25, 0.01)]}
    result["borders"] = boundary_study()
    result["valid_positions"] = positions(patches, 48)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
