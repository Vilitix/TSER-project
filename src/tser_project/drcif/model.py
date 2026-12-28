"""Arthur.ipynb's DrCIF, with explicit seeds and optional feature ablations."""

import numpy as np
from aeon.transformations.collection.feature_based import Catch22
from joblib import delayed
from scipy.stats import iqr
from sklearn.tree import DecisionTreeRegressor

SIZES = (10, 25, 50, 100, 200, 500)
MODES = ("DrCIF", "Stats7", "Catch22Only")


def representations(X):
    n = 1 << (X.shape[-1] - 1).bit_length()
    return X, np.abs(np.fft.rfft(X, n=n, axis=-1)[..., :-1]), np.diff(X, axis=-1)


def sample_intervals(views, rng):
    intervals = []
    for i, view in enumerate(views):
        _, d, m = view.shape
        for _ in range(4 + int(np.sqrt(d * m) / 3)):
            channel = rng.integers(d)
            length = rng.integers(3, m // 2 + 1)
            start = rng.integers(m - length + 1)
            intervals.append((i, channel, start, start + length))
    return intervals


def interval_features(segment, feature_ids):
    def slope(x):
        t = np.arange(x.shape[1], dtype=float)
        t -= t.mean()
        return (x @ t) / (t @ t)

    stats = (np.mean, np.std, slope, np.median, iqr, np.min, np.max)
    result = np.empty((len(segment), len(feature_ids)))
    mask = feature_ids < 22
    if mask.any():
        x = segment.copy()
        constant = np.std(x, axis=1) <= 1e-7
        x[constant] = x[constant].mean(axis=1, keepdims=True)
        catch = Catch22(features=feature_ids[mask].tolist())
        result[:, mask] = catch.fit_transform(x[:, None, :])
    for j, i in enumerate(feature_ids):
        if i >= 22:
            result[:, j] = slope(segment) if i == 24 else stats[i - 22](segment, axis=1)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def transform(views, intervals, feature_ids):
    return np.concatenate([
        interval_features(views[i][:, c, start:stop], feature_ids)
        for i, c, start, stop in intervals
    ], axis=1)


def single_tree(train, test, y, intervals, ids, seed):
    tree = DecisionTreeRegressor(random_state=seed, criterion="absolute_error")
    tree.fit(transform(train, intervals, ids), y)
    return tree.predict(transform(test, intervals, ids))


def plans(views, seed, mode):
    # Always draw the baseline IDs so all variants use exactly the same intervals.
    rng = np.random.default_rng(seed)
    alt = np.random.default_rng([seed, 1])
    for _ in range(SIZES[-1]):
        ids = rng.choice(29, size=10, replace=False)
        intervals = sample_intervals(views, rng)
        if mode == "Stats7":
            ids = np.arange(22, 29)
        elif mode == "Catch22Only":
            ids = alt.choice(22, size=10, replace=False)
        yield intervals, ids


def forest(pool, train, test, y, seed, mode):
    predictions = pool(
        delayed(single_tree)(train, test, y, intervals, ids, seed)
        for intervals, ids in plans(train, seed, mode)
    )
    cumulative = np.cumsum(predictions, axis=0)
    return {k: cumulative[k - 1] / k for k in SIZES}
