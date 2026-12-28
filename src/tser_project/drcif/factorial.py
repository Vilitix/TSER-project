"""Paired study of DrCIF forest size, training size and descriptors per interval."""
import argparse
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.tree import DecisionTreeRegressor

from benchmark import ROOT, load_data, save, split_indices
from model import SIZES, interval_features, plans

OUT = ROOT / "output/drcif_factors"
NAMES = ("DailyOilGasPrices", "BitcoinSentiment", "DhakaHourlyAirQuality", "ParkingBirmingham_eq")
COUNTS = (32, 64, 128)
WIDTHS = (5, 10, 20)
GRID = list(product(COUNTS, WIDTHS))
EXTENDED = [(256, 10), (512, 10), (1024, 10)]


def cache_features(pool, views):
    # Only for short series. All 29 statistics are per case and target-free.
    intervals = [(i, c, start, start + length)
                 for i, v in enumerate(views)
                 for c in range(v.shape[1])
                 for length in range(3, v.shape[-1] // 2 + 1)
                 for start in range(v.shape[-1] - length + 1)]
    blocks = pool(delayed(interval_features)(views[i][:, c, a:b], np.arange(29))
                  for i, c, a, b in intervals)
    return np.vstack([b.T for b in blocks]), {iv: j*29 for j, iv in enumerate(intervals)}


def column_plans(views, seed, offsets):
    """Preserve Arthur's 10 original draws, nesting 5 and 20 around them."""
    extra = np.random.default_rng([seed, 129])
    for intervals, ids in plans(views, seed, "DrCIF"):
        remaining = np.setdiff1d(np.arange(29), ids)
        ordered = np.r_[ids, extra.choice(remaining, 10, replace=False)]
        yield np.array([offsets[iv] for iv in intervals])[:, None] + ordered


def tree_grid(cache, columns, train, test, y, seed, grid):
    # A row corresponds to one matched configuration, with the same intervals.
    votes = []
    for n, width in grid:
        cols = columns[:, :width].ravel()
        tr = train[:n]
        tree = DecisionTreeRegressor(random_state=seed, criterion="absolute_error")
        train_x = cache[np.ix_(cols, tr)].T
        test_x = cache[np.ix_(cols, test)].T
        tree.fit(train_x, y[tr])
        votes.append(tree.predict(test_x))
    return np.array(votes)


def evaluate(pool, name, views, y, n_train, cache, offsets, seed, grid):
    tr, te = split_indices(n_train, len(y), seed)
    # Nested random subsets, even when the archive's original order is structured.
    train = np.random.default_rng([seed, 467]).permutation(tr)
    cols = list(column_plans(views, seed, offsets))
    pred = np.array(pool(delayed(tree_grid)(cache, c, train, te, y, seed, grid)
                         for c in cols))
    assert pred.shape == (500, len(grid), len(te)) and np.isfinite(pred).all()
    cumulative = np.cumsum(pred, axis=0)
    for i, (n, width) in enumerate(grid):
        row = dict(Dataset=name, Resample=seed, Train=n, Features=width,
                   Columns=width*len(cols[0]), Test=len(te), TargetSD=y[te].std(),
                   V=pred[:, i].var(axis=0, ddof=1).mean(),
                   EarlyV=pred[:100, i].var(axis=0, ddof=1).mean())
        for size in SIZES:
            error = cumulative[size-1, i]/size - y[te]
            row[f"RMSE_{size}"] = np.sqrt(np.mean(error**2))
        yield row


def main(args):
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / "splits.csv"
    records = pd.read_csv(file, float_precision="round_trip").to_dict("records") if file.exists() else []
    done = {(r["Dataset"], r["Resample"], r["Train"], r["Features"]) for r in records}
    with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(n_jobs=args.jobs) as pool:
        for name in args.datasets:
            views, y, n_train = load_data(name)
            grid = GRID + [(n, f) for n, f in EXTENDED if n <= n_train]
            cache = None
            for seed in range(args.splits):
                pending = [(n, w) for n, w in grid if (name, seed, n, w) not in done]
                if not pending:
                    continue
                start = perf_counter()
                if cache is None:
                    cache, offsets = cache_features(pool, views)
                    print(name, "intervals", len(offsets), flush=True)
                records.extend(evaluate(pool, name, views, y, n_train, cache, offsets, seed, pending))
                done.update((name, seed, n, w) for n, w in pending)
                save(pd.DataFrame(records), file)
                print(f"{name} split {seed}: {len(pending)} forests in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=NAMES, default=NAMES)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--splits", type=int, default=10, choices=range(1,31))
    main(p.parse_args())
