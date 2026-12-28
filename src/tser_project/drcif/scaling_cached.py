"""Equivalent fast path for Dhaka's short, univariate series."""
from time import perf_counter
import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.tree import DecisionTreeRegressor

from benchmark import load_data, split_indices
from model import interval_features, plans
from scaling import NAME, OUT


def cached_tree(cache, columns, tr, te, y, seed):
    # Rows of the cache are individual feature vectors over all observations.
    features = cache[columns].T
    tree = DecisionTreeRegressor(random_state=seed, criterion="absolute_error")
    tree.fit(features[tr], y[tr])
    return tree.predict(features[te])


def run_cached(jobs=6):
    OUT.mkdir(parents=True, exist_ok=True)
    views, y, n_train = load_data(NAME)
    # No target, fit or cross-case statistics enter this cache.
    intervals = [(i, 0, start, start + length)
                 for i, v in enumerate(views)
                 for length in range(3, v.shape[-1] // 2 + 1)
                 for start in range(v.shape[-1] - length + 1)]
    offsets = {interval: idx * 29 for idx, interval in enumerate(intervals)}
    start_time = perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(n_jobs=jobs) as pool:
        blocks = pool(delayed(interval_features)(views[i][:, c, a:b], np.arange(29))
                      for i, c, a, b in intervals)
        cache = np.vstack([block.T for block in blocks])
        del blocks
        print(f"Cached {len(intervals)} intervals in {perf_counter()-start_time:.1f}s", flush=True)
        for seed in [0, *range(29, 0, -1)]:
            path = OUT / f"split_{seed:02}.npz"
            if seed and path.exists():
                continue
            tr, te = split_indices(n_train, len(y), seed)
            t = perf_counter()
            columns = [np.concatenate([offsets[iv] + ids for iv in ivs])
                       for ivs, ids in plans(views, seed, "DrCIF")]
            pred = np.asarray(pool(delayed(cached_tree)(cache, cols, tr, te, y, seed)
                                   for cols in columns))
            elapsed = perf_counter() - t
            assert np.isfinite(pred).all()
            if path.exists():
                with np.load(path) as direct:
                    np.testing.assert_array_equal(pred, direct['predictions'])
                print(f"Split {seed} matches direct predictions exactly", flush=True)
            else:
                tmp = path.with_suffix(".cached.npz")
                np.savez_compressed(tmp, predictions=pred, y=y[te], indices=te, seconds=elapsed)
                tmp.replace(path)
            print(f"Split {seed}: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    run_cached()
