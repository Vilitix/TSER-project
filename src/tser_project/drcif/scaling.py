"""Measure DrCIF forest-size convergence on a larger TSER dataset."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from joblib import Parallel, delayed, parallel_config

from benchmark import ROOT, load_data, split_indices
from model import plans, single_tree

NAME = "DhakaHourlyAirQuality"
OUT = ROOT / "output/drcif_scaling"


def run(minutes, splits, jobs):
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    views, y, n_train = load_data(NAME)
    times = []
    with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(n_jobs=jobs) as pool:
        for seed in range(splits):
            path = OUT / f"split_{seed:02}.npz"
            if path.exists():
                continue
            remaining = minutes * 60 - (perf_counter() - start)
            if times and remaining < 1.15 * np.mean(times):
                break
            tr, te = split_indices(n_train, len(y), seed)
            train, test = [v[tr] for v in views], [v[te] for v in views]
            t = perf_counter()
            predictions = pool(
                delayed(single_tree)(train, test, y[tr], intervals, ids, seed)
                for intervals, ids in plans(train, seed, "DrCIF")
            )
            elapsed = perf_counter() - t
            times.append(elapsed)
            pred = np.asarray(predictions)
            assert pred.shape == (500, len(te)) and np.isfinite(pred).all()
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, predictions=pred, y=y[te], indices=te, seconds=elapsed)
            tmp.replace(path)
            print(f"Split {seed}: {elapsed:.1f}s, RMSE at 100 and 500 trees:",
                  [round(float(np.mean((pred[:k].mean(axis=0)-y[te])**2)**.5), 6)
                   for k in (100, 500)], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=24)
    parser.add_argument("--splits", type=int, default=30, choices=range(1, 31))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    run(args.minutes, args.splits, args.jobs)
