"""Paired RMSE uncertainty and tree-selection sensitivity for Dhaka."""
import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits

from benchmark import load_data, split_indices
from scaling import NAME, OUT

SIZES = (100, 200, 350)
DRAWS = 1000


def main():
    _, y, n_train = load_data(NAME)
    rng = np.random.default_rng(42)
    # Positive differences favor the 500-tree forest.
    paired = []
    draws = {k: [] for k in SIZES}
    for seed in range(30):
        _, test = split_indices(n_train, len(y), seed)
        with np.load(OUT / f"split_{seed:02}.npz") as f:
            np.testing.assert_array_equal(f["indices"], test)
            np.testing.assert_array_equal(f["y"], y[test])
            pred = f["predictions"]
        residual = pred - y[test]
        full = np.sqrt(np.mean(residual.mean(axis=0)**2))
        # Each row represents a random ordering of this split's 500 trees.
        order = rng.random((DRAWS, 500)).argsort(axis=1)
        for k in SIZES:
            prefix = np.sqrt(np.mean(residual[:k].mean(axis=0)**2))
            paired.append((seed, k, full, prefix - full))
            weights = np.zeros((DRAWS, 500))
            np.put_along_axis(weights, order[:, :k], 1/k, axis=1)
            subset = np.sqrt(np.mean((weights @ residual)**2, axis=1))
            draws[k].append(subset - full)

    pairs = pd.DataFrame(paired, columns=["Split", "Trees", "Full_RMSE", "Gain"])
    rows = []
    for k, g in pairs.groupby("Trees"):
        d = g.Gain
        # Nadeau-Bengio corrected resampled t approximation for overlapping splits.
        se = d.std() * np.sqrt(1/len(g) + (len(y)-n_train)/n_train)
        half = t.ppf(.975, len(g)-1) * se
        # Conditional distribution if each split had a different random prefix.
        # These are Monte Carlo draws, not extra independent datasets.
        delta = np.stack(draws[k])
        low, high = np.percentile(delta.mean(axis=0), [2.5, 97.5])
        rows.append(dict(Trees=k, Mean_gain=d.mean(), Paired_SD=d.std(),
                         Wins_500=(d > 0).sum(), Corrected_SE=se,
                         CI_low=d.mean()-half, CI_high=d.mean()+half,
                         P_two_sided_unadjusted=2*t.sf(abs(d.mean()/se), len(g)-1),
                         Mean_subset_gain=delta.mean(),
                         Mean_within_split_SD=delta.std(axis=1, ddof=1).mean(),
                         Fraction_500_better=(delta > 0).mean(),
                         Fraction_within_1pct_or_better=(delta <= .01*g.Full_RMSE.to_numpy()[:,None]).mean(),
                         Conditional_mean_p025=low, Conditional_mean_p975=high))
    results = pd.DataFrame(rows)
    print(results.T.round(5))
    results.to_csv(OUT / "noise.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
