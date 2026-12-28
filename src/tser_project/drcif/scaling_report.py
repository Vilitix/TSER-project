"""Report paper-style mean RMSE separately from the expected squared-error law."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.optimize import nnls

from benchmark import ROOT, load_data, split_indices
from model import SIZES
from scaling import NAME, OUT

GRID = [10, 25, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500]


def read_paper(model):
    folder = ROOT / "external/tsml-eval/results/regression"
    if not (folder / f"{model}_rmse.csv").exists():
        import tsml_eval
        folder = Path(tsml_eval.__file__).parent / "publications/y2023/tser_archive_expansion/results/5.C"
    return pd.read_csv(folder / f"{model}_rmse.csv", index_col=0).loc[NAME]


def scores():
    paper = {m: read_paper(m) for m in ("DrCIF", "FreshPRINCE")}
    _, y, n_train = load_data(NAME)
    rows = []
    for path in sorted(OUT.glob("split_??.npz")):
        seed = int(path.stem[-2:])
        _, te = split_indices(n_train, len(y), seed)
        with np.load(path) as data:
            np.testing.assert_array_equal(te, data["indices"])
            np.testing.assert_array_equal(y[te], data["y"])
            pred = data["predictions"]
        assert pred.shape == (500, len(te)) and np.isfinite(pred).all()
        cumulative = np.cumsum(pred, axis=0)
        row = dict(Dataset=NAME, Resample=seed,
                   EarlyVariance=pred[:100].var(axis=0, ddof=1).mean(),
                   TreeVariance=pred.var(axis=0, ddof=1).mean())
        for m in paper:
            row[f"Paper_{m}"] = paper[m][str(seed)]
        for k in GRID:
            row[f"RMSE_{k}"] = np.sqrt(np.mean((cumulative[k-1] / k - y[te])**2))
        rows.append(row)
    if not rows:
        raise ValueError("No complete forests yet")
    return pd.DataFrame(rows)


def expected_curve(df):
    # For a uniformly random k-subset without replacement, per-case variance
    # of its average is the sample variance of 500 votes times (1/k - 1/500).
    final_mse = (df.RMSE_500**2).mean()
    variance = df.TreeVariance.mean()
    rows = []
    for k in GRID:
        values = df[f"RMSE_{k}"]
        expected = np.sqrt(final_mse + variance * (1/k - 1/500))
        rows.append(dict(Trees=k, Mean_RMSE=values.mean(),
                         Mean_gap_pct=100 * (values.mean() / df.RMSE_500.mean() - 1),
                         Wins_500=(values > df.RMSE_500).sum(),
                         Root_expected_MSE=expected,
                         Random_subset_gap_pct=100 * (expected / np.sqrt(final_mse) - 1)))
    return pd.DataFrame(rows)


def extrapolate(df):
    """Fit on 10–100 trees, then evaluate on unseen sizes, using the same splits."""
    earlier = pd.read_csv(ROOT / "output/drcif/forests.csv")
    cols = [f"RMSE_{k}" for k in SIZES]
    frames = pd.concat([earlier.loc[earlier.Model == "DrCIF"], df])
    rows = []
    for name, g in frames.groupby("Dataset"):
        mse = g[cols].pow(2).mean().to_numpy()
        design = np.column_stack((np.ones(len(SIZES)), 1 / np.array(SIZES)))
        (a, b), _ = nnls(design[:4], mse[:4])
        row = dict(Dataset=name, Splits=len(g), A=a, B=b)
        for k, observed in zip(SIZES[-2:], mse[-2:]):
            row[f"Observed_root_MSE_{k}"] = np.sqrt(observed)
            row[f"Predicted_root_MSE_{k}"] = np.sqrt(a + b/k)
            row[f"Prediction_error_pct_{k}"] = 100 * (np.sqrt((a + b/k) / observed) - 1)
            row[f"Flat_100_error_pct_{k}"] = 100 * (np.sqrt(mse[3] / observed) - 1)
        rows.append(row)
    return pd.DataFrame(rows)


def thresholds(df):
    """Estimate with 100 trees, then check against the 500-tree subset formula."""
    rows = []
    groups = [("all", df, df)]
    if len(df) == 30:
        groups.append(("first15_to_last15", df[df.Resample < 15], df[df.Resample >= 15]))
    for scope, train, test in groups:
        final = np.mean(test.RMSE_500**2)
        variance = test.TreeVariance.mean()
        early = train.EarlyVariance.mean()
        estimated_final = np.mean(train.RMSE_100**2) + early * (1/500 - 1/100)
        for pct in (.5, 1, 2, 5):
            allowed = (1 + pct/100)**2 - 1
            exact = 1 / (1/500 + allowed * final / variance)
            estimate = 1 / (1/500 + allowed * estimated_final / early)
            rows.append(dict(Scope=scope, Tolerance_pct=pct,
                             Random_subset_trees=int(np.ceil(exact)),
                             Projected_from_100=int(np.ceil(estimate))))
    return pd.DataFrame(rows)


def variance_check(df):
    """Estimate the slope with only the first 100 votes for each test case."""
    v = df.EarlyVariance.mean()
    observed = (df.RMSE_100**2).mean()
    rows = []
    for k in (200, 300, 400, 500):
        predicted = np.sqrt(observed + v * (1/k - 1/100))
        actual = np.sqrt((df[f"RMSE_{k}"]**2).mean())
        rows.append(dict(Trees=k, Estimated_root_MSE=predicted,
                         Observed_root_MSE=actual, Error_pct=100 * (predicted/actual - 1)))
    return pd.DataFrame(rows)


def draw(df, curve, fits):
    blue, rust = "#116985", "#b74721"
    fig = Figure(figsize=(11, 4.7), layout="constrained")
    left, right = fig.subplots(1, 2)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle(f"Dhaka hourly air quality   /   DrCIF across {len(df)} splits", fontsize=15)
    for _, row in df.iterrows():
        left.plot(GRID, [row[f"RMSE_{k}"] for k in GRID], color=blue, alpha=.12)
    left.plot(GRID, curve.Mean_RMSE, ".-", lw=2, color=blue, label="Our mean")
    left.axhline(df.Paper_DrCIF.mean(), color=rust, linestyle="--", label="Paper, 500 trees")
    left.set(title="Observed test RMSE (mean and individual splits)", xlabel="Trees (first k)", ylabel="RMSE",
             xticks=[10, 100, 200, 300, 400, 500])
    left.legend(frameon=False)
    fit = fits.set_index("Dataset").loc[NAME]
    x = np.arange(10, 501)
    right.plot(x, np.sqrt(fit.A + fit.B/x), color=blue, label="Fit from 10–100 trees")
    subset = np.sqrt(np.mean(df.RMSE_500**2) + df.TreeVariance.mean() * (1/x - 1/500))
    right.plot(x, subset, "--", color=rust, label="Random subsets (exact)")
    right.axvspan(100, 500, color="#efede9", alpha=.55, zorder=-1)
    right.scatter(GRID, [np.sqrt(df[f"RMSE_{k}"].pow(2).mean()) for k in GRID],
                  color="#20252c", s=18, label="Observed prefixes")
    right.set(title="Does the inverse-size law extrapolate?", ylabel="Root mean squared error across splits",
              xlabel="Trees (log scale)", xscale="log")
    right.set_xticks(SIZES, list(map(str, SIZES)))
    right.minorticks_off()
    right.legend(frameon=False)
    fig.savefig(OUT / "scaling.png", dpi=165)


if __name__ == "__main__":
    df = scores()
    curve = expected_curve(df)
    fits = extrapolate(df)
    thresholds(df).to_csv(OUT / "cutoffs.csv", index=False)
    print(thresholds(df).to_string(index=False))
    variance_check(df).to_csv(OUT / "variance_check.csv", index=False)
    df.to_csv(OUT / "splits.csv", index=False)
    curve.to_csv(OUT / "convergence.csv", index=False)
    fits.to_csv(OUT / "extrapolation.csv", index=False)
    print(df[["RMSE_500", "Paper_DrCIF", "Paper_FreshPRINCE"]].mean())
    print(curve.round(4).to_string(index=False))
    print(fits[["Dataset", "Prediction_error_pct_500", "Flat_100_error_pct_500"]])
    draw(df, curve, fits)
