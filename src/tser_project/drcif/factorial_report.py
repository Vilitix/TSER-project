"""Descriptive effects, curve comparisons and out-of-size prediction checks."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from factorial import COUNTS, EXTENDED, GRID, NAMES, OUT, WIDTHS
from model import SIZES

KEYS = ["Dataset", "Train", "Features"]
LABELS = {
    "DhakaHourlyAirQuality": "Dhaka air quality",
    "ParkingBirmingham_eq": "Birmingham parking",
    "BitcoinSentiment": "Bitcoin sentiment",
    "DailyOilGasPrices": "Oil and gas prices",
}
ORDER = tuple(LABELS)
COLORS = {5: "#ad4b23", 10: "#09677b", 20: "#7147a1"}


def validate(df):
    assert not df.duplicated(KEYS + ["Resample"]).any()
    assert np.isfinite(df.select_dtypes("number")).all().all()
    for name in NAMES:
        expected = set(GRID)
        if name in ("DhakaHourlyAirQuality", "ParkingBirmingham_eq"):
            expected |= set(EXTENDED)
        sub = df.loc[df.Dataset == name]
        assert sub.Resample.nunique() >= 10, name
        for _, g in sub.groupby("Resample"):
            assert set(zip(g.Train, g.Features)) == expected, name
            assert g.Test.nunique() == g.TargetSD.nunique() == 1
        assert (sub.Columns / sub.Features).nunique() == 1


def summarize(df):
    rows = []
    for (name, n, f), g in df.groupby(KEYS):
        # Root of mean squared error for the variance law, mean of split
        # RMSEs for the paper comparison. They are different aggregates.
        mse = g.RMSE_500.pow(2).mean()
        variance = g.V.mean()
        projected = g.RMSE_100.pow(2).mean() + g.EarlyV.mean() * (1/500 - 1/100)
        row = dict(Dataset=name, Train=n, Features=f, Columns=g.Columns.iloc[0],
                   Splits=len(g), Tree_variance=variance, MSE_500=mse,
                   Error_floor_MSE=mse - variance/500,
                   Pct_gap_100=100*(g.RMSE_100.mean()/g.RMSE_500.mean()-1),
                   Root_MSE_projection_error_pct=100*(np.sqrt(projected/mse)-1),
                   Trees_within_1pct=int(np.ceil(1/(1/500 + (1.01**2 - 1)*mse/variance))))
        for k in SIZES:
            row[f"Mean_RMSE_{k}"] = g[f"RMSE_{k}"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def paired(df):
    """Within each split, change one setting at a time."""
    rows = []
    for name, g in df.groupby("Dataset"):
        wide = g.pivot(index="Resample", columns=["Train","Features"], values="RMSE_500")
        for (n, f), a in wide.items():
            for factor, new in (("Train", (n*2, f)), ("Features", (n, f*2))):
                if new not in wide:
                    continue
                b = wide[new]
                pct = 100*(b/a - 1)
                rows.append(dict(Dataset=name, Train=n, Features=f, Doubled=factor,
                                 Splits=len(a), Mean_RMSE_change_pct=100*(b.mean()/a.mean()-1),
                                 Improved=int((b<a).sum()), Median_pct=pct.median(),
                                 P25_pct=pct.quantile(.25), P75_pct=pct.quantile(.75)))
    return pd.DataFrame(rows)


def doubling_law(summary):
    """Use two sizes to forecast a third, then compare with no improvement."""
    rows = []
    for name, sub in summary.groupby("Dataset"):
        lookup = sub.set_index(["Train","Features"]).Mean_RMSE_500
        for factor, fixed_values, start in (("Train", WIDTHS, 32), ("Features", COUNTS, 5)):
            for fixed in fixed_values:
                low = start
                while True:
                    keys = [(x, fixed) if factor == "Train" else (fixed, x)
                            for x in (low, 2*low, 4*low)]
                    if keys[-1] not in lookup:
                        break
                    a, b, observed = (lookup[key] for key in keys)
                    # If R(x)=C*x^-alpha, every doubling multiplies RMSE by b/a.
                    predicted = b*b/a
                    rows.append(dict(Dataset=name, Factor=factor, Held_train=keys[-1][0],
                                     Held_features=keys[-1][1], Alpha=np.log2(a/b),
                                     Forecast=predicted, Observed=observed,
                                     Power_error_pct=100*(predicted/observed-1),
                                     Flat_error_pct=100*(b/observed-1)))
                    low *= 2
    return pd.DataFrame(rows)


def contrasts(df):
    """Key paired endpoints of the common grid, without pooling different RMSE units."""
    rows = []
    for name in ORDER:
        sub = df.loc[df.Dataset == name].set_index(["Train", "Features", "Resample"]).sort_index()
        for label, small, large in [
            ("32 to 128 cases", (32,10,500), (128,10,500)),
            ("5 to 10 descriptors", (128,5,500), (128,10,500)),
            ("10 to 20 descriptors", (128,10,500), (128,20,500)),
            ("100 to 500 trees", (128,10,100), (128,10,500)),
        ]:
            baseline, changed = [sub.loc[(n,f), f"RMSE_{k}"] for n,f,k in (small,large)]
            delta = baseline - changed
            rows.append(dict(Dataset=name, Contrast=label, Original=baseline.mean(),
                             Changed=changed.mean(), Reduction_pct=100*delta.mean()/baseline.mean(),
                             Wins=int((delta>0).sum()), Splits=len(delta),
                             Paired_mean_gain=delta.mean(), Paired_SD=delta.std()))
    return pd.DataFrame(rows)


def plot_curves(table):
    fig = Figure(figsize=(14, 7.3), layout="constrained")
    axes = fig.subplots(2, 4)
    for j, name in enumerate(ORDER):
        data = table[table.Dataset == name].set_index(["Train", "Features"]).sort_index()
        top, bottom = axes[:, j]
        top.set_title(LABELS[name], weight="bold", fontsize=12, pad=12)
        for f in WIDTHS:
            row = data.loc[(128, f), :]
            top.plot(SIZES, [row[f"Mean_RMSE_{k}"] for k in SIZES],
                     "o-", color=COLORS[f], lw=2, ms=4)
            series = data.xs(f, level="Features").Mean_RMSE_500
            bottom.plot(series.index, series, "o-", color=COLORS[f], lw=2, ms=4)
        top.set_xlabel("Trees  ·  128 training cases")
        bottom.set_xlabel("Training cases  ·  500 trees")
        for ax, ticks in [(top, SIZES), (bottom, sorted(data.index.get_level_values(0).unique()))]:
            ax.set_xscale("log")
            ax.set_xticks(ticks, [str(k) for k in ticks])
            ax.minorticks_off()
            ax.tick_params(labelsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#dfe4ea", lw=.7)
            ax.set_axisbelow(True)
            ax.ticklabel_format(axis="y", useOffset=False)
            if j == 0:
                ax.set_ylabel("Mean test RMSE")
    fig.suptitle("DrCIF learning curves   /   Lower is better, vertical scales differ by panel",
                 fontsize=15, weight="bold")
    handles = [Line2D([], [], color=COLORS[f], marker="o", label=f"{f} descriptors per interval")
               for f in WIDTHS]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(OUT / "curves.png", dpi=165)


def plot_relative(table):
    """Compare learning curves without mixing target units."""
    fig = Figure(figsize=(11, 4.7), layout="constrained")
    left, right = fig.subplots(1, 2)
    for name, color in zip(ORDER, ("#09677b","#ae4821","#8355b1","#568335")):
        data = table.loc[table.Dataset == name]
        train = data.loc[data.Features == 10].sort_values("Train")
        features = data.loc[data.Train == 128].sort_values("Features")
        for ax, series, key in [(left, train, "Train"), (right, features, "Features")]:
            relative = 100 * (series.Mean_RMSE_500 / series.Mean_RMSE_500.iloc[0] - 1)
            ax.plot(series[key], relative, "o-", color=color, label=LABELS[name], lw=2)
    for ax, ticks, label, title in [
        (left, [32,64,128,256,512,1024], "Training cases", "Change vs 32 cases  ·  10 descriptors"),
        (right, WIDTHS, "Descriptors per interval", "Change vs 5 descriptors  ·  128 cases")]:
        ax.axhline(0, color="#555555", linewidth=.7, zorder=-1)
        ax.set_xscale("log")
        ax.set_xticks(ticks, list(map(str, ticks)))
        ax.minorticks_off()
        ax.set_xlabel(label)
        ax.set_title(title, fontsize=11, pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_ylabel("Change in mean RMSE (%)")
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("DrCIF at 500 trees   /   Lower error is better", fontsize=15, weight="bold")
    fig.savefig(OUT / "relative.png", dpi=165)


def plot_tree_budget(table):
    fig = Figure(figsize=(11, 4.3), layout="constrained")
    left, right = fig.subplots(1, 2)
    for name, color in zip(ORDER, ("#09677b","#ae4821","#8355b1","#568335")):
        d = table[(table.Dataset == name) & (table.Features == 10)].sort_values("Train")
        left.plot(d.Train, d.Trees_within_1pct, "o-", color=color, label=LABELS[name])
        v = table[(table.Dataset == name) & (table.Train == 128)].sort_values("Features")
        right.plot(v.Features, v.Trees_within_1pct, "o-", color=color)
    for ax, ticks, label in [(left, [32,64,128,256,512,1024], "Training cases (10 descriptors)"),
                             (right, WIDTHS, "Descriptors per interval (128 cases)")]:
        ax.set_xscale("log")
        ax.set_xticks(ticks, [str(k) for k in ticks])
        ax.minorticks_off()
        ax.set_xlabel(label)
        ax.set_ylim(0, table.Trees_within_1pct.max()*1.08)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.28)
    left.set_ylabel("Trees needed on average")
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Random subsets within 1% of the 500-tree root expected MSE", fontsize=14)
    fig.savefig(OUT / "tree_budget.png", dpi=165)


if __name__ == "__main__":
    df = pd.read_csv(OUT / "splits.csv")
    validate(df)
    table = summarize(df)
    table.to_csv(OUT / "curves.csv", index=False)
    contrasts(df).to_csv(OUT / "contrasts.csv", index=False)
    paired(df).to_csv(OUT / "paired_effects.csv", index=False)
    doubling_law(table).to_csv(OUT / "doubling_check.csv", index=False)
    plot_curves(table)
    plot_tree_budget(table)
    plot_relative(table)
