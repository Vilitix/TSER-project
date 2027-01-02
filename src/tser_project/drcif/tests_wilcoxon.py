"""Paired Wilcoxon tests for the DrCIF benchmark, mirroring the FreshPRINCE ones.

Per dataset on 30 splits: DrCIF vs the eight other models (Holm over the 8 comparisons)
and DrCIF vs the published scores (Holm applied later across the 5 datasets in the report).
Global on 150 splits (5 datasets x 30): relative RMSE difference, Holm over the 8 models.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output" / "drcif"
DATASETS = [
    "NaturalGasPricesSentiment",
    "CardanoSentiment",
    "DailyOilGasPrices",
    "BitcoinSentiment",
    "Covid3Month",
]
OTHER_MODELS = [
    "FreshPRINCE", "RotF", "RandF", "XGBoost", "Ridge",
    "Fresh-RandF", "Fresh-XGBoost", "Fresh-Ridge",
]


def wilcoxon_stats(diff):
    d = np.asarray(diff, float)
    wins, ties, losses = int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())
    p = float(wilcoxon(d, alternative="two-sided").pvalue) if len(d) > 1 and np.any(d != 0) else np.nan
    return wins, ties, losses, p


def holm(pvals):
    p = np.asarray(pvals, float)
    n, order, adj, run = len(p), np.argsort(p), np.empty(len(p)), 0.0
    for i, idx in enumerate(order):
        run = max(run, (n - i) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


def main():
    drc = pd.read_csv(OUT / "rmse_par_resample.csv")
    drc = drc[drc.Model == "DrCIF"].set_index(["Dataset", "Resample"])
    fp = pd.read_csv(ROOT / "output" / "freshprince" / "benchmark" / "rmse_par_resample.csv")
    fp = fp.pivot(index=["Dataset", "Resample"], columns="Model", values="RMSE")
    wide = drc.join(fp, rsuffix="_fp")
    wide = wide.rename(columns={"FreshPRINCE_fp": "FreshPRINCE_ref"})
    # same splits and same FreshPRINCE values as the saved reference column
    assert np.allclose(wide["FreshPRINCE"], wide["FreshPRINCE_ref"])

    rows = []
    for ds in DATASETS:
        sub = wide.loc[ds]
        block = []
        for model in OTHER_MODELS:
            w, t, l, p = wilcoxon_stats(sub["RMSE"] - sub[model])
            block.append({
                "scope": ds, "comparison": f"DrCIF_vs_{model}", "n": len(sub),
                "wins": w, "ties": t, "losses": l,
                "wilcoxon_p_raw": p, "wilcoxon_p_rel": np.nan,
            })
        for row, ph in zip(block, holm([r["wilcoxon_p_raw"] for r in block])):
            row["p_holm"] = float(ph)
        rows.extend(block)
        # reproduction against the published per-split scores
        w, t, l, p = wilcoxon_stats(sub["RMSE"] - sub["Paper_DrCIF"])
        rows.append({
            "scope": ds, "comparison": "DrCIF_ours_vs_paper", "n": len(sub),
            "wins": w, "ties": t, "losses": l,
            "wilcoxon_p_raw": p, "wilcoxon_p_rel": np.nan, "p_holm": np.nan,
        })

    block = []
    for model in OTHER_MODELS:
        rel = (wide["RMSE"] - wide[model]) / wide[model]
        w, t, l, p = wilcoxon_stats(rel)
        block.append({
            "scope": "global_150", "comparison": f"DrCIF_vs_{model}", "n": len(rel),
            "wins": w, "ties": t, "losses": l,
            "wilcoxon_p_raw": np.nan, "wilcoxon_p_rel": p,
        })
    for row, ph in zip(block, holm([r["wilcoxon_p_rel"] for r in block])):
        row["p_holm"] = float(ph)
    rows.extend(block)

    rel = (wide["RMSE"] - wide["Paper_DrCIF"]) / wide["Paper_DrCIF"]
    w, t, l, p = wilcoxon_stats(rel)
    rows.append({
        "scope": "global_150", "comparison": "DrCIF_ours_vs_paper", "n": len(rel),
        "wins": w, "ties": t, "losses": l,
        "wilcoxon_p_raw": np.nan, "wilcoxon_p_rel": p, "p_holm": np.nan,
    })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tests_wilcoxon.csv", index=False)
    print(df[df.scope == "global_150"].to_string(index=False))


if __name__ == "__main__":
    main()
