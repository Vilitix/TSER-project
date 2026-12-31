"""Run Arthur's DrCIF on the same splits as the FreshPRINCE notebook."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from aeon.datasets import load_from_ts_file
from joblib import Parallel, parallel_config
from sklearn.metrics import root_mean_squared_error
from sklearn.utils import check_random_state

from model import MODES, SIZES, forest, representations

ROOT = Path(__file__).resolve().parents[3]
DATASETS = (
    "NaturalGasPricesSentiment", "CardanoSentiment", "DailyOilGasPrices",
    "BitcoinSentiment", "Covid3Month",
)
KEY = ["Dataset", "Resample"]
OUT = ROOT / "output/drcif"


def references():
    """Match Aimine's saved baseline and both paper models by dataset and split."""
    fresh = pd.read_csv(ROOT / "output/freshprince/benchmark/rmse_par_resample.csv")
    fresh = fresh.loc[fresh.Model == "FreshPRINCE"].set_index(KEY, verify_integrity=True)
    index = pd.MultiIndex.from_product([DATASETS, range(30)], names=KEY)
    ref = fresh.loc[index, ["RMSE"]].rename(columns={"RMSE": "FreshPRINCE"})
    folder = ROOT / "external/tsml-eval/results/regression"
    if not (folder / "DrCIF_rmse.csv").exists():
        import tsml_eval
        folder = Path(tsml_eval.__file__).parent / "publications/y2023/tser_archive_expansion/results/5.C"
    for model in ("DrCIF", "FreshPRINCE"):
        scores = pd.read_csv(folder / f"{model}_rmse.csv", index_col=0)
        ref[f"Paper_{model}"] = scores.loc[list(DATASETS), list(map(str, range(30)))].to_numpy().ravel()
    if not np.isfinite(ref.to_numpy()).all():
        raise ValueError("Missing or non-finite reference score")
    return ref


def load_data(name):
    folder = ROOT / "data/TSER" / name
    if not folder.is_dir():
        folder = ROOT / "data" / name
    x, y = load_from_ts_file(folder / f"{name}_TRAIN.ts")
    xt, yt = load_from_ts_file(folder / f"{name}_TEST.ts")
    # These three transforms are per case, independent of targets and split.
    return representations(np.concatenate([x, xt])), np.concatenate([y, yt]), len(y)


def split_indices(n_train, total, seed):
    order = np.arange(total)
    if seed:
        check_random_state(seed).shuffle(order)
    return order[:n_train], order[n_train:]


def run_split(pool, data, seed, mode):
    views, y, n_train = data
    tr, te = split_indices(n_train, len(y), seed)
    start = perf_counter()
    preds = forest(pool, [v[tr] for v in views], [v[te] for v in views], y[tr], seed, mode)
    elapsed = perf_counter() - start
    scores = {f"RMSE_{k}": root_mean_squared_error(y[te], p) for k, p in preds.items()}
    return dict(**scores, Seconds=elapsed)


def save(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def report(results, ref, out):
    """Use only the completed splits of each model for each paired comparison."""
    results = results.join(ref, on=KEY, validate="many_to_one")
    results["RMSE"] = results[f"RMSE_{SIZES[-1]}"]
    base = results.loc[results.Model == "DrCIF"].set_index(KEY)["RMSE"]
    results = results.join(base.rename("Full_DrCIF"), on=KEY)
    save(results[KEY + ["Model", "RMSE", "FreshPRINCE", "Paper_DrCIF",
                        "Paper_FreshPRINCE", "Seconds"]], out / "rmse_par_resample.csv")
    rows = []
    for (name, model), g in results.groupby(["Dataset", "Model"], sort=False):
        mean = g.RMSE.mean()
        delta = g.RMSE - g.FreshPRINCE
        rows.append(dict(
            Dataset=name, Model=model, Splits=len(g),
            Split0=g.loc[g.Resample == 0, "RMSE"].iloc[0],
            Paper_DrCIF_Split0=g.loc[g.Resample == 0, "Paper_DrCIF"].iloc[0],
            Mean=mean, SD=g.RMSE.std(),
            Median=g.RMSE.median(), IQR=g.RMSE.quantile(.75) - g.RMSE.quantile(.25),
            Paper_DrCIF=g.Paper_DrCIF.mean(), Paper_FreshPRINCE=g.Paper_FreshPRINCE.mean(),
            Gap_vs_paper_DrCIF_pct=100 * (mean / g.Paper_DrCIF.mean() - 1),
            FreshPRINCE=g.FreshPRINCE.mean(), Gap_vs_full_pct=100 * (mean / g.Full_DrCIF.mean() - 1),
            Wins_vs_Fresh=(delta < 0).sum(), Ties=(delta == 0).sum(),
            Losses_vs_Fresh=(delta > 0).sum(), Mean_seconds=g.Seconds.mean(),
        ))
    save(pd.DataFrame(rows), out / "summary.csv")
    cols = [f"RMSE_{k}" for k in SIZES]
    curves = results.groupby(["Dataset", "Model"])[cols].mean().reset_index()
    save(curves, out / "convergence.csv")


def plot(out):
    """Plot within-dataset ratios so high-RMSE datasets do not dominate."""
    from matplotlib.figure import Figure

    table = pd.read_csv(out / "summary.csv")
    base = table.loc[table.Model == "DrCIF"].set_index("Dataset")
    curves = pd.read_csv(out / "convergence.csv")
    curves = curves.loc[curves.Model == "DrCIF"].set_index("Dataset")
    fig = Figure(figsize=(12, 4.8), layout="constrained")
    comparison, convergence = fig.subplots(1, 2)
    for ax in (comparison, convergence):
        ax.axhline(0, color="0.5", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    labels = {
        "NaturalGasPricesSentiment": "NaturalGas\nSentiment",
        "CardanoSentiment": "Cardano",
        "DailyOilGasPrices": "DailyOil",
        "BitcoinSentiment": "Bitcoin",
        "Covid3Month": "Covid",
    }
    for column, label, color, offset in [
        ("Paper_DrCIF", "DrCIF de l'article", "#15658f", -.18),
        ("FreshPRINCE", "Notre FreshPRINCE", "#cb6237", .18),
    ]:
        gap = 100 * (base.Mean / base[column] - 1)
        comparison.bar(np.arange(len(base)) + offset, gap, .36, label=label, color=color)
    comparison.set_xticks(range(len(base)), [labels[n] for n in base.index])
    comparison.set_title("Notre DrCIF à 500 arbres contre deux références")
    comparison.set_ylabel("Écart relatif de RMSE moyen (%)\nun écart négatif favorise notre modèle")
    comparison.legend(frameon=False)
    for name, row in curves.iterrows():
        values = row[[f"RMSE_{k}" for k in SIZES]].to_numpy(dtype=float)
        convergence.plot(SIZES, 100 * (values / values[-1] - 1), ".-", label=labels[name].replace("\n", " "))
    convergence.set_xscale("log")
    convergence.set_xticks(SIZES, list(map(str, SIZES)))
    convergence.minorticks_off()
    convergence.set_title("Effet du nombre d'arbres")
    convergence.set_xlabel("Arbres de la même forêt")
    convergence.set_ylabel("Écart de RMSE moyen\ncontre 500 arbres (%)")
    convergence.legend(frameon=False, fontsize=8)
    fig.savefig(out / "comparison.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--splits", type=int, choices=range(1, 31), default=30)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    ref = references()
    data = {name: load_data(name) for name in DATASETS}
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "forests.csv"
    records = []
    if checkpoint.exists():
        existing = pd.read_csv(checkpoint, float_precision="round_trip")
        if existing.duplicated(KEY + ["Model"]).any():
            raise ValueError("Duplicate forests in checkpoint")
        report(existing, ref, args.out)
        records = existing.to_dict("records")
    done = {(r["Dataset"], r["Resample"], r["Model"]) for r in records}
    modes = MODES[:1] if args.baseline_only else MODES
    tasks = [(name, r, m) for m in modes for r in range(args.splits)
             for name in DATASETS if (name, r, m) not in done]
    print(f"{len(tasks)} forests remaining, {args.jobs} workers, output {args.out}")
    with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(n_jobs=args.jobs) as pool:
        for i, (name, seed, mode) in enumerate(tasks, 1):
            scores = run_split(pool, data[name], seed, mode)
            records.append(dict(Dataset=name, Resample=seed, Model=mode, **scores))
            results = pd.DataFrame(records)
            save(results, checkpoint)
            report(results, ref, args.out)
            print(f"[{i}/{len(tasks)}] {mode} {name} split {seed}: "
                  f"RMSE {scores['RMSE_500']:.6g} in {scores['Seconds']:.1f}s", flush=True)


    plot(args.out)


if __name__ == "__main__":
    main()
