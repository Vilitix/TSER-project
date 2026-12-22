# Ablation des jeux de descripteurs TSFresh (forêt par défaut, 30 rééchantillonnages).

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.metrics import root_mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tuning_hyperparametres import (  # noqa: E402
    BENCH, DATASETS, DEFAULT, N_EST_FINAL, ROOT, RotationForestRegressor,
    load_feats, load_xy, resample_indices,
)

FC_ORDER = ["minimal", "efficient", "comprehensive"]
DEFAULT_DS = DATASETS
OUT_ABLAT = ROOT / "output" / "freshprince" / "ablation_tsfresh"
PER_CSV = "ablation_par_resample.csv"
SUM_CSV = "synthese_ablation.csv"


def eval_one(X, y, n_train, resample_id, fc):
    itr, ite = resample_indices(n_train, len(y), resample_id)
    t0 = time.perf_counter()
    pred = RotationForestRegressor(
        n_estimators=N_EST_FINAL,
        min_group=DEFAULT["min_group"],
        max_group=DEFAULT["max_group"],
        remove_proportion=DEFAULT["remove_proportion"],
        max_depth=DEFAULT["max_depth"],
        min_samples_leaf=DEFAULT["min_samples_leaf"],
        n_jobs=1,
        random_state=resample_id,
    ).fit(X[itr], y[itr]).predict(X[ite])
    dt = time.perf_counter() - t0
    return {
        "resample_id": resample_id,
        "fc_params": fc,
        "n_features": int(X.shape[1]),
        "rmse": float(root_mean_squared_error(y[ite], pred)),
        "fit_predict_s": dt,
    }


def run_dataset(name):
    y, ntr = load_xy(name)
    feats = load_feats(name, len(y))
    jobs = [(r, fc) for r in range(30) for fc in FC_ORDER]
    rows = Parallel(n_jobs=-1)(
        delayed(eval_one)(feats[fc], y, ntr, r, fc) for r, fc in jobs
    )
    for row in rows:
        row["dataset"] = name
    return rows


def dataset_complete(df, name):
    if df is None or df.empty:
        return False
    g = df[df.dataset == name]
    return (
        len(g) == 90
        and set(g.fc_params) == set(FC_ORDER)
        and set(g.resample_id) == set(range(30))
    )


def summarize(df, paper):
    rows = []
    for ds, gds in df.groupby("dataset", sort=False):
        base = gds[gds.fc_params == "comprehensive"].set_index("resample_id")["rmse"]
        t_base = float(gds[gds.fc_params == "comprehensive"]["fit_predict_s"].mean())
        for fc, g in gds.groupby("fc_params", sort=False):
            s = g.set_index("resample_id")["rmse"]
            diff = base.loc[s.index].to_numpy() - s.to_numpy()
            p = np.nan if fc == "comprehensive" or not np.any(diff != 0) else float(
                wilcoxon(diff, alternative="two-sided").pvalue
            )
            t_mean = float(g["fit_predict_s"].mean())
            rows.append({
                "dataset": ds,
                "fc_params": fc,
                "n_features": int(g["n_features"].iloc[0]),
                "split0_rmse": float(s.loc[0]),
                "rmse_mean": float(s.mean()),
                "rmse_median": float(s.median()),
                "rmse_std": float(s.std(ddof=1)),
                "gain_pct_vs_comprehensive": float(100.0 * (base.mean() - s.mean()) / base.mean()),
                "wilcoxon_p_vs_comprehensive": p,
                "fit_predict_s_mean": t_mean,
                "speedup_vs_comprehensive": float(t_base / t_mean) if t_mean > 0 else np.nan,
                "paper_mean30_rmse": float(paper.loc[ds]) if fc == "comprehensive" else np.nan,
            })
    return pd.DataFrame(rows)


def verifier_coherence_benchmark(df):
    ref = pd.read_csv(BENCH / "rmse_par_resample.csv")
    ref = ref[ref.Model == "FreshPRINCE"]
    for ds, g in df[df.fc_params == "comprehensive"].groupby("dataset"):
        r = ref[ref.Dataset == ds].set_index("Resample")["RMSE"]
        s = g.set_index("resample_id")["rmse"]
        assert abs(float(s.loc[0]) - float(r.loc[0])) < 1e-8, f"{ds} split 0 : {s.loc[0]} contre {r.loc[0]}"
        assert abs(float(s.mean()) - float(r.mean())) < 1e-8, f"{ds} moyenne 30 : {s.mean()} contre {r.mean()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true", help="recalcule la synthèse depuis le CSV")
    args = ap.parse_args()

    OUT_ABLAT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_ABLAT / PER_CSV
    paper = pd.read_csv(BENCH / "comparaison_papier.csv")
    paper = paper[paper.Model == "FreshPRINCE"].set_index("Dataset")["Paper_Mean30_RMSE"]

    if args.summary_only:
        df = pd.read_csv(csv_path)
        verifier_coherence_benchmark(df)
        summary = summarize(df, paper)
        summary.to_csv(OUT_ABLAT / SUM_CSV, index=False)
        print(summary.to_string(index=False), flush=True)
        print(f"Synthèse enregistrée -> {OUT_ABLAT / SUM_CSV}", flush=True)
        return

    have = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame()
    t0 = time.perf_counter()
    parts = []
    for name in args.datasets:
        if not args.force and dataset_complete(have, name):
            print(f"[{name}] déjà calculé (90 lignes)", flush=True)
            parts.append(have[have.dataset == name])
            continue
        print(f"[{name}] 30 rééchantillonnages x 3 jeux de descripteurs", flush=True)
        parts.append(pd.DataFrame(run_dataset(name)))
        done = {p["dataset"].iloc[0] for p in parts}
        rest = have[~have.dataset.isin(done)] if len(have) else have
        pd.concat([rest, *parts], ignore_index=True).to_csv(csv_path, index=False)

    df = pd.concat(parts, ignore_index=True)[
        ["dataset", "resample_id", "fc_params", "n_features", "rmse", "fit_predict_s"]
    ]
    df.to_csv(csv_path, index=False)
    for name in args.datasets:
        assert dataset_complete(df, name), name
    verifier_coherence_benchmark(df)

    summary = summarize(df, paper)
    summary.to_csv(OUT_ABLAT / SUM_CSV, index=False)
    from generer_figures import tracer_ablation_tsfresh

    tracer_ablation_tsfresh(df, summary)
    print(summary.to_string(index=False), flush=True)
    print(f"Terminé en {time.perf_counter() - t0:.1f}s -> {OUT_ABLAT}", flush=True)


if __name__ == "__main__":
    main()
