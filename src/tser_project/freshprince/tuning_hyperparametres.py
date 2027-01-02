# Optimisation bayésienne imbriquée (Optuna) des hyperparamètres de FreshPRINCE.

import argparse
import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from aeon.datasets import load_from_ts_file
from joblib import Parallel, delayed, effective_n_jobs, parallel_config
from scipy.sparse import block_diag
from scipy.stats import wilcoxon
from sklearn import config_context
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state
from tsfresh.feature_extraction import (
    ComprehensiveFCParameters,
    EfficientFCParameters,
    MinimalFCParameters,
)

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
DATA = ROOT / "data"
CACHE = ROOT / "output" / "freshprince" / "cache_tsfresh"
BENCH = ROOT / "output" / "freshprince" / "benchmark"
OUT = ROOT / "output" / "freshprince" / "tuning_hyperparametres"

DATASETS = [
    "NaturalGasPricesSentiment",
    "CardanoSentiment",
    "DailyOilGasPrices",
    "BitcoinSentiment",
    "Covid3Month",
]
FC = {
    "minimal": set(MinimalFCParameters()),
    "efficient": set(EfficientFCParameters()),
    "comprehensive": set(ComprehensiveFCParameters()),
}
DEFAULT = {
    "fc_params": "comprehensive",
    "min_group": 3,
    "max_group": 3,
    "remove_proportion": 0.5,
    "max_depth": None,
    "min_samples_leaf": 1,
}
N_RESAMPLES = 10
N_TRIALS = 20
N_EST_CV = 100
N_EST_FINAL = 500
N_FOLDS = 5


class TrainFeaturePrep(BaseEstimator, TransformerMixin):
    def __init__(self, scale: bool = True, min_ptp: float = 0.0):
        self.scale = scale
        self.min_ptp = min_ptp

    def fit(self, X, y=None):
        Xc = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
        valid = ~np.isnan(Xc).all(axis=0)
        self.medians_ = np.zeros(Xc.shape[1], dtype=np.float64)
        if valid.any():
            self.medians_[valid] = np.nanmedian(Xc[:, valid], axis=0)
        if self.scale:
            Xi = np.where(np.isnan(Xc), self.medians_, Xc)
            ptp = Xi.max(axis=0) - Xi.min(axis=0)
            mask = ptp > self.min_ptp
            self.useful_ = mask if mask.any() else np.array([0])
            Xu = Xi[:, self.useful_]
            self.min_ = Xu.min(axis=0)
            span = Xu.max(axis=0) - self.min_
            self.ptp_ = np.where(span > 0, span, 1.0)
        return self

    def transform(self, X):
        Xc = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
        Xi = np.where(np.isnan(Xc), self.medians_, Xc)
        return (Xi[:, self.useful_] - self.min_) / self.ptp_ if self.scale else Xi


def _project_rotated(X_scaled, flat_cols, flat_means, R):
    X_rot = ((X_scaled[:, flat_cols] - flat_means) @ R).astype(np.float32)
    return np.nan_to_num(
        X_rot, copy=False, nan=0.0,
        posinf=np.finfo(np.float32).max, neginf=np.finfo(np.float32).min,
    )


def _predict_rotf_tree(tree, flat_cols, flat_means, R, X_scaled):
    return tree.predict(_project_rotated(X_scaled, flat_cols, flat_means, R))


def _fit_rotf_tree(X_scaled, y, seed, min_group, max_group, remove_proportion, max_depth, min_samples_leaf):
    rng = check_random_state(seed)
    n_samples, n_atts = X_scaled.shape
    perm = rng.permutation(n_atts)

    counts = np.zeros(max_group - min_group + 1, dtype=int)
    total = 0
    while total < n_atts:
        k = rng.randint(len(counts))
        counts[k] += 1
        total += min_group + k

    groups, cur = [], 0
    for k, cnt in enumerate(counts):
        size = min_group + k
        for _ in range(cnt):
            groups.append(np.array([
                perm[cur + j] if cur + j < n_atts else perm[rng.randint(n_atts)]
                for j in range(size)
            ], dtype=int))
            cur += size

    n_keep = max(1, int(n_samples * (1.0 - remove_proportion)))
    pcas = []
    with config_context(assume_finite=True):
        for g in groups:
            X_sub = X_scaled[rng.choice(n_samples, n_keep, replace=False)][:, g]
            while True:
                # Les sous-échantillons constants donnent 0/0 ; on ajoute du bruit comme aeon.
                with np.errstate(divide="ignore", invalid="ignore"):
                    pca = PCA(svd_solver="full", random_state=rng).fit(X_sub)
                if not np.isnan(pca.explained_variance_ratio_).all():
                    break
                X_sub = np.concatenate([X_sub, rng.random_sample((10, X_sub.shape[1]))], axis=0)
            pcas.append(pca)

        flat_cols = np.concatenate(groups)
        flat_means = np.concatenate([p.mean_ for p in pcas])
        R = block_diag([p.components_.T for p in pcas], format="csc")
        tree = DecisionTreeRegressor(
            criterion="squared_error",
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=rng.randint(np.iinfo(np.int32).max),
        )
        tree.fit(_project_rotated(X_scaled, flat_cols, flat_means, R), y)
    return tree, flat_cols, flat_means, R


class RotationForestRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        n_estimators: int = 500,
        min_group: int = 3,
        max_group: int = 3,
        remove_proportion: float = 0.5,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        n_jobs: int = 1,
        random_state: int | None = None,
    ):
        self.n_estimators = n_estimators
        self.min_group = min_group
        self.max_group = max_group
        self.remove_proportion = remove_proportion
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=np.float64)
        self.prep_ = TrainFeaturePrep(scale=True, min_ptp=0.0)
        X_scaled = self.prep_.fit_transform(X)
        rng = check_random_state(self.random_state)
        seeds = [rng.randint(np.iinfo(np.int32).max) for _ in range(self.n_estimators)]
        args = (self.min_group, self.max_group, self.remove_proportion, self.max_depth, self.min_samples_leaf)
        if effective_n_jobs(self.n_jobs) == 1:
            self.trees_ = [_fit_rotf_tree(X_scaled, y_arr, s, *args) for s in seeds]
        else:
            with parallel_config(backend="loky", inner_max_num_threads=1):
                self.trees_ = Parallel(n_jobs=self.n_jobs)(
                    delayed(_fit_rotf_tree)(X_scaled, y_arr, s, *args) for s in seeds
                )
        return self

    def predict(self, X):
        X_scaled = self.prep_.transform(X)
        if effective_n_jobs(self.n_jobs) == 1:
            preds = [_predict_rotf_tree(t, c, m, R, X_scaled) for t, c, m, R in self.trees_]
        else:
            with parallel_config(backend="loky", inner_max_num_threads=1):
                preds = Parallel(n_jobs=self.n_jobs)(
                    delayed(_predict_rotf_tree)(t, c, m, R, X_scaled)
                    for t, c, m, R in self.trees_
                )
        return np.mean(preds, axis=0)


def load_xy(name):
    folder = DATA / "TSER" / name
    if not folder.is_dir():
        folder = DATA / name
    _, ytr = load_from_ts_file(folder / f"{name}_TRAIN.ts")
    _, yte = load_from_ts_file(folder / f"{name}_TEST.ts")
    y = np.concatenate([np.asarray(ytr, float), np.asarray(yte, float)])
    return y, len(ytr)


def load_feats(name, n):
    X = np.load(CACHE / f"{name}_tsfresh.npz")["X"]
    cols = json.loads((CACHE / f"{name}_tsfresh_columns.json").read_text(encoding="utf-8"))
    assert X.shape == (n, len(cols)), name
    kind = np.array([c.split("__", 2)[1] for c in cols])
    return {k: X[:, np.isin(kind, list(v))] for k, v in FC.items()}


def resample_indices(n_train, n_total, resample_id):
    if resample_id == 0:
        return np.arange(n_train), np.arange(n_train, n_total)
    rng = check_random_state(resample_id)
    idx = np.arange(n_total, dtype=int)
    rng.shuffle(idx)
    return idx[:n_train], idx[n_train:]


def fit_predict(Xtr, ytr, Xte, hyp, n_estimators, seed):
    model = RotationForestRegressor(
        n_estimators=n_estimators,
        min_group=hyp["min_group"],
        max_group=hyp["max_group"],
        remove_proportion=hyp["remove_proportion"],
        max_depth=hyp["max_depth"],
        min_samples_leaf=hyp["min_samples_leaf"],
        n_jobs=1,
        random_state=seed,
    )
    return model.fit(Xtr, ytr).predict(Xte)


def fold_rmse(X, y, tr, va, hyp, seed):
    pred = fit_predict(X[tr], y[tr], X[va], hyp, N_EST_CV, seed)
    return float(root_mean_squared_error(y[va], pred))


def suggest(trial):
    mg = trial.suggest_int("min_group", 2, 4)
    return {
        "fc_params": trial.suggest_categorical("fc_params", ["minimal", "efficient", "comprehensive"]),
        "min_group": mg,
        "max_group": trial.suggest_int("max_group", mg, 8),
        "remove_proportion": trial.suggest_float("remove_proportion", 0.3, 0.7),
        "max_depth": trial.suggest_categorical("max_depth", [None, 5, 10]),
        "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [1, 2, 4]),
    }


def tune_one(feats, itr, ytr, resample_id, n_trials):
    folds = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=resample_id).split(itr))
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=resample_id),
    )
    study.enqueue_trial(DEFAULT)

    def objective(trial):
        hyp = suggest(trial)
        X = feats[hyp["fc_params"]][itr]
        with parallel_config(backend="loky", inner_max_num_threads=1):
            scores = Parallel(n_jobs=N_FOLDS)(
                delayed(fold_rmse)(X, ytr, ftr, fva, hyp, resample_id * 100 + i)
                for i, (ftr, fva) in enumerate(folds)
            )
        return float(np.mean(scores))

    study.optimize(objective, n_trials=n_trials)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        return dict(DEFAULT), None, []
    return dict(study.best_params), float(study.best_value), done


def _wilcoxon_p(diff):
    diff = np.asarray(diff, float)
    if len(diff) < 2 or not np.any(diff != 0):
        return np.nan
    return float(wilcoxon(diff, alternative="two-sided").pvalue)


def summarize(df):
    rows = []

    def add(name, g, note=""):
        d, t = g["rmse_default"].to_numpy(), g["rmse_tuned"].to_numpy()
        s0 = g.loc[g["resample_id"] == 0]
        pool = name.startswith("Pool_")
        rows.append({
            "dataset": name,
            "n_resamples": len(g),
            "default_rmse_mean": float(d.mean()),
            "default_rmse_std": float(d.std(ddof=1)) if len(g) > 1 else 0.0,
            "tuned_rmse_mean": float(t.mean()),
            "tuned_rmse_std": float(t.std(ddof=1)) if len(g) > 1 else 0.0,
            "median_default": float(np.median(d)),
            "median_tuned": float(np.median(t)),
            "gain_mean_pct": float(g["gain_pct"].mean()),
            "split0_default": np.nan if pool or s0.empty else float(s0["rmse_default"].iloc[0]),
            "split0_tuned": np.nan if pool or s0.empty else float(s0["rmse_tuned"].iloc[0]),
            "split0_gain_pct": np.nan if pool or s0.empty else float(s0["gain_pct"].iloc[0]),
            "wilcoxon_p": _wilcoxon_p(d - t),
            "note": note,
        })

    for ds, g in df.groupby("dataset", sort=False):
        add(ds, g)
    add("Pool_50_heterogene", df, "pool multi-échelles : ne pas interpréter le RMSE brut agrégé")
    add("Pool_sans_DailyOil", df[df["dataset"] != "DailyOilGasPrices"], "pool hors DailyOilGasPrices")
    return pd.DataFrame(rows)


def _compute_fanova(done):
    if len(done) < 2:
        return None
    study = optuna.create_study(direction="minimize")
    study.add_trials(done)
    try:
        return {k: round(float(v), 4) for k, v in optuna.importance.get_param_importances(study).items()}
    except Exception:
        return None


def save_all(rows, bests, trials):
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    synth = summarize(df)
    for ds, done in trials.items():
        imp = _compute_fanova(done)
        if imp is not None:
            bests.setdefault(ds, {"resamples": {}})["importance_fanova_cv"] = imp

    df.to_csv(OUT / "resultats_par_resample.csv", index=False)
    synth.to_csv(OUT / "synthese_defaut_vs_tune.csv", index=False)
    (OUT / "meilleurs_hyperparametres.json").write_text(
        json.dumps(bests, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )

    from generer_figures import tracer_importance, tracer_tuning

    tracer_tuning(df, synth)
    tracer_importance(bests)


def gate_split0():
    name = "NaturalGasPricesSentiment"
    y, ntr = load_xy(name)
    feats = load_feats(name, len(y))
    itr, ite = resample_indices(ntr, len(y), 0)
    pred = fit_predict(feats["comprehensive"][itr], y[itr], feats["comprehensive"][ite], DEFAULT, N_EST_FINAL, 0)
    rmse = float(root_mean_squared_error(y[ite], pred))
    ref = pd.read_csv(BENCH / "rmse_par_resample.csv")
    ref = float(ref[(ref.Dataset == name) & (ref.Resample == 0) & (ref.Model == "FreshPRINCE")].RMSE.iloc[0])
    assert abs(rmse - ref) < 1e-4, f"écart split 0 : {rmse} contre {ref}"
    print(f"Vérification split 0 {name} : {rmse:.6f} (référence {ref:.6f})", flush=True)


def run_ds(name, n_res, n_trials, done_rows):
    y, ntr = load_xy(name)
    feats = load_feats(name, len(y))
    rows, ents, trials = [], [], []
    have = {(r["dataset"], int(r["resample_id"])) for r in done_rows}

    for r in range(n_res):
        if (name, r) in have:
            print(f"[{name}] r={r} déjà calculé", flush=True)
            continue
        itr, ite = resample_indices(ntr, len(y), r)
        ytr, yte = y[itr], y[ite]

        t0 = time.perf_counter()
        rm_def = float(root_mean_squared_error(
            yte, fit_predict(feats["comprehensive"][itr], ytr, feats["comprehensive"][ite], DEFAULT, N_EST_FINAL, r)
        ))
        dt_def = time.perf_counter() - t0

        t1 = time.perf_counter()
        hyp, cv, done = tune_one(feats, itr, ytr, r, n_trials)
        Xb = feats[hyp["fc_params"]]
        rm_tun = float(root_mean_squared_error(
            yte, fit_predict(Xb[itr], ytr, Xb[ite], hyp, N_EST_FINAL, r)
        ))
        dt_tun = time.perf_counter() - t1
        gain = 100.0 * (rm_def - rm_tun) / rm_def if rm_def > 0 else 0.0

        rows.append({
            "dataset": name, "resample_id": r, "rmse_default": rm_def, "rmse_tuned": rm_tun,
            "gain_pct": gain, "time_default_s": dt_def, "time_tuned_s": dt_tun,
            "n_trials_complete": len(done),
        })
        ents.append({"resample_id": r, "params": hyp, "cv_rmse": cv,
                     "test_rmse_default": rm_def, "test_rmse_tuned": rm_tun})
        trials.extend(done)
        print(f"[{name}] r={r} def={rm_def:.5f} ({dt_def:.1f}s) opt={rm_tun:.5f} ({dt_tun:.1f}s) "
              f"gain={gain:+.2f}% essais={len(done)} fc={hyp['fc_params']}", flush=True)
    return rows, ents, trials


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 jeu, 1 rééchantillonnage, 2 essais")
    ap.add_argument("--summary-only", action="store_true", help="recalcule la synthèse depuis le CSV")
    args = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if args.summary_only:
        df = pd.read_csv(OUT / "resultats_par_resample.csv")
        synth_path = OUT / "synthese_defaut_vs_tune.csv"
        summarize(df).to_csv(synth_path, index=False)
        print(f"Synthèse enregistrée -> {synth_path}", flush=True)
        return

    n_res = 1 if args.smoke else N_RESAMPLES
    n_trials = 2 if args.smoke else N_TRIALS
    datasets = DATASETS[:1] if args.smoke else DATASETS

    gate_split0()
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / "resultats_par_resample.csv"
    done_rows = pd.read_csv(csv).to_dict("records") if csv.is_file() and not args.smoke else []

    t0 = time.perf_counter()
    rows, bests, trials = list(done_rows), {}, {}
    json_path = OUT / "meilleurs_hyperparametres.json"
    if json_path.is_file() and not args.smoke:
        bests = json.loads(json_path.read_text(encoding="utf-8"))

    for name in datasets:
        rs, ents, tr = run_ds(name, n_res, n_trials, rows)
        rows.extend(rs)
        prev = bests.get(name, {})
        res_map = dict(prev.get("resamples", {}))
        res_map.update({str(e["resample_id"]): e for e in ents})
        updated = {"resamples": res_map}
        if "importance_fanova_cv" in prev:
            updated["importance_fanova_cv"] = prev["importance_fanova_cv"]
        bests[name] = updated
        trials[name] = tr
        save_all(rows, bests, trials)
    print(f"Terminé en {time.perf_counter() - t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
