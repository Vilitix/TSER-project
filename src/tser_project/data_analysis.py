"""Data diagnosis of the TSER archive (course tools: ACF, detrending, periodogram, Med-Mad).

Produces output/data_analysis/{corpus_stats,focus_stats}.csv and report/images/data_diagnosis.pdf.
Run with the project venv:  .venv/bin/python src/tser_project/data_analysis.py
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "TSER"
OUT = ROOT / "output" / "data_analysis"
FIG = ROOT / "report" / "images"
FOCUS = [
    "BitcoinSentiment",
    "CardanoSentiment",
    "NaturalGasPricesSentiment",
    "DailyOilGasPrices",
    "Covid3Month",
]
SHORT = {
    "BitcoinSentiment": "Bitcoin",
    "CardanoSentiment": "Cardano",
    "NaturalGasPricesSentiment": "GasSent.",
    "DailyOilGasPrices": "OilGas",
    "Covid3Month": "Covid3M",
}


def parse_ts(path: Path):
    meta: dict[str, str] = {}
    rows = []
    indata = False
    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("@"):
                key, _, val = line[1:].partition(" ")
                if key.lower() == "data":
                    indata = True
                else:
                    meta[key.lower()] = val
                continue
            if indata:
                rows.append([np.fromstring(p, sep=",") for p in line.split(":")])
    return meta, rows


def load_dataset(name: str):
    out = {}
    for split in ("TRAIN", "TEST"):
        meta, rows = parse_ts(DATA / name / f"{name}_{split}.ts")
        X = [r[:-1] for r in rows]
        y = np.array([float(r[-1][0]) if len(r[-1]) else np.nan for r in rows])
        out[split] = (meta, X, y)
    return out


def series_diagnostics(x: np.ndarray) -> dict | None:
    """Course-aligned diagnostics of one 1-D series (ACF, linear trend, half shift)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return None
    xc = x - x.mean()
    v = float(np.mean(xc * xc))
    if v <= 0:
        return None
    out = {}
    # normalized autocorrelation gamma'(m) = gamma(m)/gamma(0), biased estimator (AST2)
    out["acf1"] = float(np.dot(xc[:-1], xc[1:]) / (n * v))
    # least-squares linear detrending (AST4): share of variance explained by the line
    t = np.arange(n, dtype=float) - (n - 1) / 2
    slope = float(np.dot(t, xc) / np.dot(t, t))
    out["trend_r2"] = float(1.0 - np.mean((xc - slope * t) ** 2) / v)
    # shift between the two halves of the window, in units of std
    h = n // 2
    out["half_shift"] = float(abs(x[:h].mean() - x[h:].mean()) / np.sqrt(v))
    return out


def corpus_statistics() -> list[dict]:
    rng = np.random.default_rng(0)
    rows_out = []
    for name in sorted(os.listdir(DATA)):
        ds = load_dataset(name)
        _, Xtr, ytr = ds["TRAIN"]
        _, Xte, yte = ds["TEST"]
        yall = np.concatenate([ytr, yte])
        dims = len(Xtr[0])
        lens = [len(c) for r in Xtr for c in r]
        idx = rng.choice(len(Xtr), size=min(len(Xtr), 120), replace=False)
        # diagnostics per channel, median over the sampled series
        per_ch = [
            [d for i in idx if (d := series_diagnostics(Xtr[i][ch])) is not None]
            for ch in range(dims)
        ]
        diags = [d for lst in per_ch for d in lst]
        rec = dict(
            name=name,
            n_train=len(ytr),
            n_test=len(yte),
            dims=dims,
            len_min=int(np.min(lens)),
            len_max=int(np.max(lens)),
            y_mean=float(yall.mean()),
            y_std=float(np.std(yall)),
            y_min=float(yall.min()),
            y_max=float(yall.max()),
            y_skew=float(stats.skew(yall)),
        )
        for key in ("acf1", "trend_r2", "half_shift"):
            # one median per channel, then median across channels; min/max give the channel spread
            ch_med = [float(np.median([d[key] for d in lst])) for lst in per_ch if lst]
            rec[key + "_med"] = float(np.median(ch_med))
            rec[key + "_ch_min"] = float(np.min(ch_med))
            rec[key + "_ch_max"] = float(np.max(ch_med))
            rec[key + "_mean"] = float(np.mean([d[key] for d in diags]))
        rec["outlier_points_pct"] = float(np.nan)
        rows_out.append(rec)
    return rows_out


def medmad_flags(x: np.ndarray, lam: float = 5.0) -> np.ndarray:
    med = np.median(x)
    s = 1.4826 * np.median(np.abs(x - med))
    if s <= 0:
        q25, q75 = np.percentile(x, [25, 75])
        s = (q75 - q25) / 1.349
    if s <= 0:
        return np.zeros_like(x, dtype=bool)
    return np.abs(x - med) > lam * s


def focus_statistics() -> list[dict]:
    rows_out = []
    for name in FOCUS:
        ds = load_dataset(name)
        _, Xtr, ytr = ds["TRAIN"]
        _, Xte, yte = ds["TEST"]
        yall = np.concatenate([ytr, yte])
        dims = len(Xtr[0])
        x0 = Xtr[0][0]
        L = len(x0)
        diags_by_ch = [
            [d for r in Xtr if (d := series_diagnostics(r[ch])) is not None]
            for ch in range(dims)
        ]
        diags = diags_by_ch[0]  # price / signal channel (channel 0)

        # target train/test consistency: Kolmogorov-Smirnov two-sample test
        ks = stats.ks_2samp(ytr, yte)
        # channel scale ratio (std per series, median over series, ratio max/min channel)
        std_med = [
            float(np.median([c.std() for r in Xtr for c in [r[ch]]])) for ch in range(dims)
        ]
        ratio = max(std_med) / min(std_med) if min(std_med) > 0 else np.nan
        # detrended values -> Med-Mad outlier share per channel (AST4/AST5)
        out_pct = []
        for ch in range(dims):
            pts = tot = 0
            for r in Xtr:
                x = r[ch]
                n = len(x)
                t = np.arange(n) - (n - 1) / 2
                slope = np.dot(t, x - x.mean()) / np.dot(t, t)
                res = x - x.mean() - slope * t
                flag = medmad_flags(res, 5.0)
                pts += int(flag.sum())
                tot += len(res)
            out_pct.append(100.0 * pts / tot)
        # Spearman corr between y and simple window statistics (train/test)
        corr = {}
        for split, X, y in (("train", Xtr, ytr), ("test", Xte, yte)):
            for ch in range(dims):
                mean_ch = np.array([r[ch].mean() for r in X])
                std_ch = np.array([r[ch].std() for r in X])
                corr[f"ch{ch}_mean_{split}"] = float(stats.spearmanr(mean_ch, y).statistic)
                corr[f"ch{ch}_std_{split}"] = float(stats.spearmanr(std_ch, y).statistic)
        # mean ACF up to lag 12 (same as figure)
        maxlag = min(12, L // 2)
        acf_mat = []
        for r in Xtr:
            c = r[0]
            if len(c) != L:
                continue
            xc = c - c.mean()
            v = np.mean(xc * xc)
            if v <= 0:
                continue
            acf_mat.append(
                [np.dot(xc[: L - m], xc[m:]) / (L * v) for m in range(1, maxlag + 1)]
            )
        acf_mean = np.mean(acf_mat, axis=0)
        # detrended mean periodogram peak (price channel)
        Lmode = max(set(len(r[0]) for r in Xtr), key=lambda k: sum(len(r[0]) == k for r in Xtr))
        per_mat = []
        for r in Xtr:
            c = r[0]
            if len(c) != Lmode:
                continue
            xc = c - c.mean()
            t = np.arange(Lmode) - (Lmode - 1) / 2
            slope = np.dot(t, xc) / np.dot(t, t)
            xd = xc - slope * t
            P = np.abs(np.fft.rfft(xd * np.hanning(Lmode))) ** 2
            if P.sum() > 0:
                per_mat.append(P / P.sum())
        Pmean = np.mean(per_mat, axis=0)
        freqs = np.fft.rfftfreq(Lmode)[1:]
        keep = (1.0 / freqs) <= Lmode / 2
        peak_idx = np.argmax(Pmean[1:][keep])
        rec = dict(
            name=name,
            n_train=len(ytr),
            n_test=len(yte),
            length=L,
            dims=dims,
            y_mean=float(yall.mean()),
            y_std=float(np.std(yall)),
            y_min=float(yall.min()),
            y_max=float(yall.max()),
            y_skew=float(stats.skew(yall)),
            acf1_med=float(np.median([d["acf1"] for d in diags])),
            trend_r2_med=float(np.median([d["trend_r2"] for d in diags])),
            half_shift_med=float(np.median([d["half_shift"] for d in diags])),
            frac_half_shift_gt1=float(np.mean([d["half_shift"] > 1 for d in diags])),
            ks_p=float(ks.pvalue),
            channel_std_ratio=float(ratio),
            outlier_pct_max=float(max(out_pct)),
            outlier_pct_min=float(min(out_pct)),
            spec_peak_period=float((1.0 / freqs[keep])[peak_idx]),
            spec_peak_share=float(Pmean[1:][keep][peak_idx]),
        )
        for ch in range(1, dims):
            rec[f"ch{ch}_acf1_med"] = float(np.median([d["acf1"] for d in diags_by_ch[ch]]))
            rec[f"ch{ch}_trend_r2_med"] = float(np.median([d["trend_r2"] for d in diags_by_ch[ch]]))
            rec[f"ch{ch}_half_shift_med"] = float(np.median([d["half_shift"] for d in diags_by_ch[ch]]))
        rec.update(corr)
        rec["_acf_mean"] = acf_mean.tolist()
        rows_out.append(rec)
    return rows_out


def write_csv(rows: list[dict], path: Path):
    keys = []
    for r in rows:
        for k in r:
            if not k.startswith("_") and k not in keys:
                keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


# ---------------------------------------------------------------------------
# Figure


def make_figure(corpus: list[dict], focus: list[dict], focus_raw: dict):
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(7.0, 4.5))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.28)

    # ---- (a) corpus scatter: linear trend R^2 vs lag-1 autocorrelation
    ax = fig.add_subplot(gs[0, 0])
    xs = [r["trend_r2_med"] for r in corpus]
    ys = [r["acf1_med"] for r in corpus]
    univ = [r["dims"] == 1 for r in corpus]
    # channel spread (min-max of per-channel medians) shown for the retrained multivariate focus sets
    focus_names = {r["name"] for r in focus}
    for r in corpus:
        if r["dims"] > 1 and r["name"] in focus_names:
            ax.errorbar(
                r["trend_r2_med"],
                r["acf1_med"],
                xerr=[[r["trend_r2_med"] - r["trend_r2_ch_min"]], [r["trend_r2_ch_max"] - r["trend_r2_med"]]],
                yerr=[[r["acf1_med"] - r["acf1_ch_min"]], [r["acf1_ch_max"] - r["acf1_med"]]],
                fmt="none",
                ecolor="0.45",
                elinewidth=0.8,
                capsize=0,
                zorder=0.5,
            )
    ax.scatter(
        [x for x, u in zip(xs, univ) if u],
        [y for y, u in zip(ys, univ) if u],
        s=18,
        c="#1f77b4",
        alpha=0.75,
        label="univarié",
        edgecolors="none",
        zorder=3,
    )
    ax.scatter(
        [x for x, u in zip(xs, univ) if not u],
        [y for y, u in zip(ys, univ) if not u],
        s=22,
        marker="^",
        c="#ff7f0e",
        alpha=0.8,
        label="multivarié",
        edgecolors="none",
        zorder=3,
    )
    # focus datasets
    for r in corpus:
        if r["name"] in focus_names:
            ax.scatter(
                r["trend_r2_med"], r["acf1_med"], s=42, facecolors="none", edgecolors="crimson", linewidths=1.3, zorder=5
            )
    ax.scatter([], [], s=42, facecolors="none", edgecolors="crimson", linewidths=1.3, label="5 jeux retenus")
    # reference processes (simulated medians, see text)
    ax.scatter([0.02], [-0.05], marker="x", color="black", s=28, linewidths=1.2)
    ax.annotate("bruit blanc", (0.02, -0.05), textcoords="offset points", xytext=(4, 2), fontsize=7)
    ax.scatter([0.45], [0.85], marker="x", color="black", s=28, linewidths=1.2)
    ax.annotate("marche aléatoire", (0.45, 0.85), textcoords="offset points", xytext=(-10, -12), fontsize=7)
    # annotate notable datasets
    by_name = {r["name"]: r for r in corpus}
    for nm, txt, dx, dy in [
        ("NewsTitleSentiment", "NewsTitleSentiment", 5, 4),
        ("ParkingBirmingham_eq", "ParkingBirmingham", -52, -12),
    ]:
        r = by_name[nm]
        ax.annotate(
            txt,
            (r["trend_r2_med"], r["acf1_med"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=6.5,
            color="0.35",
        )
    ax.set_xlabel(r"tendance : $R^2_{\mathrm{lin}}$ médian")
    ax.set_ylabel(r"persistance : $\gamma'(1)$ médian")
    ax.set_title("(a) 63 jeux de l'archive")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.1)
    ax.set_xlim(-0.03, 0.92)
    ax.set_ylim(-0.08, 1.08)

    # ---- (b) BitcoinSentiment: target vs mean price
    ax = fig.add_subplot(gs[0, 1])
    btc = focus_raw["BitcoinSentiment"]
    for split, style, col, lab in [
        ("TRAIN", "o", "#1f77b4", "train"),
        ("TEST", "^", "#ff7f0e", "test"),
    ]:
        _, X, y = btc[split]
        mean_price = np.array([r[0].mean() for r in X]) / 1e3
        ax.scatter(mean_price, y, s=12 if split == "TRAIN" else 18, marker=style, color=col, alpha=0.6, label=lab, edgecolors="none")
    fr = next(r for r in focus if r["name"] == "BitcoinSentiment")
    ax.text(
        0.03,
        0.97,
        f"$\\rho_{{train}}={fr['ch0_mean_train']:+.2f}$\n$\\rho_{{test}}={fr['ch0_mean_test']:+.2f}$",
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
    )
    ax.set_xlabel("prix horaire moyen de la fenêtre (k\\$)")
    ax.set_ylabel("score de sentiment $y$")
    ax.set_title("(b) BitcoinSentiment : $y$ vs niveau de prix")
    ax.legend(loc="lower right", frameon=False)

    # ---- (c) mean normalized ACF curves of the 5 focus datasets
    ax = fig.add_subplot(gs[1, 0])
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, r in enumerate(focus):
        acf = np.array(r["_acf_mean"])
        lags = np.arange(1, len(acf) + 1)
        ax.plot(lags, acf, marker="o", ms=2.5, lw=1.2, color=colors[i], label=f"{SHORT[r['name']]} (L={r['length']})")
    ax.axhline(0, color="0.6", lw=0.6, ls=":")
    ax.set_xlabel("décalage $m$")
    ax.set_ylabel(r"$\gamma'(m)$ moyen")
    ax.set_title("(c) autocorrélation moyenne")
    ax.legend(frameon=False, ncol=2, handlelength=1.2, columnspacing=0.8)

    # ---- (d) interpolation artifact in AcousticContaminationMadrid_nmv
    ax = fig.add_subplot(gs[1, 1])
    ds_ac = load_dataset("AcousticContaminationMadrid_nmv")
    _, Xac, yac = ds_ac["TRAIN"]
    x = Xac[0][0]
    a, b = 295, 345
    idx = np.arange(a, b)
    ax.plot(idx, x[a:b], color="#1f77b4", lw=1.0, marker="o", ms=2.2)
    interp = np.arange(319, 327)
    ax.plot(interp, x[interp], color="crimson", lw=1.4, marker="o", ms=3.0, label="rampe interpolée")
    ax.axvspan(318.5, 326.5, color="crimson", alpha=0.10)
    ax.annotate("8 points interpolés\n(63,978… à 64,522…)", (322.5, 63.5), fontsize=7, color="crimson", ha="left")
    ax.set_xlabel("indice temporel (jour)")
    ax.set_ylabel("LAeq (dB)")
    ax.set_title("(d) AcousticContaminationMadrid (_nmv)")

    fig.subplots_adjust(left=0.075, right=0.985, top=0.94, bottom=0.085)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "data_diagnosis.pdf")
    fig.savefig(FIG / "data_diagnosis.png", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = corpus_statistics()
    write_csv(corpus, OUT / "corpus_stats.csv")
    focus = focus_statistics()
    write_csv(focus, OUT / "focus_stats.csv")
    focus_raw = {name: load_dataset(name) for name in FOCUS}
    make_figure(corpus, focus, focus_raw)

    summary = {
        "n_datasets": len(corpus),
        "n_univariate": sum(r["dims"] == 1 for r in corpus),
        "n_multivariate": sum(r["dims"] > 1 for r in corpus),
        "n_series_total": int(sum(r["n_train"] + r["n_test"] for r in corpus)),
        "median_length": float(np.median([r["len_min"] for r in corpus])),
        "n_short_le24": int(sum(r["len_max"] <= 24 for r in corpus)),
        "n_acf1_med_gt05": int(sum(r["acf1_med"] > 0.5 for r in corpus)),
        "median_of_acf1_med": float(np.median([r["acf1_med"] for r in corpus])),
        "n_trend_gt025": int(sum(r["trend_r2_med"] > 0.25 for r in corpus)),
        "n_trend_lt005": int(sum(r["trend_r2_med"] < 0.05 for r in corpus)),
        "y_std_min": float(min(r["y_std"] for r in corpus)),
        "y_std_max": float(max(r["y_std"] for r in corpus)),
        "n_missing_datasets": int(sum("_nmv" in r["name"] for r in corpus)),
        "n_unequal_datasets": int(sum("_eq" in r["name"] for r in corpus)),
        "focus": [{k: v for k, v in r.items() if not k.startswith("_")} for r in focus],
    }
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "focus"}, indent=2))


if __name__ == "__main__":
    main()
