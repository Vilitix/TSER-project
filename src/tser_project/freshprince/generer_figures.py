"""Génère les figures de synthèse du projet FreshPRINCE en français."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

PROJECT_ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file()
)
OUT_ROOT = PROJECT_ROOT / "output" / "freshprince"
BENCH_DIR = OUT_ROOT / "benchmark"
TUNING_DIR = OUT_ROOT / "tuning_hyperparametres"
ABLATION_DIR = OUT_ROOT / "ablation_tsfresh"

DATASETS = [
    "NaturalGasPricesSentiment",
    "CardanoSentiment",
    "DailyOilGasPrices",
    "BitcoinSentiment",
    "Covid3Month",
]

DATASET_TITLES = {
    "NaturalGasPricesSentiment": "NaturalGasPrices\nSentiment",
    "CardanoSentiment": "CardanoSentiment",
    "DailyOilGasPrices": "DailyOilGasPrices",
    "BitcoinSentiment": "BitcoinSentiment",
    "Covid3Month": "Covid3Month",
}

HP_LABELS = {
    "fc_params": "Jeu de descripteurs TSFresh",
    "min_group": "Taille min. de groupe",
    "max_group": "Taille max. de groupe",
    "remove_proportion": "Part d'instances écartées",
    "max_depth": "Profondeur max. des arbres",
    "min_samples_leaf": "Échantillons min. par feuille",
}

FC_ORDER = ["minimal", "efficient", "comprehensive"]
FC_LABELS = {
    "minimal": "minimal",
    "efficient": "efficient",
    "comprehensive": "complet",
}

COLORS = {
    "slate": "#7b8a97",
    "slate_light": "#a9b7c4",
    "blue": "#2b5c8f",
    "blue_soft": "#5a84ab",
    "coral": "#d96b43",
    "teal": "#3f8f7b",
    "dark": "#2c3e50",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _fr(val: float, fmt: str = ".3f") -> str:
    return f"{val:{fmt}}".replace(".", ",")


def _fr_gain(val: float) -> str:
    if abs(val) < 0.05:
        return "0,0 %"
    return f"{_fr(val, '+.1f')} %"


def _fr_temps(secondes: float) -> str:
    if secondes < 10:
        return f"{_fr(secondes, '.1f')} s"
    return f"{_fr(secondes, '.0f')} s"


def _fr_p(p: float) -> str:
    if p < 0.001:
        return "p < 0,001"
    return f"p = {_fr(p, '.3f')}"


def _fr_facteur(facteur: float) -> str:
    if facteur >= 10:
        return f"{_fr(facteur, '.0f')}×"
    return f"{_fr(facteur, '.1f')}×"


def _formatter_fr(ndigits: int | None = None) -> FuncFormatter:
    def _fmt(x: float, _pos: int) -> str:
        if ndigits is not None:
            return _fr(x, f".{ndigits}f")
        return f"{x:g}".replace(".", ",")

    return FuncFormatter(_fmt)


def _style_axe(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.28, color="#666666")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#333333", labelsize=8.5)


def _sauver(fig: plt.Figure, chemin: Path) -> Path:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=200, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return chemin


def tracer_benchmark_papier() -> Path:
    """Compare les RMSE moyens publiés et réimplémentés sur 30 rééchantillonnages."""
    df = pd.read_csv(BENCH_DIR / "comparaison_papier.csv")
    models = ["FreshPRINCE", "RotF", "RandF", "XGBoost", "Ridge"]
    x = np.arange(len(models))
    w = 0.37

    fig, axes = plt.subplots(1, 5, figsize=(18.5, 4.9))
    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        sub = df[df["Dataset"] == ds].set_index("Model").reindex(models)
        paper_m = sub["Paper_Mean30_RMSE"].to_numpy(dtype=float)
        paper_se = sub["Paper_Std30_RMSE"].to_numpy(dtype=float) / np.sqrt(30.0)
        our_m = sub["Our_Mean30_RMSE"].to_numpy(dtype=float)
        our_se = sub["Our_Std30_RMSE"].to_numpy(dtype=float) / np.sqrt(30.0)

        err_kw = {"ecolor": "#333333", "elinewidth": 0.9, "capsize": 2.4, "capthick": 0.9}
        ax.bar(
            x - w / 2,
            paper_m,
            width=w,
            yerr=paper_se,
            color=COLORS["slate"],
            label="Article publié (Guijo-Rubio et al., 2023)",
            error_kw=err_kw,
            zorder=3,
        )
        ax.bar(
            x + w / 2,
            our_m,
            width=w,
            yerr=our_se,
            color=COLORS["blue"],
            label="Notre réimplémentation",
            error_kw=err_kw,
            zorder=3,
        )

        if ds == "Covid3Month":
            autres = np.concatenate([paper_m[:-1], our_m])
            ymax = 1.35 * float(np.max(autres))
            ax.set_ylim(0, ymax)
            ridge_pub = float(paper_m[-1])
            ax.annotate(
                f"CSV publié : {_fr(ridge_pub, '.3f')}\n(hors échelle)",
                xy=(x[-1] - w / 2, ymax * 0.985),
                xytext=(x[-1] - 0.72, ymax * 0.78),
                ha="right",
                va="top",
                fontsize=7.6,
                color=COLORS["dark"],
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": "#cccccc",
                    "alpha": 0.95,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": COLORS["dark"],
                    "lw": 1.0,
                    "connectionstyle": "arc3,rad=-0.12",
                },
                zorder=5,
            )
        else:
            ymax = float(np.max(np.concatenate([paper_m + paper_se, our_m + our_se])))
            ax.set_ylim(0, ymax * 1.15)

        ax.set_title(DATASET_TITLES[ds], pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=28, ha="right")
        ax.yaxis.set_major_formatter(_formatter_fr())
        if i == 0:
            ax.set_ylabel("RMSE moyen (30 rééchantillonnages)")
        _style_axe(ax, grid_axis="y")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle(
        "Comparaison des modèles publiés et réimplémentés sur 30 rééchantillonnages",
        fontsize=13,
        fontweight="bold",
        y=1.035,
    )
    fig.text(
        0.5,
        0.96,
        "RMSE moyen ± erreur standard (n = 30), axe vertical plafonné sur Covid3Month pour préserver la lisibilité",
        ha="center",
        fontsize=9.2,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.885])
    return _sauver(fig, BENCH_DIR / "comparaison_modeles_papier.png")


def tracer_ablation_modeles() -> Path:
    """Compare séries brutes aplaties et descripteurs TSFresh en RMSE médian."""
    df = pd.read_csv(BENCH_DIR / "synthese_robuste.csv")
    familles = [
        ("RotF", "FreshPRINCE", "RotF"),
        ("RandF", "Fresh-RandF", "RandF"),
        ("XGBoost", "Fresh-XGBoost", "XGBoost"),
        ("Ridge", "Fresh-Ridge", "Ridge"),
    ]
    x = np.arange(len(familles))
    w = 0.37

    fig, axes = plt.subplots(1, 5, figsize=(18.5, 4.9))
    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        sub = df[df["Dataset"] == ds].set_index("Model")
        bruts = [float(sub.loc[m_raw, "median"]) for m_raw, _, _ in familles]
        tsf = [float(sub.loc[m_tsf, "median"]) for _, m_tsf, _ in familles]

        ax.bar(
            x - w / 2,
            bruts,
            width=w,
            color=COLORS["slate"],
            label="Séries brutes aplaties",
            zorder=3,
        )
        ax.bar(
            x + w / 2,
            tsf,
            width=w,
            color=COLORS["coral"],
            label="Descripteurs TSFresh",
            zorder=3,
        )

        ymax = float(max(max(bruts), max(tsf)))
        n_inst = int(sub.loc["Fresh-Ridge", "n_explosions"])
        if n_inst > 0:
            ax.set_ylim(0, ymax * 1.30)
            ax.text(
                0.97,
                0.96,
                f"Fresh-Ridge : {n_inst}/30 tirages instables",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.6,
                color="#8c3b20",
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "#fff7f4",
                    "edgecolor": "#e6b8a8",
                    "alpha": 0.96,
                },
                zorder=5,
            )
        else:
            ax.set_ylim(0, ymax * 1.15)

        ax.set_title(DATASET_TITLES[ds], pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, lbl in familles], rotation=20, ha="right")
        ax.yaxis.set_major_formatter(_formatter_fr())
        if i == 0:
            ax.set_ylabel("RMSE médian (30 rééchantillonnages)")
        _style_axe(ax, grid_axis="y")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle(
        "Apport des descripteurs TSFresh par famille de modèles",
        fontsize=13,
        fontweight="bold",
        y=1.035,
    )
    fig.text(
        0.5,
        0.96,
        "RMSE médian sur 30 rééchantillonnages (un tirage est dit instable lorsque RMSE > 2 × médiane)",
        ha="center",
        fontsize=9.2,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.885])
    return _sauver(fig, BENCH_DIR / "ablation_tsfresh_modeles.png")


def tracer_tuning(
    df: pd.DataFrame | None = None,
    synth: pd.DataFrame | None = None,
) -> Path:
    """Compare FreshPRINCE par défaut et optimisé en validation croisée imbriquée."""
    if df is None:
        df = pd.read_csv(TUNING_DIR / "resultats_par_resample.csv")
    if synth is None:
        synth = pd.read_csv(TUNING_DIR / "synthese_defaut_vs_tune.csv")
    synth_idx = synth.set_index("dataset")

    fig, axes = plt.subplots(1, 5, figsize=(18.5, 4.9))
    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        sub = df[df["dataset"] == ds]
        d_vals = sub["rmse_default"].to_numpy(dtype=float)
        t_vals = sub["rmse_tuned"].to_numpy(dtype=float)

        bp = ax.boxplot(
            [d_vals, t_vals],
            tick_labels=["Par défaut", "Optimisé"],
            patch_artist=True,
            widths=0.52,
            showfliers=True,
            medianprops={"color": "#111111", "linewidth": 1.6},
            whiskerprops={"color": "#555555", "linewidth": 1.0},
            capprops={"color": "#555555", "linewidth": 1.0},
            flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.65, "color": "#555555"},
        )
        for patch, color in zip(bp["boxes"], [COLORS["slate_light"], COLORS["blue"]]):
            patch.set_facecolor(color)
            patch.set_edgecolor("#333333")
            patch.set_linewidth(0.8)
            patch.set_alpha(0.92)

        all_vals = np.concatenate([d_vals, t_vals])
        ymin, ymax = float(np.min(all_vals)), float(np.max(all_vals))
        span = max(ymax - ymin, 1e-6)
        ax.set_ylim(ymin - 0.08 * span, ymax + 0.36 * span)

        row = synth_idx.loc[ds]
        gain = float(row["gain_mean_pct"])
        p_val = float(row["wilcoxon_p"])
        ax.text(
            0.5,
            0.96,
            f"Gain moyen : {_fr_gain(gain)}\nWilcoxon : {_fr_p(p_val)}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.3,
            color=COLORS["dark"],
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "#f7f9fb",
                "edgecolor": "#d5dde5",
                "alpha": 0.96,
            },
        )

        ax.set_title(DATASET_TITLES[ds], pad=8)
        ax.yaxis.set_major_formatter(_formatter_fr())
        if i == 0:
            ax.set_ylabel("RMSE (10 rééchantillonnages)")
        _style_axe(ax, grid_axis="y")

    fig.suptitle(
        "FreshPRINCE par défaut contre optimisé (validation croisée imbriquée)",
        fontsize=13,
        fontweight="bold",
        y=1.025,
    )
    fig.text(
        0.5,
        0.955,
        "Distribution du RMSE sur 10 rééchantillonnages, gain positif = baisse du RMSE",
        ha="center",
        fontsize=9.2,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.915])
    return _sauver(fig, TUNING_DIR / "comparaison_defaut_vs_tune.png")


def tracer_importance(bests: dict | None = None) -> Path:
    """Trace l'importance fANOVA des hyperparamètres sur la validation croisée."""
    if bests is None:
        with (TUNING_DIR / "meilleurs_hyperparametres.json").open(encoding="utf-8") as f:
            bests = json.load(f)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.2))
    axes_flat = axes.flat

    for ax, ds in zip(axes_flat, DATASETS):
        imps = bests[ds].get("importance_fanova_cv", {})
        items = sorted(imps.items(), key=lambda kv: kv[1])
        labels = [HP_LABELS.get(k, k) for k, _ in items]
        vals = [float(v) for _, v in items]
        y = np.arange(len(labels))
        colors = [
            COLORS["coral"] if i == len(vals) - 1 else COLORS["blue_soft"]
            for i in range(len(vals))
        ]

        ax.barh(y, vals, height=0.62, color=colors, edgecolor="none", zorder=3)
        for yi, v in zip(y, vals):
            ax.text(
                v + 0.018,
                yi,
                _fr(v, ".3f"),
                va="center",
                ha="left",
                fontsize=8.4,
                color=COLORS["dark"],
            )

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.xaxis.set_major_formatter(_formatter_fr(1))
        ax.set_title(ds, pad=8)
        _style_axe(ax, grid_axis="x")

    axes_flat[-1].axis("off")

    fig.suptitle(
        "Importance des hyperparamètres par jeu de données",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        0.96,
        "Importance estimée par fANOVA sur le score de validation croisée interne (200 essais Optuna par jeu)",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    return _sauver(fig, TUNING_DIR / "importance_hyperparametres.png")


def tracer_ablation_tsfresh(
    df: pd.DataFrame | None = None,
    synth: pd.DataFrame | None = None,
) -> Path:
    """Compare les jeux minimal, efficient et complet de TSFresh sur 30 rééchantillonnages."""
    if df is None:
        df = pd.read_csv(ABLATION_DIR / "ablation_par_resample.csv")
    if synth is None:
        synth = pd.read_csv(ABLATION_DIR / "synthese_ablation.csv")

    fig, axes = plt.subplots(2, 3, figsize=(15.8, 7.9))
    axes_flat = axes.flat
    palette = [COLORS["teal"], COLORS["coral"], COLORS["blue"]]

    for ax, ds in zip(axes_flat, DATASETS):
        sub_df = df[df["dataset"] == ds]
        sub_s = synth[synth["dataset"] == ds].set_index("fc_params")

        data = [
            sub_df[sub_df["fc_params"] == fc]["rmse"].to_numpy(dtype=float)
            for fc in FC_ORDER
        ]
        n_feats = [int(sub_s.loc[fc, "n_features"]) for fc in FC_ORDER]
        xlabels = [f"{FC_LABELS[fc]}\n({n} desc.)" for fc, n in zip(FC_ORDER, n_feats)]

        bp = ax.boxplot(
            data,
            tick_labels=xlabels,
            patch_artist=True,
            widths=0.52,
            showfliers=True,
            medianprops={"color": "#111111", "linewidth": 1.6},
            whiskerprops={"color": "#555555", "linewidth": 1.0},
            capprops={"color": "#555555", "linewidth": 1.0},
            flierprops={"marker": "o", "markersize": 3.2, "alpha": 0.65, "color": "#555555"},
        )
        for patch, color in zip(bp["boxes"], palette):
            patch.set_facecolor(color)
            patch.set_edgecolor("#333333")
            patch.set_linewidth(0.8)
            patch.set_alpha(0.88)

        paper_mean = sub_s.loc["comprehensive", "paper_mean30_rmse"]
        if pd.notna(paper_mean):
            ax.axhline(
                float(paper_mean),
                color=COLORS["dark"],
                linestyle="--",
                linewidth=1.3,
                zorder=2,
            )

        all_vals = np.concatenate(data)
        if pd.notna(paper_mean):
            all_vals = np.append(all_vals, float(paper_mean))
        ymin, ymax = float(np.min(all_vals)), float(np.max(all_vals))
        span = max(ymax - ymin, 1e-6)
        ax.set_ylim(ymin - 0.08 * span, ymax + 0.44 * span)

        r_min = sub_s.loc["minimal"]
        r_eff = sub_s.loc["efficient"]
        r_cmp = sub_s.loc["comprehensive"]
        txt = (
            f"minimal : {_fr_gain(float(r_min['gain_pct_vs_comprehensive']))}, "
            f"{_fr_temps(float(r_min['fit_predict_s_mean']))} "
            f"({_fr_facteur(float(r_min['speedup_vs_comprehensive']))} plus rapide)\n"
            f"efficient : {_fr_gain(float(r_eff['gain_pct_vs_comprehensive']))}, "
            f"{_fr_temps(float(r_eff['fit_predict_s_mean']))} "
            f"({_fr_facteur(float(r_eff['speedup_vs_comprehensive']))})\n"
            f"complet : {_fr_temps(float(r_cmp['fit_predict_s_mean']))} (référence)"
        )
        ax.text(
            0.5,
            0.97,
            txt,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.9,
            linespacing=1.35,
            color=COLORS["dark"],
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "#f7f9fb",
                "edgecolor": "#d5dde5",
                "alpha": 0.96,
            },
            zorder=5,
        )

        ax.set_title(ds, pad=8)
        ax.set_ylabel("RMSE (30 rééchantillonnages)")
        ax.yaxis.set_major_formatter(_formatter_fr())
        _style_axe(ax, grid_axis="y")

    ax_leg = axes_flat[-1]
    ax_leg.axis("off")
    handles = [
        Patch(facecolor=COLORS["teal"], edgecolor="#333333", alpha=0.88, label="minimal (descripteurs de base)"),
        Patch(facecolor=COLORS["coral"], edgecolor="#333333", alpha=0.88, label="efficient (sans les plus coûteux)"),
        Patch(facecolor=COLORS["blue"], edgecolor="#333333", alpha=0.88, label="complet (tous les descripteurs)"),
        Line2D([0], [0], color=COLORS["dark"], linestyle="--", linewidth=1.3, label="Moyenne publiée (30 tirages)"),
    ]
    ax_leg.legend(
        handles=handles,
        loc="center",
        frameon=True,
        facecolor="#f7f9fb",
        edgecolor="#d5dde5",
        fontsize=9.5,
        borderpad=1.0,
        labelspacing=0.9,
    )

    fig.suptitle(
        "Ablation des jeux de descripteurs TSFresh sur 30 rééchantillonnages",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        0.96,
        "Forêt de rotation par défaut, gain positif = baisse du RMSE moyen par rapport au jeu complet",
        ha="center",
        fontsize=9.3,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    return _sauver(fig, ABLATION_DIR / "ablation_jeux_features_30_resamples.png")


def main() -> None:
    chemins = [
        tracer_benchmark_papier(),
        tracer_ablation_modeles(),
        tracer_tuning(),
        tracer_importance(),
        tracer_ablation_tsfresh(),
    ]
    for p in chemins:
        print(f"Figure enregistrée : {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
