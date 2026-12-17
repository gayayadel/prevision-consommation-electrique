"""Figures du rapport."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from conso_elec.config import FIGURES_DIR, TIMEZONE  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {
    "consommation": "#222222",
    "rte_j1": "#e67e22",
    "rte_j1_recale": "#e67e22",
    "lightgbm": "#1f4e79",
    "naif_j7": "#999999",
}
LABELS = {
    "consommation": "Consommation réalisée",
    "rte_j1": "Prévision RTE J-1",
    "rte_j1_recale": "Prévision RTE J-1 (recalée)",
    "lightgbm": "LightGBM (ce projet)",
    "naif_j7": "Naïf (semaine précédente)",
}


def plot_thermosensitivity(df: pd.DataFrame) -> None:
    daily = df.tz_convert(TIMEZONE).resample("D").mean().dropna()
    daily = daily[daily.index.day_of_week < 5]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(daily["temperature"], daily["consommation"] / 1e3, s=4, alpha=0.3, color="#1f4e79")
    ax.set_xlabel("Température nationale moyenne du jour (°C)")
    ax.set_ylabel("Consommation moyenne (GW)")
    ax.set_title("Thermosensibilité : jours ouvrés 2015-2026")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "thermosensibilite.png")
    plt.close(fig)


def plot_week(preds: pd.DataFrame) -> None:
    """Semaine d'hiver la plus chargée de la période de test."""
    local = preds.tz_convert(TIMEZONE)
    peak_day = local["consommation"].idxmax().normalize()
    week = local[peak_day - pd.Timedelta(days=3) : peak_day + pd.Timedelta(days=4)]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for col in ["consommation", "rte_j1_recale", "lightgbm"]:
        ax.plot(
            week.index,
            week[col] / 1e3,
            label=LABELS[col],
            color=COLORS[col],
            lw=2 if col == "consommation" else 1.4,
        )
    ax.set_ylabel("GW")
    ax.set_title(f"Semaine du pic de consommation ({peak_day:%d/%m/%Y})")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d/%m", tz=TIMEZONE))
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "semaine_pic.png")
    plt.close(fig)


def plot_error_by_hour(preds: pd.DataFrame) -> None:
    local = preds.dropna().tz_convert(TIMEZONE)
    fig, ax = plt.subplots(figsize=(9, 4))
    for col in ["naif_j7", "rte_j1_recale", "lightgbm"]:
        ape = (local[col] - local["consommation"]).abs() / local["consommation"] * 100
        ax.plot(
            ape.groupby(local.index.hour).mean(),
            marker="o",
            ms=3,
            label=LABELS[col],
            color=COLORS[col],
        )
    ax.set_xlabel("Heure (locale)")
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Erreur moyenne par heure de la journée (période de test)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "erreur_par_heure.png")
    plt.close(fig)


def plot_monthly_error(preds: pd.DataFrame) -> None:
    local = preds.dropna().tz_convert(TIMEZONE)
    month = local.index.tz_localize(None).to_period("M").to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 4))
    for col in ["rte_j1_recale", "lightgbm"]:
        ape = (local[col] - local["consommation"]).abs() / local["consommation"] * 100
        ax.plot(ape.groupby(month).mean(), marker="o", ms=3, label=LABELS[col], color=COLORS[col])
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Erreur mensuelle : LightGBM vs prévision officielle RTE")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "erreur_mensuelle.png")
    plt.close(fig)


def plot_importance(importance: pd.Series) -> None:
    imp = importance.sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color="#1f4e79")
    ax.set_xlabel("Part du gain total (%)")
    ax.set_title("Importance des variables (dernier modèle)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "importance_variables.png")
    plt.close(fig)


def make_figures(df: pd.DataFrame, preds: pd.DataFrame, importance: pd.Series) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_thermosensitivity(df)
    plot_week(preds)
    plot_error_by_hour(preds)
    plot_monthly_error(preds)
    plot_importance(importance)
