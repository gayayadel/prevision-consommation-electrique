"""Backtest à fenêtre croissante et comparaison à la prévision officielle de RTE."""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from conso_elec import config
from conso_elec.features import FEATURES, build_features
from conso_elec.ingest import load_dataset

log = logging.getLogger(__name__)

LGBM_PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=127,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=config.RANDOM_STATE,
    verbose=-1,
)


def metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    mask = y_true.notna() & y_pred.notna()
    err = (y_pred - y_true)[mask]
    return {
        "mape_pct": float((err.abs() / y_true[mask]).mean() * 100),
        "mae_mw": float(err.abs().mean()),
        "rmse_mw": float(np.sqrt((err**2).mean())),
        "biais_mw": float(err.mean()),
        "n_heures": int(mask.sum()),
    }


def training_mask(index: pd.DatetimeIndex) -> np.ndarray:
    keep = np.ones(len(index), dtype=bool)
    for start, end in config.EXCLUDED_PERIODS:
        keep &= ~(
            (index >= pd.Timestamp(start, tz=config.TIMEZONE))
            & (index < pd.Timestamp(end, tz=config.TIMEZONE) + pd.Timedelta(days=1))
        )
    return keep


def noisy_temperature(temp: pd.Series, sigma: float, seed: int = 0) -> pd.Series:
    """Simule l'erreur d'une prévision météo à J+1 : biais journalier + bruit horaire."""
    rng = np.random.default_rng(seed)
    days = temp.index.floor("D")
    unique_days = days.unique()
    daily = pd.Series(rng.normal(0, sigma, len(unique_days)), index=unique_days)
    hourly = rng.normal(0, sigma / 3, len(temp))
    return temp + daily.reindex(days).to_numpy() + hourly


def run_backtest(df: pd.DataFrame, test_years=config.TEST_YEARS, temp_noise: float = 1.5):
    X = build_features(df)
    y = df["consommation"]
    local_year = df.index.tz_convert(config.TIMEZONE).year

    # Mêmes features, mais calculées avec une température bruitée (prévision imparfaite).
    df_noisy = df.assign(temperature=noisy_temperature(df["temperature"], temp_noise))
    X_noisy = build_features(df_noisy)

    preds = []
    for year in test_years:
        train = (local_year < year) & y.notna().to_numpy() & training_mask(df.index)
        train &= X["lag_168h"].notna().to_numpy()
        test = local_year == year
        if not test.any():
            continue
        log.info("année %d : %d heures d'entraînement", year, train.sum())
        model = LGBMRegressor(**LGBM_PARAMS).fit(X[train], y[train])
        # La prévision RTE est biaisée par rapport à la série consolidée (écart de périmètre) :
        # on la recale sur le biais moyen observé l'année précédente, pour une comparaison juste.
        last_year = (local_year == year - 1) & y.notna().to_numpy()
        rte_bias = float((y[last_year] - df.loc[last_year, "prevision_j1"]).mean())
        preds.append(
            pd.DataFrame(
                {
                    "consommation": y[test],
                    "rte_j1": df.loc[test, "prevision_j1"],
                    "rte_j1_recale": df.loc[test, "prevision_j1"] + rte_bias,
                    "naif_j7": X.loc[test, "lag_168h"],
                    "lightgbm": model.predict(X[test]),
                    "lightgbm_meteo_bruitee": model.predict(X_noisy[test]),
                },
                index=df.index[test],
            )
        )
    importance = pd.Series(
        model.booster_.feature_importance(importance_type="gain"), index=FEATURES
    )
    return pd.concat(preds), importance / importance.sum() * 100


def summarize(preds: pd.DataFrame) -> dict:
    models = ["naif_j7", "rte_j1", "rte_j1_recale", "lightgbm", "lightgbm_meteo_bruitee"]
    # On ne compare que les heures où tous les modèles et la vérité sont disponibles.
    complete = preds.dropna()
    year = complete.index.tz_convert(config.TIMEZONE).year
    out = {"global": {m: metrics(complete["consommation"], complete[m]) for m in models}}
    for y_ in sorted(year.unique()):
        part = complete[year == y_]
        out[str(y_)] = {m: metrics(part["consommation"], part[m]) for m in models}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest des modèles de prévision J-1.")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    df = load_dataset()
    preds, importance = run_backtest(df)
    summary = summarize(preds)
    summary["periode_test"] = [str(preds.index.min()), str(preds.index.max())]

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    for name, m in summary["global"].items():
        log.info("%-24s MAPE %.2f %%  RMSE %.0f MW", name, m["mape_pct"], m["rmse_mw"])

    if not args.no_figures:
        from conso_elec.report import make_figures

        make_figures(df, preds, importance)


if __name__ == "__main__":
    main()
