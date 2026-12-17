"""Ingestion : consommation RTE (éCO2mix) et températures historiques (Open-Meteo).

Les deux sources sont mises en cache en Parquet dans ``data/raw``. Relancer la commande
ne re-télécharge que ce qui manque (``--force`` pour tout rafraîchir).
"""

from __future__ import annotations

import argparse
import io
import logging
from datetime import date, timedelta

import pandas as pd
import requests

from conso_elec import config

log = logging.getLogger(__name__)


def fetch_consumption(force: bool = False) -> pd.DataFrame:
    """Consommation nationale au pas horaire (MW) et prévision J-1 publiée par RTE."""
    path = config.RAW_DIR / "consommation.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)

    frames = []
    for dataset in config.ODRE_DATASETS:
        url = config.ODRE_EXPORT.format(dataset=dataset)
        log.info("téléchargement %s", dataset)
        resp = requests.get(url, timeout=600)
        resp.raise_for_status()
        frames.append(pd.read_parquet(io.BytesIO(resp.content)))

    df = to_hourly(pd.concat(frames, ignore_index=True))
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def to_hourly(raw: pd.DataFrame) -> pd.DataFrame:
    """Passe du pas 15/30 min au pas horaire, en heure UTC (pas d'ambiguïté au changement d'heure)."""
    df = raw.copy()
    df["date_heure"] = pd.to_datetime(df["date_heure"], utc=True)
    df = df.drop_duplicates("date_heure").set_index("date_heure").sort_index()
    hourly = df[["consommation", "prevision_j1"]].astype(float).resample("1h").mean()
    # Une heure sans aucune mesure reste NaN : elle sera ignorée à l'entraînement et au scoring.
    return hourly


def _fetch_city_temperature(name: str, lat: float, lon: float, end: str) -> pd.Series:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": config.START_DATE,
        "end_date": end,
        "hourly": "temperature_2m",
        "timezone": "UTC",
    }
    resp = requests.get(config.OPEN_METEO_ARCHIVE, params=params, timeout=300)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    idx = pd.to_datetime(hourly["time"], utc=True)
    return pd.Series(hourly["temperature_2m"], index=idx, name=name, dtype=float)


def fetch_temperature(force: bool = False) -> pd.DataFrame:
    """Température par ville + température nationale pondérée par la population."""
    path = config.RAW_DIR / "temperature.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)

    # L'archive Open-Meteo a quelques jours de retard sur le temps réel.
    end = (date.today() - timedelta(days=5)).isoformat()
    cols = {}
    for name, (lat, lon, _) in config.CITIES.items():
        log.info("températures %s", name)
        cols[name] = _fetch_city_temperature(name, lat, lon, end)
    temp = pd.DataFrame(cols)
    temp["temperature"] = national_temperature(temp)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    temp.to_parquet(path)
    return temp


def national_temperature(temp: pd.DataFrame) -> pd.Series:
    weights = pd.Series({name: w for name, (_, _, w) in config.CITIES.items()})
    weights = weights[weights.index.isin(temp.columns)]
    return temp[weights.index].mul(weights).sum(axis=1, min_count=1) / weights.sum()


def load_dataset(force: bool = False) -> pd.DataFrame:
    conso = fetch_consumption(force)
    temp = fetch_temperature(force)
    df = conso.join(temp[["temperature"]], how="inner")
    return df[df.index >= pd.Timestamp(config.START_DATE, tz="UTC")]


def missing_ranges(series: pd.Series, min_hours: int = 24) -> pd.DataFrame:
    """Plages contiguës de valeurs manquantes d'au moins ``min_hours`` heures."""
    missing = series.isna()
    groups = (missing != missing.shift()).cumsum()[missing]
    ranges = (
        series.index[missing].to_series().groupby(groups.to_numpy()).agg(["min", "max", "count"])
    )
    ranges.columns = ["debut", "fin", "heures"]
    return ranges[ranges["heures"] >= min_hours].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Télécharge consommation et températures.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = load_dataset(force=args.force)
    log.info("%d heures, du %s au %s", len(df), df.index.min(), df.index.max())
    for col in ["consommation", "temperature"]:
        for _, gap in missing_ranges(df[col]).iterrows():
            log.warning("%s manquante : %s -> %s (%d h)", col, gap.debut, gap.fin, gap.heures)


if __name__ == "__main__":
    main()
