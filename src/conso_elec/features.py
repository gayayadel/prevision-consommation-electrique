"""Construction des variables explicatives pour une prévision J-1.

Contexte opérationnel : la prévision du jour J est produite la veille (J-1) vers midi.
À ce moment, la dernière consommation connue est celle de J-1 au matin. On ne s'autorise
donc que des retards d'**au moins 48 heures** : ``lag_48h`` (même heure, J-2) et
``lag_168h`` (même heure, semaine précédente). Toute variable plus récente serait une fuite
d'information et rendrait le backtest artificiellement bon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from conso_elec.calendar_fr import bridge_days, holiday_set
from conso_elec.config import TIMEZONE

FEATURES = [
    "heure",
    "jour_semaine",
    "jour_annee_sin",
    "jour_annee_cos",
    "ferie",
    "pont",
    "vacances_noel",
    "aout",
    "temperature",
    "temp_lissee_24h",
    "temp_lissee_72h",
    "degres_chauffage",
    "lag_48h",
    "lag_168h",
    "moyenne_j2",
    "temp_lag_48h",
    "tendance",
]


def _require_hourly(index: pd.DatetimeIndex) -> None:
    if index.tz is None:
        raise ValueError("l'index doit être en UTC (tz-aware)")
    if len(index) > 1 and not (index[1:] - index[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("l'index doit être horaire et régulier (utiliser resample('1h'))")


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(TIMEZONE)
    days = pd.Series(local.date, index=index)
    holidays = holiday_set(range(local.year.min() - 1, local.year.max() + 2))
    bridges = bridge_days(holidays)
    doy = local.day_of_year.to_numpy()
    return pd.DataFrame(
        {
            "heure": local.hour,
            "jour_semaine": local.day_of_week,
            "jour_annee_sin": np.sin(2 * np.pi * doy / 365.25),
            "jour_annee_cos": np.cos(2 * np.pi * doy / 365.25),
            "ferie": days.isin(holidays).astype(int).to_numpy(),
            "pont": days.isin(bridges).astype(int).to_numpy(),
            "vacances_noel": (
                ((local.month == 12) & (local.day >= 24)) | ((local.month == 1) & (local.day <= 2))
            ).astype(int),
            "aout": (local.month == 8).astype(int),
            # Années écoulées depuis 2015 : capte l'évolution lente (efficacité, sobriété...).
            "tendance": (index - pd.Timestamp("2015-01-01", tz="UTC")).days / 365.25,
        },
        index=index,
    )


def temperature_features(temp: pd.Series) -> pd.DataFrame:
    """Le chauffage réagit avec inertie : on ajoute des températures lissées (bâtiments)."""
    return pd.DataFrame(
        {
            "temperature": temp,
            "temp_lissee_24h": temp.ewm(halflife=24).mean(),
            "temp_lissee_72h": temp.ewm(halflife=72).mean(),
            # Degrés de chauffage : seule la partie sous 15 °C pilote le chauffage électrique.
            "degres_chauffage": (15 - temp.ewm(halflife=24).mean()).clip(lower=0),
            "temp_lag_48h": temp.shift(48),
        }
    )


def lag_features(conso: pd.Series) -> pd.DataFrame:
    daily_mean = conso.rolling(24, min_periods=18).mean()
    return pd.DataFrame(
        {
            "lag_48h": conso.shift(48),
            "lag_168h": conso.shift(168),
            # Moyenne des 24 h se terminant 48 h avant l'heure cible.
            "moyenne_j2": daily_mean.shift(48),
        }
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` : index horaire UTC, colonnes ``consommation`` et ``temperature``."""
    _require_hourly(df.index)
    feats = pd.concat(
        [
            calendar_features(df.index),
            temperature_features(df["temperature"]),
            lag_features(df["consommation"]),
        ],
        axis=1,
    )
    return feats[FEATURES]
