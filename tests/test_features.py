import numpy as np
import pandas as pd
import pytest

from conso_elec.features import FEATURES, build_features
from conso_elec.ingest import missing_ranges, national_temperature, to_hourly


@pytest.fixture
def hourly_df():
    idx = pd.date_range("2024-01-01", periods=24 * 30, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    temp = 8 + 5 * np.sin(np.arange(len(idx)) * 2 * np.pi / 24) + rng.normal(0, 1, len(idx))
    conso = 60_000 - 2_000 * temp + rng.normal(0, 500, len(idx))
    return pd.DataFrame({"consommation": conso, "temperature": temp}, index=idx)


def test_features_shape_and_columns(hourly_df):
    X = build_features(hourly_df)
    assert list(X.columns) == FEATURES
    assert len(X) == len(hourly_df)


def test_no_leakage_from_last_47_hours(hourly_df):
    """Modifier la consommation des 47 dernières heures ne doit changer aucune feature
    de l'heure cible : c'est la garantie qu'on respecte le contexte J-1."""
    X = build_features(hourly_df)
    altered = hourly_df.copy()
    altered.iloc[-47:, altered.columns.get_loc("consommation")] = 0
    X_alt = build_features(altered)
    pd.testing.assert_series_equal(X.iloc[-1], X_alt.iloc[-1])


def test_holiday_flag_uses_local_time(hourly_df):
    X = build_features(hourly_df)
    # 1er janvier 00:00 heure de Paris = 31/12 23:00 UTC (hors index) ; 1er janvier 22:00 UTC
    # = 23:00 à Paris, toujours férié ; 23:00 UTC = 2 janvier à Paris, non férié.
    assert X.loc[pd.Timestamp("2024-01-01 22:00", tz="UTC"), "ferie"] == 1
    assert X.loc[pd.Timestamp("2024-01-01 23:00", tz="UTC"), "ferie"] == 0


def test_rejects_irregular_index(hourly_df):
    with pytest.raises(ValueError):
        build_features(hourly_df.drop(hourly_df.index[5]))


def test_to_hourly_averages_quarter_hours():
    raw = pd.DataFrame(
        {
            "date_heure": pd.date_range("2024-01-01", periods=8, freq="15min", tz="UTC"),
            "consommation": [100, None, 200, None, 300, None, 500, None],
            "prevision_j1": [1, 1, 1, 1, 2, 2, 2, 2],
        }
    )
    hourly = to_hourly(raw)
    assert hourly["consommation"].tolist() == [150, 400]
    assert len(hourly) == 2


def test_national_temperature_weighting():
    temp = pd.DataFrame({"paris": [10.0], "lyon": [20.0]})
    t = national_temperature(temp).iloc[0]
    assert 10 < t < 12  # Paris pèse ~6 fois plus que Lyon


def test_missing_ranges():
    idx = pd.date_range("2024-01-01", periods=100, freq="1h", tz="UTC")
    s = pd.Series(1.0, index=idx)
    s.iloc[10:40] = np.nan
    s.iloc[60:62] = np.nan
    gaps = missing_ranges(s)
    assert len(gaps) == 1 and gaps.iloc[0]["heures"] == 30
