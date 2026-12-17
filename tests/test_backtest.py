import numpy as np
import pandas as pd

from conso_elec.backtest import metrics, noisy_temperature, training_mask


def test_metrics():
    y = pd.Series([100.0, 200.0, np.nan])
    p = pd.Series([110.0, 180.0, 50.0])
    m = metrics(y, p)
    assert m["n_heures"] == 2
    assert m["mape_pct"] == 10.0
    assert m["biais_mw"] == -5.0


def test_training_mask_excludes_lockdown():
    idx = pd.DatetimeIndex(["2020-03-01", "2020-04-15", "2020-06-15"], tz="UTC")
    assert training_mask(idx).tolist() == [True, False, True]


def test_noisy_temperature_is_reproducible_and_centered():
    idx = pd.date_range("2024-01-01", periods=24 * 365, freq="1h", tz="UTC")
    temp = pd.Series(10.0, index=idx)
    a, b = noisy_temperature(temp, 1.5), noisy_temperature(temp, 1.5)
    pd.testing.assert_series_equal(a, b)
    assert abs((a - temp).mean()) < 0.3
    assert 1.2 < (a - temp).std() < 1.9
