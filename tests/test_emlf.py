import numpy as np
import pandas as pd
import pytest

from emlf.features import forward_vol, vol_features, direction_features
from emlf.lstm import LSTMRegressor
from emlf.studies import anomaly_study, diebold_mariano, direction_metrics, direction_study, volatility_study


def synthetic(n=2600, seed=0):
    """Two GARCH(1,1) return series and a VIX-like series on business days."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n)
    out = {}
    for name in ["brent", "henry_hub"]:
        r, v = np.zeros(n), np.full(n, 0.02**2)
        for t in range(1, n):
            v[t] = 2e-6 + 0.08 * r[t - 1] ** 2 + 0.9 * v[t - 1]
            r[t] = np.sqrt(v[t]) * rng.standard_normal()
        out[name] = r
    rets = pd.DataFrame(out, index=idx)
    vix = pd.Series(20 * np.exp(np.cumsum(rng.normal(0, 0.03, n)) * 0.2), index=idx)
    return rets, vix


def test_target_uses_only_the_next_h_days():
    r = pd.Series(np.r_[np.zeros(10), 0.1, np.zeros(10)], index=pd.bdate_range("2020-01-01", periods=21))
    fv = forward_vol(r, 5)
    assert fv.iloc[9] > 0.5 and fv.iloc[5] > 0.5          # windows t+1..t+5 that contain day 10
    assert fv.iloc[10] == pytest.approx(0.01) and fv.iloc[4] == pytest.approx(0.01)


def test_features_do_not_look_ahead():
    rets, vix = synthetic(400)
    f1 = vol_features(rets, vix, "brent")
    rets2 = rets.copy(); rets2.iloc[300:] *= 5
    f2 = vol_features(rets2, vix, "brent")
    pd.testing.assert_frame_equal(f1.iloc[:300], f2.iloc[:300])
    d1, d2 = direction_features(rets, vix, "brent"), direction_features(rets2, vix, "brent")
    pd.testing.assert_frame_equal(d1.iloc[:300], d2.iloc[:300])


def test_volatility_study_runs_and_har_is_the_benchmark():
    rets, vix = synthetic()
    pred = volatility_study(rets, vix, "brent", first_test_year=2020, lstm=False)
    assert set(pred.index.year) == {2020, 2021}
    assert np.corrcoef(pred["har"], pred["actual"])[0, 1] > 0.3   # GARCH volatility is forecastable


def test_diebold_mariano_sign():
    rng = np.random.default_rng(0)
    e_bench = rng.normal(0, 1, 2000)
    stat, p = diebold_mariano(0.8 * e_bench + rng.normal(0, 0.1, 2000), e_bench, h=5)
    assert stat < 0 and p < 0.01


def test_no_edge_on_unpredictable_returns():
    rets, vix = synthetic()
    m = direction_metrics(direction_study(rets, vix, "brent", first_test_year=2016), h=5)
    assert m["logit"]["pvalue_vs_reference"] > 0.01
    assert 0.4 < m["logit"]["accuracy"] < 0.6


def test_anomaly_detector_finds_injected_shocks():
    rets, vix = synthetic()
    shocks = rets.index[[1500, 1800, 2100, 2400]]
    rets.loc[shocks, "brent"] = -0.25
    flags, _ = anomaly_study(rets, vix, first_test_year=2015)
    assert flags.loc[shocks, "isolation_forest"].all()


def test_lstm_learns_a_simple_sequence_rule():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((3000, 2))
    y = X[:, 0] + np.r_[0, X[:-1, 0]] + np.r_[0, 0, X[:-2, 0]]      # sum of the last three values
    m = LSTMRegressor(lookback=5, hidden=16, max_epochs=60, patience=6, lr=5e-3).fit(X[:2500], y[:2500])
    p = m.predict(X, 500)
    assert 1 - np.mean((p - y[2500:]) ** 2) / np.var(y[2500:]) > 0.8
