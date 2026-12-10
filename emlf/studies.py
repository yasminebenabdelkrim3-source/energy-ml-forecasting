"""Walk-forward studies: refit at the start of every test year on all earlier data, predict that year.

A gap of `h` days is left between the training targets and the test year, since a target at t
uses returns up to t + h (no overlap leakage).
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import HAR_COLS, direction_features, forward_return, forward_vol, vol_features
from .lstm import LSTMRegressor

LSTM_COLS = ["log_rv_d", "log_rv_w", "log_rv_m", "ret_d", "other_log_rv_w", "log_vix"]


def _year_splits(index, first_test_year, last_test_year=None):
    years = sorted(set(index.year))
    for y in years:
        if y < first_test_year or (last_test_year and y > last_test_year):
            continue
        yield y, index.year < y, index.year == y


def diebold_mariano(e_model, e_bench, h):
    """DM test on squared-error loss differential with Newey-West variance (lag h - 1).
    Negative statistic = model better than benchmark."""
    d = e_model**2 - e_bench**2
    n = len(d)
    dc = d - d.mean()
    gamma = [dc @ dc / n] + [dc[k:] @ dc[:-k] / n for k in range(1, h)]
    var = gamma[0] + 2 * sum((1 - k / h) * g for k, g in enumerate(gamma[1:], start=1))
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def volatility_study(rets, vix, asset, h=5, first_test_year=2008, last_test_year=None, lstm=True):
    """Models, all refitted every year on past data only:
    - har: HAR regression on log daily, weekly, monthly realised vol (the benchmark);
    - har_x: ridge regression on all features (HAR + cross-asset + VIX + asymmetry + seasonality);
    - boosting: gradient boosting on all features, predicting the target directly;
    - har_boosting: HAR plus gradient boosting fitted on the HAR residuals;
    - har_lstm: HAR plus an LSTM (22-day sequences, early stopping) fitted on the HAR residuals."""
    f = vol_features(rets, vix, asset)
    y = np.log(forward_vol(rets[asset], h))
    data = pd.concat([f, y.rename("y")], axis=1).dropna()
    X, Y = data.drop(columns="y"), data["y"]
    names = ["har", "har_x", "boosting", "har_boosting"] + (["har_lstm"] if lstm else [])
    preds, idx = {k: [] for k in names}, []
    for year, tr, te in _year_splits(data.index, first_test_year, last_test_year):
        tr = tr.copy()
        last = np.flatnonzero(tr)
        if len(last) <= h or te.sum() == 0:
            continue
        tr[last[-h:]] = False                          # drop the last h targets that overlap the test year
        har = LinearRegression().fit(X.loc[tr, HAR_COLS], Y[tr])
        p_har = har.predict(X.loc[te, HAR_COLS])
        resid = Y[tr] - har.predict(X.loc[tr, HAR_COLS])
        preds["har"].append(p_har)
        preds["har_x"].append(make_pipeline(StandardScaler(), RidgeCV(alphas=[0.1, 1, 10, 100]))
                              .fit(X[tr], Y[tr]).predict(X[te]))
        gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                           min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        preds["boosting"].append(gb.fit(X[tr], Y[tr]).predict(X[te]))
        gbr = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.03, max_depth=3, min_samples_leaf=100,
                                            l2_regularization=5.0, random_state=0)
        preds["har_boosting"].append(p_har + gbr.fit(X[tr], resid).predict(X[te]))
        if lstm:
            Xl = X[LSTM_COLS].to_numpy()
            m = LSTMRegressor(seed=year).fit(Xl[np.asarray(tr)], resid.to_numpy())
            upto = np.flatnonzero(np.asarray(te))[-1] + 1
            preds["har_lstm"].append(p_har + m.predict(Xl[:upto], int(te.sum())))
        idx.append(data.index[te])
    index = idx[0].append(idx[1:]) if len(idx) > 1 else idx[0]
    out = pd.DataFrame({k: np.concatenate(v) for k, v in preds.items()}, index=index)
    out["actual"] = Y.loc[index]
    return out


def vol_metrics(pred: pd.DataFrame, h: int):
    y = pred["actual"].to_numpy()
    e_har = pred["har"].to_numpy() - y
    res = {}
    for k in [c for c in pred.columns if c != "actual"]:
        e = pred[k].to_numpy() - y
        var_t, var_p = np.exp(2 * y), np.exp(2 * pred[k].to_numpy())
        qlike = np.mean(var_t / var_p - np.log(var_t / var_p) - 1)
        row = {"rmse_log_vol": float(np.sqrt(np.mean(e**2))), "mae_log_vol": float(np.mean(np.abs(e))),
               "qlike": float(qlike), "r2_oos_vs_har": float(1 - np.mean(e**2) / np.mean(e_har**2))}
        if k != "har":
            row["dm_stat_vs_har"], row["dm_pvalue"] = diebold_mariano(e, e_har, h)
        res[k] = row
    return res


def direction_study(rets, vix, asset, h=5, first_test_year=2008, last_test_year=None):
    f = direction_features(rets, vix, asset)
    fr = forward_return(rets[asset], h)
    data = pd.concat([f, fr.rename("fwd")], axis=1).dropna()
    X, up = data.drop(columns="fwd"), (data["fwd"] > 0).astype(int)
    rows = []
    for year, tr, te in _year_splits(data.index, first_test_year, last_test_year):
        tr = tr.copy()
        last = np.flatnonzero(tr)
        tr[last[-h:]] = False
        logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(X[tr], up[tr])
        gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                            min_samples_leaf=50, l2_regularization=1.0, random_state=0).fit(X[tr], up[tr])
        rows.append(pd.DataFrame({"logit": logit.predict_proba(X[te])[:, 1], "boosting": gb.predict_proba(X[te])[:, 1],
                                  "base_rate": up[tr].mean(), "actual": up[te]}, index=data.index[te]))
    return pd.concat(rows)


def direction_metrics(pred: pd.DataFrame, h: int):
    """Accuracy on non-overlapping h-day periods (every h-th day), with a binomial test against
    the better of 50 % and always predicting the training majority class."""
    sub = pred.iloc[::h]
    y = sub["actual"].to_numpy()
    majority = (sub["base_rate"] > 0.5).astype(int).to_numpy()
    acc_major = float((majority == y).mean())
    res = {"n_periods": int(len(y)), "share_up": float(y.mean()), "majority_class_accuracy": acc_major}
    for k in ["logit", "boosting"]:
        p = sub[k].to_numpy()
        hit = ((p > 0.5).astype(int) == y)
        ref = max(0.5, acc_major)
        res[k] = {"accuracy": float(hit.mean()), "auc": float(roc_auc_score(y, p)),
                  "brier": float(np.mean((p - y) ** 2)),
                  "pvalue_vs_reference": float(stats.binomtest(int(hit.sum()), len(hit), ref, alternative="greater").pvalue)}
    return res


STRESS_EPISODES = [  # public, well-documented market stress periods
    ("2001-09-11", "2001-11-30", "9/11 and oil collapse"),
    ("2008-09-15", "2009-03-31", "Global financial crisis"),
    ("2014-11-27", "2015-01-31", "OPEC decides not to cut"),
    ("2020-02-24", "2020-05-31", "Covid crash, negative WTI"),
    ("2021-02-10", "2021-02-28", "Texas freeze (Henry Hub spike)"),
    ("2022-02-24", "2022-09-30", "Russia-Ukraine energy crisis"),
]


def anomaly_features(rets, vix):
    """Daily moves scaled by the trailing one-year volatility (known at t), plus the VIX move."""
    sd = rets.rolling(252).std().shift(1)
    f = (rets / sd).add_prefix("z_")
    lv = np.log(vix.reindex(rets.index))
    dv = lv.diff()
    f["z_vix"] = dv / dv.rolling(252).std().shift(1)
    return f.dropna()


def anomaly_study(rets, vix, contamination=0.01, first_test_year=2001):
    f = anomaly_features(rets, vix)
    flags_if, flags_z = [], []
    for year, tr, te in _year_splits(f.index, first_test_year):
        iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=0).fit(f[tr])
        thr = np.quantile(-iso.score_samples(f[tr]), 1 - contamination)   # threshold set on past data only
        flags_if.append(pd.Series(-iso.score_samples(f[te]) > thr, index=f.index[te]))
        zmax = f.abs().max(axis=1)
        zthr = np.quantile(zmax[tr], 1 - contamination)
        flags_z.append(pd.Series(zmax[te] > zthr, index=f.index[te]))
    flags = pd.DataFrame({"isolation_forest": pd.concat(flags_if), "max_abs_z": pd.concat(flags_z)})
    in_ep = pd.Series(False, index=flags.index)
    for a, b, _ in STRESS_EPISODES:
        in_ep |= (flags.index >= a) & (flags.index <= b)
    res = {"days": int(len(flags)), "share_days_in_episodes": float(in_ep.mean())}
    for k in flags.columns:
        fl = flags[k]
        share = float(in_ep[fl].mean()) if fl.sum() else float("nan")
        res[k] = {"flagged_days": int(fl.sum()), "share_flagged_in_episodes": share,
                  "lift": share / float(in_ep.mean()) if in_ep.mean() > 0 else float("nan"),
                  "episodes_detected": int(sum(fl[(flags.index >= a) & (flags.index <= b)].any()
                                               for a, b, _ in STRESS_EPISODES))}
    return flags, res
