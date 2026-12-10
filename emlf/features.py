"""Features and targets. Everything at date t uses information up to the close of t only."""
import numpy as np
import pandas as pd

ANN = np.sqrt(252)
FLOOR = 1e-4  # floor on |return| before taking logs (stale prices give zero returns)


def realised_vol(r: pd.Series, window: int) -> pd.Series:
    """Annualised root mean square of the last `window` returns, including t."""
    return np.sqrt((r**2).rolling(window).mean()) * ANN


def forward_vol(r: pd.Series, h: int) -> pd.Series:
    """Target: annualised realised volatility over t+1 .. t+h."""
    fwd = (r**2).rolling(h).mean().shift(-h)
    return np.maximum(np.sqrt(fwd) * ANN, 0.01)   # floor at 1 %: stale prices can give five zero returns


def vol_features(rets: pd.DataFrame, vix: pd.Series, asset: str) -> pd.DataFrame:
    """HAR features (daily, weekly, monthly realised vol, in logs) plus cross-asset and VIX features."""
    r = rets[asset]
    other = [c for c in rets.columns if c != asset][0]
    f = pd.DataFrame(index=rets.index)
    f["log_rv_d"] = np.log(np.maximum(r.abs(), FLOOR) * ANN)
    f["log_rv_w"] = np.log(np.maximum(realised_vol(r, 5), FLOOR))
    f["log_rv_m"] = np.log(np.maximum(realised_vol(r, 22), FLOOR))
    f["log_rv_q"] = np.log(np.maximum(realised_vol(r, 66), FLOOR))
    f["ret_d"] = r
    f["ret_w"] = r.rolling(5).sum()
    f["ret_m"] = r.rolling(22).sum()
    f["neg_ret_w"] = np.minimum(f["ret_w"], 0.0)            # leverage / asymmetry effect
    f["other_log_rv_w"] = np.log(np.maximum(realised_vol(rets[other], 5), FLOOR))
    f["other_log_rv_m"] = np.log(np.maximum(realised_vol(rets[other], 22), FLOOR))
    lv = np.log(vix.reindex(rets.index))
    f["log_vix"] = lv
    f["dlog_vix_w"] = lv.diff(5)
    f["month_sin"] = np.sin(2 * np.pi * rets.index.month / 12)  # gas volatility is seasonal
    f["month_cos"] = np.cos(2 * np.pi * rets.index.month / 12)
    return f


HAR_COLS = ["log_rv_d", "log_rv_w", "log_rv_m"]


def direction_features(rets: pd.DataFrame, vix: pd.Series, asset: str) -> pd.DataFrame:
    r = rets[asset]
    other = [c for c in rets.columns if c != asset][0]
    f = pd.DataFrame(index=rets.index)
    for w in [1, 5, 22, 66, 252]:
        f[f"ret_{w}"] = r.rolling(w).sum()
    for w in [5, 22]:
        f[f"other_ret_{w}"] = rets[other].rolling(w).sum()
    f["vol_22"] = realised_vol(r, 22)
    f["vol_ratio"] = realised_vol(r, 5) / realised_vol(r, 66)
    f["log_vix"] = np.log(vix.reindex(rets.index))
    f["dlog_vix_w"] = f["log_vix"].diff(5)
    f["month_sin"] = np.sin(2 * np.pi * rets.index.month / 12)
    f["month_cos"] = np.cos(2 * np.pi * rets.index.month / 12)
    return f


def forward_return(r: pd.Series, h: int) -> pd.Series:
    return r.rolling(h).sum().shift(-h)
