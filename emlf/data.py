"""Daily Brent and WTI (EIA), Henry Hub natural gas (EIA) and VIX (CBOE).

Source: the public mirrors at https://github.com/datasets (oil-prices, natural-gas, finance-vix).
`download()` refreshes the snapshot in data/, which is committed so that results reproduce offline.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = "https://raw.githubusercontent.com/datasets"
SOURCES = {
    "brent": f"{RAW}/oil-prices/main/data/brent-daily.csv",
    "wti": f"{RAW}/oil-prices/main/data/wti-daily.csv",
    "henry_hub": f"{RAW}/natural-gas/main/data/daily.csv",
}
VIX = f"{RAW}/finance-vix/main/data/vix-daily.csv"
DATA = Path(__file__).resolve().parent.parent / "data"


def download() -> None:
    DATA.mkdir(exist_ok=True)
    cols = {k: pd.read_csv(u, parse_dates=["Date"]).set_index("Date")["Price"] for k, u in SOURCES.items()}
    vix = pd.read_csv(VIX, parse_dates=["DATE"]).set_index("DATE")["CLOSE"]
    cols["vix"] = vix
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "date"
    df.to_csv(DATA / "energy_daily.csv")


def load(start: str = "1997-01-01") -> pd.DataFrame:
    """Prices on common business days, short gaps forward-filled. WTI is kept for reference
    but not used for log returns, since it settled at -37 USD/bbl on 20 April 2020."""
    df = pd.read_csv(DATA / "energy_daily.csv", index_col=0, parse_dates=True)
    df = df.loc[start:]
    df["vix"] = df["vix"].ffill(limit=3)
    return df.dropna(subset=["brent", "henry_hub", "vix"])  # days where both energy prices are published


def log_returns(df: pd.DataFrame, cols=("brent", "henry_hub")) -> pd.DataFrame:
    r = np.log(df[list(cols)]).diff()
    return r.dropna()
