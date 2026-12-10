"""Run the three studies on Brent and Henry Hub and write results/.

    python -m scripts.run_all          # full run, test years 2008-2026 (~3 minutes)
    python -m scripts.run_all --quick  # CI: two test years, no LSTM
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from emlf.data import load, log_returns
from emlf.studies import (STRESS_EPISODES, anomaly_study, direction_metrics, direction_study,
                          vol_metrics, volatility_study)

H = 5
COL = {"har": "#8f929c", "har_x": "#5b9be6", "boosting": "#c0504d", "har_boosting": "#f0a63a", "har_lstm": "#2e7d32"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    first = 2025 if args.quick else 2008

    d = load()
    rets = log_returns(d)
    summary = {"data": {"start": str(rets.index[0].date()), "end": str(rets.index[-1].date()), "days": len(rets),
                        "annualised_vol": {k: float(v) for k, v in (rets.std() * np.sqrt(252)).items()}},
               "settings": {"horizon_days": H, "first_test_year": first, "refit": "every January, all past data"}}

    vol, preds = {}, {}
    for asset in ["brent", "henry_hub"]:
        p = volatility_study(rets, d["vix"], asset, h=H, first_test_year=first, lstm=not args.quick)
        preds[asset] = p
        vol[asset] = {"all": vol_metrics(p, H)}
        if not args.quick:
            for name, a, b in [("2008-2014", 2008, 2014), ("2015-2019", 2015, 2019), ("2020-2026", 2020, 2026)]:
                sub = p[(p.index.year >= a) & (p.index.year <= b)]
                vol[asset][name] = {k: v["r2_oos_vs_har"] for k, v in vol_metrics(sub, H).items()}
    summary["volatility_forecast"] = vol

    summary["direction"] = {a: direction_metrics(direction_study(rets, d["vix"], a, h=H, first_test_year=first), H)
                            for a in ["brent", "henry_hub"]}

    flags, anom = anomaly_study(rets, d["vix"], first_test_year=2001 if not args.quick else 2024)
    anom["episodes"] = [{"start": a, "end": b, "label": l,
                         "isolation_forest_flags": int(flags.loc[a:b, "isolation_forest"].sum()),
                         "max_abs_z_flags": int(flags.loc[a:b, "max_abs_z"].sum())} for a, b, l in STRESS_EPISODES]
    anom["top_flagged_dates"] = [str(x.date()) for x in flags.index[flags["isolation_forest"]][:40]]
    summary["anomaly_detection"] = anom
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---------------------------------------------------------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    for i, asset in enumerate(["brent", "henry_hub"]):
        p = preds[asset]
        last = p[p.index.year >= p.index.year.max() - 1]
        ax[i].plot(np.exp(last["actual"]), color="k", lw=0.8, label="realised (next 5 days)")
        for k in ["har", "har_boosting"]:
            ax[i].plot(np.exp(last[k]), color=COL[k], lw=1, label=k)
        ax[i].set_title(f"{asset.replace('_', ' ').title()}: 5-day volatility forecast, out of sample")
        ax[i].legend()
    fig.tight_layout(); fig.savefig(out / "vol_forecast.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(15, 4.2))
    b = d["brent"].reindex(flags.index)
    ax.plot(b, color="#1f4e79", lw=0.7)
    fl = flags.index[flags["isolation_forest"]]
    ax.scatter(fl, b.loc[fl], color="#c0504d", s=14, zorder=3, label="Isolation Forest flag")
    for a, e, _ in STRESS_EPISODES:
        ax.axvspan(np.datetime64(a), np.datetime64(e), color="#f0a63a", alpha=0.18)
    ax.set_title("Brent (USD/bbl) with anomalous days flagged out of sample; shaded = documented stress episodes")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "anomalies.png", dpi=120); plt.close(fig)

    for a in vol:
        print(a, {k: round(v["r2_oos_vs_har"], 3) for k, v in vol[a]["all"].items()})
    for a, m in summary["direction"].items():
        print(a, "direction", round(m["logit"]["accuracy"], 3), round(m["boosting"]["accuracy"], 3), round(m["majority_class_accuracy"], 3))
    print({k: v for k, v in anom.items() if k in ("isolation_forest", "max_abs_z", "share_days_in_episodes")})


if __name__ == "__main__":
    main()
