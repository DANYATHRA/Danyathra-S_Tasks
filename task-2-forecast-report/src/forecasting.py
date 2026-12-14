"""Final 1-7 December forecast with intervals, plus the hourly stretch goal."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _paths
import model_training as train
from model_evaluation import MODELS, SNAIVE, TEST, BLUE, ORANGE
from preprocessing import future_index, calendar_features
from common.data import load_window

FINAL_ORIGIN = pd.Timestamp("2026-12-01")


def interval_quantiles(val_preds, chosen, window):
    """10th and 90th percentiles of validation log errors (an 80% interval)."""
    v = val_preds[(val_preds.model == chosen) & (val_preds.window == window)].dropna()
    return np.log1p(v.actual).sub(np.log1p(v.forecast)).quantile([0.1, 0.9]).tolist()


def final_forecast(data, chosen, best, quantiles):
    idx = future_index(FINAL_ORIGIN)
    fc = pd.DataFrame({m: MODELS[m](data, FINAL_ORIGIN, train.WINDOWS.get(best[m])) for m in MODELS}, index=idx)
    low, high = quantiles
    fc["lower_80"] = np.expm1(np.log1p(fc[chosen]) + low)
    fc["upper_80"] = np.expm1(np.log1p(fc[chosen]) + high)
    fc.index.name = "date"
    fc.round(0).to_csv(_paths.OUT / "forecast_dec_01_07.csv")
    return fc


def plot_forecast(fc, chosen, observed):
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    hist = observed.loc["2026-11-01":]
    ax.plot(hist.index, hist, color="black", lw=1.2, label="Actual")
    ax.fill_between(fc.index, fc.lower_80, fc.upper_80, color=BLUE, alpha=.18, label="80% interval")
    ax.plot(fc.index, fc[chosen], color=BLUE, marker="o", ms=2.5, lw=1.6, label="SARIMA")
    ax.plot(fc.index, fc[SNAIVE], color=ORANGE, ls="--", lw=1.1, label=SNAIVE)
    ax.set_title("Figure 3. Forecast, 1-7 December"); ax.set_ylim(0, 5600)
    ax.legend(frameon=False, ncol=2, fontsize=6.5)
    ax.set_xticks(pd.to_datetime(["2026-11-01", "2026-11-15", "2026-12-01"]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.tight_layout(); fig.savefig(_paths.VIS / "fig3_forecast.png", dpi=250); plt.close(fig)


def hourly_forecast(data, window_hours, origin, train_window):
    """Split the daily SARIMA forecast using each hour's share in the last 8 weeks."""
    daily = train.sarima(data, origin, train_window)
    past = window_hours.loc[origin - pd.Timedelta(weeks=8): origin - pd.Timedelta(hours=1)].dropna()
    days = pd.date_range(past.index[0].normalize(), origin + pd.Timedelta(days=6), freq="D")
    off = pd.Series((days.dayofweek >= 5) | calendar_features(days).major_holiday.astype(bool).to_numpy(), index=days)
    shape = past.groupby([off.reindex(past.index.normalize()).to_numpy(), past.index.hour]).mean()
    shape = shape / shape.groupby(level=0).transform("sum")
    out = []
    for total, d in zip(daily, future_index(origin)):
        out.extend(total * shape.loc[bool(off[d])].reindex(range(24), fill_value=0).to_numpy())
    return pd.Series(out, index=pd.date_range(origin, periods=168, freq="h"), name="forecast")


def hourly_evaluation(data, train_window):
    """Compare with 'same hour last week' on the test weeks, then forecast 1-7 December."""
    hourly = load_window().Total
    rows = []
    for origin in TEST:
        idx = pd.date_range(origin, periods=168, freq="h")
        prev = pd.Series(hourly.reindex(idx - pd.Timedelta(days=7)).to_numpy(), index=idx)
        prev = prev.fillna(pd.Series(hourly.reindex(idx - pd.Timedelta(days=14)).to_numpy(), index=idx))
        rows.append(pd.DataFrame({"actual": hourly.reindex(idx), "naive": prev,
                                  "model": hourly_forecast(data, hourly, origin, train_window)}))
    r = pd.concat(rows).dropna()
    result = {}
    for col, label in [("naive", "Seasonal naive (hourly)"), ("model", "SARIMA x hourly profile")]:
        e = r[col] - r.actual
        result[label] = {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                         "WAPE": e.abs().sum() / r.actual.sum() * 100, "hours": len(r)}
    pd.DataFrame(result).T.round(2).to_csv(_paths.OUT / "hourly_test_scores.csv")
    fc = hourly_forecast(data, hourly, FINAL_ORIGIN, train_window)
    fc.rename_axis("datetime").round(1).to_csv(_paths.OUT / "hourly_forecast_dec_01_07.csv")
    fig, ax = plt.subplots(figsize=(7.2, 2.2), dpi=200)
    ax.plot(fc.index, fc, color=BLUE); ax.set_title("Hourly forecast, 1-7 December 2026")
    fig.tight_layout(); fig.savefig(_paths.VIS / "fig4_hourly_forecast.png"); plt.close(fig)
    return result
