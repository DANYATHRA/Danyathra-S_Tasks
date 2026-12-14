"""Rolling-origin backtest, metrics, model selection and residual checks."""
import warnings
from concurrent.futures import ProcessPoolExecutor
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf

import _paths
import baseline_model as base
import model_training as train
from preprocessing import HORIZON, daily_series, future_index

# Every forecast starts on a Tuesday, like 1 December 2026.
VALIDATION = pd.date_range("2025-01-07", "2026-09-22", freq="7D")
TEST = pd.date_range("2026-09-29", "2026-11-24", freq="7D")
NAIVE, SNAIVE = "Naive", "Seasonal naive"
HW, SAR, RIDGE = "Holt-Winters", "SARIMA + calendar", "Calendar ridge"
BASELINES, CANDIDATES = (NAIVE, SNAIVE), (HW, SAR, RIDGE)
MODELS = {NAIVE: base.naive, SNAIVE: base.seasonal_naive, HW: train.holt_winters,
          SAR: train.sarima, RIDGE: train.calendar_ridge}
BLUE, ORANGE = "#1f4e79", "#d9822b"


def _one(job):
    name, wname, origin = job
    warnings.filterwarnings("ignore")
    data = daily_series()
    pred = MODELS[name](data, origin, train.WINDOWS.get(wname))
    idx = future_index(origin)
    return pd.DataFrame({"model": name, "window": wname, "origin": origin, "date": idx,
                         "horizon": range(1, HORIZON + 1), "forecast": pred,
                         "actual": data.observed.reindex(idx).to_numpy()})


def backtest(jobs):
    """Refit for every (model, window, origin); origins are in time order, never shuffled."""
    with ProcessPoolExecutor() as pool:
        return pd.concat(pool.map(_one, jobs, chunksize=4), ignore_index=True)


def scores(frame):
    """MAE, RMSE and MAPE on observed days only; imputed values are never scored."""
    d = frame.dropna(subset=["actual"])
    e = d.forecast - d.actual
    return pd.Series({"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                      "MAPE": (e.abs() / d.actual).mean() * 100, "days": len(d)})


def score_table(frame, by):
    return frame.groupby(by)[["actual", "forecast"]].apply(scores)


def validate():
    """Choose the training window per model, then the model, on validation weeks."""
    jobs = [(m, "none", o) for m in BASELINES for o in VALIDATION]
    jobs += [(m, w, o) for m in CANDIDATES for w in train.WINDOWS for o in VALIDATION]
    preds = backtest(jobs)
    table = score_table(preds, ["model", "window"])
    best = {m: table.loc[m].MAE.idxmin() for m in MODELS}
    chosen = min(CANDIDATES, key=lambda m: table.loc[(m, best[m]), "MAE"])
    return preds, table, best, chosen


def test(best):
    return backtest([(m, best[m], o) for m in MODELS for o in TEST])


def residual_check(fit, observed):
    res = fit.resid.iloc[30:]
    res = res[observed.reindex(res.index).notna()]
    return res, {"mean": res.mean(), "acf1": res.autocorr(1),
                 "ljungbox_p_lag14": float(acorr_ljungbox(res, lags=[14]).lb_pvalue.iloc[0])}


def plot_test_and_residuals(preds, chosen, observed, res):
    """Actual vs predicted on the test weeks, with residual plots beside it."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.0), gridspec_kw={"width_ratios": [2.3, 1, 1]})
    act = observed.loc[TEST[0]:"2026-11-30"]
    a.plot(act.index, act, color="black", lw=1.5, label="Actual")
    for m, color, ls in [(chosen, BLUE, "-"), (SNAIVE, ORANGE, "--")]:
        s = preds[preds.model == m].set_index("date").forecast
        a.plot(s.index, s, color=color, lw=1.1, ls=ls, label=m)
    a.set_title("Figure 2. Test weeks: actual vs forecast"); a.set_ylim(0, 6800)
    a.legend(frameon=False, ncol=2, fontsize=6.5); a.xaxis.set_major_locator(mdates.MonthLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    b.plot(res.index, res, color=BLUE, lw=.4); b.set_title("Residuals (log)")
    b.xaxis.set_major_locator(mdates.YearLocator(2)); b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plot_acf(res, lags=21, ax=c, zero=False, color=BLUE); c.set_title("Residual ACF"); c.set_ylim(-.2, .2)
    fig.tight_layout(); fig.savefig(_paths.VIS / "fig2_test_and_residuals.png", dpi=250); plt.close(fig)


def leakage_check(best, origin=pd.Timestamp("2026-10-06")):
    """Scramble everything from `origin` onwards; forecasts made at `origin` must not move."""
    data = daily_series()
    altered = data.copy()
    altered.loc[origin:, ["observed", "filled", "train"]] = 99999.0
    return {name: bool(np.allclose(func(data, origin, train.WINDOWS.get(best[name])),
                                   func(altered, origin, train.WINDOWS.get(best[name]))))
            for name, func in MODELS.items()}
