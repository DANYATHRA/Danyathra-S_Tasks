"""Run Task 2 end to end. The validation backtest takes several minutes."""
import json, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

import _paths
import missing_value_handling as mvh
import outlier_analysis, decomposition, stationarity, forecasting
import model_evaluation as ev
import model_training as train
from preprocessing import daily_series


def explore(data):
    """Decomposition, ACF/PACF, stationarity and outliers, with Figure 1."""
    logy = np.log1p(data.filled)
    fit, strength = decomposition.decompose(data.filled)
    st = stationarity.tests(data.filled)
    st.to_csv(_paths.OUT / "stationarity_tests.csv")
    odd = outlier_analysis.stl_outliers(data.filled, data.observed)
    odd.to_csv(_paths.OUT / "outliers.csv")

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.0))
    a = axes.ravel()
    a[0].plot(data.observed, color="#9aa5b1", lw=.4); a[0].set_title("Figure 1. Daily crossings")
    a[1].plot(np.expm1(fit.trend), color="#1f4e79"); a[1].set_title("Trend (MSTL)"); a[1].set_ylim(0)
    a[2].plot(fit.seasonal["seasonal_365"], color="#1f4e79", lw=.7); a[2].set_title("Annual component (log)")
    a[3].plot(fit.seasonal["seasonal_7"].iloc[-28:].to_numpy(), color="#1f4e79")
    a[3].set_title("Weekly component, last 4 weeks")
    plot_acf(logy, lags=28, ax=a[4], zero=False); a[4].set_title("ACF (log)")
    plot_pacf(logy, lags=28, ax=a[5], zero=False); a[5].set_title("PACF (log)")
    for ax in (a[0], a[1], a[2]):
        ax.set_xticks(pd.to_datetime(["2023-01-01", "2024-01-01", "2025-01-01", "2026-01-01"]),
                      ["2023", "2024", "2025", "2026"])
    fig.tight_layout(); fig.savefig(_paths.VIS / "fig1_exploration.png", dpi=250); plt.close(fig)
    return {"strength": strength, "stationarity": st.to_dict("index"), "stl_outliers": len(odd),
            "stl_outliers_holiday": int(odd.holiday_flag_in_model.sum()),
            "acf1": logy.autocorr(1), "acf7": logy.autocorr(7)}


def main():
    warnings.filterwarnings("ignore")
    window, sim, check = mvh.investigate_and_impute()
    data = daily_series()
    data.to_csv(_paths.OUT / "daily_series.csv")
    facts = explore(data)

    val, table, best, chosen = ev.validate()
    table.round(2).to_csv(_paths.OUT / "validation_scores.csv")
    preds = ev.test(best)
    preds.to_csv(_paths.OUT / "test_predictions.csv", index=False)
    test_scores = ev.score_table(preds, "model")
    test_scores.round(2).to_csv(_paths.OUT / "test_scores.csv")

    quantiles = forecasting.interval_quantiles(val, chosen, best[chosen])
    c = preds[preds.model == chosen].dropna()
    coverage = (np.log1p(c.actual) - np.log1p(c.forecast)).between(*quantiles).mean() * 100
    weekly = preds.dropna().assign(ae=lambda d: (d.forecast - d.actual).abs()) \
        .pivot_table(index="origin", columns="model", values="ae")

    # Days whose seasonal naive value (7 days earlier) was itself observed.
    real = c[data.observed.reindex(c.date - pd.Timedelta(days=7)).notna().to_numpy()]
    sn = preds[(preds.model == ev.SNAIVE) & preds.date.isin(real.date)]

    dec = ev.backtest([(m, best[m], o) for m in (ev.SNAIVE, chosen)
                       for o in pd.to_datetime(["2024-12-03", "2025-12-02"])])
    dec_scores = ev.score_table(dec, ["origin", "model"])
    dec_scores.round(2).to_csv(_paths.OUT / "early_december_check.csv")

    fit = train.sarima_fit(data, forecasting.FINAL_ORIGIN, train.WINDOWS.get(best[ev.SAR]))
    res, diag = ev.residual_check(fit, data.observed)
    ev.plot_test_and_residuals(preds, chosen, data.observed, res)
    fc = forecasting.final_forecast(data, chosen, best, quantiles)
    forecasting.plot_forecast(fc, chosen, data.observed)

    # Sensitivity: what if the outage zeros had been kept as real counts?
    zeros = data.copy()
    zeros.loc["2026-11-13":"2026-11-18", ["train", "filled"]] = 0.0
    zeros.loc["2026-11-18", ["train", "filled"]] = window.loc["2026-11-18"].Total.fillna(0).sum()
    zero_total = train.sarima(zeros, forecasting.FINAL_ORIGIN, train.WINDOWS.get(best[ev.SAR])).sum()

    hourly = forecasting.hourly_evaluation(data, train.WINDOWS.get(best[ev.SAR]))
    facts.update({
        "chosen": chosen, "best_window": best,
        "validation": {f"{m}|{w}": r.to_dict() for (m, w), r in table.iterrows()},
        "test": test_scores.to_dict("index"), "coverage": coverage,
        "test_bias": float((c.forecast - c.actual).mean()),
        "weeks_beating_snaive": int((weekly[chosen] < weekly[ev.SNAIVE]).sum()),
        "strict_days": len(real), "strict_mae": float((real.forecast - real.actual).abs().mean()),
        "strict_snaive_mae": float((sn.forecast - sn.actual).abs().mean()),
        "december": {f"{o.year}|{m}": r.MAE for (o, m), r in dec_scores.iterrows()},
        "residuals": diag, "week_total": float(fc[chosen].sum()), "snaive_total": float(fc[ev.SNAIVE].sum()),
        "zeros_total": float(zero_total), "hourly": hourly,
        "simulation": {f"{r.gap}|{r.method}": r.MAE for r in sim.itertuples()},
        "imputation_check": check.to_dict("index"), "n_validation": len(ev.VALIDATION), "n_test": len(ev.TEST),
        "min_scored": float(val.actual.min())})
    (_paths.OUT / "facts.json").write_text(json.dumps(facts, indent=2, default=float))
    print(table.round(1)); print(test_scores.round(1)); print(fc.round(0))
    print({k: facts[k] for k in ["chosen", "best_window", "coverage", "test_bias", "weeks_beating_snaive",
                                 "strict_mae", "strict_snaive_mae", "december", "residuals", "zeros_total",
                                 "week_total", "strength", "stationarity", "stl_outliers", "stl_outliers_holiday"]})


if __name__ == "__main__":
    main()
