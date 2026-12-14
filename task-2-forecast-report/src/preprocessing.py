"""Timestamp processing, daily aggregation and calendar features."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

import _paths
from common.data import load_window, daily_observed
from common import imputation

HORIZON = 7
MIN_OBSERVED_HOURS = 12   # train on a day only if at least half of it was observed


def daily_series():
    """Return a frame of daily values built from hourly data.

    observed : sum of days with no lost hours (the only values ever scored)
    filled   : sum after hourly imputation (no gaps; used for lags and baselines)
    train    : filled, but missing where fewer than 12 hours were observed
    """
    window = load_window()
    filled, _ = imputation.fill(window)
    observed = daily_observed(window).Total
    full = filled.Total.resample("D").sum()
    seen = (window.gap_type == "observed").resample("D").sum()
    out = pd.DataFrame({"observed": observed, "filled": full,
                        "train": full.where(seen >= MIN_OBSERVED_HOURS), "observed_hours": seen})
    return out.asfreq("D")


def future_index(origin):
    return pd.date_range(origin, periods=HORIZON, freq="D")


def calendar_features(index, harmonics=3):
    """Annual Fourier terms and holiday flags: all known in advance."""
    x = pd.DataFrame(index=index)
    angle = 2 * np.pi * index.dayofyear.to_numpy() / 365.25
    for k in range(1, harmonics + 1):
        x[f"sin{k}"], x[f"cos{k}"] = np.sin(k * angle), np.cos(k * angle)
    hol = USFederalHolidayCalendar().holidays(start="2022-12-01", end="2027-01-31")
    major = [d for d in hol if (d.month, d.day) in [(1, 1), (7, 4), (12, 25)]
             or (d.month in (5, 9) and d.dayofweek == 0) or (d.month == 11 and d.dayofweek == 3)
             or (d.month == 12 and d.day in (24, 26))]
    thanksgiving = [d for d in hol if d.month == 11 and d.dayofweek == 3]
    x["major_holiday"] = index.isin(major).astype(float)
    x["minor_holiday"] = (index.isin(hol) & ~index.isin(major)).astype(float)
    x["bridge_day"] = index.isin([d + pd.Timedelta(days=1) for d in thanksgiving]).astype(float)
    x["year_end"] = (((index.month == 12) & (index.day >= 23)) |
                     ((index.month == 1) & (index.day == 1))).astype(float)
    return x
