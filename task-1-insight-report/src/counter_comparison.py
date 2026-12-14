"""West and East sidewalk counters: volumes, hourly shape and weekday behaviour."""
import numpy as np
import pandas as pd

import _paths

PERIODS = [("2023-01-01", "2025-06-30", "Jan 2023 - Jun 2025"),
           ("2025-07-01", "2026-01-11", "Jul 2025 - 11 Jan 2026"),
           ("2026-01-12", "2026-11-30", "12 Jan - Nov 2026")]


def share_by_period(daily):
    rows = []
    for start, end, label in PERIODS:
        d = daily.loc[start:end].dropna()
        rows.append({"period": label, "West": d.West.sum(), "East": d.East.sum(),
                     "west_share_pct": d.West.sum() / d.Total.sum() * 100,
                     "daily_correlation": d.West.corr(d.East)})
    return pd.DataFrame(rows).set_index("period")


def hourly_by_counter(window):
    """Mean per hour for each year, day type and sidewalk."""
    h = window[~window.lost].dropna(subset=["Total"])
    day_type = np.where(h.index.dayofweek >= 5, "weekend", "weekday")
    t = h.groupby([h.index.year, day_type, h.index.hour])[["West", "East"]].mean()
    t.index.names = ["year", "day_type", "hour"]
    return t


def weekend_ratio_by_counter(daily):
    d = daily.dropna()
    m = d.groupby(d.index.dayofweek >= 5)[["West", "East"]].mean()
    m.index = ["weekday", "weekend"]
    return m
