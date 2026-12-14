"""Hourly, weekly, monthly, seasonal and long-term statistics (observed data only)."""
import numpy as np
import pandas as pd

import _paths

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
DAY_PARTS = {"Night (00-05)": range(0, 6), "Morning (06-10)": range(6, 11), "Midday (11-14)": range(11, 15),
             "Afternoon peak (15-19)": range(15, 20), "Evening (20-23)": range(20, 24)}
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def hourly_profile(window):
    """Mean crossings for each hour, weekdays against weekends."""
    h = window[~window.lost].dropna(subset=["Total"])
    p = h.groupby([h.index.hour, h.index.dayofweek >= 5]).Total.mean().unstack()
    p.columns, p.index.name = ["weekday", "weekend"], "hour"
    return p


def day_part_share(profile):
    """Percentage of a day's crossings in each part of the day."""
    share = profile / profile.sum() * 100
    return pd.DataFrame({k: share.loc[list(v)].sum() for k, v in DAY_PARTS.items()}).T


def day_hour_matrix(window):
    h = window[~window.lost].dropna(subset=["Total"])
    m = h.groupby([h.index.dayofweek, h.index.hour]).Total.mean().unstack()
    m.index = DAYS
    return m


def weekday_weekend(daily, draws=5000, seed=42):
    """Means, and a bootstrap 95% interval for the paired weekly difference.

    Whole weeks are resampled; this treats weeks as independent, so the true
    uncertainty is somewhat wider than shown.
    """
    d = daily.dropna(subset=["Total"])
    weekend = d.index.dayofweek >= 5
    wk = d.Total.groupby([d.index.to_period("W"), weekend]).mean().unstack().dropna()
    diff = (wk[False] - wk[True]).to_numpy()
    boot = np.random.default_rng(seed).choice(diff, (draws, len(diff))).mean(axis=1)
    by_year = d.Total.groupby([d.index.year, weekend]).mean().unstack()
    by_year.columns = ["weekday", "weekend"]
    by_year["weekend_to_weekday"] = by_year.weekend / by_year.weekday
    return {"weekday_mean": d.Total[~weekend].mean(), "weekend_mean": d.Total[weekend].mean(),
            "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
            "weeks": len(diff), "pct_weeks_weekday_higher": (diff > 0).mean() * 100}, by_year


def monthly_and_seasonal(daily):
    d = daily.Total.dropna()
    monthly = d.groupby([d.index.month, d.index.year]).mean().unstack()
    monthly.index = MONTHS
    return monthly, d.groupby(d.index.month.map(SEASONS)).mean(), d.groupby(d.index.month).mean()


def matched_years(daily, last_month=11):
    """Compare years on exactly the same calendar days (January to November)."""
    d = daily.Total.dropna()
    d = d[d.index.month <= last_month]
    key = d.index.strftime("%m-%d")
    years = d.index.year
    common = pd.Series(years, index=key).groupby(level=0).nunique()
    d = d[key.isin(common[common == years.nunique()].index)]
    t = d.groupby(d.index.year).agg(days="count", total="sum", daily_mean="mean")
    t["change_pct"] = t.total.pct_change() * 100
    return t


def annual_totals(history):
    """Recorded totals for every calendar year in the file (first and last partial)."""
    t = history.Total.groupby(history.index.year).agg(["sum", "count"])
    t.columns = ["recorded_total", "hours_with_value"]
    return t
