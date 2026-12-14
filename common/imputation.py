"""Gap-filling methods and a simulation test that chooses between them."""
import numpy as np
import pandas as pd

WEEK = 168  # hours


def past_profile(s, weeks):
    """Median of the same weekday and hour over the previous `weeks` weeks."""
    stack = pd.concat([s.shift(WEEK * i) for i in range(1, weeks + 1)], axis=1)
    return stack.median(axis=1)


def scaled_profile(s, weeks=4, min_hours=6):
    """Past profile, rescaled to the level of the hours observed that same day.

    A quiet or busy day keeps its own level. If fewer than `min_hours` are
    observed (for example a whole missing day) the profile is used as it is.
    """
    p = past_profile(s, weeks)
    both = s.notna() & p.notna()
    day = s.index.normalize()
    seen = s.where(both).groupby(day).transform("sum")
    expected = p.where(both).groupby(day).transform("sum")
    hours = both.astype(int).groupby(day).transform("sum")
    factor = (seen / expected).where((hours >= min_hours) & (expected > 0), 1.0)
    return p * factor


def neighbour_weeks(s):
    """Median of the same hour 1 and 2 weeks before AND after (uses the future)."""
    return pd.concat([s.shift(WEEK * i) for i in (-2, -1, 1, 2)], axis=1).median(axis=1)


# name -> (function giving a candidate value for every hour, uses nothing after the same day)
METHODS = {
    "Previous week": (lambda s: s.shift(WEEK), True),
    "Median of past 4 weeks": (lambda s: past_profile(s, 4), True),
    "Median of past 8 weeks": (lambda s: past_profile(s, 8), True),
    "Past 4 weeks, scaled to the day": (lambda s: scaled_profile(s, 4), True),
    "Past 8 weeks, scaled to the day": (lambda s: scaled_profile(s, 8), True),
    "Median of 2 weeks either side": (neighbour_weeks, False),
    "Linear time interpolation": (lambda s: s.interpolate("time"), False),
}
CHOSEN = "Past 4 weeks, scaled to the day"


def simulate(s, before="2026-09-29", trials=40, seed=42):
    """Hide known values, fill them, and measure the error (hourly MAE).

    Two gap shapes mirror the real ones: the first 11 hours of a day and five
    whole days. Only data before the forecast test period is used.
    """
    s = s.loc[:pd.Timestamp(before) - pd.Timedelta(hours=1)]
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-03-01", s.index[-1] - pd.Timedelta(days=30), freq="D")
    rows = []
    for shape, length in [("11 hours (00:00-10:00)", 11), ("5 whole days", 120)]:
        for start in rng.choice(days, trials, replace=False):
            t = pd.date_range(start, periods=length, freq="h")
            local = s.loc[t[0] - pd.Timedelta(weeks=9): t[-1] + pd.Timedelta(weeks=3)]
            truth = local.reindex(t)
            if truth.isna().mean() > .05:
                continue
            hidden = local.copy()
            hidden.loc[t] = np.nan
            for name, (func, past_only) in METHODS.items():
                err = (func(hidden).reindex(t) - truth).abs()
                rows.append((shape, name, past_only, err.mean()))
    r = pd.DataFrame(rows, columns=["gap", "method", "past_only", "MAE"])
    return r.groupby(["gap", "method", "past_only"], sort=False).MAE.mean().reset_index()


def fill(df, method=CHOSEN):
    """Return a filled copy of the hourly frame and a log of every imputed hour.

    Only 'lost' hours are filled. The spring-forward hour stays empty because it
    never existed. West and East are filled separately and Total is their sum.
    """
    out = df.copy()
    func = METHODS[method][0]
    west, east = func(df.West).round(), func(df.East).round()
    out.loc[df.lost, "West"] = west[df.lost]
    out.loc[df.lost, "East"] = east[df.lost]
    out.loc[df.lost, "Total"] = west[df.lost] + east[df.lost]
    log = out.loc[df.lost, ["gap_type", "West", "East", "Total"]].assign(method=method)
    return out, log


def future_independent(df, cutoff="2026-11-19"):
    """True if filled values before midnight `cutoff` stay the same when later days are removed.

    The chosen method uses other hours of the SAME day to set its level, so the
    cutoff must be a day boundary. Forecast origins are always at midnight.
    """
    early = df.loc[:pd.Timestamp(cutoff) - pd.Timedelta(hours=1)]
    a, b = fill(df)[0].loc[early.index, COLS_FILLED], fill(early)[0][COLS_FILLED]
    return bool(a.equals(b))


COLS_FILLED = ["Total", "West", "East"]
