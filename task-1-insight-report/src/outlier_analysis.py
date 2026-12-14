"""Flag unusual days with a robust score; nothing is deleted automatically."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

import _paths


def unusual_days(daily, threshold=3.5):
    """Compare each day with the same weekday up to 4 weeks either side.

    The score is the log ratio to that median, scaled by the median absolute
    deviation, so a few extreme days do not inflate the spread.
    """
    s = daily.Total
    ref = pd.concat([s.shift(7 * k) for k in (-4, -3, -2, -1, 1, 2, 3, 4)], axis=1).median(axis=1)
    ratio = np.log(s / ref).dropna()
    mad = (ratio - ratio.median()).abs().median()
    score = 0.6745 * (ratio - ratio.median()) / mad
    flagged = score[score.abs() > threshold].index
    holidays = USFederalHolidayCalendar().holidays("2023-01-01", "2026-12-31")
    near_xmas = (flagged.month == 12) & (flagged.day >= 23)
    out = pd.DataFrame({"total": s[flagged], "typical": ref[flagged].round(), "score": score[flagged].round(1)})
    out["label"] = np.where(flagged.isin(holidays) | near_xmas, "holiday period",
                            np.where(out.total < out.typical, "low, cause not established",
                                     "high, cause not established"))
    out.index.name = "date"
    return out


def identical_days(window):
    """Dates whose 24 hourly West/East values are exactly the same."""
    seen = {}
    for day, g in window[["West", "East"]].groupby(window.index.date):
        if g.notna().all().all():
            seen.setdefault(tuple(g.to_numpy().ravel()), []).append(str(day))
    return [v for v in seen.values() if len(v) > 1]
