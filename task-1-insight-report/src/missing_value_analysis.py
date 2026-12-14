"""Where values are missing, how long the gaps run, and the 18 April 2023 check."""
import pandas as pd

import _paths
from common.data import COLS


def gap_runs(window):
    """One row per consecutive block of unusable hours."""
    bad = window.gap_type != "observed"
    block = (window.gap_type != window.gap_type.shift()).cumsum()
    g = window[bad].groupby(block[bad])
    return pd.DataFrame({"start": g.apply(lambda x: x.index[0]), "end": g.apply(lambda x: x.index[-1]),
                         "hours": g.size(), "type": g.gap_type.first()}).reset_index(drop=True)


def missing_by(window):
    """Lost hours broken down by hour of day, weekday and counter."""
    lost = window[window.lost]
    return {"by_hour": lost.groupby(lost.index.hour).size(),
            "by_weekday": lost.groupby(lost.index.day_name()).size(),
            "by_counter": window.loc[window.lost, COLS].isna().sum()}


def april_18_check(window):
    """Test the preliminary claim against comparable Tuesdays."""
    rows = []
    for day in ["2023-04-04", "2023-04-11", "2023-04-18", "2023-04-25"]:
        v = window.loc[day]
        rows.append({"date": day, "weekday": pd.Timestamp(day).day_name(), "rows": len(v),
                     "null_total": int(v.Total.isna().sum()), "null_west": int(v.West.isna().sum()),
                     "null_east": int(v.East.isna().sum()),
                     "total_00_to_10": v.Total.iloc[:11].sum(min_count=1),
                     "total_11_to_23": v.Total.iloc[11:].sum()})
    return pd.DataFrame(rows)
