"""Project paths, raw-data loading and gap classification (used by both tasks)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "fremont_bridge_counter.csv"
PROCESSED = ROOT / "data" / "processed"
START, END = "2023-01-01", "2026-11-30 23:00"   # analysis window set by the assignment
COLS = ["Total", "West", "East"]
MIN_OUTAGE_HOURS = 24    # a zero run this long on a busy bridge is not real demand


def read_raw(path=RAW_CSV):
    """Read the original CSV unchanged (text timestamps, original column names)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found at {path}. See data/README.md.")
    return pd.read_csv(path)


def standardise(raw):
    """Validate columns, rename them, parse timestamps and sort by time.

    Columns are matched by name fragment, so small changes in the portal's long
    headers do not silently shuffle West and East.
    """
    def find(*words):
        hits = [c for c in raw.columns if all(w in c.lower() for w in words)]
        if len(hits) != 1:
            raise ValueError(f"Cannot identify column containing {words}: {list(raw.columns)}")
        return hits[0]

    names = {find("date"): "Date", find("total"): "Total",
             find("west"): "West", find("east"): "East"}
    df = raw.rename(columns=names)[["Date"] + COLS].copy()
    df["Date"] = pd.to_datetime(df.Date, format="%m/%d/%Y %I:%M:%S %p", errors="raise")
    return df.sort_values("Date").set_index("Date")


def load_window():
    """Hourly data for the assignment window with every expected hour present.

    Column 'gap_type' separates the different kinds of problem:
    observed, absent (no row), dst_null, null (row with blank value) and
    outage_zero (long run of zeros on both sidewalks). Unusable values are NaN.
    """
    src = standardise(read_raw()).loc[START:END]
    full = pd.date_range(START, END, freq="h", name="Date")
    df = src[~src.index.duplicated()].reindex(full)
    absent = ~df.index.isin(src.index)

    # Spring-forward: 02:00 local time does not exist on the second Sunday of March.
    spring = ((df.index.month == 3) & (df.index.dayofweek == 6) & (df.index.day >= 8)
              & (df.index.day <= 14) & (df.index.hour == 2))
    zero = df.Total.eq(0)
    run = (zero != zero.shift()).cumsum()
    outage = zero & (zero.groupby(run).transform("size") >= MIN_OUTAGE_HOURS)

    df["gap_type"] = "observed"
    df.loc[df.Total.isna(), "gap_type"] = "null"
    df.loc[df.Total.isna() & spring, "gap_type"] = "dst_null"
    df.loc[absent, "gap_type"] = "absent"
    df.loc[outage, "gap_type"] = "outage_zero"
    df.loc[outage, COLS] = np.nan
    df["lost"] = df.gap_type.isin(["absent", "null", "outage_zero"])
    return df


def daily_observed(df):
    """Daily sums for days with no data loss; other days are NaN."""
    out = df[COLS].resample("D").sum(min_count=1)
    out.loc[df.lost.resample("D").max().astype(bool)] = np.nan
    return out
