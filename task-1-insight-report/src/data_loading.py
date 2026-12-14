"""Load the original CSV and describe its structure (full history)."""
import hashlib
import pandas as pd

import _paths
from common.data import RAW_CSV, read_raw, standardise


def load_full_history():
    """All years, renamed columns, parsed and sorted timestamps."""
    return standardise(read_raw())


def describe_raw():
    """Schema, size, types, date range, frequency and a file fingerprint."""
    raw, df = read_raw(), load_full_history()
    step = df.index.to_series().diff().mode()[0]
    return {"rows": len(raw), "columns": raw.shape[1], "column_names": list(raw.columns),
            "raw_dtypes": {c: str(t) for c, t in raw.dtypes.items()},
            "first": str(df.index.min()), "last": str(df.index.max()),
            "usual_step": str(step), "timezone_in_file": "none (naive local clock time)",
            "file_was_time_sorted": bool(pd.to_datetime(raw.iloc[:, 0], format="%m/%d/%Y %I:%M:%S %p")
                                         .is_monotonic_increasing),
            "sha256": hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()}


def clock_changes(df):
    """Values around 01:00-02:00 on every daylight-saving date in the data."""
    rows = []
    for year in sorted(set(df.index.year)):
        for month, nth, kind in [(3, 1, "spring forward"), (11, 0, "fall back")]:
            sundays = [d for d in pd.date_range(f"{year}-{month:02d}-01", periods=14)
                       if d.dayofweek == 6]
            day = sundays[nth]
            if day < df.index[0] or day > df.index[-1]:
                continue
            v = df.loc[str(day.date())]
            rows.append({"date": day.date(), "change": kind, "rows_that_day": len(v),
                         **{f"total_{h:02d}h": v.Total.get(day + pd.Timedelta(hours=h)) for h in (0, 1, 2, 3)}})
    return pd.DataFrame(rows)
