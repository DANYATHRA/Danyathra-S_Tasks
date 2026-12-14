"""Completeness, duplicate and validity checks on the full history and the window."""
import pandas as pd

import _paths
from common.data import COLS


def quality_summary(df):
    """Counts for each kind of problem, kept separate from one another."""
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    complete = df.dropna()
    return {"rows": len(df), "expected_hours": len(full),
            "absent_timestamps": len(full.difference(df.index)),
            "duplicate_rows": int(df.reset_index().duplicated().sum()),
            "duplicate_timestamps": int(df.index.duplicated().sum()),
            "invalid_timestamps": int(df.index.isna().sum()),
            "off_the_hour": int(((df.index.minute != 0) | (df.index.second != 0)).sum()),
            "null_rows": int(df.Total.isna().sum()),
            "rows_with_only_some_counters_null": int((df[COLS].isna().any(axis=1)
                                                      & ~df[COLS].isna().all(axis=1)).sum()),
            "zero_total_rows": int(df.Total.eq(0).sum()),
            "negative_values": int((complete[COLS] < 0).sum().sum()),
            "non_integer_values": int(((complete[COLS] % 1) != 0).sum().sum()),
            "total_not_west_plus_east": int((complete.Total != complete.West + complete.East).sum())}
