"""Create the cleaned dataset and the cleaning and imputation logs."""
import pandas as pd

import _paths
from common.data import PROCESSED, COLS
from common import imputation


def clean(window):
    """Fill lost hours with the chosen method; the raw file is never modified."""
    filled, log = imputation.fill(window)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = filled[COLS + ["gap_type"]].copy()
    out["imputed"] = filled.lost
    out.to_csv(PROCESSED / "fremont_hourly_clean.csv")
    return filled, log


def cleaning_log(window):
    """What was found, what was done and why."""
    n = window.gap_type.value_counts()
    return pd.DataFrame([
        ("Columns", "Renamed to Date, Total, West, East", "all", "Portal headers are very long"),
        ("Timestamps", "Parsed and sorted", len(window), "The file is not in time order"),
        ("Analysis window", "Kept 2023-01-01 to 2026-11-30", len(window), "Set by the assignment"),
        ("Zero run on both sidewalks", "Set to missing", int(n.get("outage_zero", 0)), "Counter outage, not demand"),
        ("Blank values", "Kept blank, then imputed", int(n.get("null", 0)), "Value unknown"),
        ("Spring-forward 02:00", "Left blank", int(n.get("dst_null", 0)), "That hour does not exist"),
        ("Lost hours", f"Imputed: {imputation.CHOSEN}", int(window.lost.sum()),
         "Best past-only method in the simulation; flagged in the 'imputed' column"),
        ("Unusual high or low days", "Retained", "see outliers.csv", "No evidence they are recording errors"),
    ], columns=["issue", "action", "hours_or_rows", "reason"])
