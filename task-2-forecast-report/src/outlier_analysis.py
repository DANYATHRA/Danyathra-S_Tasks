"""Unusual days in the training series, judged from STL residuals."""
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

import _paths
from preprocessing import calendar_features


def stl_outliers(filled, observed, threshold=3.5):
    """Flag observed days whose weekly STL residual is extreme on a log scale.

    Decision: keep them. Many are holidays (modelled with flags) and none can be
    shown to be a recording error, so removing them would understate variability.
    """
    res = STL(np.log1p(filled), period=7, robust=True).fit().resid
    mad = (res - res.median()).abs().median()
    score = 0.6745 * (res - res.median()) / mad
    flag = score[(score.abs() > threshold) & observed.notna()]
    cal = calendar_features(flag.index)
    holiday = cal[["major_holiday", "minor_holiday", "bridge_day", "year_end"]].max(axis=1).astype(bool)
    return pd.DataFrame({"total": observed[flag.index], "score": flag.round(1),
                         "holiday_flag_in_model": holiday})
