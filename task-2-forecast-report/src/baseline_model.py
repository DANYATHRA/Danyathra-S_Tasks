"""Naive and weekly seasonal naive forecasts."""
import numpy as np
import pandas as pd

import _paths
from preprocessing import HORIZON


def naive(data, origin, window=None):
    """Repeat the last day before the forecast starts."""
    return np.repeat(data.filled.loc[origin - pd.Timedelta(days=1)], HORIZON)


def seasonal_naive(data, origin, window=None):
    """Same weekday of the previous week."""
    return data.filled.loc[origin - pd.Timedelta(days=7): origin - pd.Timedelta(days=1)].to_numpy()
