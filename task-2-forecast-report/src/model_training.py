"""Holt-Winters, SARIMA with calendar effects and a ridge regression.

Every function uses only rows dated before `origin`, and returns 7 daily values.
Models are fitted to log(1 + count) to stabilise the variance.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

import _paths
from preprocessing import HORIZON, calendar_features, future_index

SARIMA_ORDER, SARIMA_SEASONAL = (1, 0, 1), (0, 1, 1, 7)
RIDGE_ALPHA = 1.0
WINDOWS = {"1 year": 365, "2 years": 730, "all since 2023": None}


def _history(series, origin, window):
    s = series.loc[:origin - pd.Timedelta(days=1)]
    return s.tail(window) if window else s


def holt_winters(data, origin, window=None):
    y = np.log1p(_history(data.filled, origin, window))
    fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                               seasonal_periods=7, initialization_method="estimated").fit()
    return np.expm1(fit.forecast(HORIZON)).to_numpy()


def sarima_fit(data, origin, window=None):
    """Fitted SARIMAX; missing training days are handled by the Kalman filter."""
    y = np.log1p(_history(data.train, origin, window))
    return SARIMAX(y, exog=calendar_features(y.index), order=SARIMA_ORDER,
                   seasonal_order=SARIMA_SEASONAL).fit(disp=False, maxiter=100)


def sarima(data, origin, window=None):
    f = sarima_fit(data, origin, window).forecast(HORIZON, exog=calendar_features(future_index(origin)))
    return np.expm1(f).to_numpy()


def calendar_ridge(data, origin, window=None):
    """Ridge on weekday, season, holidays and the recent level.

    'level' for day t is the mean of days t-34..t-7, so for horizons up to 7
    days it uses only data observed before the origin.
    """
    idx = data.loc[:origin - pd.Timedelta(days=1)].index.append(future_index(origin))
    x = calendar_features(idx)
    for d in range(1, 7):
        x[f"dow{d}"] = (idx.dayofweek == d).astype(float)
    level = np.log1p(_history(data.filled, origin, None)).reindex(idx)
    x["level"] = level.shift(HORIZON).rolling(28, min_periods=14).mean()
    train = x.loc[:origin - pd.Timedelta(days=1)].dropna()
    y = np.log1p(data.train.reindex(train.index)).dropna()
    y = y.tail(window) if window else y
    model = Ridge(alpha=RIDGE_ALPHA).fit(train.loc[y.index], y)
    return np.expm1(model.predict(x.loc[future_index(origin)]))
