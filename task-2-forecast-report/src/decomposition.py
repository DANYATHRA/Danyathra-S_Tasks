"""Trend, weekly and annual components (MSTL on the log scale)."""
import numpy as np
from statsmodels.tsa.seasonal import MSTL

import _paths


def decompose(filled):
    fit = MSTL(np.log1p(filled), periods=(7, 365), stl_kwargs={"robust": True}).fit()
    resid = fit.resid
    strength = lambda c: max(0.0, 1 - np.var(resid) / np.var(c + resid))
    return fit, {"weekly": strength(fit.seasonal["seasonal_7"]), "annual": strength(fit.seasonal["seasonal_365"]),
                 "trend": strength(fit.trend)}
