"""ADF (null: unit root) and KPSS (null: stationary) on the log series."""
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

import _paths


def tests(filled):
    y = np.log1p(filled)
    rows = []
    for name, s in [("log level", y), ("seasonal difference (lag 7)", y.diff(7).dropna())]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # KPSS p-values are clipped to 0.01-0.10
            rows.append({"series": name, "adf_p": adfuller(s)[1],
                         "kpss_p": kpss(s, regression="c", nlags="auto")[1]})
    return pd.DataFrame(rows).set_index("series")
