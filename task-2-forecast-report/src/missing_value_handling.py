"""Choose, apply and check the imputation method for the forecasting series."""
import pandas as pd

import _paths
from common.data import load_window
from common import imputation

BLOG_ESTIMATE_NOV = 12258   # Seattle Bike Blog, 7 Dec 2026: trips missing 12-18 November


def investigate_and_impute():
    window = load_window()
    test = imputation.simulate(window.Total, trials=80)
    test.round(2).to_csv(_paths.OUT / "imputation_method_test.csv", index=False)
    _, log = imputation.fill(window)
    log.to_csv(_paths.OUT / "imputation_log.csv")

    # Validation: what each method adds for the November outage.
    rows = []
    for name, (_, past_only) in imputation.METHODS.items():
        _, alt = imputation.fill(window, name)
        rows.append({"method": name, "past_only": past_only,
                     "april_18": alt.loc["2023-04-18"].Total.sum(),
                     "november_outage": alt.loc["2026-11-12":"2026-11-18"].Total.sum()})
    check = pd.DataFrame(rows).set_index("method")
    check.to_csv(_paths.OUT / "imputation_check.csv")

    assert not (window.lost & imputation.fill(window)[0].Total.isna()).any(), "a lost hour was not filled"
    assert imputation.fill(window)[0].Total[~window.lost].equals(window.Total[~window.lost]), "observed values changed"
    return window, test, check
