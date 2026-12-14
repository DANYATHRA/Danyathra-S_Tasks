"""Run the whole Task 1 workflow and save every table the report uses."""
import json
import pandas as pd

import _paths
from common.data import load_window, daily_observed
from common import imputation
import data_loading, data_quality, missing_value_analysis as mv, data_cleaning
import outlier_analysis, exploratory_analysis as eda, counter_comparison as cc, visualization as viz


def main():
    out = _paths.OUT
    save = lambda obj, name: obj.to_csv(out / f"{name}.csv")
    history = data_loading.load_full_history()
    window = load_window()
    daily = daily_observed(window)
    facts = {"raw": data_loading.describe_raw(), "history": data_quality.quality_summary(history)}
    save(pd.Series(facts["history"], name="value"), "00_data_quality_full_history")
    data_loading.clock_changes(history).to_csv(out / "01_daylight_saving_dates.csv", index=False)

    runs = mv.gap_runs(window)
    runs.to_csv(out / "02_gap_runs.csv", index=False)
    for name, series in mv.missing_by(window).items():
        save(series.rename("lost_hours"), f"03_missing_{name}")
    april = mv.april_18_check(window)
    april.to_csv(out / "04_april_18_check.csv", index=False)

    sim = imputation.simulate(window.Total, trials=80)
    sim.round(2).to_csv(out / "05_imputation_method_test.csv", index=False)
    filled, log = data_cleaning.clean(window)
    save(log, "imputation_log")
    data_cleaning.cleaning_log(window).to_csv(out / "cleaning_log.csv", index=False)

    odd = outlier_analysis.unusual_days(daily)
    save(odd.sort_values("score"), "06_outliers")

    profile = eda.hourly_profile(window)
    parts = eda.day_part_share(profile)
    wk, wk_year = eda.weekday_weekend(daily)
    monthly, season, month_all = eda.monthly_and_seasonal(daily)
    years = eda.matched_years(daily)
    annual = eda.annual_totals(history)
    matrix = eda.day_hour_matrix(window)
    for name, obj in [("07_hourly_profile", profile.round(1)), ("08_day_part_share", parts.round(2)),
                      ("09_weekday_weekend_by_year", wk_year.round(3)), ("10_monthly_daily_mean", monthly.round(0)),
                      ("11_season_daily_mean", season.rename("daily_mean").round(0)),
                      ("12_matched_years", years.round(2)), ("13_annual_totals_full_history", annual),
                      ("14_day_hour_matrix", matrix.round(1))]:
        save(obj, name)

    periods = cc.share_by_period(daily)
    by_counter = cc.hourly_by_counter(window)
    save(periods.round(3), "15_counter_share_by_period")
    save(by_counter.round(1), "16_counter_hourly")
    save(cc.weekend_ratio_by_counter(daily).round(1), "17_counter_weekday_weekend")

    viz.monthly_by_year(monthly); viz.long_term(annual); viz.hourly(profile)
    viz.counters_hourly(by_counter); viz.west_share(window); viz.heatmap(matrix)

    a18 = april.set_index("date")
    lost = window.lost
    facts.update({
        "window_rows": len(window), "complete_days": int(daily.Total.notna().sum()),
        "gap_types": window.gap_type.value_counts().to_dict(),
        "april18": {"observed": a18.total_11_to_23["2023-04-18"],
                    "imputed": float(log.loc["2023-04-18"].Total.sum()),
                    "other_mornings": a18.total_00_to_10.drop("2023-04-18").tolist()},
        "outage_imputed": float(log.loc["2026-11-12":"2026-11-18"].Total.sum()),
        "outage_imputed_two_sided": float(imputation.fill(window, "Median of 2 weeks either side")[1]
                                          .loc["2026-11-12":"2026-11-18"].Total.sum()),
        "simulation": {f"{r.gap}|{r.method}": r.MAE for r in sim.itertuples()},
        "outliers": odd.label.value_counts().to_dict(), "identical_days": outlier_analysis.identical_days(window),
        "yearly": years.to_dict("index"), "growth_23_26": (years.total.iloc[-1] / years.total.iloc[0] - 1) * 100,
        "months_26_above_25": int((monthly[2026] > monthly[2025]).iloc[:11].sum()),
        "season": season.to_dict(), "peak_month": float(month_all.max()), "low_month": float(month_all.min()),
        "weekday": wk, "weekend_ratio": wk_year.weekend_to_weekday.to_dict(),
        "dow": daily.Total.groupby(daily.index.dayofweek).mean().tolist(),
        "peaks": {"am_hour": int(profile.weekday.loc[:11].idxmax()), "am": profile.weekday.loc[:11].max(),
                  "pm_hour": int(profile.weekday.loc[12:].idxmax()), "pm": profile.weekday.loc[12:].max(),
                  "weekend_hour": int(profile.weekend.idxmax()), "weekend": profile.weekend.max()},
        "five_peak_hours_share": float((profile.weekday / profile.weekday.sum() * 100).loc[[7, 8, 16, 17, 18]].sum()),
        "day_parts": parts.to_dict(), "annual": annual.recorded_total.to_dict(),
        "periods": periods.to_dict("index"),
        "side_peaks": {f"{y}|{h}": by_counter.loc[(y, "weekday", h)].to_dict() for y in (2024, 2026) for h in (8, 17)},
        "lowest_day": [str(daily.Total.idxmin().date()), daily.Total.min()]})
    (out / "facts.json").write_text(json.dumps(facts, indent=2, default=float))
    return facts


if __name__ == "__main__":
    f = main()
    print(json.dumps({k: f[k] for k in ["history", "gap_types", "april18", "outage_imputed", "outage_imputed_two_sided",
                                        "outliers", "day_parts", "annual", "periods", "growth_23_26"]}, indent=1, default=float))
