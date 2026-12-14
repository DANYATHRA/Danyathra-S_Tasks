"""Build the two-page forecasting report from outputs/ (run run_pipeline.py first)."""
import json
import pandas as pd
from reportlab.platypus import PageBreak, Table, TableStyle

import _paths
from common.report_style import *

f = json.loads((_paths.OUT / "facts.json").read_text())
fc = pd.read_csv(_paths.OUT / "forecast_dec_01_07.csv", index_col=0, parse_dates=True)
T_DIR, chosen, SN = _paths.TASK, f["chosen"], "Seasonal naive"
n = lambda v: f"{v:,.0f}"
gain = lambda a, b: (1 - a / b) * 100
val = lambda m: f["validation"][f"{m}|{f['best_window'][m]}"]["MAE"]
T, N, H = f["test"][chosen], f["test"][SN], f["test"]["Holt-Winters"]
S11, S5 = "11 hours (00:00-10:00)", "5 whole days"
sim = lambda g, m: f"{f['simulation'][f'{g}|{m}']:.1f}"
d, st, hn = f["december"], f["stationarity"], f["hourly"]["Seasonal naive (hourly)"]
hm = f["hourly"]["SARIMA x hourly profile"]
check = f["imputation_check"]
CH = "Past 4 weeks, scaled to the day"
models = ["Naive", SN, "Holt-Winters", "SARIMA + calendar", "Calendar ridge"]

methods = [("Usual value, past 4 weeks, adjusted to the day (chosen)", CH, "No"),
           ("Same, using past 8 weeks", "Past 8 weeks, scaled to the day", "No"),
           ("Middle value of past 4 weeks", "Median of past 4 weeks", "No"),
           ("Copy the previous week", "Previous week", "No"),
           ("Middle value of 2 weeks either side", "Median of 2 weeks either side", "Yes"),
           ("Straight line across the gap", "Linear time interpolation", "Yes")]

log = pd.read_csv(_paths.OUT / "imputation_log.csv", keep_default_na=False)   # "null" is a label here
daily = pd.read_csv(_paths.OUT / "daily_series.csv", parse_dates=["Date"])
blank, zero = (log.gap_type == "null").sum(), (log.gap_type == "outage_zero").sum()
BLOG_ESTIMATE = 12258          # published by Seattle Bike Blog, 7 December 2026
first, last = daily.Date.min(), daily.Date.max()
day = lambda t: t.strftime("%d %B %Y").lstrip("0")
busy = fc[chosen].nlargest(2).index.sort_values()
quiet = fc[chosen].nsmallest(2).index.sort_values()

s = [P("Seven-Day Forecast of Fremont Bridge Crossings", TITLE),
     P("Problem Statement", HEAD),
     P("How many crossings will the bridge see on each day from <b>1 to 7 December 2026</b>? A crossing is one bicycle or "
       "scooter on either sidewalk. I forecast daily totals because that is what was asked, and because a city team can "
       "use them to choose days for path work or to spot a suspicious reading."),
     P("Data Preparation", HEAD),
     P(f"City of Seattle hourly counts from {day(first)} to {day(last)}, {n(len(daily))} days. I used local clock time, "
       "sorted the rows and compared them with a complete hourly calendar; no timestamps were repeated or missing. The spring clock change leaves one blank hour each "
       "year, which is expected. The autumn change shows only one 01:00 row, so it is unclear whether it holds one hour or "
       f"two. A null test found {blank} blank hours on 18 April 2023. A rule for zero totals lasting 24 hours or more "
       f"found {zero} hours in November 2026, when Seattle Bike Blog reported the counter broken."),
     P("Missing-Value Imputation", HEAD),
     P("To choose how to estimate missing hours (imputation), I hid known hours and compared each method's MAE, the "
       "average miss in crossings per hour."),
     table([["Method (MAE: lower is better)", "11-hour gap", "5-day gap", "Uses later days?"]] +
           [[label, sim(S11, k), sim(S5, k), p] for label, k, p in methods], [.49, .17, .17, .17]),
     P(f"I chose the method that did best without using later days. It does use other hours of the same day, which is safe "
       f"because each forecast starts at midnight. It estimates {n(check[CH]['november_outage'])} crossings lost in November, "
       f"more than the {n(BLOG_ESTIMATE)} published by the blog, so treat it as rough. Had I kept the zeros, the forecast "
       f"for the week would be {n(f['zeros_total'])} instead of {n(f['week_total'])}."),
     P("Time-Series Analysis", HEAD),
     shot(T_DIR, "fig1_exploration"),
     P(f"I separated the series (log scale) into trend, weekly and yearly parts with MSTL decomposition. On a 0 to 1 "
       f"scale of how clearly each stands out from the noise, the yearly, weekly and trend strengths are "
       f"{f['strength']['annual']:.2f}, {f['strength']['weekly']:.2f} and {f['strength']['trend']:.2f}. Each day also "
       f"resembles the day before and the same day last week (correlations {f['acf1']:.2f} and {f['acf7']:.2f}). Many models "
       "need a series whose behaviour stays steady over time (stationarity). Two tests check this: ADF looks for evidence "
       "that it is steady and KPSS for evidence that it is not. At the 5% level they disagreed on the log series, and "
       "both indicated a steady series after subtracting the value from a week earlier. "
       f"{f['stl_outliers']} days were flagged as unusual (robust score above 3.5 on the "
       f"remainder of a weekly STL decomposition), {f['stl_outliers_holiday']} of them on holiday-related dates. I kept them all."),
     PageBreak(),
     P("Models and Evaluation Design", HEAD),
     P("I compared two simple baselines with three models. <b>Naive</b> repeats the last day. <b>Seasonal naive</b> repeats "
       "the same weekday from last week, as the task requires. <b>Holt-Winters</b> smooths the level and weekly pattern. "
       "<b>SARIMA + calendar</b> learns from recent days and the previous week, with added yearly and holiday signals. "
       "<b>Calendar ridge</b> is a regression on the calendar and recent averages."),
     P(f"Models were always tested on weeks that came after their training data. I used {f['n_validation']} weeks from "
       f"January 2025 to September 2026 to pick the model and how much history it uses, then checked it on {f['n_test']} "
       "later weeks (29 September to 30 November 2026). <b>MAE</b> is the average miss in crossings a day and was my main "
       "score. <b>RMSE</b> gives big misses more weight. <b>MAPE</b> is the average miss as a percentage."),
     table([["Model", "History used", "Selection MAE", "Test MAE", "Test RMSE", "Test MAPE"]] +
           [[f"<b>{m}</b>" if m == chosen else m, "-" if f["best_window"][m] == "none" else f["best_window"][m],
             n(val(m)), n(f["test"][m]["MAE"]), n(f["test"][m]["RMSE"]), f"{f['test'][m]['MAPE']:.1f}%"]
            for m in models], [.26, .2, .15, .12, .14, .13]),
     shot(T_DIR, "fig2_test_and_residuals"),
     P(f"On the test weeks, SARIMA's average miss was {gain(T['MAE'], N['MAE']):.0f}% smaller than seasonal naive's. The "
       f"result is not one-sided. SARIMA won on MAE in only {f['weeks_beating_snaive']} of {f['n_test']} weeks, and "
       f"Holt-Winters had a lower test MAE ({n(H['MAE'])}). I kept SARIMA because it won the selection weeks and had the "
       f"lowest test RMSE and MAPE. It tended to forecast low, by {n(-f['test_bias'])} crossings a day on average."),
     P("Forecast: 1 to 7 December 2026", HEAD)]

rows = [["Date", "Forecast", "80% range", "Seasonal naive"]] + \
       [[t.strftime("%a %d %b"), n(r[chosen]), f"{n(r.lower_80)}-{n(r.upper_80)}", n(r[SN])] for t, r in fc.iterrows()] + \
       [["<b>Week</b>", f"<b>{n(f['week_total'])}</b>", "-", n(f["snaive_total"])]]
s += [row([table(rows, [.14, .11, .16, .11]), shot(T_DIR, "fig3_forecast")], [.55, .45]),
      P(f"{busy[0]:%A} and {busy[1]:%A} look busiest. {quiet[0]:%A} and {quiet[1]:%A} look quietest, so "
        f"{quiet[0].day} or {quiet[1].day} December would suit path work. The 80% "
        f"range is where a day's count should usually fall; on the test weeks it held the true value {f['coverage']:.0f}% of "
        "the time. Seasonal naive shows a very low Thursday only because it copies Thanksgiving."),
      P(f"<b>Hourly forecast (optional task).</b> I split each daily forecast into hours using the typical hourly shape of "
        f"the past 8 weeks, with working days and days off handled separately. On the test weeks the average miss was "
        f"{hm['MAE']:.1f} crossings an hour, against {hn['MAE']:.1f} for copying last week. What changed: one extra splitting "
        "step, and a percentage score based on totals (WAPE), because many night hours are close to zero."),
      P("Limitations and Future Work", HEAD),
      P("The model knows nothing about weather or events, the counter fault was only two weeks before the forecast, and new "
        "equipment in 2025 may make older data less comparable. The figures are planning estimates, not promises. Adding a "
        "weather forecast would be the first improvement to try.")]

build(_paths.TASK / "report" / "task-2-forecasting-report.pdf", s, "Task 2: Forecasting Technical Report | Danyathra S")
