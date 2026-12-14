"""Build the two-page insight report from outputs/facts.json (run run_analysis.py first)."""
import json
import pandas as pd
from reportlab.platypus import PageBreak

import _paths
from common.report_style import *

f = json.loads((_paths.OUT / "facts.json").read_text())
T = _paths.TASK
n = lambda v: f"{v:,.0f}"
h, raw, wk, pk = f["history"], f["raw"], f["weekday"], f["peaks"]
sim = lambda g, m: f["simulation"][f"{g}|{m}"]
S11, S5 = "11 hours (00:00-10:00)", "5 whole days"
M = "Past 4 weeks, scaled to the day"
per = list(f["periods"].values())
parts = f["day_parts"]
a18 = f["april18"]
y = f["yearly"]
season, ratio, side = f["season"], f["weekend_ratio"], f["side_peaks"]
BLOG = "Seattle Bike Blog"

d = lambda text: pd.Timestamp(text).strftime("%d %B %Y").lstrip("0")
gaps = f["gap_types"]
zero_days = pd.read_csv(_paths.OUT / "imputation_log.csv", parse_dates=["Date"]).query("gap_type == 'outage_zero'").Date
twins = " and ".join(d(x) for x in f["identical_days"][0])

s = [P("Bike and Scooter Traffic on Seattle's Fremont Bridge", TITLE),
     P("Executive Summary", HEAD),
     P(f"The bridge is getting busier. Comparing the same January to November days, crossings rose "
       f"<b>{f['growth_23_26']:.1f}%</b> between 2023 and 2026. Use is bunched into commuting hours: five weekday hours "
       f"hold <b>{f['five_peak_hours_share']:.0f}%</b> of weekday crossings, and the busiest month is "
       f"<b>{f['peak_month']/f['low_month']:.1f} times</b> as busy as the quietest. Two data problems matter before "
       "anyone plans with these figures: a counter fault that was recorded as zeros, and a sudden change in how traffic "
       "splits between the two sidewalks."),
     P("Dataset Overview", HEAD),
     table([["Item", "Description"],
            ["Source", "City of Seattle Open Data, Fremont Bridge counter (dataset 65db-xm6k)"],
            ["Size", f"{n(h['rows'])} hourly rows and {raw['columns']} columns, {d(raw['first'])} to {d(raw['last'])}. "
                     f"This report uses 1 January 2023 to 30 November 2026 ({n(f['window_rows'])} hours)"],
            ["Columns", "Date and time (local clock), Total, West sidewalk, East sidewalk. Total equals West plus East "
                        "in every complete row"],
            ["What is counted", "Crossings in either direction. The dataset title says bicycles and scooters, while the "
                                "portal description mentions only bicycles"]], [.16, .84]),
     P("Data Quality Assessment", HEAD),
     table([["Check (2023 to 2026)", "How it was detected", "Result", "Treatment"],
            ["Missing or repeated timestamps", "Compared with a complete hourly calendar; duplicate-index test",
             "None", "None needed; file sorted by time"],
            ["Blank counts", "Null test on Total, West and East", f"{gaps['null']} hours, 18 April 2023, 00:00-10:00",
             "Imputed and flagged"],
            ["Spring clock change", "Blank 02:00 row on the second Sunday of March", f"{gaps['dst_null']} hours",
             "Left blank; the hour does not exist"],
            ["Counter outage", "Run of zero totals lasting 24 hours or more", f"{gaps['outage_zero']} hours, "
             f"{d(zero_days.min())[:-5]} to {d(zero_days.max())[:-5]} 2026",
             f"Set to missing; fault reported by {BLOG}"],
            ["Invalid values", "Tests for negative counts and for Total differing from West plus East",
             "None", "Short night-time zeros kept"],
            ["Unusual days", "Robust z-score (median absolute deviation) against the same weekday 4 weeks either side; "
             "flagged above 3.5", f"{sum(f['outliers'].values())} days, {f['outliers']['holiday period']} in holiday periods",
             "Kept; no evidence of recording error"]], [.18, .39, .21, .22]),
     P(f"<b>Missing-value imputation.</b> Filling a gap (imputation) means estimating what the counter would have shown. To "
       f"choose a method, I hid hours whose values I knew and checked which method came closest. The score is MAE, the "
       f"average size of the miss in crossings per hour, so lower is better. The best choice takes the usual value for that "
       f"hour over the past 4 weeks and adjusts it to how busy that day was. It missed by {sim(S11, M):.1f} on 11-hour gaps, "
       f"against {sim(S11, 'Previous week'):.1f} for copying last week and {sim(S11, 'Linear time interpolation'):.1f} for "
       f"drawing a straight line across. It adds {n(a18['imputed'])} crossings on 18 April 2023 and {n(f['outage_imputed'])} "
       f"for the November 2026 fault. The second figure is rough: a method that also uses later weeks gives "
       f"{n(f['outage_imputed_two_sided'])}. <b>The findings below use recorded values only.</b>"),
     P("Monthly, Seasonal and Annual Trends", HEAD),
     row([shot(T, "fig1_monthly_by_year"), shot(T, "fig2_long_term")], [.625, .375]),
     P(f"On an average summer day there are {n(season['Summer'])} crossings, compared with {n(season['Autumn'])} in autumn, "
       f"{n(season['Spring'])} in spring and {n(season['Winter'])} in winter. Totals for the same January to November days "
       f"rose from {n(y['2023']['total'])} in 2023 to {n(y['2024']['total'])} in 2024, {n(y['2025']['total'])} in 2025 and "
       f"{n(y['2026']['total'])} in 2026. For background only, before the study period, the yearly total fell from "
       f"{n(f['annual']['2019'])} in 2019 to {n(f['annual']['2021'])} in 2021."),
     PageBreak(),
     P("Hourly and Weekly Patterns", HEAD),
     row([shot(T, "fig3_hourly_profile"), shot(T, "fig4_counters_hourly")], [.5, .5]),
     P(f"Weekdays have two peaks, at {pk['am_hour']:02d}:00 ({n(pk['am'])} crossings an hour) and {pk['pm_hour']:02d}:00 "
       f"({n(pk['pm'])}), which looks like travel to and from work. Weekends have one gentle peak around "
       f"{pk['weekend_hour']}:00 ({n(pk['weekend'])}). A typical weekday has {n(wk['weekday_mean'])} crossings and a weekend "
       f"day {n(wk['weekend_mean'])}. The gap is consistent: weekdays were busier in {wk['pct_weeks_weekday_higher']:.1f}% "
       f"of {wk['weeks']} weeks. Resampling whole weeks (a bootstrap) gives a 95% interval for the average gap of {n(wk['ci_low'])} to "
       f"{n(wk['ci_high'])} crossings a day."),
     shot(T, "fig5_west_share"),
     P(f"<b>Sidewalk distribution.</b> I identified this shift by plotting West as a share of Total for each week (Figure 5), "
       f"which shows two sharp steps. The West side carried {per[0]['west_share_pct']:.0f}% of crossings until June 2025, "
       f"then {per[1]['west_share_pct']:.0f}% until 11 January 2026, then {per[2]['west_share_pct']:.0f}%. {BLOG} reported "
       "that the old counter was removed after 28 June 2025 and temporary ones were installed. The timing suggests the "
       "equipment caused the change, but no source confirms it. Do not compare sidewalk figures from before and after "
       "July 2025."),
     P("Findings and Recommendations", HEAD),
     table([["Finding", "Interpretation", "Recommendation"],
            [f"Five weekday hours (07:00, 08:00 and 16:00 to 18:00) hold {f['five_peak_hours_share']:.0f}% of weekday crossings.",
             "Mostly commuting, although trip purpose is not recorded.",
             "Check space on the path and at junctions for the 17:00 peak first."],
            [f"Winter days have {season['Winter']/season['Summer']*100:.0f}% of summer traffic.",
             "Works disturb far fewer people at some times of year.", "Schedule path and deck work for winter or at night."],
            [f"Crossings grew {y['2026']['change_pct']:.1f}% in 2026.",
             "Demand is rising, but the counter change adds some doubt.", "Check the growth against other city counters."],
            [f"A weekend day had {ratio['2023']*100:.0f}% of weekday traffic in 2023 and {ratio['2026']*100:.0f}% in 2026.",
             "Weekend riding may be growing.", "Consider weekend users when planning closures."],
            [f"The counter showed zero for {gaps['outage_zero']} hours, which looks like real data in the file.",
             "Faults can quietly distort totals.", "Raise an alert after several daytime hours of zeros."]], [.38, .29, .33]),
     P("Limitations", HEAD),
     P("This is one counter, so it does not describe cycling across the city, and it cannot separate bicycles from "
       f"scooters. I did not add weather, event or roadworks data, so I cannot say why the patterns happen. {twins} have "
       "the same West and East values in all 24 hours, found by comparing "
       "every day's hourly records; I kept both.")]

build(_paths.TASK / "report" / "task-1-insight-report.pdf", s, "Task 1: Insight Report | Danyathra S")
