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

s = [P("Bicycle Traffic on Seattle's Fremont Bridge", TITLE),
     P("Executive Summary", HEAD),
     P(f"Bicycle traffic across the Fremont Bridge grew substantially between 2023 and 2026. Over identical January-November "
       f"calendar days, crossings rose <b>{f['growth_23_26']:.1f}%</b>, with all {f['months_26_above_25']} months of 2026 outpacing "
       f"2025. Demand concentrates heavily in commuting hours—five peak weekday hours carry <b>{f['five_peak_hours_share']:.0f}%</b> "
       f"of weekday trips—and the busiest month averages <b>{f['peak_month']/f['low_month']:.1f} times</b> the quietest. Two data "
       f"issues require attention before planning: a <b>{gaps['outage_zero']}-hour</b> November 2026 outage logged as zeros, and a "
       "mid-2025 shift in sidewalk splits."),
     P("Dataset Overview", HEAD),
     table([["Item", "Description"],
            ["Source", "City of Seattle Open Data, Fremont Bridge counter (dataset 65db-xm6k)."],
            ["Coverage", f"The full file contains {n(h['rows'])} hourly rows and {raw['columns']} columns from {d(raw['first'])} "
                         f"to {d(raw['last'])}; this analysis focuses on 1 January 2023 to 30 November 2026 ({n(f['window_rows'])} hours)."],
            ["Columns", "Timestamps (naive local clock time) alongside Total, West sidewalk, and East sidewalk counts, where "
                        "Total equals West plus East in every complete row."],
            ["Scope", "Bicycle crossings recorded in either direction, matching the dataset's Cyclist columns and portal description."]], [.14, .86]),
     P("Data Quality Assessment", HEAD),
     table([["Check (2023-2026)", "Detection Method", "Result", "Treatment"],
            ["Missing or repeated timestamps", "Checked against a continuous hourly calendar and tested for duplicate indices.",
             "0 missing or duplicate rows", "None required; rows were sorted chronologically."],
            ["Blank counts", "Checked for null entries across Total, West, and East columns.",
             f"{gaps['null']} hours (18 April 2023, 00:00-10:00)",
             "Imputed and logged for completeness."],
            ["Spring clock change", "Checked the 02:00 hour on the second Sunday of March (DST spring-forward).",
             f"{gaps['dst_null']} non-existent hours",
             "Left blank because local 02:00 does not exist."],
            ["Counter outage", "Flagged consecutive zero-total runs lasting 24 hours or longer.",
             f"{gaps['outage_zero']} hours ({zero_days.min().day}-{zero_days.max().day} {zero_days.max():%B %Y})",
             f"Reclassified as missing; aligns with a {BLOG} fault report."],
            ["Invalid values", "Tested for negative counts and rows where Total differed from West + East.",
             "0 invalid records", "Valid short nighttime zeros were retained."],
            ["Unusual days", "Applied a robust MAD z-score (&gt;3.5) against the same weekday within +/-4 weeks.",
             f"{sum(f['outliers'].values())} unusual days ({f['outliers']['holiday period']} near holidays)",
             "Retained as genuine rider surges or weather drops."]], [.18, .35, .22, .25]),
     P(f"<b>Missing-value imputation.</b> To fill missing hours without using future data, methods were tested by masking known "
       f"11-hour and 5-day blocks and scoring hourly Mean Absolute Error (MAE). Scaling the 4-week weekday-hour median to each "
       f"day's level achieved the lowest causal MAE (<b>{sim(S11, M):.1f}</b> crossings/hour on 11-hour gaps, versus "
       f"<b>{sim(S11, 'Previous week'):.1f}</b> for prior-week copying and <b>{sim(S11, 'Linear time interpolation'):.1f}</b> for "
       f"linear interpolation). This adds <b>{n(a18['imputed'])}</b> crossings on 18 April 2023 and <b>{n(f['outage_imputed'])}</b> "
       f"during the November 2026 outage (approximate, as a two-sided benchmark gives <b>{n(f['outage_imputed_two_sided'])}</b>). "
       "<b>All insights below use observed readings only.</b>"),
     P("Monthly, Seasonal and Annual Trends", HEAD),
     row([shot(T, "fig1_monthly_by_year"), shot(T, "fig2_long_term")], [.625, .375]),
     P(f"Ridership follows strong seasonal and growth cycles (Figures 1 and 2). Summer averages <b>{n(season['Summer'])}</b> "
       f"crossings/day—over double winter's <b>{n(season['Winter'])}</b>—while spring (<b>{n(season['Spring'])}</b>) and autumn "
       f"(<b>{n(season['Autumn'])}</b>) fall in between; monthly means peak in July (<b>{n(f['peak_month'])}</b>/day) and dip in "
       f"December (<b>{n(f['low_month'])}</b>/day). Across 327 matched January-November days each year, total volume grew from "
       f"<b>{n(y['2023']['total'])}</b> (2023) to <b>{n(y['2024']['total'])}</b> (2024, +{y['2024']['change_pct']:.1f}%), "
       f"<b>{n(y['2025']['total'])}</b> (2025, +{y['2025']['change_pct']:.1f}%), and <b>{n(y['2026']['total'])}</b> (2026, "
       f"+{y['2026']['change_pct']:.1f}%), recovering past 2019's pre-pandemic total (<b>{n(f['annual']['2019'])}</b>) after "
       f"dropping to <b>{n(f['annual']['2021'])}</b> in 2021."),
     PageBreak(),
     P("Hourly and Weekly Patterns", HEAD),
     row([shot(T, "fig3_hourly_profile"), shot(T, "fig4_counters_hourly")], [.5, .5]),
     P(f"Weekday and weekend travel serve distinctly different purposes (Figures 3 and 4). Weekdays exhibit a sharp bimodal "
       f"commuter profile peaking at <b>{pk['am_hour']:02d}:00</b> (<b>{n(pk['am'])}</b> crossings/hour) and <b>{pk['pm_hour']:02d}:00</b> "
       f"(<b>{n(pk['pm'])}</b> crossings/hour), averaging <b>{n(wk['weekday_mean'])}</b> crossings/day. By contrast, weekends form a "
       f"single midday curve peaking gently around <b>{pk['weekend_hour']}:00</b> (<b>{n(pk['weekend'])}</b> crossings/hour) and "
       f"averaging <b>{n(wk['weekend_mean'])}</b> crossings/day. Weekdays were busier than weekends in <b>{wk['pct_weeks_weekday_higher']:.1f}%</b> "
       f"of the {wk['weeks']} observed weeks (95% bootstrap CI: <b>{n(wk['ci_low'])} to {n(wk['ci_high'])}</b> more crossings/day). "
       f"Figure 4 also highlights a clear directional split in 2026: morning commuters favor the West pathway (<b>{n(side['2026|8']['West'])}</b> "
       f"vs. <b>{n(side['2026|8']['East'])}</b>/hour at 08:00), whereas evening commuters favor the East pathway (<b>{n(side['2026|17']['East'])}</b> "
       f"vs. <b>{n(side['2026|17']['West'])}</b>/hour at 17:00)."),
     shot(T, "fig5_west_share"),
     P(f"<b>Sidewalk distribution.</b> Weekly West-sidewalk shares (Figure 5) reveal two abrupt structural breaks. The West sidewalk "
       f"carried <b>{per[0]['west_share_pct']:.0f}%</b> of crossings from January 2023 through June 2025, dropped sharply to "
       f"<b>{per[1]['west_share_pct']:.0f}%</b> from July 2025 to 11 January 2026, and then stabilized at <b>{per[2]['west_share_pct']:.0f}%</b> "
       f"from 12 January 2026 onward. Because {BLOG} reported that the legacy counter was removed after 28 June 2025 and replaced with "
       "temporary units, these jumps likely reflect hardware changes rather than rider shifts—so pre- and post-July 2025 sidewalk "
       "shares should not be compared directly."),
     P("Findings and Recommendations", HEAD),
     table([["Key Insight", "What It Means", "Recommended Action"],
            [f"Five weekday commuting hours (07:00-08:00 and 16:00-18:00) carry {f['five_peak_hours_share']:.0f}% of weekday crossings.",
             "Traffic is strongly commute-driven, though trip purpose is not directly recorded.",
             "Prioritize path capacity and junction signal timing for the 17:00 evening peak."],
            [f"Winter daily traffic averages {season['Winter']/season['Summer']*100:.0f}% of summer volume ({n(season['Winter'])} vs. {n(season['Summer'])}/day).",
             "Off-peak seasons expose less than half as many riders to detours or closures.",
             "Schedule non-urgent deck and pathway maintenance during winter or overnight."],
            [f"Matched-day ridership climbed {y['2026']['change_pct']:.1f}% in 2026 ({f['growth_23_26']:.1f}% overall since 2023).",
             "Underlying demand is rising, though mid-2025 counter changes add calibration doubt.",
             "Cross-check 2025-2026 growth against neighboring Seattle bicycle counters."],
            [f"Weekend volume rose from {ratio['2023']*100:.0f}% of weekday traffic in 2023 to {ratio['2026']*100:.0f}% in 2026.",
             "Recreational and non-commute riding is growing faster than weekday commuting.",
             "Account for midday weekend cyclists when planning weekend path closures."],
            [f"The November 2026 outage logged {gaps['outage_zero']} consecutive zero-count hours as valid data.",
             "Silent sensor failures distort daily and monthly totals unless flagged promptly.",
             "Trigger automated alerts whenever daytime counts remain at zero across consecutive hours."]], [.36, .31, .33]),
     P("Limitations", HEAD),
     P("This dataset reflects a single bridge counter and cannot represent citywide cycling trends on its own. External drivers such as "
       "weather, public events, and nearby roadworks were not modeled, so causal explanations for daily fluctuations remain unverified. "
       f"Additionally, two consecutive Wednesdays (<b>{twins}</b>, immediately following the late-June 2025 sensor change) contain "
       "identical hourly counts across all 24 hours on both sidewalks; both days were retained as recorded to preserve data integrity.")]

build(_paths.TASK / "report" / "task-1-insight-report.pdf", s, "Task 1: Insight Report | Danyathra S")
