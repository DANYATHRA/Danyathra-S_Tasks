"""Charts for the insight report and notebook."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _paths

BLUE, ORANGE, GREY, MID = "#1f4e79", "#d9822b", "#9aa5b1", "#6b9ac4"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "savefig.dpi": 250})


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(_paths.VIS / f"{name}.png")
    plt.close(fig)


def monthly_by_year(monthly):
    fig, ax = plt.subplots(figsize=(4.5, 2.25))
    for year, color, width in zip(monthly.columns, [GREY, MID, ORANGE, BLUE], [1.2, 1.2, 1.4, 2.1]):
        ax.plot(monthly.index, monthly[year], marker="o", ms=2.5, lw=width, color=color, label=str(year))
    ax.set_title("Figure 1. Average crossings per day, by month")
    ax.set_ylim(0); ax.legend(ncol=4, frameon=False, fontsize=7); ax.tick_params(axis="x", labelsize=6.5)
    _save(fig, "fig1_monthly_by_year")


def long_term(annual):
    a = annual.loc[2013:]
    fig, ax = plt.subplots(figsize=(2.7, 2.25))
    ax.bar(a.index, a.recorded_total / 1e6, color=[BLUE if y >= 2023 else GREY for y in a.index])
    ax.set_title("Figure 2. Annual total (millions)"); ax.set_xticks([2013, 2016, 2019, 2022, 2026])
    ax.text(2026, a.recorded_total.iloc[-1] / 1e6 + .02, "to Nov", ha="center", fontsize=6)
    _save(fig, "fig2_long_term")


def hourly(profile):
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    ax.plot(profile.index, profile.weekday, color=BLUE, lw=2, label="Weekday")
    ax.plot(profile.index, profile.weekend, color=ORANGE, lw=2, label="Weekend")
    ax.set_title("Figure 3. Average crossings per hour"); ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day"); ax.legend(frameon=False)
    _save(fig, "fig3_hourly_profile")


def counters_hourly(by_counter):
    fig, axes = plt.subplots(1, 2, figsize=(3.6, 2.2), sharey=True)
    for ax, year in zip(axes, [2024, 2026]):
        t = by_counter.loc[(year, "weekday")]
        ax.plot(t.index, t.West, color=BLUE, lw=1.5, label="West")
        ax.plot(t.index, t.East, color=ORANGE, lw=1.5, label="East")
        ax.set_title(f"Figure 4. Weekday {year}" if year == 2024 else str(year)); ax.set_xticks([0, 8, 17])
    axes[0].legend(frameon=False, fontsize=7)
    _save(fig, "fig4_counters_hourly")


def west_share(window):
    weekly = window.loc[~window.lost, ["West", "Total"]].resample("W").sum(min_count=1)
    share = weekly.West / weekly.Total * 100
    fig, ax = plt.subplots(figsize=(7.2, 1.45))
    ax.plot(share.index, share, color=BLUE, lw=1.2)
    for date, text in [("2025-07-01", "old counter removed (reported)"), ("2026-01-12", "second shift")]:
        ax.axvline(pd.Timestamp(date), color=ORANGE, ls="--", lw=1)
        left = date == "2025-07-01"
        ax.text(pd.Timestamp(date), 76, text + " " if left else " " + text, fontsize=6.5, va="top",
                ha="right" if left else "left")
    ax.set_title("Figure 5. West sidewalk share of weekly crossings (%)"); ax.set_ylim(0, 80)
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _save(fig, "fig5_west_share")


def heatmap(matrix):
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    im = ax.imshow(matrix, aspect="auto", cmap="Blues"); ax.grid(False)
    ax.set_yticks(range(7), matrix.index); ax.set_xticks(range(0, 24, 2))
    ax.set_title("Mean crossings by weekday and hour"); fig.colorbar(im, ax=ax)
    _save(fig, "heatmap_day_hour")
