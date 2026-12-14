# Fremont Bridge Crossings: Insights and Seven-Day Forecast

**Author:** Danyathra S (B.Tech Artificial Intelligence and Data Science)

## Reports
| Task | Report (2 pages) | Notebook |
|---|---|---|
| 1. Insights | [task-1-insight-report.pdf](task-1-insight-report/report/task-1-insight-report.pdf) | [insight_analysis.ipynb](task-1-insight-report/notebooks/insight_analysis.ipynb) |
| 2. Forecasting | [task-2-forecasting-report.pdf](task-2-forecast-report/report/task-2-forecasting-report.pdf) | [forecasting_analysis.ipynb](task-2-forecast-report/notebooks/forecasting_analysis.ipynb) |

## Assignment overview
Analyse hourly counter data from 1 January 2023 to 30 November 2026 and forecast daily `Total` crossings for
1-7 December 2026, compared with a seasonal naive baseline. The hourly forecast is an optional stretch goal.

## Dataset
City of Seattle Open Data, Fremont Bridge counter: hourly counts for the West and East pathways plus their total,
from October 2012. The dataset title says bicycles and scooters; the portal description mentions bicycles only.
Download instructions: [data/README.md](data/README.md).

## Task 1: insights
**Objectives:** assess data quality, find temporal and pathway patterns, and recommend planning actions.

**Method:** validate the full history, classify gaps by type, clean, flag unusual days with a robust score, then
describe hourly, weekly, seasonal, long-term and sidewalk patterns from observed values only.

**Key findings**
- Crossings on identical January-November days rose 38.9% from 2023 to 2026.
- Five weekday hours carry 51% of weekday traffic.
- The busiest month averages 2.9 times the quietest.
- The West sidewalk share fell from 63% to 29% in July 2025, just after the old counter was reported removed.
  The cause is not confirmed.

## Task 2: forecasting
**Objectives:** forecast 7 days of daily totals, compare with the baseline, and show uncertainty.

**Method:** hourly data is imputed and summed to days; trend, seasonality, ACF/PACF and stationarity are examined;
baselines and three models are compared with rolling 7-day forecasts in time order.

**Missing values**
- 18 April 2023, 00:00-10:00: rows exist but all counts are blank.
- 13-18 November 2026: 133 hours of zeros, treated as missing.
- Spring-forward 02:00: left blank because the hour does not exist.
- Fill method: median of the same weekday and hour over the past 4 weeks, scaled to the level observed that day.
  It uses nothing after the same day and was chosen by hiding known values and re-estimating them. Filled values are never scored.
- The November estimate (15,704) is above a two-sided estimate (12,660), so it is approximate.

**Model selection:** SARIMA(1,0,1)(0,1,1,7) with annual Fourier terms and holiday flags had the lowest validation
MAE. Alternatives: damped Holt-Winters and ridge regression. Baselines: naive and seasonal naive.

**Evaluation:** every forecast starts on a Tuesday and is refitted on earlier data. Validation: 90 weeks,
January 2025 to September 2026. Test: the next 9 weeks. Metrics: MAE (selection), RMSE, MAPE; WAPE for hourly.

**Actual performance on the test weeks**

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Calendar ridge | 779 | 897 | 23.9% |
| Holt-Winters | 519 | 694 | 25.6% |
| Naive | 912 | 1,104 | 43.2% |
| **SARIMA + calendar** | 564 | 655 | 19.6% |
| Seasonal naive | 676 | 952 | 31.5% |

Forecast for 1-7 December 2026: about 13,348 crossings.

## Important limitations
- SARIMA beats the seasonal naive MAE in only 4 of 9 test weeks, and Holt-Winters has a lower test MAE.
- Excluding days whose baseline value was imputed, the MAE gain falls to about 12%.
- Test forecasts were low by about 278 crossings a day.
- No weather, event or works data; one counter does not represent the city.
- Counter equipment was reportedly replaced in 2025, so comparisons across that date need care.

## Repository structure
```
common/                    loading, gap classification, imputation, PDF layout
data/README.md             download instructions (CSV files are not committed)
task-1-insight-report/     src/  notebooks/  outputs/  visuals/  report/
task-2-forecast-report/    src/  notebooks/  outputs/  visuals/  report/
```

## Technologies
Python, pandas, NumPy, Matplotlib, statsmodels, scikit-learn, ReportLab, Jupyter.

## Installation (Windows)
```
git clone https://github.com/DANYATHRA/Danyathra-S_Tasks.git
cd Danyathra-S_Tasks
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
On macOS or Linux use `source .venv/bin/activate`. Then download the data as described in
[data/README.md](data/README.md).

## Run Task 1
```
python task-1-insight-report/src/run_analysis.py
python task-1-insight-report/src/build_report.py
```

## Run Task 2
```
python task-2-forecast-report/src/run_pipeline.py    # several minutes
python task-2-forecast-report/src/build_report.py
```

## Run the notebooks
Run the scripts for both tasks first, then:
```
jupyter notebook
```
Open a notebook and choose *Run All*.

## Refresh the report screenshots
The reports show screenshots of executed notebook cells, saved in each task's `visuals/screenshots/`.
After re-running the notebooks:

```
playwright install chromium
python common/screenshots.py
python task-1-insight-report/src/build_report.py
python task-2-forecast-report/src/build_report.py
```

## References
- City of Seattle Open Data, dataset `65db-xm6k`: https://data.seattle.gov/Transportation/Fremont-Bridge-Combined-Bicycle-and-Scooter-Counter/65db-xm6k
- Seattle Bike Blog, counter replacement (3 July 2025): https://www.seattlebikeblog.com/2025/07/03/sdot-is-replacing-the-13-year-old-fremont-bridge-bike-counter/
- Seattle Bike Blog, 2026 record and November outage (25 November 2026): https://www.seattlebikeblog.com/2026/11/25/fremont-bridge-riders-break-annual-bike-and-scooter-trip-record-with-more-than-5-weeks-left-in-2026/
- Seattle Bike Blog, missing-data estimate (7 December 2026): https://www.seattlebikeblog.com/2026/12/07/celebrate-the-fremont-bridge-bike-trip-record-with-ballard-fremont-green-streets-wednesday-morning/
