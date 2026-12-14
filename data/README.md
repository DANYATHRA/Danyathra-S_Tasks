# Data

The raw and cleaned CSV files are not committed.

| Item | Value |
|---|---|
| Dataset | Fremont Bridge - Combined Bicycle and Scooter Counter (City of Seattle Open Data, `65db-xm6k`) |
| Dataset page | https://data.seattle.gov/Transportation/Fremont-Bridge-Combined-Bicycle-and-Scooter-Counter/65db-xm6k |
| Download (link given in the assignment) | https://cos-data.seattle.gov/api/views/65db-xm6k/rows.csv?accessType=DOWNLOAD |
| Save as | `data/raw/fremont_bridge_counter.csv` |
| Version used | 124,139 rows, 2 Oct 2012 to 30 Nov 2026, downloaded 14 Dec 2026 |
| SHA-256 | `0c83be54f186610ac456be7f0d4d4aa83b8e3cf9974fa946bdf6d42a352f9a1e` |

## Steps
1. Open the download link and save the file under the name above in `data/raw/`.
2. Run `python task-1-insight-report/src/run_analysis.py`. It writes `data/processed/fremont_hourly_clean.csv`
   and never changes the raw file.

The city updates this dataset. A later download will have more rows and may have revised values (for example if
the November 2026 outage is back-filled), so results can differ. The code keeps only 2023-01-01 to 2026-11-30.
The loader expects the date format `MM/DD/YYYY hh:mm:ss AM/PM` used by the CSV export above.
