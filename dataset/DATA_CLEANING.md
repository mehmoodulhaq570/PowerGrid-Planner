# Data Cleaning — What We Did and Why

Code: `src/clean.py` (cleaning), `src/plot_cleaning.py` (plots).
Run: `python src/clean.py` — takes about 10 seconds for train + test.

The same code cleans the train folder and any test-style folder (with `window_id`).
This matters because the app has to clean new test folders by itself.

---

## 1. Folder structure

```
dataset/
  raw/                      original files, never edited
    feeders.csv, calendar.csv
    train/  meter_readings, shedding_log, trip_log, weather, task_a_labels
    test/   same files + station_supply, task_a_rows, task_b_rows, sample_submission_*
  processed/                output of src/clean.py
    feeders.parquet, calendar.parquet
    train/  meter, shedding, trips, weather, task_a, cleaning_report.json
    test/   meter, shedding, trips, weather, task_a, task_b, station_supply, cleaning_report.json
    plots/  before/after pictures used below
  DATA_CLEANING.md          this file
```

Parquet is a fast, compressed table format. Load with `pd.read_parquet(path)`.

---

## 2. Summary of what changed

| # | Problem found | What we did | Train | Test |
|---|---|---|---|---|
| 1 | Meter time is UTC | Added 5 hours to get Pakistan time | all rows | all rows |
| 2 | Exact duplicate meter rows | Dropped | 2,273 | 495 |
| 3 | 7 feeders reported kW, not MW | Divided those readings by 1000 | 35,684 | 0 |
| 4 | Missing hours | Added the hour back, marked `missing` | 4,741 | 992 |
| 5 | Feeder off (load 0, voltage 0) | Marked `off`, not used as demand | 32,218 | 8,878 |
| 6 | Feeder off for part of the hour | Marked `partial`, not used as demand | 21,338 | 5,727 |
| 7 | First hour back after an outage (pick-up) | Marked `pickup`, not used as demand | 19,856 | 5,388 |
| 8 | Stuck meter (same value repeated) | Marked `stuck`, not used as demand | 5,145 | 1,201 |
| 9 | Value above 1.5 × capacity | Marked `outlier`, not used as demand | 3 | 3 |
| 10 | F12 split into F12 + F40 in Feb 2026 | Old F12 level marked `rearranged` | 5,721 | 0 |
| 11 | Shedding log dates DD/MM/YYYY, slots over midnight | Parsed, turned into minutes off per hour | 24,312 entries | 6,635 |
| 12 | Trip log cause missing | Set to `unknown` | 892 | 243 |
| 13 | Complaints leak the answer in train | Built a leak-free version `complaints_prev` | 76,572 rows | as given |

Status counts include only the first reason per hour, so a stuck hour that is also missing is
counted once.

**Result:** 370,409 clean training hours (81% of all hours) that we trust as real demand.

---

## 3. Each step in detail

### 3.1 Time zone (UTC → PKT)

- Meter `ts` is in UTC. All other files use Pakistan time (PKT = UTC + 5).
- Without this, every meter hour would be joined to the wrong weather hour and the wrong shed.
- Check: after the shift, the daily peak sits at 17:00–20:00 PKT, a normal evening peak.

### 3.2 Duplicates

- 2,273 rows in train and 495 in test were exact copies. We dropped them.
- No rows had the same feeder and time with different values.

### 3.3 kW instead of MW

Seven feeders sent readings in kilowatts for part of the training period (1 MW = 1000 kW).
Example: F04 sent `2,780` when it really used `2.78 MW`.

| Feeder | Readings fixed | kW period ended |
|---|---|---|
| F24 | 3,860 | 2025-08-21 |
| F05 | 4,347 | 2025-09-08 |
| F33 | 4,282 | 2025-09-21 |
| F26 | 4,893 | 2025-10-26 |
| F13 | 5,552 | 2025-10-27 |
| F04 | 5,489 | 2025-11-01 |
| F15 | 7,261 | 2026-01-21 |

**How we detect it (per period, not per value):**
- Any reading above 20 is kW. No real MW reading is above 13.
- Inside a kW period (the 2-day rolling median is above 50), we also fix smaller values
  that are above 1.5 × capacity, or that sit between two kW readings.
- The smaller values (e.g. 34) are kW readings from hours where the feeder was on for only a
  few minutes. A simple "above 100" rule would have missed them.
- After the fix, no feeder has a reading above 12.3 MW in a normal hour. The test data has no kW readings.

![kW fix](processed/plots/01_kw_fix_F04.png)

### 3.4 Missing hours

- We rebuilt a complete hourly timeline for every feeder: train from the feeder's first reading
  (F40 starts in Feb 2026), test with the full 7 × 24 hours of every window.
- Hours with no reading are added back and marked `missing`. **Never filled with 0.**

### 3.5 Off hours (load = 0)

- When load is 0, voltage is also 0 in every case. The line was dead.
- The feeder was shed, tripped or had an unlogged outage. People still wanted power, so **0 is not demand**.
- Check against the shedding log: hours fully covered by a logged shed read 0 in 98.9% of cases.
  The log is reliable.
- 4,271 zero hours in train have no shed or trip in the logs: unlogged outages or link drops.
- 321 hours are logged as fully shed but still show a reading. The log and meter disagree, so we don't use them.

### 3.6 Partial hours

- A shed from 13:30 to 14:30 covers half of hour 13 and half of hour 14.
- The data shows the reading falls almost exactly in line with the time on.
  On for 50% of the hour gives about 53% of normal load.
- These hours are not full demand, so they are marked `partial` and not used as the target.

### 3.7 Pick-up after an outage

The first full hour after a feeder comes back draws more than normal. We measured it in the data
(compared with the same hour on the surrounding ±3 days):

| Hours off before (k) | Data | Replay rule 3 |
|---|---|---|
| 1 | × 1.118 | × 1.12 |
| 2 | × 1.234 | × 1.24 |
| 3+ | × 1.365 | × 1.36 |

The data matches the rule almost exactly. This confirms our off-hour and pick-up detection works.
Pick-up hours are inflated, so they're marked `pickup` and not used as demand.
We'll use the same rule in the Task C planner.

![pick-up](processed/plots/04_pickup.png)

### 3.8 Stuck meters

- Some meters freeze and repeat the last value for hours. The longest run is 37 hours, for example
  F01 reading exactly 3.991 MW from 04:00 to 14:00.
- Real load almost never repeats to 3 decimals in the next hour.
- Every hour that repeats the previous hour's value exactly is marked `stuck`.
  This is 1.2% of hours in train and 1.4% in test.

### 3.9 Outliers

- After the kW fix, only 10 readings (6 train, 4 test) are above 1.5 × the feeder's capacity.
- They're borderline (e.g. 13.1 MW on an 8.58 MW feeder) and could be real peaks.
  There are so few that excluding them changes nothing, so we mark them `outlier` to be safe.

### 3.10 Rearranged feeder (F12 → F12 + F40)

The PDF warns that feeders get rearranged. We found one case:

| Month | F12 | F40 | F12 + F40 |
|---|---|---|---|
| Jan 2026 | 2.68 | — | 2.68 |
| Feb 2026 | 1.50 | 1.17 | 2.67 |

- F40 was commissioned on 2026-02-01 on the same station as F12 (GS2).
- From that day, F12 lost about 44% of its load, and F40 carries the same amount.
- So part of F12's area was moved to F40.
- F12 readings before 2026-02-01 are kept for history (`load_clean`) but not used as the
  training target (`demand`), because that level is no longer real.

![rearrangement](processed/plots/03_rearrangement_F12_F40.png)

We also checked all other feeders for sudden lasting level jumps (relative to feeders of the same
category). None were big enough to be a rearrangement. The rest are seasonal changes.

### 3.11 Shedding log

- Dates are DD/MM/YYYY. We parsed them strictly, with no unparsable rows.
- 1,078 train slots cross midnight (e.g. 23:00 → 00:00). The end is moved to the next day.
- 6,909 slots start at :30.
- Each slot is turned into **minutes off per clock hour** (`shed_min`) on the meter table.
- No duplicate or overlapping entries. Critical feeders are never in the log.

### 3.12 Trip log

- Times parsed. No invalid rows (restore always after trip).
- Missing `cause` set to `unknown`.
- Each trip is turned into **minutes off per hour** (`trip_min`).
- **The cause column is not reliable.** Trips labelled "weather" happen in bad weather
  (rain, strong wind or extreme heat within 3 hours) 14.8% of the time.
  "Equipment" trips do too (14.8%). The label carries no weather information,
  so we won't use it as a feature. The trip times themselves are fine.

### 3.13 Weather

- No duplicates or gaps in train or test.
- `is_forecast` = 1 for the 24 target-day hours in each test window (360 hours).
  Train only has observed weather.

### 3.14 Complaints (Task A)

We checked which trips `complaints_24h` in train is linked to:

| Trip in block... | t−3 | t−2 | t−1 | **t (same block)** | t+1 |
|---|---|---|---|---|---|
| Correlation with complaints at t | 0.42 | 0.42 | 0.42 | **0.40** | 0.14 |

- The train value counts complaints in the **24 hours ending at the end of the block**.
  So it includes the trip we're trying to predict. That's the leak.
- The test value is a snapshot at **00:00 on the target day** = the 24 hours **before** the day.
  It's the same for all 4 blocks of a feeder-day.
- The equivalent in train is the **previous day's block 3 value**.
- We built that as `complaints_prev` in train, and renamed the test column to `complaints_prev`
  too, so both mean the same thing. The leaky train column is kept as
  `complaints_24h_leaky`. **Do not use it as a feature.**

---

## 4. Filling gaps (for history features only)

The **training target is never filled.** Only `load_filled`, which we use to build history
features such as "load at the same hour yesterday", is filled.

| Order | Method | When | Train hours | Test hours |
|---|---|---|---|---|
| 1 | Real clean reading | Hour is `ok` | 376,130 | 78,611 |
| 2 | Short gap (≤ 2 hours) | Straight line between neighbours (train: carry last value) | 36,184 | 8,470 |
| 3 | Same hour on other days | Median of that hour on the other days | 46,466 | 13,217 |
| 4 | Day-profile interpolation | That hour is never clean on any day (e.g. shed at 21:00 every day) | 602 | 502 |
| 5 | Left empty | Nothing to fill from (first day of a feeder) | 49 | 0 |

**No look-ahead in train:** the train fill only uses the past (previous 7 days), so a training row
never sees future data. Test windows are history only, so they use the whole window.

---

## 5. Hour status (the `status` column)

Every feeder-hour gets exactly one status:

| Status | Meaning | Used as demand target? |
|---|---|---|
| `ok` | Normal, trusted reading | **Yes** |
| `missing` | No reading | No |
| `off` | Load 0, voltage 0 (shed, trip or outage) | No |
| `partial` | Off for part of the hour | No |
| `pickup` | First hour back after an outage | No |
| `stuck` | Same value as the previous hour | No |
| `outlier` | Above 1.5 × capacity | No |
| `rearranged` | F12 before 2026-02-01 | No (kept in history) |

![status week](processed/plots/02_status_week_F30.png)

The chart shows F30 in a hot July week: it's shed almost every evening. The black dots are 0
readings that are **not** real demand. If we trained on them, the model would think demand drops
in the evening, when it actually peaks.

---

## 6. Output columns

### `processed/*/meter.parquet` (one row per feeder per hour)

| Column | Meaning |
|---|---|
| `window_id` | Test only |
| `feeder_id`, `grid_station` | Feeder and its station |
| `ts`, `date`, `hour` | Time in PKT |
| `load`, `voltage_kv` | Raw meter values |
| `load_mw` | Load after the kW fix |
| `kw_fixed` | True if divided by 1000 |
| `shed_min`, `trip_min`, `off_min` | Minutes off in this hour from the logs |
| `k_before` | Hours fully off just before this hour |
| `is_missing`, `is_off`, `is_partial`, `is_pickup`, `is_stuck`, `is_outlier`, `is_rearranged` | Flags |
| `status` | One label per hour (section 5) |
| `load_clean` | Trusted reading, else empty (for history) |
| `demand` | **Training target for Task B** (`load_clean` minus old F12 level) |
| `load_filled` | `load_clean` with gaps filled (for history features) |
| `fill_method` | How `load_filled` was made |

### Other files

| File | Content |
|---|---|
| `shedding.parquet` | Parsed sheds: `feeder_id, start, end, hours, type` |
| `trips.parquet` | Parsed trips: `feeder_id, trip_time, restored_time, cause, hours` |
| `weather.parquet` | `ts, date, hour, temp_c, humidity, wind_kmh, rain_mm, cloud_pct, is_forecast` |
| `train/task_a.parquet` | Labels + `complaints_prev` (leak-free) + `complaints_24h_leaky` |
| `test/task_a.parquet` | Rows to predict, with `complaints_prev` (the 00:00 snapshot) |
| `test/task_b.parquet` | Rows to predict for Task B and C |
| `test/station_supply.parquet` | `available_mw` per station per hour of the target day |
| `cleaning_report.json` | All counts from this run |

---

## 7. What this means for modelling

1. **Task B target** = `demand` (only `ok` hours). Features come from `load_filled`.
2. **Peak hours are often shed**, so they're under-represented among clean hours.
   The model must learn peaks from weather, hour and feeder level, not from shed days.
3. **Task A** uses `complaints_prev` only. The trip `cause` column is not used.
4. **Task C** can use the pick-up rule as given (1 + 0.12k, max 3). The data confirms it.
5. **F12 and F40**: only use data after 2026-02-01 for their level.
