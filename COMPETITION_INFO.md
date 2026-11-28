# FEEDER-24 — Full Competition and Dataset Reference

Everything from the problem PDF and what we found in the data, in one place.
Numbers in section 6 come from our own checks of the files.

---

## Part 1 — The Competition

### 1.1 Event

| Item | Value |
|---|---|
| Event | Technoverse 5.0, Machine Learning track (ACM CUI) |
| Challenge name | FEEDER-24 |
| Date | 28 November 2026 |
| Build time | 12:00 PM to 6:00 PM |
| Team | Solo |

### 1.2 The story

Lahore Distribution Company (LDC) is a made-up power utility. It runs **40 feeders** from **5 grid stations**.

- A **grid station** receives power from the national grid. It only gets a limited amount each hour.
- A **feeder** is one 11 kV line from a grid station to an area: a neighbourhood, a market or a group of factories.
- Every feeder belongs to exactly one grid station.

Every evening the control room plans the next day:

1. How much load will each feeder ask for, hour by hour? (Task B)
2. Which feeders are likely to trip? (Task A)
3. Which feeders to switch off, and when, because the station does not get enough power? (Task C)

Today this is done by hand. We build the tool that does it from data.

### 1.3 Key terms

| Term | Meaning |
|---|---|
| Load | Power that actually flowed through the meter in an hour (MW). |
| Demand | Power the feeder *would* draw if it stayed on the whole hour. Not the same as load when the feeder was off. |
| Trip | Unplanned shutdown (overload, equipment fault, weather). Like a fuse blowing. |
| Shedding | Planned switch-off by the control room to stay within supply. |
| Block | A 6-hour slice of a day: 0 = 00–06, 1 = 06–12, 2 = 12–18, 3 = 18–24. |
| Critical feeder | `critical = 1`. Must never be shed (hospital-type load). |
| Priority weight | Cost multiplier when a feeder is off. Higher means more important. |
| Pick-up | Extra load a feeder draws in its first hour back after being off. |
| PKT | Pakistan time = UTC + 5 hours. |

---

## Part 2 — The Three Tasks

### 2.1 Task A — Trip risk (classification)

- **Input rows:** `test/task_a_rows.csv`, one row per feeder × target day × block.
- **Predict:**
  - `trip_prob`: probability that at least one unplanned trip **starts** in that block.
  - `trip_flag`: our own 0/1 call.
- **Output file:** `submission_a.csv` with columns `row_id, trip_prob, trip_flag`. 2,400 rows (15 days × 40 feeders × 4 blocks).
- **Scoring:** ROC-AUC on `trip_prob`, F1 on `trip_flag`.
- **Rule:** we choose the cut-off for `trip_flag` ourselves, before seeing any test score.

### 2.2 Task B — Demand forecast (regression)

- **Input rows:** `test/task_b_rows.csv`, one row per feeder × target day × hour.
- **Predict:** `demand_mw`, the load the feeder would draw in that hour if it stayed on the whole hour.
- **Important:** the meter only records what actually flowed. When a feeder was shed or tripped, the meter shows less (or 0), but demand was still there.
- **Output file:** `submission_b.csv` with columns `row_id, demand_mw`. 14,400 rows (15 days × 40 feeders × 24 hours).
- **Scoring:** RMSE in MW (lower is better). R² is shown next to it.

### 2.3 Task C — Shedding plan (decision)

- **Input:** `test/station_supply.csv` gives `available_mw` per station per hour of each target day.
- **Predict:** for every row in `test/task_b_rows.csv`, `shed` = 1 (feeder off that hour) or 0 (stays on).
- **Output file:** `submission_c.csv` with columns `row_id, shed`. 14,400 rows.
- **Scoring:** the plan is replayed against the **real** demand of the target day. Lower total cost is better.

**Replay rules:**

| # | Rule | Cost |
|---|---|---|
| 1 | Unserved load: for every hour a feeder is off | real demand (MW) × `priority_weight` |
| 2 | Overload: if feeders left on at a station draw more than `available_mw` that hour, the station breaker opens. **Every** feeder on that station loses the hour, critical ones included. | All of them charged as in rule 1 |
| 3 | Pick-up: a feeder back on after being shed for k hours in a row draws demand × (1 + 0.12 × k) in its first hour back, k capped at 3. This extra load counts in the overload check. Only hours **we** shed count towards k, not overload hours. | Can cause rule 2 |
| 4 | Shedding a critical feeder: the instruction is ignored | 30 per hour |
| 5 | Daily limit: a feeder off more than 6 hours on the target day | 15 per extra hour |
| 6 | No long outages: a feeder off more than 2 hours in a row | 15 per extra hour |

- Rules 5 and 6 are charges, not bans.
- A plan that sheds nothing is valid, but it is the most expensive plan possible (overloads everywhere).
- Pick-up (rule 3) also happens in real life, so it is visible in the historical meter data.

**Pick-up multipliers:**

| Hours shed in a row (k) | First hour back draws |
|---|---|
| 1 | demand × 1.12 |
| 2 | demand × 1.24 |
| 3 or more | demand × 1.36 |

---

## Part 3 — The MVP (required)

A notebook alone is not enough. We must hand the control room a working tool that:

1. Takes a folder in the same layout as `data/test` (new windows, same columns).
2. Runs our trained models on it. No retraining by hand, no editing code, no copy-pasting numbers.
3. Shows the forecast, the trip risk and the shedding plan for a chosen grid station and day, readable by an engineer.
4. Lets the user download `submission_a.csv`, `submission_b.csv` and `submission_c.csv`.

The format is free: web page, desktop app or command-line tool with a clear report.
It can run on a laptop, Colab or Kaggle.

---

## Part 4 — Evaluation and Submitting

### 4.1 How we are judged

- Development ends at **6:00 PM**. After that, every team demonstrates its MVP to a judge. No further changes or hand-edits.
- **Preliminary assessment:** functionality and genuine model integration matter most. Usability, model size and speed also count.
- **Top 10 teams** (leaderboard + preliminary assessment) go to the main judge. If fewer than 10 teams submit, all advance.
- The main judge may ask technical questions or ask for a live demo.
- **Final ranking** = private leaderboard + preliminary assessment + judge's evaluation.
- Stay in the lab until the evaluation session ends.

### 4.2 Submitting

- Submit through the form in Google Classroom: team ID + the three CSV files.
- Up to **6 submissions** before 6:00 PM. The last permitted one counts.
- The projector scoreboard uses only **5 of the 15** test windows. The final score uses the **other 10**.
- By 6:00 PM also submit a zip or link of the code and `MODEL_CARD.md` through the code form.
- Ties are broken by fewer submissions, then by earlier final submission time.

### 4.3 Model card (`MODEL_CARD.md`)

Half a page. Must cover:

- Data preparation
- Validation approach and results
- Model choices and tuning
- Classification cut-off (Task A)
- Safety margin for the shedding plan (Task C)
- Model size and full run time

### 4.4 Rules

- AI tools are allowed. **External data is not.**
- Do not tune anything against the scoreboard. The hidden windows will punish it.
- No hand-edited predictions. Every number must come out of our code.
- Hardcoded or prerecorded predictions do not count as model inference.
- All Technoverse 5.0 lab rules apply.

### 4.5 Suggested order (from the PDF)

1. Load everything, plot a few feeders, get one valid submission in for A and B.
2. Fix what you find in the data. Check that validation matches the scoreboard.
3. Build the plan for Task C on top of the forecast.
4. Wrap it in the MVP and test it on `data/test` as if it were a new folder.

---

## Part 5 — The Dataset

Location: `dataset/raw/` (the PDF calls it `data/`). Cleaned copy in `dataset/processed/`, see `dataset/DATA_CLEANING.md`.
Times are PKT unless a column says otherwise.

```
data/
  feeders.csv              40 rows   feeder master table
  calendar.csv            640 rows   holidays and Ramadan
  train/
    meter_readings.csv    456,963    hourly load and voltage (ts in UTC)
    shedding_log.csv       24,312    scheduled shedding
    trip_log.csv            4,298    unplanned trips
    weather.csv            11,688    hourly weather
    task_a_labels.csv      76,572    trip labels per feeder x day x block
  test/
    meter_readings.csv    100,303    7 days of history per window
    shedding_log.csv        6,635
    trip_log.csv            1,174
    weather.csv             2,880    7 days observed + 1 day forecast
    station_supply.csv      1,800    available MW per station x hour (target day)
    task_a_rows.csv         2,400    rows to predict for Task A
    task_b_rows.csv        14,400    rows to predict for Task B and C
    sample_submission_a/b/c.csv      format examples
```

### 5.1 `feeders.csv` — feeder master table

Columns: `feeder_id, grid_station, category, critical, capacity_mw, transformer_age_years, loss_band, priority_weight, commissioned`

| Column | Meaning | Values |
|---|---|---|
| `feeder_id` | Feeder name | F01–F40 |
| `grid_station` | Station it belongs to | GS1–GS5 |
| `category` | Type of area | residential 16, commercial 10, industrial 8, mixed 6 |
| `critical` | 1 = must never be shed | 5 feeders |
| `capacity_mw` | Rated capacity | 3.37–10.89 MW |
| `transformer_age_years` | Age of the transformer | 3–32 years |
| `loss_band` | Line loss class | A (best) to E (worst) |
| `priority_weight` | Cost multiplier when off | 1.0 (14), 1.5 (5), 2.0 (8), 3.0 (8), 10.0 (5) |
| `commissioned` | Date the feeder started | 1993 to 2026-02-01 |

**Priority weight follows category:** residential 1.0, mixed 1.5, commercial 2.0, industrial 3.0, critical 10.0.

**Feeders per station:**

| Station | Feeders | Critical | Total capacity (MW) |
|---|---|---|---|
| GS1 | 8 | 1 (F16) | 52.8 |
| GS2 | 9 | 1 (F22) | 62.2 |
| GS3 | 8 | 1 (F08) | 67.7 |
| GS4 | 8 | 1 (F04) | 56.0 |
| GS5 | 7 | 1 (F05) | 46.0 |

**Full feeder list:**

| Feeder | Station | Category | Crit | Cap MW | Age | Loss | Weight |
|---|---|---|---|---|---|---|---|
| F01 | GS1 | residential | 0 | 8.83 | 19 | D | 1.0 |
| F02 | GS2 | residential | 0 | 5.07 | 20 | A | 1.0 |
| F03 | GS3 | mixed | 0 | 8.58 | 30 | E | 1.5 |
| F04 | GS4 | mixed | **1** | 6.71 | 24 | A | 10.0 |
| F05 | GS5 | commercial | **1** | 3.90 | 22 | A | 10.0 |
| F06 | GS1 | commercial | 0 | 3.54 | 29 | B | 2.0 |
| F07 | GS2 | residential | 0 | 8.49 | 18 | E | 1.0 |
| F08 | GS3 | commercial | **1** | 9.43 | 14 | A | 10.0 |
| F09 | GS4 | mixed | 0 | 7.06 | 3 | C | 1.5 |
| F10 | GS5 | industrial | 0 | 8.02 | 30 | C | 3.0 |
| F11 | GS1 | residential | 0 | 6.04 | 21 | B | 1.0 |
| F12 | GS2 | mixed | 0 | 9.11 | 29 | D | 1.5 |
| F13 | GS3 | industrial | 0 | 10.89 | 8 | B | 3.0 |
| F14 | GS4 | commercial | 0 | 3.37 | 8 | D | 2.0 |
| F15 | GS5 | residential | 0 | 7.23 | 26 | C | 1.0 |
| F16 | GS1 | residential | **1** | 5.81 | 11 | A | 10.0 |
| F17 | GS2 | industrial | 0 | 3.83 | 5 | C | 3.0 |
| F18 | GS3 | residential | 0 | 9.80 | 3 | B | 1.0 |
| F19 | GS4 | residential | 0 | 9.28 | 17 | C | 1.0 |
| F20 | GS5 | residential | 0 | 5.34 | 19 | C | 1.0 |
| F21 | GS1 | commercial | 0 | 7.00 | 16 | C | 2.0 |
| F22 | GS2 | residential | **1** | 8.41 | 17 | A | 10.0 |
| F23 | GS3 | residential | 0 | 8.90 | 19 | C | 1.0 |
| F24 | GS4 | industrial | 0 | 9.52 | 20 | C | 3.0 |
| F25 | GS5 | commercial | 0 | 8.21 | 28 | E | 2.0 |
| F26 | GS1 | commercial | 0 | 5.09 | 21 | D | 2.0 |
| F27 | GS2 | industrial | 0 | 8.17 | 12 | B | 3.0 |
| F28 | GS3 | residential | 0 | 4.47 | 5 | E | 1.0 |
| F29 | GS4 | commercial | 0 | 7.26 | 9 | D | 2.0 |
| F30 | GS5 | residential | 0 | 8.88 | 26 | E | 1.0 |
| F31 | GS1 | industrial | 0 | 9.80 | 32 | D | 3.0 |
| F32 | GS2 | residential | 0 | 6.25 | 22 | D | 1.0 |
| F33 | GS3 | residential | 0 | 8.25 | 22 | D | 1.0 |
| F34 | GS4 | mixed | 0 | 7.58 | 23 | B | 1.5 |
| F35 | GS5 | industrial | 0 | 4.40 | 23 | C | 3.0 |
| F36 | GS1 | residential | 0 | 6.68 | 21 | C | 1.0 |
| F37 | GS2 | commercial | 0 | 8.25 | 30 | E | 2.0 |
| F38 | GS3 | industrial | 0 | 7.33 | 21 | C | 3.0 |
| F39 | GS4 | mixed | 0 | 5.17 | 30 | C | 1.5 |
| F40 | GS2 | commercial | 0 | 4.63 | 4 | B | 2.0 |

### 5.2 `calendar.csv`

Columns: `date, is_holiday, ramadan`. Covers 2025-03-01 to 2026-11-30 (includes the test period).

- 28 holidays. In the test period: 2026-08-14 and 2026-08-26 (both on history days, not target days).
- 58 Ramadan days: March 2025 and Feb–March 2026. **No Ramadan in the test period.**

### 5.3 `train/meter_readings.csv`

Columns: `feeder_id, ts, load, voltage_kv`

| Column | Meaning |
|---|---|
| `ts` | Time stamp sent by the meter, **in UTC** (PKT = UTC + 5) |
| `load` | Reading sent by the meter. Supposed to be MW, but not always (see issues). |
| `voltage_kv` | Bus voltage. Normal is about 10.3–11.1 kV. 0 means no supply. |

- Range: 2025-03-01 00:00 PKT to 2026-06-30 23:00 PKT (stored as 2025-02-28 19:00 to 2026-06-30 18:00 UTC).
- Rows are **not sorted**.
- Normal load per feeder: median about 2.5 MW, highest real values about 13 MW.
- Daily shape (in PKT): lowest around 04:00–05:00, peak around 17:00–20:00.

### 5.4 `train/shedding_log.csv`

Columns: `feeder_id, date, start_time, end_time, type`

- Scheduled shedding typed in by hand by the control room.
- `date` is **DD/MM/YYYY** (different from every other file).
- Times are HH:MM. Start minutes are :00 or :30, so a shed can cover half an hour.
- Durations are 1 or 2 hours. Some cross midnight (e.g. 23:00 → 00:00, or 22:00 → 00:00).
- `type` is always `scheduled`.
- 34 of 40 feeders appear. **Critical feeders never appear.**

### 5.5 `train/trip_log.csv`

Columns: `feeder_id, trip_time, restored_time, cause`

- One row per unplanned trip. Times in PKT, format `YYYY-MM-DD HH:MM`.
- Outage length: 0.7 to 4 hours, median about 2.3 hours.
- `cause`: overload 1,313, equipment 1,047, weather 1,046, **missing 892**.
- Trips per feeder range from 11 (F40) to 489 (F04). F04 and F05 (both critical) trip the most.
- More trips in summer (peak in June–July) and in the afternoon and evening blocks.

### 5.6 `train/weather.csv`

Columns: `ts_local, temp_c, humidity, wind_kmh, rain_mm, cloud_pct, source`

- Hourly weather for the whole city (one series, not per station). Time in PKT.
- `source` is always `observed` in train.
- Temperature 2.8–44.2 °C. Monthly mean from about 14 °C (Dec–Jan) to 35 °C (June 2026).

### 5.7 `train/task_a_labels.csv`

Columns: `feeder_id, date, block, complaints_24h, trip`

- One row per feeder × day × block (76,572 rows).
- `trip = 1` if at least one trip **started** in that block. Matches the trip log exactly (4,057 positives).
- Positive rate: **5.3%** overall. By block: 0 → 4.0%, 1 → 4.3%, 2 → 6.4%, 3 → 6.5%.
- Per feeder the rate ranges from 0.6% to 21.4%.
- `complaints_24h`: consumer complaints logged against the feeder (see the leakage warning in 6.8).

### 5.8 Test folder

**15 windows** (`window_id` 0–14). Each window has 7 days of history, then 1 target day.

| Window | History (PKT) | Target day |
|---|---|---|
| 0 | 01–07 Jul 2026 | 2026-07-08 |
| 1 | 09–15 Jul | 2026-07-16 |
| 2 | 17–23 Jul | 2026-07-24 |
| 3 | 25–31 Jul | 2026-08-01 |
| 4 | 02–08 Aug | 2026-08-09 |
| 5 | 10–16 Aug | 2026-08-17 |
| 6 | 18–24 Aug | 2026-08-25 |
| 7 | 26 Aug – 01 Sep | 2026-09-02 |
| 8 | 03–09 Sep | 2026-09-10 |
| 9 | 11–17 Sep | 2026-09-18 |
| 10 | 19–25 Sep | 2026-09-26 |
| 11 | 27 Sep – 03 Oct | 2026-10-04 |
| 12 | 05–11 Oct | 2026-10-12 |
| 13 | 13–19 Oct | 2026-10-20 |
| 14 | 21–27 Oct | 2026-10-28 |

- The test period (July–October 2026) comes **after** the training period. The closest seasonal match in train is July–October 2025.
- 5 windows go to the live scoreboard and 10 are hidden. We do not know which.

**Test files:**

| File | Content |
|---|---|
| `meter_readings.csv` | Same as train + `window_id`. 7 days of history per window. ts in UTC. |
| `shedding_log.csv` | Same as train + `window_id`. History days only. |
| `trip_log.csv` | Same as train + `window_id`. History days only. |
| `weather.csv` | Same as train + `window_id`. 7 days `observed` + 24 hours `forecast` for the target day. |
| `station_supply.csv` | `window_id, grid_station, date, hour, available_mw` for the target day. 11–55 MW per station per hour. |
| `task_a_rows.csv` | `row_id, window_id, feeder_id, date, block, complaints_24h`. Complaints are a snapshot at 00:00 on the target day. |
| `task_b_rows.csv` | `row_id, window_id, feeder_id, date, hour`. Used for both Task B and Task C. |
| `sample_submission_*.csv` | Format examples (constant values). |

**For the target day we only get:** the weather forecast, the station supply, and the complaints snapshot. No meter readings, no trips, no shedding.

---

## Part 6 — Data Problems Found (the PDF says: "Look at the data before you trust it")

### 6.1 Meter time is UTC

All other files use PKT. Add 5 hours to meter `ts` before joining with anything.
Check: in UTC the load peaks at 13:00–14:00, which is 18:00–19:00 PKT (a normal evening peak).

### 6.2 Some meters report in kW instead of MW

7 feeders send values about 1000× too high for part of the training period, then switch to MW
(probably after a meter replacement or reconfiguration):

| Feeder | kW period ends around |
|---|---|
| F24 | 2025-08-20 |
| F05 | 2025-09-08 |
| F33 | 2025-09-21 |
| F26 | 2025-10-25 |
| F13 | 2025-10-27 |
| F04 | 2025-10-31 |
| F15 | 2026-01-21 |

- A simple "divide anything above 100 by 1000" rule is not enough. Some values of 90–100 remain
  after it (F04, F05, F15, F26). These are likely kW readings at low load. We should detect the unit
  **per period per feeder**, not per value.
- The test data has no kW values (max 13 MW).

### 6.3 Duplicate rows

- Train: 2,273 exact duplicate meter rows. Test: 495.
- Drop them.

### 6.4 Zero readings = feeder was off

- Train: 32,369 rows with `load = 0` **and** `voltage_kv = 0` (always together). Test: 8,922.
- This happens when the feeder was shed or tripped, or the link dropped.
- This is not real demand. Do not train the demand model on these as 0.
- A shed or trip can also cover part of an hour (e.g. 13:30–14:30), so the reading can be lower than demand without being 0.

### 6.5 Pick-up after outages

After an outage the first hour back is higher than normal (up to +36%).
For the demand target, these hours should be corrected or dropped.

### 6.6 Missing hours

- 12,830 feeder-hours are missing in train (out of 467,520). Links drop.
- F40 only exists from 2026-02-01 (newly commissioned), so it has only about 5 months of history.

### 6.7 Feeders may be rearranged

Confirmed: F12 was split on 2026-02-01. Part of its area moved to the new feeder F40 (same station GS2).
F12 dropped from about 2.68 to 1.50 MW, and F40 took about 1.17 MW, so the sum is unchanged.
No other feeder shows a rearrangement. Monthly mean load changes up to 4–5× across the year, mostly from season.
Also found in cleaning: stuck meters (same value repeated for up to 37 hours), and the trip `cause`
column carries no real information. See `dataset/DATA_CLEANING.md`.

### 6.8 `complaints_24h` may leak the answer

- When `trip = 1`, complaints have median 6 (90th percentile 11).
- When `trip = 0`, complaints have median 2 (90th percentile 5).
- **Training** values come from the complaints archive, which likely includes complaints made after the trip.
- **Test** values are a snapshot at 00:00 on the target day, before any trip of that day.
- So the feature is much stronger in train than it will be in test. Using it blindly can ruin Task A.
- Plan: compare validation with and without it, or use only past-day complaints.

### 6.9 Hand-typed shedding log

- Different date format (DD/MM/YYYY).
- Half-hour starts and slots that cross midnight.
- Must be parsed carefully and turned into hourly "minutes off" per feeder.

### 6.10 Supply is tight

Station supply in the test period (11–55 MW per hour) is often below the sum of feeder demand at peak hours,
so shedding will be needed on most target days, mostly in the afternoon and evening.

---

## Part 7 — What This Means for Us (short)

1. **Clean first.** UTC shift, kW fix, drop duplicates, mask off-hours and pick-up hours, parse the shedding log.
2. **Validate like the test.** Simulate many "7 days history → 1 target day" windows from train, especially July–October 2025.
3. **Task B is the base.** Task C depends on it.
4. **Task A:** be careful with complaints. Pick the cut-off on validation.
5. **Task C:** greedy planner using the forecast, with a safety margin. Build our own replay simulator to test it.
6. **MVP:** Streamlit app that reads any test-style folder, runs saved models and gives the 3 CSVs.
7. **Model card:** keep it updated as we go.

See `PLAN.md` for the architecture and time plan.
