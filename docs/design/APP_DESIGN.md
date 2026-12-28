# FEEDER-24 app design

The control room tool for Part 3 (MVP) of the PDF. Built with Streamlit.
**This is the competition-day design. The current app (Dec 2026) is described in `docs/SYSTEM_DESCRIPTION.md`, section 11.**

Visual mockup: `docs/design/app_mockup.html` (chosen design, 5 tabs: Overview, Forecast, Trip risk, Shedding plan, Model performance; light/dark). Sample day data; model numbers are real.

## What it must do (from the PDF)

1. Take any folder in the same layout as `data/test`.
2. Run the saved models. No retraining, no code edits, no copy-pasted numbers.
3. Show the forecast, trip risk and shedding plan for one grid station and one day.
4. Download `submission_a.csv`, `submission_b.csv` and `submission_c.csv`.

Judges score functionality and real model use first, then usability, model size and speed.
They may ask for a live demo.

## Stack

- Streamlit for the page.
- pandas and the saved LightGBM models for the work.
- matplotlib with `src/plot_style.py` for charts (serif font, bold titles, dashed grid).
- `src/predict.py` runs the whole pipeline. The app and the command line both call it.

## Data flow

```mermaid
flowchart LR
    A[Test folder] -->|clean_folder| B[Clean data]
    B -->|features.py| C[Features]
    C -->|model B| D[Demand forecast]
    D -->|model A| E[Trip risk]
    D -->|planner| F[Shed plan]
```

```mermaid
flowchart LR
    D[Demand forecast] --> G[submission_b.csv]
    E[Trip risk + cut-off] --> H[submission_a.csv]
    F[Shed plan] --> I[submission_c.csv]
    F -->|replay.py| J[Plan cost check]
    J --> K[Shown in app]
```

## Page layout

One page. A sidebar for inputs, the main area for results.

```
+-- Sidebar -------------+  +-- FEEDER-24 Control Room ---------------------------+
| Test folder            |  |  [Windows 15] [Feeders 40] [Run 3.2 s] [Models 1.5 MB]|
| [ D:/.../test       ]  |  +-----------------------------------------------------+
| [ Run models ]         |  |  Tabs:  Forecast | Trip risk | Shedding plan        |
|                        |  |                                                     |
| Station  [ GS-1   v ]  |  |  (tab content, see below)                           |
| Day      [ date   v ]  |  |                                                     |
|                        |  |                                                     |
| Downloads              |  |                                                     |
| [ submission_a.csv ]   |  |                                                     |
| [ submission_b.csv ]   |  |                                                     |
| [ submission_c.csv ]   |  |                                                     |
+------------------------+  +-----------------------------------------------------+
```

- Station and day lists fill in after the run, from the folder's own data.
- Download buttons stay disabled until the run is done.
- The summary row shows the number of windows and feeders, run time and model size on disk.

## Tab 1: Forecast

```
+-----------------------------------------------------------+
| Station demand vs available power, GS-1, 2026-..          |
|  MW                                                       |
|   |      ____                    ---- forecast (sum)      |
|   |  ___/    \___      _____     .... available_mw        |
|   | /            \____/     \                             |
|   +----------------------------------------> hour 0..23   |
+-----------------------------------------------------------+
| Feeder | Weight | Critical | Peak MW | Daily MWh          |
| F01    | 1.0    | no       | 4.2     | 71.3               |
+-----------------------------------------------------------+
```

- Line chart: sum of forecast demand and available power over 24 hours.
- Hours where forecast is above available power are shaded.
- Table: one row per feeder on the station.

## Tab 2: Trip risk

```
+-----------------------------------------------------------+
| Trip risk by block, GS-1, 2026-..   cut-off = 0.xx        |
|          00-06   06-12   12-18   18-24                    |
|  F01     0.03    0.04    0.09    0.12                     |
|  F02     0.05    0.06    0.31*   0.28*                    |
+-----------------------------------------------------------+
```

- Heatmap of `trip_prob`, feeders by 4 blocks.
- Cells at or above the cut-off are marked (`trip_flag = 1`).
- The cut-off value comes from the saved model file, chosen on validation.

## Tab 3: Shedding plan

```
+-----------------------------------------------------------+
| [Shed MWh 12.4] [Weighted cost 31.0] [Overload hrs 0]     |
+-----------------------------------------------------------+
| Shed plan, GS-1, 2026-..   (# = off)                      |
|        0 1 2 3 4 5 6 7 8 9 ...                      23    |
|  F01   . . . . . . . . . . . . . . . . . # # . . . . .    |
|  F02   . . . . . . . . . . . . . . . . . . # # # . . .    |
|  F09c  . . . . . . . . . . . . . . . . . . . . . . . .    |
+-----------------------------------------------------------+
| Station load after shedding vs available power (chart)    |
+-----------------------------------------------------------+
```

- Grid: feeders by 24 hours, shed hours filled. Critical feeders are labelled and never shed.
- The KPI tiles come from `replay.py` run on the forecast, so the engineer sees the plan's cost.
- Chart: station load after shedding (with pick-up) against available power.

## Errors and empty states

| Case | What the app shows |
|---|---|
| Folder missing or wrong layout | Which file or column is missing |
| Saved models not found | "Models not found. Run src/train_b.py and src/train_a.py." |
| Not run yet | Short help text, tabs empty |
| Run fails | Error message and the step that failed |

## Command-line backup

`python src/predict.py <test_folder> <out_folder>` writes the same 3 CSVs and prints a short report.
Use it if Streamlit fails during the demo.

## Files

```
frontend/app.py     Streamlit page (view only)
frontend/ui.py      page styles, cards and charts
src/predict.py      pipeline: folder -> 3 CSVs + plan cost
models/             saved models and cut-off (made by training scripts)
```
