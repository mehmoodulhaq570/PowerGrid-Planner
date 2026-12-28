# FEEDER-24 — Plan and Architecture

Technoverse 5.0 ML competition, 28 Nov 2026. Build time 12:00 PM to 6:00 PM. Solo.

## 1. The idea in one line

Clean the messy data, forecast tomorrow's power demand and trip risk per feeder,
then use the forecast to decide which feeders to switch off at the lowest cost.
Wrap it all in a simple app.

## 2. Key terms

| Term | Meaning |
|---|---|
| Grid station (GS1–GS5) | The source of power. Each one gets a limited supply per hour. |
| Feeder (F01–F40) | One 11 kV line from a grid station to an area. Each feeder belongs to one station. |
| Demand | Power a feeder would draw in an hour if it stayed on. |
| Trip | Unplanned shutdown (overload, equipment, weather). |
| Shedding | Planned switch-off by the control room. |
| Critical feeder | Must never be shed (5 of the 40). |
| Priority weight | Cost multiplier when a feeder is off. Higher = more important. |

## 3. Deliverables

| # | File | Content |
|---|---|---|
| 1 | `submission_a.csv` | `row_id, trip_prob, trip_flag` — 2,400 rows |
| 2 | `submission_b.csv` | `row_id, demand_mw` — 14,400 rows |
| 3 | `submission_c.csv` | `row_id, shed` — 14,400 rows |
| 4 | MVP app | Takes a test-style folder, runs models, shows results, downloads CSVs |
| 5 | `MODEL_CARD.md` | Half page: data prep, validation, models, cut-off, safety margin, size, run time |
| 6 | Code zip | Submitted with the model card by 6:00 PM |

Scoring: A = ROC-AUC + F1, B = RMSE, C = replay cost. Plus MVP demo and judge questions.
Max 6 submissions. Scoreboard uses 5 windows, final score uses the other 10.

## 4. Data cleaning (step 0, most important)

| Problem | Fix |
|---|---|
| Meter `ts` is UTC | Add 5 hours to get PKT. |
| Some feeders report in kW (values ~1000x) | Divide those readings by 1000. |
| Exact duplicate meter rows | Drop duplicates. |
| `load = 0` and `voltage = 0` | Feeder was off. Mark as "off", do not use as demand target. |
| First hour after an outage has extra pick-up load | Mark it, drop or correct it for the demand target. |
| Missing hours | Leave as missing. Do not fill with zeros. |
| Shedding log dates are DD/MM/YYYY, some slots cross midnight | Parse carefully, expand to hourly flags. |
| `complaints_24h` likely leaky in train | Test with and without it. Keep only if validation stays honest. |
| Feeders may be rearranged between stations | Check station totals over time. Use `feeders.csv` mapping for test. |

## 5. Validation (to copy the test setup)

Test = 7 days of history + 1 target day. We copy that from the train data:
pick many target days in the last months of train, use only the 7 days before as history,
and score A, B and C on those days. Time-based split only, never random.
All tuning and the trip cut-off are chosen here, never from the scoreboard.

## 6. Architecture

```
data folder (train or test layout)
        |
        v
[1] clean.py      -> clean hourly table per feeder (PKT, MW, off flags)
        |
        v
[2] features.py   -> features per feeder x day x hour
        |              - lags from the last 7 days (same hour yesterday, 7-day mean, etc.)
        |              - hour, weekday, holiday, Ramadan
        |              - weather (forecast for target day)
        |              - feeder info (category, capacity, age, loss band)
        |              - recent trips and shedding counts
        v
[3] models
     - Task B: LightGBM regressor -> demand_mw per hour
     - Task A: LightGBM classifier -> trip_prob per 6-hour block
               (uses predicted demand / capacity as an overload feature)
        |
        v
[4] planner.py    -> Task C shedding plan (rules, not ML)
        |
        v
[5] frontend/app.py -> Streamlit MVP: pick folder, run, view, download CSVs
```

Models are trained once by `train.py` and saved to `models/`.
The app only loads saved models. No retraining in the app.

## 7. Task C — shedding plan logic

Goal: keep each station under `available_mw` every hour at the lowest cost.

Simple greedy plan, hour by hour, per station:

1. Expected load = sum of forecast demand of feeders that are on,
   plus pick-up extra for feeders coming back on.
2. Target = `available_mw` minus a safety margin (forecast is not perfect).
3. If expected load > target, switch off feeders in order of cheapest first
   (lowest `demand x priority_weight`), skipping:
   - critical feeders
   - feeders already off 2 hours in a row
   - feeders already off 6 hours today
4. Repeat until under target.

Then improve if time allows (e.g. spread cuts fairly, try a few safety margins).

We build our own cost simulator with the 6 replay rules, so we can test the plan
on validation days and pick the safety margin from data.

## 8. Time plan

Updated at 13:47 (cleaning done 12:10–13:45).

| Time | Step | Work |
|---|---|---|
| 13:50–14:35 | 1. Features + validation | 7-day history → target day features. Folds: A = Jul–Oct 2025 (same season as test), B = May–Jun 2026 (most recent). Baselines. |
| 14:35–15:05 | 2. Task B | LightGBM regression on `demand`, relative to the feeder's 7-day level. Must beat the "same hour, last 7 days" baseline. |
| 15:05–15:30 | 3. Task A | LightGBM classifier. Uses predicted demand / capacity, weather, trip history, `complaints_prev`. Cut-off = best F1 on validation, then frozen. |
| 15:30–16:15 | 4. Task C | Replay simulator (6 rules), synthetic supply for validation days, greedy planner, safety margin chosen on the simulator. **Submission #1.** |
| 16:15–17:15 | 5. App | Streamlit: folder in → clean → features → saved models → plan. Station/day views. Download 3 CSVs. CLI backup `src/predict.py`. **Submission #2 from the app.** |
| 17:15–17:30 | 6. Polish | Only changes that validation supports. |
| 17:30–17:40 | | **Final submission** (from the app). |
| 17:40–17:50 | | Finish MODEL_CARD.md, zip code. |
| 17:50–18:00 | | Buffer, code form. |

Submission budget: #1 (step 4), #2 (app), #3 final, 3 spare.
If time runs short, priority: valid A+B+C → working app → model card → extra accuracy.

## 9. Rules to follow

- No external data.
- Do not tune on the scoreboard.
- Every number comes from code. No hand edits.
- Max 6 submissions. Submit only when validation improves.

## 10. Project layout

The current layout is in the "Folders" table in `README.md`.

## 11. After the competition: beat our own final (28 Dec 2026)

**Goal.** A better result than Submission #4 on every task, and an app an engineer can use without help.

**Product vision, checked against the PDF (Part 3).** The user is a shift engineer who plans tomorrow in
the evening. They need three answers: where is power short, which feeders go off and when, what could
still go wrong. The first app put model scores first and gave each answer its own tab. The new app puts
the day plan first, shows one station on one shared hour axis, and moves model scores to the last tab.

**What "better" means.** The public board is closed, so its best scores (A 12.25, B 13.50, C 23.03) cannot
be measured again. We compare with Submission #4 on our own two folds first, then once on the 4 backtest
cases. A change is kept only if it is better on both folds and on the backtest mean.

**Work streams, each in its own git worktree:**

| Tree | Idea | Why it could work |
|---|---|---|
| `wt/b-demand` | Rebuild history hours we throw away (pick-up ÷ 1.12 / 1.24 / 1.36, partial hours scaled up), features from the other feeders, more model families, small neural net | The lost hours are mostly peak hours. The top team rebuilt them and reports 0.29 MW |
| `wt/a-trips` | Blends, noisy weather in training, F1 rule | Small gain at best: near the ceiling (section "Known findings" in CLAUDE.md) |
| `wt/c-plan` | Error scenarios that match the season and load level, more scenarios, search over the whole day (exact solver or beam) | Errors are drawn from the whole year, but the test is in summer, when errors are larger |
| main tree | Bug fixes and new app | Works with any models folder |

**Result:** all three trees gave a gain and were merged as version 5, see `experiments/v5/RESULT.md`.

**Review of this plan:**

| View | Concern | Answer |
|---|---|---|
| Power engineer | A plan that looks perfect on the forecast can still overload | App shows the chance of overload per hour from past forecast errors |
| Design | Many identical cards, no focus | One board of all feeders and hours is the main element, the rest stays quiet |
| Software | Three trees change the same files | Each tree writes only to `experiments/<name>/`; the merge step alone changes `src/` |
| Machine learning | Many tries on the same folds overfit them | Both folds must agree, the backtest is used once per final candidate, A and C are scored again with the new B |
| Rules | `models/` is Submission #4 | It stays. The new version lives in `experiments/` until the user promotes it |
