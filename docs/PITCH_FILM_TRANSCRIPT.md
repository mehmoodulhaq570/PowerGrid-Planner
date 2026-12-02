# FEEDER-24 pitch film: transcript

Source: `FEEDER24_Pitch_Film_4K30.mp4` (3:20). The file has no subtitle track. The captions are burned into the video, so this text was read from the frames with Tesseract OCR at 2 frames per second, then checked by hand where the OCR was unclear.

## Transcript

| Time | Caption |
|---|---|
| 0:04 | Every evening, a control room in Lahore makes three decisions for tomorrow, by hand. |
| 0:09 | How much power each of forty feeders will draw, hour by hour. Which feeders are likely to trip. |
| 0:15 | And with too little power to go round, which ones to switch off, and when. |
| 0:21 | This is FEEDER-24. |
| 0:22 | One pipeline that turns raw field exports into all three answers, and a control room that runs it on any new day. |
| 0:32 | But the data does not tell the truth. |
| 0:33 | Meter clocks run in UTC. |
| 0:35 | Seven meters report in kilowatts. |
| 0:37 | Registers freeze for hours, and thousands of outage hours never reached the log. |
| 0:43 | And a meter only records what flowed. |
| 0:46 | When a feeder is switched off, its demand does not disappear. It hides. |
| 0:51 | So we rebuilt it, removing every outage and undoing the surge each feeder draws when it comes back. |
| 0:58 | We also found a leak. |
| 1:00 | The complaints column in training already contains the trips it is meant to predict. |
| 1:05 | We removed it, and rebuilt only what the control room truly knows at midnight. |
| 1:11 | Every forecast is made exactly like the test: seven days of history, a weather forecast, and nothing from the future. |
| 1:17 | Every choice was validated on two forward folds, never on the scoreboard. |
| 1:23 | For demand, four gradient boosted model families, three seeds each, blended with four neural networks trained on a GPU: an MLP, a gated network, a temporal convolution and an FT-Transformer. |
| 1:36 | The error fell from 0.74 megawatts for a naive forecast to 0.29, with an R squared of 0.97. |
| 1:45 | For trip risk, a regularised gradient boosting model reads recent trips, the weather, and tomorrow's load against capacity, blended with an hourly hazard model. |
| 1:55 | It ranks risk with an AUC near 0.80, and the cut-off was locked before any test score. |
| 2:01 | Then the hard part: the shedding plan. |
| 2:04 | Switch a feeder off, and you pay for lost load. |
| 2:07 | Leave too much on, and the whole station trips. |
| 2:11 | And every feeder surges when it returns. |
| 2:14 | We solve each station's day exactly with constraint programming: the surge, the two hour limit and the six hour cap are all in the model, and critical feeders are never [shed]. |
| 2:24 | But no forecast is perfect. |
| 2:26 | So for every station and day, we plan at four safety reserves, replay each plan against two hundred demand scenarios, and keep the cheapest. |
| 2:35 | In replay, it costs about a third of planning with no reserve, and less than any fixed reserve. |
| 2:41 | All of it ships as a control room. |
| 2:44 | Point it at any new folder, see the forecast, the risk and the plan for any station and day, and download all three files. |
| 2:52 | We tested it on new windows we built ourselves, with nine planted data traps. |
| 2:57 | It ran clean through every one, and never shed a critical feeder. |
| 3:02 | Twenty-six megabytes of models. |
| 3:04 | Fifteen days planned in minutes, on a laptop. |
| 3:08 | FEEDER-24. Forecast the load, foresee the trips, and keep the lights on where it matters most. |

"[shed]" at 2:14 is cut off in the frame and filled in from context. On-screen chart labels, such as "0.292 + seed bagging", are not included.

## What the film describes

- **Cleaning:** convert UTC to local time; fix 7 meters that report in kW; handle frozen registers; add the outage hours missing from the log; rebuild hidden demand by removing outages and the restore surge.
- **Leak:** the complaints column holds the target trips. They drop it and use only what is known at midnight.
- **Validation:** inputs match the test setup (7 days of history, weather forecast, nothing from the future). They use 2 forward folds and never tune on the scoreboard.
- **Task B (demand):** 4 gradient-boosting families × 3 seeds, blended with 4 GPU neural nets (MLP, gated network, TCN, FT-Transformer). RMSE goes from 0.74 for the naive forecast to 0.29, R² 0.97.
- **Task A (trips):** regularised GBM on recent trips, weather and tomorrow's load vs capacity, blended with an hourly hazard model. AUC is about 0.80, and the cut-off was locked before any test score.
- **Task C (shedding):** an exact constraint-programming solve per station-day, with the surge, 2-hour limit, 6-hour cap and protected critical feeders. Each day is planned at 4 safety reserves, each plan is replayed on 200 demand scenarios, and the cheapest is kept. Cost is about 1/3 of planning with no reserve, and lower than any fixed reserve.
- **App and tests:** works on any folder and downloads all 3 files. Tested on self-built windows with 9 planted data traps. 26 MB of models; 15 days planned in minutes on a laptop.
