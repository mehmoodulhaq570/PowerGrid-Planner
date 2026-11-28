# FEEDER-24 — final package

Self-contained: code, saved models, submission CSVs, model card, app.

| Path | What |
|---|---|
| `submission/` | `submission_a.csv`, `submission_b.csv`, `submission_c.csv` |
| `MODEL_CARD.md` | Data, validation, models, cut-off, safety margin, size, run time |
| `models/` | Saved models (Task B LightGBM blend, Task A hourly LightGBM, Task C settings) |
| `src/` | Cleaning, features, training, planner, replay, `predict.py` |
| `frontend/` | Streamlit app |

## Run
- Predict: `python src/predict.py <test_folder> submission`
- App: `python -m streamlit run frontend/app.py`, pick the test folder, press **Run models**
  (open `http://localhost:8501/?run=1` to run on open).
- Needs: Python with pandas, numpy, lightgbm, scikit-learn, scipy, matplotlib, streamlit.
- Retraining needs the competition data in `dataset/` next to `src/` (not included).
