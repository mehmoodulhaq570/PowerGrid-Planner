"""Best estimate of the true demand for every training feeder-hour -> experiments/v5/truth.parquet

read = 1  hours with a usable reading: demand rebuilt from the meter with the full pick-up rule.
read = 0  no usable reading (about 12%, mostly peak shedding hours). Filled with the demand formula fitted on ALL days,
          times the feeder's own error around that hour, plus random noise of the size seen in measured hours, so a
          forecast is not rewarded for being smooth. For scoring and planner tuning only, never a model input.
Prints how well three ways of filling do on measured hours that are hidden first.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "b_boost")]
from features_b2 import repair  # noqa: E402
from normal_model import NormalModel, month_time  # noqa: E402
from train_b2 import data  # noqa: E402

rng = np.random.default_rng(0)


def near_median(x, col):
    """Same feeder and hour, median of the 3 days before and after."""
    p = x.pivot_table(index="date", columns=["feeder_id", "hour"], values=col, dropna=False)
    p = p.rolling(7, center=True, min_periods=1).median()
    return x[["date", "feeder_id", "hour"]].merge(p.stack([0, 1], future_stack=True).rename("v").reset_index(), how="left")["v"].values


def smooth_error(x, col):
    """Mean relative error of the feeder in the 12 hours before and after (0 if nothing was measured)."""
    r = np.log(x[col] / x["base"]).clip(-0.4, 0.4)
    return r.groupby(x["feeder_id"]).transform(lambda s: s.rolling(25, center=True, min_periods=4).mean()).fillna(0).values


def main():
    D = data()
    fe, cal, w = D["feeders"], D["cal"].set_index("date"), D["weather"]
    M = NormalModel.load(ROOT / "experiments" / "b_boost" / "models" / "normal_model.npz")
    m = repair(D["meter"], w, D["cal"], fe, M)
    x = m[["feeder_id", "ts", "date", "hour", "on_share", "trusted", "demand_full"]].merge(w[["ts", "temp_c", "humidity", "cloud_pct"]], on="ts", how="left")
    # F40 took over part of F12 on 2026-02-01. Before that, both get their demand of today (formula), like in the real test.
    grid = pd.DataFrame({"ts": pd.date_range(x["ts"].min(), "2026-01-31 23:00", freq="h")}).merge(w[["ts", "temp_c", "humidity", "cloud_pct"]], on="ts")
    x = pd.concat([x, grid.assign(feeder_id="F40", date=grid["ts"].dt.normalize(), hour=grid["ts"].dt.hour, on_share=1.0, trusted=False)],
                  ignore_index=True).drop_duplicates(["feeder_id", "ts"]).sort_values(["feeder_id", "ts"]).reset_index(drop=True)
    f = x["feeder_id"].map({n: i for i, n in enumerate(fe["feeder_id"])}).values
    use, sun = M.parts(f, x["hour"].values, x["date"].dt.dayofweek.values, cal["is_holiday"].reindex(x["date"]).fillna(0).values,
                       cal["ramadan"].reindex(x["date"]).fillna(0).values, x["temp_c"].values, x["humidity"].values,
                       x["cloud_pct"].values, x["date"].dt.dayofyear.values)
    lv, so = M.priors(f, month_time(x["date"]))
    x["base"] = np.exp(lv) * np.maximum(use - so * sun, 0.1 * use)
    x["read"] = x["demand_full"].notna() & (x["on_share"] >= 0.3)
    x["y"] = x["demand_full"].where(x["read"])

    # check: hide the same hours on 10% of the measured feeder-days' evening peaks, then fill them
    hide = x["read"] & x["trusted"] & (x["hour"].between(17, 22)) & (pd.util.hash_pandas_object(x["feeder_id"] + x["date"].astype(str), index=False) % 10 == 0)
    x["seen"] = x["y"].where(~hide)
    y = x.loc[hide, "y"]
    rm = lambda p: float(np.sqrt(np.nanmean((p[hide.values] - y.values) ** 2)))
    fill = x["base"].values * np.exp(smooth_error(x, "seen"))
    print(f"filling {hide.sum()} hidden peak hours, RMSE in MW: nearby-day median {rm(near_median(x, 'seen')):.3f}, "
          f"formula {rm(x['base'].values):.3f}, formula x feeder's own error {rm(fill):.3f}")
    noise = np.nanstd(np.log(y.values / fill[hide.values]).clip(-0.4, 0.4))
    print(f"relative noise of measured hours around the fill: {noise:.3f}")
    fill = x["base"].values * np.exp(smooth_error(x, "y") + rng.normal(0, noise, len(x)))
    x["true"] = x["y"].fillna(pd.Series(fill, index=x.index)).astype("float32")
    print("hours", len(x), "filled", round(float(1 - x["read"].mean()), 3), "empty", int(x["true"].isna().sum()))
    x[["date", "feeder_id", "hour", "true", "read"]].to_parquet(HERE / "truth.parquet", index=False)


if __name__ == "__main__":
    main()
