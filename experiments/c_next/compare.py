"""Compare per station-day results of validate_next.py: python compare.py <new.csv> <old.csv> (names in the cache folder).
Paired bootstrap by date (5 stations of a day stay together), 90% interval of the total change."""
import sys

import numpy as np
import pandas as pd

import cases as C


def compare(new, old, B=5000):
    a, b = (pd.read_csv(C.CACHE / f"{n}.csv").sort_values(["date", "gs"]).reset_index(drop=True) for n in (new, old))
    assert (a[["date", "gs"]] == b[["date", "gs"]]).all().all()
    d = a["cost"] - b["cost"]
    day = d.groupby(a["date"]).sum().values
    fold = a.groupby("date")["fold"].first().values
    rng = np.random.default_rng(0)
    bs = sum(day[fold == f][rng.integers(0, (fold == f).sum(), (B, (fold == f).sum()))].sum(1) for f in "AB")
    lo, hi = np.percentile(bs, [5, 95])
    s = d.groupby(a["fold"]).sum()
    print(f"{new} vs {old}: A {s['A']:+.0f}  B {s['B']:+.0f}  total {d.sum():+.0f} ({100 * d.sum() / b.cost.sum():+.1f}%)  "
          f"better/worse/same {(d < -1e-6).sum()}/{(d > 1e-6).sum()}/{(d.abs() <= 1e-6).sum()}  "
          f"90% interval {lo:+.0f} to {hi:+.0f}")


if __name__ == "__main__":
    for n in sys.argv[2:]:
        compare(sys.argv[1], n)
