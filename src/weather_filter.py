"""Clean the hourly noise out of the target-day weather forecast.

The forecast in the test folder is rougher from hour to hour than observed weather (temperature about 0.64 degC of
hourly noise, humidity 5.6, cloud 10). The usual pattern of real weather is learned from training days only:
deviation of a day from the same hours of the past 7 days (mean, covariance). For a new folder the noise size is
measured from its own forecast (second differences, forecast vs observed), and the best linear estimate is taken.
If the forecast is as smooth as real weather, nothing changes.
"""
from __future__ import annotations

import numpy as np

V = 3               # temp, humidity, cloud = first 3 columns of the weather cube


def _dev(W):
    """W (N,8,24,>=3) -> same-hour mean of the past 7 days (N,24,3), target-day deviation, last observed hour deviation."""
    hm = W[:, :7, :, :V].mean(1)
    return hm, W[:, 7, :, :V] - hm, W[:, 6, 23, :V] - hm[:, 23]


def learn(W):
    """Mean and covariance of [24 x 3 target-day deviations, 3 last observed deviations] on training windows."""
    _, d, last = _dev(W)
    x = np.concatenate([d.reshape(len(d), -1), last], 1)
    x = x[np.isfinite(x).all(1)]
    return dict(wf_mean=x.mean(0), wf_cov=np.cov(x.T) + 1e-3 * np.diag(x.var(0)))


def noise_size(W):
    """Hourly noise of the forecast per variable, from second differences: forecast minus observed days."""
    r = lambda a: np.nanmean(np.diff(a, 2, axis=-2) ** 2, axis=tuple(range(a.ndim - 1)))
    return np.sqrt(np.maximum(r(W[:, 7, :, :V]) - r(W[:, :7, :, :V]), 0) / 6)


def apply(W, P, sigma=None):
    """Returns a copy of W with the target day (index 7) cleaned."""
    W = W.copy()
    sigma = noise_size(W) if sigma is None else np.asarray(sigma, float)
    if (sigma < [0.15, 1.0, 2.0]).all():
        return W, sigma
    hm, d, last = _dev(W)
    x = np.concatenate([d.reshape(len(d), -1), last], 1) - P["wf_mean"]
    C = P["wf_cov"]
    R = np.diag(np.concatenate([np.tile(sigma ** 2, 24), np.zeros(V)]))
    est = (C @ np.linalg.solve(C + R, x.T)).T + P["wf_mean"]
    out = hm + est[:, :24 * V].reshape(-1, 24, V)
    out[..., 1:] = out[..., 1:].clip(0, 100)
    W[:, 7, :, :V] = np.where(np.isfinite(out), out, W[:, 7, :, :V])
    return W, sigma
