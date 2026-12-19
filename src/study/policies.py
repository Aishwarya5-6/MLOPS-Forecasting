"""Promotion policies compared in the study (docs/study-protocol.md).

A policy sees the validation-window squared errors of the champion and the challenger
(arrays shaped (n_origins, horizon), NaN where the actual value is missing) and returns
True to promote the challenger.
"""

from __future__ import annotations

import numpy as np

from src.promote import decide
from src.study.stats import dm_test


def pooled_rmse(sq_err: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean(sq_err)))


def daily_loss(sq_err: np.ndarray) -> np.ndarray:
    """Mean squared error per origin (one value per day); NaN if the day has no actuals."""
    with np.errstate(invalid="ignore"):
        valid = (~np.isnan(sq_err)).sum(axis=1)
        return np.where(valid > 0, np.nansum(sq_err, axis=1) / np.maximum(valid, 1), np.nan)


class Threshold:
    """Promote if the challenger's RMSE is at least `tau` (relative) lower. Same as promote.py."""

    def __init__(self, tau: float):
        self.tau = tau
        self.name = f"tau{round(tau * 100):g}"

    def __call__(self, champ_err: np.ndarray, chall_err: np.ndarray) -> bool:
        return decide(pooled_rmse(chall_err), pooled_rmse(champ_err), self.tau).promote


class DieboldMariano:
    """Promote if a one-sided DM test on daily losses says the challenger is better (p < alpha)."""

    name = "dm"

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def __call__(self, champ_err: np.ndarray, chall_err: np.ndarray) -> bool:
        d = daily_loss(chall_err) - daily_loss(champ_err)
        _, p = dm_test(d, h=1, alternative="less")
        return p < self.alpha


def expected_max_normal(m: int) -> float:
    """E[max of m iid standard normals] (0 for m = 1), by numerical integration."""
    if m <= 1:
        return 0.0
    from scipy import integrate, stats

    f = lambda x: x * m * stats.norm.pdf(x) * stats.norm.cdf(x) ** (m - 1)  # noqa: E731
    return float(integrate.quad(f, -12, 12)[0])


class SelectionAdjusted:
    """SAT (protocol D4): promote if the relative RMSE gain >= (e_m + 1) * sigma_rel.

    e_m * sigma_rel is the expected optimistic bias of the best of m equally good challengers;
    +1 * sigma_rel is a one-standard-error margin. No tunable parameter.
    """

    name = "sat"
    needs_pool = True

    def threshold(self, champ_err: np.ndarray, pool_errs: list[np.ndarray]) -> float:
        lc = daily_loss(champ_err)
        sds = []
        for e in pool_errs:
            d = daily_loss(e) - lc
            d = d[~np.isnan(d)]
            if len(d) >= 2:
                sds.append(np.std(d, ddof=1))
        n = int((~np.isnan(lc)).sum())
        if not sds or n < 2 or np.nanmean(lc) <= 0:
            return float("inf")  # not enough information: keep the champion
        sigma_rel = float(np.mean(sds)) / (2 * float(np.nanmean(lc)) * np.sqrt(n))
        return (expected_max_normal(len(pool_errs)) + 1.0) * sigma_rel

    def __call__(self, champ_err, chall_err, pool_errs=None) -> bool:
        tau = self.threshold(champ_err, pool_errs if pool_errs is not None else [chall_err])
        return decide(pooled_rmse(chall_err), pooled_rmse(champ_err), tau).promote


class Never:
    name = "never"

    def __call__(self, champ_err: np.ndarray, chall_err: np.ndarray) -> bool:
        return False


def policies_from_params(study: dict) -> list:
    thresholds = [Threshold(t) for t in study["thresholds"]]
    return [*thresholds, DieboldMariano(study["dm_alpha"]), SelectionAdjusted(), Never()]
