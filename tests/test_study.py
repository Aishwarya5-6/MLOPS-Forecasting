"""Promotion study: stats, policies and the replay loop, on synthetic data with known answers."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.study.cache import forecast_segment, make_schedule
from src.study.policies import DieboldMariano, Never, Threshold, daily_loss
from src.study.replay import initial_champion, replay_oracle, replay_policy
from src.study.stats import bootstrap_rmse, ci, dm_test

H = 24


# --------------------------------------------------------------------------- statistics
def test_dm_matches_hand_calculation():
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # mean 3, population variance 2 -> DM = 3 / sqrt(2/5); HLN factor sqrt((5+1-2)/5)
    expected = 3 / np.sqrt(2 / 5) * np.sqrt(4 / 5)
    stat, p = dm_test(d)
    assert stat == pytest.approx(expected)
    assert p == pytest.approx(2 * stats.t(df=4).sf(expected))
    assert dm_test(-d, alternative="less")[1] == pytest.approx(stats.t(df=4).cdf(-expected))


def test_dm_degenerate_inputs():
    assert dm_test([1.0])[1] == 1.0
    assert dm_test([2.0, 2.0, 2.0])[1] == 1.0  # zero variance
    assert dm_test([np.nan, 1.0, 2.0, 3.0])[0] == pytest.approx(dm_test([1.0, 2.0, 3.0])[0])


def test_bootstrap_ci_covers_true_rmse():
    rng = np.random.default_rng(0)
    e = rng.normal(0, 3.0, size=(52, 168))  # true RMSE 3
    sse, n = {"a": (e**2).sum(axis=1)}, {"a": np.full(52, 168.0)}
    lo, hi = ci(bootstrap_rmse(sse, n, 2000, 1)["a"])
    assert lo < 3.0 < hi and hi - lo < 0.2


# --------------------------------------------------------------------------- policies
def test_threshold_policy_matches_promote_rule():
    champ, chall = np.full((7, H), 100.0), np.full((7, H), 96.0)  # RMSE 10 vs 9.80 = 2.0%
    assert Threshold(0.02)(champ, chall)
    assert not Threshold(0.05)(champ, chall)
    assert Threshold(0.0)(champ, chall)
    assert not Never()(champ, chall)
    assert Threshold(0.02).name == "tau2" and Threshold(0.10).name == "tau10"


def test_dm_policy_needs_consistent_evidence():
    rng = np.random.default_rng(1)
    base = rng.uniform(50, 150, size=(30, H))
    assert DieboldMariano()(base, base * 0.8)  # 20% better every day -> significant
    noisy = base * rng.uniform(0.7, 1.3, size=(30, 1))  # same on average
    assert not DieboldMariano()(base, noisy)


def test_daily_loss_skips_missing_hours():
    e = np.array([[1.0, 3.0, np.nan], [np.nan, np.nan, np.nan]])
    out = daily_loss(e)
    assert out[0] == 2.0 and np.isnan(out[1])


# --------------------------------------------------------------------------- replay
def _setup(err_by_model: dict, n_days: int):
    origins = pd.date_range("2025-01-01", periods=n_days, freq="D")
    start = origins[30]
    decisions = [start + pd.Timedelta(days=7 * k) for k in range((n_days - 30) // 7)]
    return origins, err_by_model, decisions, start


def test_strictly_better_model_is_found_and_kept():
    rng = np.random.default_rng(2)
    n = 30 + 7 * 20
    err = {"good": rng.normal(0, 1, (n, H)) ** 2, "bad": rng.normal(0, 3, (n, H)) ** 2}
    origins, err, decisions, start = _setup(err, n)
    init = initial_champion(origins, err, start, 30)
    assert init == "good"
    for policy in (Threshold(0.0), Threshold(0.1), DieboldMariano()):
        r = replay_policy(policy, 7, origins, err, decisions, "bad")  # start from the wrong one
        assert r.champions[-1] == "good" and r.swaps == 1 and r.harmful == 0
    oracle = replay_oracle(origins, err, decisions)
    r = replay_policy(Threshold(0.02), 30, origins, err, decisions, init)
    assert r.swaps == 0 and r.rmse == pytest.approx(oracle.rmse)


def test_equal_models_zero_threshold_churns():
    """Five identical-quality models: any swap is luck, so tau0 swaps often, ~half harmful."""
    rng = np.random.default_rng(3)
    n = 30 + 7 * 52
    err = {f"m{i}": rng.normal(0, 1, (n, H)) ** 2 for i in range(5)}
    origins, err, decisions, _ = _setup(err, n)
    r0 = replay_policy(Threshold(0.0), 7, origins, err, decisions, "m0")
    r10 = replay_policy(Threshold(0.10), 7, origins, err, decisions, "m0")
    rdm = replay_policy(DieboldMariano(), 7, origins, err, decisions, "m0")
    assert r0.swaps > 30
    assert r10.swaps < r0.swaps / 2
    assert rdm.swaps < r0.swaps / 2
    assert 0.3 < r0.harmful / r0.swaps < 0.7


def test_skip_when_validation_data_missing():
    n = 30 + 7 * 4
    err = {"a": np.ones((n, H)), "b": np.full((n, H), 0.25)}
    err["a"][:, :] = np.nan
    err["b"][:, :] = np.nan
    origins, err, decisions, _ = _setup(err, n)
    r = replay_policy(Threshold(0.0), 7, origins, err, decisions, "a")
    assert r.skipped == len(decisions) and r.swaps == 0


# --------------------------------------------------------------------------- cache leakage
class Spy:
    name = "spy"

    def __init__(self):
        self.fit_end, self.seen = None, []

    def fit(self, train):
        self.fit_end = train.index[-1]
        return self

    def predict(self, history, horizon):
        self.seen.append(history.index[-1])
        return np.zeros(horizon)


def test_cache_never_sees_the_future():
    idx = pd.date_range("2025-01-01", periods=24 * 60, freq="h")
    y = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    refit = pd.Timestamp("2025-02-01")
    origins = list(pd.date_range(refit, periods=5, freq="D"))
    spy = Spy()
    rows = forecast_segment(spy, y, refit, origins, H)
    assert spy.fit_end < refit
    assert all(seen < o for seen, o in zip(spy.seen, origins, strict=True))
    assert rows[0][4] == y[refit]  # actual stored for step 1 is the origin hour


def test_schedule_layout():
    idx = pd.date_range("2024-01-01", "2025-06-30 23:00", freq="h")
    study = {"replay_days": 365, "max_window_days": 30, "refit_every_days": 30}
    s = make_schedule(idx, study)
    assert s.replay_end == pd.Timestamp("2025-06-30")
    assert (s.replay_end - s.replay_start).days == 364
    assert s.cache_start == s.replay_start - pd.Timedelta(days=30)
    assert s.refits[0] == s.cache_start and len(s.origins) == 395


# --------------------------------------------------------------------------- deviation D1
STUDY = {"replay_days": 365, "max_window_days": 30, "refit_every_days": 30}


def test_eligibility_rule():
    from src.study.cache import eligibility

    idx = pd.date_range("2016-01-01", "2020-06-30 23:00", freq="h")
    y = pd.Series(1.0, index=idx)
    assert eligibility(y, STUDY)["eligible"]
    short = y.loc["2018-06-01":]  # < 730 days before the cache period
    assert not eligibility(short, STUDY)["eligible"]
    gappy = y.copy()
    gappy.loc["2019-07-01":"2019-10-01"] = np.nan  # ~23% of the cache period missing
    info = eligibility(gappy, STUDY)
    assert not info["eligible"] and info["present_fraction"] < 0.8


def test_candidate_subsets_and_derived_ensemble(tmp_path, monkeypatch):
    from src.study import cache

    study = {
        "candidates": {n: {} for n in ["a", "b", "c"]},
        "dataset_candidates": {"small": ["a", "b"]},
        "derived": {"ens": ["a", "c"]},
    }
    assert cache.candidates_for("small", study) == ["a", "b"]
    assert cache.candidates_for("other", study) == ["a", "b", "c"]
    monkeypatch.setattr(cache, "cache_dir", lambda d: tmp_path)
    for i, n in enumerate(["a", "b", "c"]):
        pd.DataFrame({"refit": [0], "origin": [0], "step": [1], "forecast": [float(i)],
                      "actual": [0.0]}).to_parquet(tmp_path / f"{n}.parquet")  # fmt: skip
    full = cache.load_cache("other", {"study": study})
    assert set(full["model"]) == {"a", "b", "c", "ens"}
    assert full.loc[full.model == "ens", "forecast"].item() == 1.0  # mean of a=0 and c=2
    sub = cache.load_cache("other", {"study": study}, candidates=["a", "b"])
    assert set(sub["model"]) == {"a", "b"}  # ensemble dropped: member c missing


# --------------------------------------------------------------------------- deviation D3
def _synthetic_cache(n_days: int, sds: dict, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    origins = pd.date_range("2025-01-01", periods=n_days, freq="D")
    actual = rng.uniform(20, 80, size=(n_days, H))
    rows = []
    for m, sd in sds.items():
        fc = actual + rng.normal(0, sd, size=actual.shape)
        for i, o in enumerate(origins):
            for s in range(H):
                rows.append((o, o, s + 1, fc[i, s], actual[i, s], m))
    return pd.DataFrame(rows, columns=["refit", "origin", "step", "forecast", "actual", "model"])


def test_inverse_mse_combination_prefers_the_accurate_model():
    from src.study.exploratory import combination
    from src.study.replay import error_matrices

    n = 30 + 7 * 8
    cache = _synthetic_cache(n, {"good": 1.0, "bad": 5.0})
    origins, err = error_matrices(cache)
    decisions = [origins[30] + pd.Timedelta(days=7 * k) for k in range(8)]
    study = {"decide_every_days": 7, "init_window_days": 30, "min_valid_fraction": 0.5,
             "bootstrap_n": 200}  # fmt: skip
    res = combination(cache, origins, err, decisions, study, seed=0)["rmse"]
    # weights ~ 1/1 : 1/25, so the combination is close to the good model and far better than C-eq
    assert res["C-inv@V30"] < res["C-eq"]
    assert res["C-inv@V30"] < 1.3


def test_pool_size_covers_every_subset():
    from src.study.cache import Schedule
    from src.study.exploratory import pool_size
    from src.study.replay import error_matrices

    n = 30 + 7 * 6
    cache = _synthetic_cache(n, {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0})
    origins, err = error_matrices(cache)
    decisions = [origins[30] + pd.Timedelta(days=7 * k) for k in range(6)]
    sched = Schedule(origins[0], origins[30], origins[-1], [origins[0]], list(origins))
    study = {"decide_every_days": 7, "init_window_days": 30, "min_valid_fraction": 0.5,
             "dm_alpha": 0.05}  # fmt: skip
    rows = pool_size(origins, err, decisions, sched, study)
    n_subsets = {r["k"]: r["n_subsets"] for r in rows}
    assert n_subsets == {2: 6, 3: 4, 4: 1}  # C(4,2), C(4,3), C(4,4)


# --------------------------------------------------------------------------- deviation D4: SAT
def test_expected_max_normal_known_values():
    from src.study.policies import expected_max_normal

    assert expected_max_normal(1) == 0.0
    assert expected_max_normal(2) == pytest.approx(1 / np.sqrt(np.pi), abs=1e-4)  # 0.5642
    assert expected_max_normal(5) == pytest.approx(1.1630, abs=1e-3)


def test_sat_threshold_grows_with_pool_and_shrinks_with_window():
    from src.study.policies import SelectionAdjusted

    rng = np.random.default_rng(4)
    sat = SelectionAdjusted()

    def errs(days, k):
        return [rng.normal(0, 1, (days, H)) ** 2 for _ in range(k)]

    champ7, champ30 = errs(7, 1)[0], errs(30, 1)[0]
    t_small = sat.threshold(champ30, errs(30, 1))
    t_large = sat.threshold(champ30, errs(30, 5))
    assert t_large > t_small > 0
    assert sat.threshold(champ7, errs(7, 3)) > sat.threshold(champ30, errs(30, 3))


def test_sat_adopts_a_clearly_better_model_and_resists_noise():
    from src.study.policies import SelectionAdjusted

    rng = np.random.default_rng(5)
    n = 30 + 7 * 52
    noise = {f"m{i}": rng.normal(0, 1, (n, H)) ** 2 for i in range(5)}
    origins, err, decisions, _ = _setup(noise, n)
    r0 = replay_policy(Threshold(0.0), 30, origins, err, decisions, "m0")
    rs = replay_policy(SelectionAdjusted(), 30, origins, err, decisions, "m0")
    assert rs.swaps < r0.swaps
    better = {"bad": rng.normal(0, 3, (n, H)) ** 2, "good": rng.normal(0, 1, (n, H)) ** 2}
    origins, err, decisions, _ = _setup(better, n)
    r = replay_policy(SelectionAdjusted(), 30, origins, err, decisions, "bad")
    assert r.champions[-1] == "good" and r.harmful == 0
