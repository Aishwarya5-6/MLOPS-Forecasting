"""Exploratory analyses E1 and E2 (protocol deviation D3, specified before running).

    python -m src.study.exploratory      # -> reports/study/exploratory.json

E1  candidate-pool size: replay every subset of k candidates (k = 2..K) and average the swaps and
    harmful swaps per k. Tests the selection-bias explanation of harmful swaps.
E2  combining instead of selecting: equal-weight mean of all candidates (C-eq) and weekly
    inverse-MSE weights from the last V days (C-inv), compared with selection policies.
Both reuse the forecast caches and the replay code; no model is retrained.
"""

from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd

from src.config import ROOT, load_params
from src.study.hypotheses import CONTROLS
from src.study.policies import DieboldMariano, SelectionAdjusted, Threshold, daily_loss
from src.study.replay import error_matrices, initial_champion, replay_policy
from src.study.stats import bootstrap_rmse, ci, dm_test

DAY = pd.Timedelta(days=1)
E1_WINDOWS = (7, 30)
E2_WINDOWS = (7, 14, 30)


def _setup(replay: str, params: dict):
    from src.study.cache import load_cache, load_series, make_schedule

    study = params["study"]
    spec = study["replays"][replay]
    y = load_series(spec["cache"], params)
    sched = make_schedule(y.index, study, params["forecast"]["horizon"])
    cache = load_cache(spec["cache"], params, spec.get("candidates"))
    origins, err = error_matrices(cache)
    decisions = [sched.replay_start + k * study["decide_every_days"] * DAY
                 for k in range(study["n_decisions"])]  # fmt: skip
    return cache, origins, err, decisions, sched


def pool_size(origins, err, decisions, sched, study) -> list[dict]:
    """E1: mean swaps / harmful swaps over all candidate subsets of each size."""
    policies = [Threshold(0.0), Threshold(0.02), Threshold(0.05),
                DieboldMariano(study["dm_alpha"]), SelectionAdjusted()]  # fmt: skip
    names = list(err)
    rows = []
    for k in range(2, len(names) + 1):
        for v in E1_WINDOWS:
            acc = {p.name: {"swaps": [], "harmful": []} for p in policies}
            for subset in combinations(names, k):
                sub = {m: err[m] for m in subset}
                init = initial_champion(origins, sub, sched.replay_start, study["init_window_days"])
                for p in policies:
                    r = replay_policy(
                        p,
                        v,
                        origins,
                        sub,
                        decisions,
                        init,
                        study["min_valid_fraction"],
                        study["decide_every_days"],
                    )
                    acc[p.name]["swaps"].append(r.swaps)
                    acc[p.name]["harmful"].append(r.harmful)
            for pname, a in acc.items():
                rows.append({"k": k, "window": v, "policy": pname,
                             "n_subsets": len(a["swaps"]),
                             "swaps": float(np.mean(a["swaps"])),
                             "harmful": float(np.mean(a["harmful"]))})  # fmt: skip
    return rows


def _forecast_matrices(cache: pd.DataFrame, origins):
    fc, actual = {}, None
    for name, g in cache.groupby("model", sort=False):
        fc[name] = g.pivot(index="origin", columns="step", values="forecast").reindex(origins)
        if actual is None:
            actual = g.pivot(index="origin", columns="step", values="actual").reindex(origins)
    return {m: f.to_numpy(float) for m, f in fc.items()}, actual.to_numpy(float)


def _weekly(err_served: np.ndarray, origins, decisions, week_days: int):
    """Per-week SSE / count and daily losses of a served forecast error matrix."""
    sse, n, daily = [], [], []
    for t in decisions:
        dep = (origins >= t) & (origins < t + week_days * DAY)
        e = err_served[dep]
        sse.append(float(np.nansum(e)))
        n.append(int((~np.isnan(e)).sum()))
        daily.extend(daily_loss(e).tolist())
    return np.array(sse), np.array(n, float), np.array(daily)


def combination(cache, origins, err, decisions, study, seed: int) -> dict:
    """E2: combining all candidates, compared with selection policies."""
    fc, actual = _forecast_matrices(cache, origins)
    names = list(fc)
    week = study["decide_every_days"]
    served: dict[str, np.ndarray] = {}

    eq = np.mean([fc[m] for m in names], axis=0)
    served["C-eq"] = (eq - actual) ** 2
    for v in E2_WINDOWS:
        comb = np.full_like(actual, np.nan)
        for t in decisions:
            val = (origins >= t - v * DAY) & (origins < t)
            dep = (origins >= t) & (origins < t + week * DAY)
            w = np.array([1.0 / np.nanmean(err[m][val]) for m in names])
            w = w / w.sum()
            comb[dep] = np.tensordot(w, np.array([fc[m][dep] for m in names]), axes=1)
        served[f"C-inv@V{v}"] = (comb - actual) ** 2

    init = initial_champion(origins, err, decisions[0], study["init_window_days"])
    refs = {}
    for v in E2_WINDOWS:
        r = replay_policy(Threshold(0.0), v, origins, err, decisions, init,
                          study["min_valid_fraction"], week)  # fmt: skip
        refs[f"tau0@V{v}"] = r
    r5 = replay_policy(Threshold(0.05), 30, origins, err, decisions, init,
                       study["min_valid_fraction"], week)  # fmt: skip
    refs["tau5@V30"] = r5

    sse, cnt, daily = {}, {}, {}
    for k, e in served.items():
        sse[k], cnt[k], daily[k] = _weekly(e, origins, decisions, week)
    for k, r in refs.items():
        sse[k], cnt[k], daily[k] = (np.array(r.week_sse), np.array(r.week_n, float),
                                    np.array(r.daily))  # fmt: skip
    boot = bootstrap_rmse(sse, cnt, study["bootstrap_n"], seed)
    rmse = {k: float(np.sqrt(sse[k].sum() / cnt[k].sum())) for k in sse}

    rows = []
    for k in served:
        v = int(k.split("@V")[1]) if "@V" in k else 30
        for ref in (f"tau0@V{v}", "tau5@V30"):
            lo, hi = ci(boot[k] - boot[ref])
            rows.append({"policy": k, "vs": ref, "rmse": rmse[k], "ref_rmse": rmse[ref],
                         "rel_pct": 100 * (rmse[k] / rmse[ref] - 1),
                         "rel_ci_pct": [100 * lo / rmse[ref], 100 * hi / rmse[ref]],
                         "dm_p": dm_test(daily[k] - daily[ref])[1]})  # fmt: skip
    return {"rmse": rmse, "comparisons": rows}


KAPPAS = (0.0, 0.1, 0.25, 0.5, 1.0)


def swap_costs(res: dict) -> list[dict]:
    """E3: cost-adjusted RMSE = sqrt(RMSE^2 + kappa * swaps * RMSE_never^2 / n_weeks), V = 30.

    Derived from SSE + kappa * swaps * (mean weekly SSE of never-switch); the scored hours N are
    the same for every policy of a replay, so N cancels.
    """
    rows = [r for r in res["results"] if r["window"] == 30]
    never = next(r for r in rows if r["policy"] == "never")["deployed_rmse"]
    n_weeks = res["n_decisions"]
    out = []
    for kappa in KAPPAS:
        adj = {r["policy"]: float(np.sqrt(r["deployed_rmse"] ** 2
                                          + kappa * r["swaps"] * never**2 / n_weeks))
               for r in rows}  # fmt: skip
        out.append({"kappa": kappa, "best": min(adj, key=adj.get), "adjusted": adj})
    return out


def equivalence(results: dict) -> dict:
    """E4: largest |bound| of the paired CI of (policy - tau0) relative RMSE, V = 30."""
    out = {}
    for pol in ("tau2", "tau5", "sat"):
        bounds = []
        for res in results.values():
            r = next(x for x in res["results"] if x["policy"] == pol and x["window"] == 30)
            base = r["deployed_rmse"] - r["diff_vs_tau0"]
            bounds += [abs(100 * b / base) for b in r["diff_vs_tau0_ci"]]
        out[pol] = max(bounds)
    return out


def main() -> None:
    params = load_params()
    study = params["study"]
    out = {}
    for name in study["replays"]:
        if name in CONTROLS:
            continue
        cache, origins, err, decisions, sched = _setup(name, params)
        out[name] = {
            "E1": pool_size(origins, err, decisions, sched, study),
            "E2": combination(cache, origins, err, decisions, study, params["seed"]),
        }
        e2 = out[name]["E2"]["rmse"]
        print(f"{name}: E1 {len(out[name]['E1'])} rows; E2 C-eq {e2['C-eq']:.3f} "
              f"C-inv@V30 {e2['C-inv@V30']:.3f} tau0@V30 {e2['tau0@V30']:.3f} "
              f"tau5@V30 {e2['tau5@V30']:.3f}")  # fmt: skip
    from src.study.hypotheses import is_heldout

    results = {n: json.loads((ROOT / "reports/study" / n / "results.json").read_text())
               for n in out}  # fmt: skip
    for name in out:
        out[name]["E3"] = swap_costs(results[name])
    dev = {k: v for k, v in results.items() if not is_heldout(k)}
    held = {k: v for k, v in results.items() if is_heldout(k)}
    summary = {"E4_dev": equivalence(dev)}
    if held:
        summary["E4_heldout"] = equivalence(held)
    (ROOT / "reports/study/exploratory.json").write_text(
        json.dumps({**out, "_summary": summary}, indent=1)
    )


if __name__ == "__main__":
    main()
