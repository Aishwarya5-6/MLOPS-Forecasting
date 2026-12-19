"""Score H1-H3 mechanically, using the criteria written in docs/study-protocol.md.

    python -m src.study.hypotheses     # -> reports/study/hypotheses.json (+ printed table)

H1  tau0 has more harmful swaps than tau2 AND tau5 (per dataset x V cell), and tau2's deployed
    RMSE is not significantly worse than tau0's (DM two-sided p >= 0.05, or tau2 better).
H2  dm has a lower harmful-swap rate than tau2, and the bootstrap CI of (dm - tau2) deployed RMSE
    includes 0 or favours dm (lower bound <= 0).
H3  for tau in {0, 1, 2}%: harmful swaps do not increase from V=7 -> 14 -> 30.

Held-out years only (protocol D4):
H4  SAT makes fewer harmful swaps than tau0 (per replay x V cell).
H5  SAT's deployed RMSE is not significantly worse than tau2 (paired CI lower bound <= 0).
H6  from k=2 to k=5 candidates, SAT's harmful swaps grow no more than tau2's (V in {7, 30}).
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import ROOT, load_params

CONTROLS = {"station_nolstm"}


def is_heldout(name: str) -> bool:
    return name.startswith("ho_")


def _growth(e1_rows: list[dict], policy: str, window: int) -> float:
    """Mean harmful swaps at the largest pool size minus at k = 2 (E1 subset replay)."""
    rows = {
        x["k"]: x["harmful"] for x in e1_rows if x["policy"] == policy and x["window"] == window
    }
    return rows[max(rows)] - rows[2]


def heldout_hypotheses(results: dict, windows: list[int], explo: dict | None) -> dict:
    out = {}
    for name, res in results.items():
        df = _cells(res)
        h4 = {v: bool(df.loc[("sat", v), "harmful"] < df.loc[("tau0", v), "harmful"])
              for v in windows}  # fmt: skip
        h5 = {v: bool(df.loc[("sat", v), "diff_vs_tau2_ci"][0] <= 0) for v in windows}
        h6 = {}
        if explo and name in explo:
            e1 = explo[name]["E1"]
            for v in (7, 30):
                h6[v] = bool(_growth(e1, "sat", v) <= _growth(e1, "tau2", v))
        out[name] = {"H4": h4, "H5": h5, "H6": h6}
    summary = {}
    for h in ("H4", "H5", "H6"):
        vals = [x for d in out.values() for x in d[h].values()]
        summary[h] = {"holds": sum(vals), "cells": len(vals),
                      "supported": sum(vals) > len(vals) / 2}  # fmt: skip
    return {"per_replay": out, "summary": summary}


def _cells(res: dict) -> pd.DataFrame:
    return pd.DataFrame(res["results"]).set_index(["policy", "window"])


def h1(df: pd.DataFrame, v: int) -> bool:
    harm = lambda p: df.loc[(p, v), "harmful"]  # noqa: E731
    more_harm = harm("tau0") > harm("tau2") and harm("tau0") > harm("tau5")
    t2 = df.loc[("tau2", v)]
    not_worse = t2["diff_vs_tau0"] <= 0 or (t2["dm_p_vs_tau0"] or 1.0) >= 0.05
    return bool(more_harm and not_worse)


def h2(df: pd.DataFrame, v: int) -> bool | None:
    dm, t2 = df.loc[("dm", v)], df.loc[("tau2", v)]
    if dm["harmful_rate"] is None or t2["harmful_rate"] is None:
        return None  # undefined: a policy made no swaps
    return bool(dm["harmful_rate"] < t2["harmful_rate"] and dm["diff_vs_tau2_ci"][0] <= 0)


def h3(df: pd.DataFrame, tau: str, windows: list[int]) -> bool:
    h = [df.loc[(tau, v), "harmful"] for v in sorted(windows)]
    return all(a >= b for a, b in zip(h, h[1:], strict=False))


def evaluate(results: dict[str, dict], windows: list[int]) -> dict:
    out = {}
    for name, res in results.items():
        df = _cells(res)
        out[name] = {
            "H1": {v: h1(df, v) for v in windows},
            "H2": {v: h2(df, v) for v in windows},
            "H3": {t: h3(df, t, windows) for t in ("tau0", "tau1", "tau2")},
        }
    # Controls (e.g. station_nolstm re-uses the station cache) are reported but not counted.
    counted = {k: d for k, d in out.items() if k not in CONTROLS}
    total = lambda h: [x for d in counted.values() for x in d[h].values()]  # noqa: E731
    summary = {}
    for h in ("H1", "H2", "H3"):
        vals = total(h)
        summary[h] = {"holds": sum(x is True for x in vals), "fails": sum(x is False for x in vals),
                      "undefined": sum(x is None for x in vals), "cells": len(vals)}  # fmt: skip
    every = lambda h: [x for d in out.values() for x in d[h].values()]  # noqa: E731
    summary_all = {h: {"holds": sum(x is True for x in every(h)), "cells": len(every(h))}
                   for h in ("H1", "H2", "H3")}  # fmt: skip
    return {"per_dataset": out, "summary": summary, "summary_with_controls": summary_all,
            "controls": sorted(CONTROLS)}  # fmt: skip


def main() -> None:
    study = load_params()["study"]
    results = {}
    for name in study["replays"]:
        f = ROOT / "reports/study" / name / "results.json"
        if f.exists():
            results[name] = json.loads(f.read_text())
    dev = {k: v for k, v in results.items() if not is_heldout(k)}
    held = {k: v for k, v in results.items() if is_heldout(k)}
    ev = evaluate(dev, study["windows"])
    explo_file = ROOT / "reports/study/exploratory.json"
    explo = json.loads(explo_file.read_text()) if explo_file.exists() else None
    if held:
        ev["heldout"] = heldout_hypotheses(held, study["windows"], explo)
        print("held-out:", ev["heldout"]["summary"])
    (ROOT / "reports/study/hypotheses.json").write_text(json.dumps(ev, indent=1))
    for name, d in ev["per_dataset"].items():
        print(f"{name:18s}", {h: d[h] for h in d})
    print(ev["summary"])


if __name__ == "__main__":
    main()
