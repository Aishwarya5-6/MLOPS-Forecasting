# Study protocol: how strict should automated model promotion be?

**Status:** fixed before any replay result was computed. Any later change goes in [Deviations](#deviations), with its date and reason. The git commit that adds this file is cited in the paper.
**Written:** 27 Nov 2026

## Research question

In automated champion/challenger promotion for time-series forecasting, how do the **promotion rule** and the **validation-window length** affect:
- (a) **harmful model swaps**, and
- (b) the **accuracy of the model actually deployed**?

## Data

| Name | Source | Preparation |
| --- | --- | --- |
| `cams` | Open-Meteo / CAMS hourly PM2.5, Hyderabad city centre, Aug 2022 – Nov 2026 (`data/processed/pm25_hourly.parquet`, the current DVC version) | Existing `prepare` stage |
| `station` | CPCB measurements: Kaggle "Air Quality Data in India (2015–2020)", `city_hour.csv`, rows with `City == "Hyderabad"`, column `PM2.5` (the city-level hourly value; timestamps are already IST) | The same `clean()` as `cams`: valid range (0, 999], hourly means, interpolate gaps ≤ 6 h, longer gaps stay missing |

The city-level series is used instead of a single station so that no station is cherry-picked.

## Replay design

All times are local (IST). Forecasts are 24 hours ahead, made once a day at midnight.

- **Replay window:** the last 365 days of each dataset. `replay_end` is the last midnight that still has all 24 following hours in the data, and `replay_start = replay_end − 364 days`.
- **Forecast cache:** for every midnight origin in `[replay_start − 30 d, replay_end]`, every candidate's 24-hour forecast is computed and stored with the actual values.
- **Refits:** every 30 days, starting at `replay_start − 30 d`.
  - At each refit, every candidate is fit on all data strictly before the refit time. Models that use only a recent window (SARIMA 42 days, LSTM 730 days) take it from that data.
  - Forecasts from a refit cover the origins until the next refit.
  - At every origin, a model sees only the history strictly before that origin.
- **Decision points:** `replay_start + 7k` days, for k = 0…51 (52 decisions).
- **Deployment weeks:** each decision is followed by a 7-day deployment week, with the 7 origins after the decision point. The champion's forecasts in that week are what was "served".

### Candidates (6)

| Key | Model | Config |
| --- | --- | --- |
| `snaive` | Seasonal naive, 24 h | `configs/seasonal_naive.yaml` |
| `sarima` | SARIMA(1,0,1)(1,0,1)₂₄, log, 42-day fit | `configs/sarima.yaml` |
| `xgb` | XGBoost d6 lr 0.05 n400, log target | `configs/xgb.yaml` + `log_target: true` |
| `xgb_tuned` | XGBoost, Optuna trial 17 | `configs/xgb_tuned.yaml` |
| `lstm` | LSTM, 2 layers, 7-day window | `configs/lstm.yaml` + `num_layers: 2` |
| `ensemble` | Equal-weight mean of `xgb_tuned` and `sarima` | computed from the cached member forecasts (identical to `EnsembleModel`) |

Hyperparameters are the ones chosen in Phases 3–4 on `cams` CV folds. They are **not re-tuned** for `station`.

### Each decision point *t*

1. **Validation window:** the last *V* origins before *t*.
2. **Score:** compute every candidate's RMSE over its forecasts in the window, pooling all hours and skipping missing actual values.
3. **Challenger:** the best non-champion candidate by validation RMSE.
4. **Policy:** decide whether the challenger replaces the champion.
5. **Skip rule:** if fewer than 50% of the window's actual hours are present, no decision is made and the champion is kept. This is reported as a skipped decision.

**Initial champion,** the same for every policy and every *V*: the candidate with the lowest RMSE on the 30 origins before `replay_start`.

### Policies

| Policy | Rule |
| --- | --- |
| `tau0`, `tau1`, `tau2`, `tau5`, `tau10` | Promote if (champion RMSE − challenger RMSE) / champion RMSE ≥ τ, for τ = 0, 1, 2, 5, 10%. This is `src/promote.py::decide()`. |
| `dm` | One-sided Diebold–Mariano test with the Harvey–Leybourne–Newbold correction. Promote if p < 0.05 that the challenger's loss is lower. The input is the **daily** loss differential (mean squared error per origin across its 24 hours), so the test has *V* observations. Daily forecasts don't overlap in time. |
| `never` | Keep the initial champion all year. |
| `oracle` | For each deployment week, serve the candidate with the lowest RMSE on that week. This uses hindsight and is a reference bound, not a policy. |

**Validation windows:** *V* ∈ {7, 14, 30} days.
**Primary configuration:** `tau2`, *V* = 30, the rule `promote.py` uses today.

## Metrics

For each dataset, policy and *V*:

- **Deployed RMSE:** RMSE over all served forecasts in the 52 deployment weeks, all hours pooled.
- **Swaps:** the number of decisions that changed the champion.
- **Harmful swap:** a swap at *t* after which, over the deployment week that follows, the new champion's RMSE is **higher** than the old champion's would have been.
  - **Harmful-swap rate** = harmful / swaps (undefined when there are 0 swaps).
- **Excess over the oracle:** deployed RMSE / oracle RMSE − 1.
- **Uncertainty:** a week-block bootstrap resamples the 52 deployment weeks with replacement (2,000 resamples, seed 42). It gives 95% percentile CIs for:
  - deployed RMSE
  - the difference in deployed RMSE against `tau0`
  - the difference in deployed RMSE against `never`
- **Significance:** a two-sided Diebold–Mariano test (HLN correction) on daily deployed losses, each policy vs `tau0` and vs `never`.

## Hypotheses

| | Hypothesis | Supported if |
| --- | --- | --- |
| **H1** | A zero threshold swaps too eagerly | `tau0` has more harmful swaps than `tau2` and `tau5` for most (dataset, *V*) cells, **and** `tau2`'s deployed RMSE is not significantly worse than `tau0`'s (DM two-sided p ≥ 0.05, or `tau2` is better) |
| **H2** | A significance test beats fixed thresholds | `dm` has a lower harmful-swap rate than `tau2`, **and** its deployed-RMSE difference vs `tau2` has a bootstrap CI that includes 0 or favours `dm` |
| **H3** | Longer validation windows help | for τ ∈ {0, 1, 2}%, harmful swaps don't increase from *V* = 7 → 14 → 30 |

With 52 decisions per cell, the swap counts are small. The harmful-swap results are reported descriptively, with counts, and the formal tests are on deployed accuracy. Every cell is reported, including any that contradict the hypotheses.

## Known features of the data (stated in advance)

- **`station`:** the last 12 months fall in mid-2019 – mid-2020 and include the COVID-19 lockdown (from 25 Mar 2020). That's a sharp regime shift. It is **kept**, not excluded, and reported as a stress test.
- **`cams`:** these are model estimates, not measurements. The series is smooth and has no gaps.
- **Overlap with Phase 5:** the `cams` replay window overlaps the Phase 5 holdout. The study doesn't use Phase 5's decisions; it recomputes everything from the cache.

## Deviations

### D1 (27 Nov 2026): more cities

Recorded **before any replay result was computed for any dataset**, and before any coverage statistic was looked at for the cities below.

- **Why:** "one city" is the main threat to generality. `city_hour.csv` already contains other cities.
- **New datasets:** `station_delhi`, `station_bengaluru`, `station_chennai`, `station_kolkata`, `station_mumbai`.
  - Each is the city-level hourly PM2.5 from `city_hour.csv` (`City` = Delhi, Bengaluru, Chennai, Kolkata, Mumbai).
  - Each is cleaned with the same `clean()` and parameters as `station`.
  - The replay design is identical: last 365 days, 30-day refits, 52 weekly decisions.
- **Candidates for these five:** `snaive`, `sarima`, `xgb`, `xgb_tuned` and the derived `ensemble`, i.e. **no LSTM**. This limits compute and heat on the laptop used. Hyperparameters are not re-tuned.
- **Like-for-like control:** Hyderabad `station` is also replayed with the same five candidates, as `station_nolstm`, from its existing cache. The full six-candidate `station` result is still reported.
- **Eligibility rule** (applied mechanically; failing cities are excluded and listed in the paper):
  1. At least 80% of hours are present (not `is_missing`) in the cache period, i.e. the replay year + 30 days.
  2. At least 730 days of data exist before the cache period starts.
- **Analysis:**
  - The policies, metrics and hypotheses are unchanged.
  - Across datasets, each hypothesis is summarised as the number of datasets where it holds, using the per-dataset criteria above, plus a per-dataset table.
  - The primary results remain `cams` and `station` (Hyderabad).
- **LSTM threads:** the Hyderabad `station` LSTM runs with 4 CPU threads (heat). Thread count can change floating-point summation order, so results are reproducible for the same thread setting.

### D2 (27 Nov 2026): analysis details, recorded **after** the first replay results

None of these changes a policy, metric, hypothesis criterion, dataset or candidate.

1. **H2 interval.** H2's criterion needs a bootstrap CI for (DM − τ=2%) deployed RMSE. The first version of `replay.py` saved CIs only against `tau0` and `never`. I added `diff_vs_tau2_ci`, computed with the same paired week-block bootstrap and seed, and reran the replays. All other numbers were unchanged.
2. **Control not counted.** `station_nolstm` re-uses the Hyderabad CPCB cache. D1 defined it as a like-for-like control, so it is reported but **not counted** in the H1–H3 totals; counting it would double-count Hyderabad. With it included, the counts would be H1 16/18, H2 6/18, H3 14/18. The conclusions are the same either way.
3. **Figures.** An absolute deployed-RMSE figure was dropped, because its unpaired week-level intervals hid the paired differences. The paper shows paired differences against τ=0 instead. The harmful-swap panel shows counts rather than rates, because a rate is undefined when a policy makes no swaps.
4. **Exploratory analyses**, labelled as such in the paper:
   - the best single candidate kept all year, compared against every policy
   - the gap between the oracle and the best policy

### D3 (19 Dec 2026): exploratory analyses, specified **before** running them

These analyses respond to expected reviewer questions. They are **exploratory**: H1–H3 and their scoring are unchanged, and the paper labels these results as exploratory. They reuse the existing forecast caches, so no model is retrained. Datasets, replay design (52 weekly decisions, 7-day deployment weeks), metrics and bootstrap are as in the main study. The five counted datasets are used; the no-LSTM control is excluded.

**E1: candidate-pool size.** Purpose: test the selection-bias explanation directly.
- For each dataset with K candidates (the derived ensemble counts as one candidate), and for each pool size k = 2 … K, the replay runs on **every** subset of k candidates.
- Each subset uses the same initial-champion rule, restricted to that subset.
- Policies: τ = 0, τ = 2%, τ = 5% and DM. Windows: V = 7 and V = 30 days.
- Reported per (dataset, policy, V, k): mean swaps and mean harmful swaps across subsets.
- **Expectation stated in advance:** at τ = 0, harmful swaps increase with k. Thresholds and the DM rule reduce the increase. A flat or decreasing pattern would count against the selection-bias explanation, and will be reported as such.

**E2: combining instead of selecting.** Purpose: answer "why select at all?".
- **C-eq:** the equal-weight mean of all candidates' forecasts, served all year with no decisions.
- **C-inv(V):** each week, every candidate gets a weight proportional to 1 / (its MSE over the last V days, as in the policies). The weighted mean forecast is served for the next 7 days. V ∈ {7, 14, 30}.
- Reported against τ = 0 at the same V and against τ = 5%, V = 30:
  - deployed RMSE
  - the paired week-block bootstrap CI of the RMSE difference
  - a two-sided DM test on daily losses
- No hypothesis is attached.

**Reporting.**
- E1 and E2 go in a clearly labelled exploratory subsection.
- Every number is generated by `src/study/exploratory.py` into `reports/study/exploratory.json` and `paper/numbers.tex`.
- The many tests in the main study and in E2 are not corrected for multiple comparisons. The paper states this, and rests its formal claims only on the pre-registered H1–H3.

### D4 (19 Dec 2026): a pool-size-aware threshold, tested on untouched years; stability analyses

Specified **before** the rule was implemented or run on any data. The rule was motivated by the E1 results on the original five datasets, so those datasets are **development** data. The pre-registered test (H4–H6) uses only the **held-out years** defined below, which no replay has used.

**The rule: SAT (selection-adjusted threshold, one-standard-error form).** At a decision with validation window V, champion c and m = K − 1 challengers (K = number of candidates):
- daily losses L_i(d): the mean squared error of candidate i on day d (as in the DM policy)
- for each challenger j: D_j(d) = L_j(d) − L_c(d), and s_j = the sample SD of D_j over the window (days with no actuals dropped)
- σ_rel = mean_j(s_j) / (2 · mean_d L_c(d) · √n), where n = number of days. This is the approximate standard error of a relative RMSE difference (delta method: RMSE = √MSE).
- e_m = the expected maximum of m independent standard normals (e_1 = 0)
- **τ_SAT = (e_m + 1) · σ_rel.** Promote if the challenger's relative RMSE improvement (as in `promote.decide`) is ≥ τ_SAT.

The term e_m · σ_rel is the expected optimistic bias of the best of m equally good challengers; the extra +1 · σ_rel is a one-standard-error margin (Breiman et al. 1984; Hastie et al. 2009). The rule has **no tunable parameter**: it grows with the pool size and shrinks with longer or less noisy windows.

**Held-out test data.** The four eligible CPCB cities (Hyderabad, Delhi, Bengaluru, Chennai), replayed on the two years **before** the original replay period:
- `ho_<city>_2019`: last origin 2019-06-01, replay 2018-06-03 → 2019-06-01
- `ho_<city>_2018`: last origin 2018-06-01, replay 2017-06-02 → 2018-06-01

Neither period overlaps a previously used cache period (which started 2019-06-02). The same design applies (365-day replay, 30-day refits, 52 decisions) with the five candidates without the LSTM, and the same eligibility rule (≥ 80% of hours present in the cache period, ≥ 730 days of earlier history). Any city-year that fails is excluded and reported. Models are trained only on data before each refit, as before.

**Hypotheses (scored on held-out replays only; cells = replay × V ∈ {7, 14, 30}):**
- **H4:** SAT makes fewer harmful swaps than τ = 0 in more than half of the cells.
- **H5:** SAT's deployed RMSE is not significantly worse than τ = 2% (the paired bootstrap CI of SAT − τ2 has lower bound ≤ 0) in more than half of the cells.
- **H6:** SAT adapts to pool size. In the E1-style subset replay (all subsets of k = 2 … 5 candidates, V ∈ {7, 30}), the increase in mean harmful swaps from k = 2 to k = 5 is no larger under SAT than under τ = 2% in more than half of the (replay, V) cells.

**SAT on development data.** SAT is also run on the five original datasets and reported, labelled as development results. H1–H3 and their scoring are unchanged.

**E3: swap costs (exploratory).**
- A swap is charged κ times the mean weekly SSE of the never-switch policy on that dataset, for κ ∈ {0, 0.1, 0.25, 0.5, 1}.
- Cost-adjusted RMSE = √((SSE + κ · swaps · W̄) / N), where W̄ is that mean weekly SSE.
- Reported: the best policy at each κ (V = 30), on all datasets.

**E4: equivalence-style accuracy statements (descriptive).** For τ = 2% and SAT against τ = 0 (V = 30), report the largest absolute bound of the paired 95% bootstrap CI across datasets, i.e. "within ±x%".
