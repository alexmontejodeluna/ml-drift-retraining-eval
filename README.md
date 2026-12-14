# When should you retrain a production ML model?

[![tests](https://github.com/alexmontejodeluna/ml-drift-retraining-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/ml-drift-retraining-eval/actions/workflows/tests.yml)

A machine learning model in production rarely fails with an exception. It keeps returning valid probabilities while customer behaviour, macroeconomic conditions, or upstream joins silently drift underneath it. Teams usually respond in one of two ways: leave the model frozen until someone notices, or attach a univariate Population Stability Index (PSI ≥ 0.20) alarm and retrain whenever a column moves.

This repository tests both habits—and a holdout promotion gate—on **41,188 real, chronologically ordered bank marketing contacts** (May 2008 – November 2010, spanning the 2008–2010 European interest-rate shift), running 100% locally on CPU with no external services. It also tests what column-by-column drift dashboards miss when **relationships between variables** break while every individual column keeps its exact histogram.

- **Leak-free production baseline**: drops `duration` (only known after a call finishes) and trains a `HistGradientBoostingClassifier` on May–July 2008 (`18,822` contacts, `4.4%` conversion).
- **15 live chronological batches** (`Aug 2008 – Nov 2010`, `22,366` contacts, `17.0%` conversion): evaluates static, blind periodic, univariate PSI, delayed calibration/Brier, and cross-variable drift policies under realistic **1-batch label delay** and explicit unit economics (`€40` deposit margin, `€8` call cost → call if `p ≥ 0.20`; `€500` per promoted deploy, `€100` per rejected gate check).
- **Cross-variable drift checks & reusable CLI**: measures pairwise Spearman correlation deltas, categorical Cramér's V deltas, and 3-fold domain-classifier AUC alongside per-column PSI, and ships `driftmon check` for any two CSV files.

![Retraining policies, May 2009 gate save, and cross-variable drift check](assets/drift_retraining_overview.png)

## Results

All figures below come from [`results/metrics.json`](results/metrics.json); batch-by-batch decisions are in [`results/per_batch_trace.csv`](results/per_batch_trace.csv).

### 1. Retraining policy comparison (22,366 live contacts, 1-batch label delay)

| Policy | Triggers | Deploys | PR-AUC | Brier | ECE | Calls | Gross value | Net value (€500/deploy) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static (never retrain) | 0 | 0 | 0.177 | 0.1528 | 0.1066 | 26 | −€8 | −€8 |
| Fixed monthly (ungated) | 14 | 14 | 0.348 | 0.1382 | 0.0784 | 9,091 | €19,032 | €12,032 |
| Univariate PSI ≥ 0.20 (ungated) | 14 | 14 | 0.348 | 0.1382 | 0.0784 | 9,091 | €19,032 | €12,032 |
| Univariate PSI ≥ 0.20 (sliding-3, ungated) | 14 | 14 | 0.354 | 0.1432 | 0.0951 | 8,552 | €17,784 | €10,784 |
| Fixed every 3 batches — start C (ungated) | 5 | 5 | 0.359 | 0.1358 | 0.0684 | 10,017 | €23,984 | €21,484 |
| Fixed every 3 batches — start A (ungated) | 4 | 4 | 0.440 | 0.1272 | 0.0761 | 2,115 | €29,920 | €27,920 |
| Fixed every 3 batches — start B (ungated) | 5 | 5 | 0.403 | 0.1233 | 0.0485 | 3,997 | €41,584 | €39,084 |
| Delayed Brier/cal + holdout gate (sliding-3) | 10 | 4 | 0.398 | 0.1278 | 0.0639 | 2,465 | €32,120 | €29,520 |
| Univariate PSI ≥ 0.20 + holdout gate (expanding) | 14 | 3 | 0.419 | 0.1264 | 0.0654 | 2,845 | €34,880 | €32,280 |
| **Delayed Brier/cal + holdout gate (expanding)** | **10** | **3** | **0.419** | **0.1264** | **0.0654** | **2,845** | **€34,880** | **€32,680** |

Paired bootstrap over the 22,366 live contacts (1,000 resamples): **Delayed Brier/cal + holdout gate (expanding)** beats ungated univariate PSI by **+€15,848** gross value (95% CI: `[+€13,623, +€18,168]`, `p < 0.001`) and **−0.0118** Brier score (95% CI: `[−0.0134, −0.0101]`), and beats its sliding-3 counterpart by **+€2,760** gross value (95% CI: `[+€1,448, +€4,016]`, `p < 0.001`).

### 2. Why column-by-column PSI is not enough (cross-variable checks)

First, on the **real data** (`2008-05..07` vs `2009-06..2010-11`), macroeconomic and campaign relationships inverted—not just their averages:

- `emp.var.rate × nr.employed`: Spearman `+1.000 → −0.676` (`|Δρ| = 1.676`)
- `cons.price.idx × cons.conf.idx`: Spearman `+0.575 → −0.749` (`|Δρ| = 1.324`)
- `pdays × previous`: Spearman `0.000 → −0.639` (`|Δρ| = 0.639`)

Second, to test whether column-by-column PSI catches broken joins or broken feature relationships on its own, I ran a **controlled synthetic stress test** (`9,411` rows per split, explicitly labelled as synthetic): I split the real 2008 baseline in two and independently permuted seven correlated columns (`euribor3m`, `emp.var.rate`, `nr.employed`, `contact`, `job`, `marital`, `housing`) so **every single column kept the exact same univariate histogram**.

| Split (9,411 real 2008 rows each) | Univariate max PSI | Numeric max `\|Δρ\|` | `job × education` Cramér's V | Domain classifier AUC | Model ROC-AUC | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Clean holdout split (real) | 0.0022 | 0.041 | 0.356 | 0.502 | 0.588 | `OK` |
| **Joint-shift trap (synthetic permutation)** | **0.0022** | **1.000** | **0.037** | **0.972** | **0.511** | **`DRIFT_ALERT`** |

## What I found

**Leaving the model static made it go silent.** Conversion jumped from `4.4%` in mid-2008 to `35%–57%` in late 2009–2010 as 3-month Euribor fell from `4.96%` to `0.67%`. The frozen 2008 model kept predicting an average probability of `6.4%`, placed only `26` calls across `22,366` prospects, and ended at **−€8**.

**A textbook univariate PSI ≥ 0.20 alarm fired on 14 of 14 batches—and lost €23,144 in a single month.** Because macroeconomic variables trend continuously, `max_PSI` stayed above `0.20` on every single live batch, turning "drift-triggered retraining" into blind monthly retraining (`14` deploys). Worse, right after a small high-conversion batch (`2008-12..2009-03`, `292` rows, `43.5%` conversion), the ungated pipeline retrained and pushed a model that predicted `34%` average conversion on May 2009 (`5,794` rows, actual conversion `9.0%`). It placed `5,403` calls and lost **−€23,144** in that month alone.

**The decisive engineering control was the holdout promotion gate, not the trigger formula.** Requiring each retrained candidate to beat the incumbent on the latest labelled validation batch by at least `0.005` Brier cut deployments from `14` to `3` (`2009-09`, `2010-04..05`, `2010-08..09`). In May 2009, the candidate scored worse than the incumbent (`Brier 0.390 vs 0.382`), so the gate blocked promotion and kept losses to `−€72` (`9` calls). Call volume fell by **69%** (`9,091 → 2,845`), call precision doubled (`25.2% → 50.7%`), and net campaign value rose from `€12,032` to `€32,680`.

**Blind periodic schedules looked good only if you got lucky with the calendar.** Retraining every 3 batches swung by **€17,600** depending solely on which month the schedule started: `€39,084` if it happened to skip May 2009 (start B), `€27,920` on start A, and `€21,484` (`10,017` calls) if it landed on May 2009 (start C).

**Contrary to my initial hypothesis, expanding windows beat sliding windows here.** Dropping 2008 rows shrank late 2009–2010 training sets to a few hundred rows across 40+ one-hot categories, raising variance (`€29,520` net vs `€32,680` expanding). Because `euribor3m` and `nr.employed` are observed features, gradient-boosted trees separated the old and new regimes without needing to discard historical rows—once the promotion gate blocked premature deployments.

**Univariate PSI was 100% blind to broken feature relationships.** On the synthetic marginal-preserving permutation, `max_PSI` stayed at `0.0022` (identical to the clean control, 90× below the `0.20` alarm line) while model ROC-AUC fell from `0.588` to `0.511`. Pairwise Spearman (`max |Δρ| = 1.000`), categorical Cramér's V (`job × education: 0.351 → 0.037`), and 3-fold domain-classifier AUC (`0.972`) flagged it immediately.

## Sensitivity checks

The decision holds across deployment costs, call thresholds, and label latency (`results/metrics.json`):

| Scenario | Static | Ungated PSI (14 deploys) | Gated sliding-3 | Gated expanding |
| --- | ---: | ---: | ---: | ---: |
| Deploy cost `€0` (gross EUR, `p* = 0.20`) | −€8 | €19,032 | €32,120 | **€34,880** |
| Deploy cost `€500` (net EUR, `p* = 0.20`) | −€8 | €12,032 | €29,520 | **€32,680** |
| Deploy cost `€1,500` (net EUR, `p* = 0.20`) | −€8 | **−€1,968** | €25,520 | **€29,680** |
| Deploy cost `€3,000` (net EUR, `p* = 0.20`) | −€8 | **−€22,968** | €19,520 | **€25,180** |
| Zero label delay (net EUR, `€500`/deploy) | −€8 | €12,728 | €34,588 | **€39,708** |
| Call threshold `p* = 0.15` (`€6` call, gross) | −€100 | €39,106 | €39,410 | **€43,350** |
| Call threshold `p* = 0.25` (`€10` call, gross) | −€30 | €2,360 | €25,740 | **€26,130** |

## Check your own CSV tables

```bash
pip install -e .
driftmon check reference.csv current.csv --target y --pred-col p_hat --fail-on-alert
```

Or run directly on two periods of UCI Bank Marketing:

```text
$ driftmon check-bank --ref-end 2008-07 --cur-start 2009-06
Rows: reference=18,822, current=4,964
Verdict: DRIFT_ALERT
Univariate: max_PSI=25.3206 (emp.var.rate), features_ge_0.20=14
Cross-variable: max_|d_Spearman|=1.6760, max_|d_CramersV|=0.1427, domain_AUC=1.0000
Top numeric pair shift: emp.var.rate x nr.employed (+1.000 -> -0.676, |delta|=1.676)
Top categorical pair shift: contact x poutcome (0.000 -> 0.143, |delta|=0.143)
```

For teams preparing post-market monitoring under EU AI Act Article 72—where Regulation (EU) 2026/1744 extended Annex III high-risk compliance to December 2, 2027 and replaced the binding template with non-binding guidance due by September 2, 2027—combining univariate checks, cross-variable checks, and an auditable promotion gate gives concrete telemetry you can run locally before every model release.

## Reproduce

```bash
pip install -e ".[dev]"
driftmon download   # downloads UCI Bank Marketing and verifies SHA-256
driftmon run        # runs all 11 policies, bootstrap CIs, sensitivity & stress test (~1–2 min on CPU)
driftmon report
driftmon plot
pytest -q
```

A ready-to-enable GitHub Actions workflow matching these exact commands is included at [`ci/tests.yml`](ci/tests.yml) (copy to `.github/workflows/tests.yml` with a `workflow`-scoped token or via the GitHub web UI to activate automated CI runs).

## Limitations

- **One real dataset and one business domain**: UCI Bank Marketing reflects a single Portuguese bank during the 2008–2010 rate cycle. Under abrupt, unobserved concept drift (when the regime variable is *not* a model input), a sliding window or exponential recency decay can outperform an expanding window; validate window choice on your own replay data.
- **Holdout gates introduce reaction lag**: waiting for confirmation on the latest labelled batch saved `€23,072` in May 2009, but delayed adaptation across June–August 2009 (`~€5,600` foregone upside vs an oracle trigger). High-stakes models should pair a promotion gate with a fast shadow/canary review when calibration error spikes across two consecutive periods.
- **Unit economics are illustrative**: `€40` deposit margin, `€8` call cost, and `€500` deployment cost are transparent assumptions, not internal bank accounting. The sensitivity table shows the ranking holds across `p* ∈ {0.15, 0.20, 0.25}` and deployment costs from `€0` to `€3,000`.
- **Synthetic stress test**: the marginal-preserving joint-shift batch is a synthetic permutation of real 2008 rows designed to isolate univariate PSI blindness; it is explicitly marked as synthetic in code and output.
- **Calendar batching**: sparse months (`< 250` rows) are merged with their chronologically adjacent month so validation batches stay statistically meaningful; raw timestamps are not provided in the UCI file beyond chronological row order and calendar month.

## References

- Moro, S., Cortez, P., & Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing*. Decision Support Systems, 62, 22–31. Dataset: UCI Machine Learning Repository, https://doi.org/10.24432/C5K306 (CC BY 4.0).
- Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). *Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift*. NeurIPS.
- Regulation (EU) 2024/1689 (EU AI Act, Article 72) as amended by Regulation (EU) 2026/1744 (Digital Omnibus on AI, entered into force July 27, 2026).

## Licence

Code: MIT. Real dataset: UCI Bank Marketing, CC BY 4.0; details in [LICENSE](LICENSE).

— Alejandro Montejo de Luna
