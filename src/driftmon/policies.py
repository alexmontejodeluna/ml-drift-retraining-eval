"""Production retraining policy simulator, promotion gate, and sensitivity analysis."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TimeBatch
from .drift import (
    check_table_drift,
    numeric_correlation_drift,
    run_joint_shift_stress_test,
    univariate_drift_report,
)


@dataclass(frozen=True)
class PolicySpec:
    name: str
    label: str
    trigger: str  # none | every_1 | every_3 | psi | perf_cal | hybrid
    window: str  # expanding | sliding_3
    gated: bool
    phase: int = 0


DEFAULT_POLICIES: tuple[PolicySpec, ...] = (
    PolicySpec("static", "Static (never retrain)", "none", "expanding", False),
    PolicySpec("monthly_expanding", "Fixed monthly (ungated)", "every_1", "expanding", False),
    PolicySpec("quarterly_p0_ungated", "Fixed every 3 batches (start A)", "every_3", "expanding", False, phase=0),
    PolicySpec("quarterly_p1_ungated", "Fixed every 3 batches (start B)", "every_3", "expanding", False, phase=1),
    PolicySpec("quarterly_p2_ungated", "Fixed every 3 batches (start C)", "every_3", "expanding", False, phase=2),
    PolicySpec("psi_expanding_ungated", "Univariate PSI >= 0.20 (ungated)", "psi", "expanding", False),
    PolicySpec("psi_sliding3_ungated", "Univariate PSI >= 0.20 (sliding-3, ungated)", "psi", "sliding_3", False),
    PolicySpec("psi_expanding_gated", "Univariate PSI >= 0.20 + holdout gate", "psi", "expanding", True),
    PolicySpec("perf_cal_expanding_gated", "Delayed Brier/cal + holdout gate (expanding)", "perf_cal", "expanding", True),
    PolicySpec("perf_cal_sliding3_gated", "Delayed Brier/cal + holdout gate (sliding-3)", "perf_cal", "sliding_3", True),
    PolicySpec("hybrid_multivariate_gated", "Delayed cal + corr drift + holdout gate", "hybrid", "expanding", True),
)


def make_model(seed: int = 0) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_FEATURES)),
        ("num", "passthrough", list(NUMERIC_FEATURES)),
    ])
    return Pipeline([
        ("pre", pre),
        (
            "clf",
            HistGradientBoostingClassifier(
                max_depth=4,
                learning_rate=0.06,
                max_iter=100,
                random_state=seed,
            ),
        ),
    ])


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_prob[mask]) - np.mean(y_true[mask])))
    return float(ece)


def campaign_value_per_row(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    deposit_margin_eur: float = 40.0,
    call_cost_eur: float = 8.0,
) -> tuple[np.ndarray, float]:
    """Per-customer net campaign contribution under profit-optimal break-even threshold p* = C/V."""
    threshold = call_cost_eur / deposit_margin_eur
    called = y_prob >= threshold
    per_row = np.where(called, np.where(y_true == 1, deposit_margin_eur - call_cost_eur, -call_cost_eur), 0.0)
    return per_row, threshold


def evaluate_policy(
    batches: list[TimeBatch],
    spec: PolicySpec,
    init_end: int = 3,
    label_delay_batches: int = 1,
    deposit_margin_eur: float = 40.0,
    call_cost_eur: float = 8.0,
    deploy_cost_eur: float = 500.0,
    eval_cost_eur: float = 100.0,
    gate_margin: float = 0.005,
    seed: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Simulate a single production retraining policy across chronological batches."""
    t_start = time.perf_counter()
    feat_cols = list(ALL_FEATURES)
    ref_df = pd.concat([b.frame for b in batches[:init_end]], ignore_index=True)

    cur_model = make_model(seed=seed).fit(ref_df[feat_cols], ref_df["target"])
    last_ref = ref_df

    triggers = 0
    promotions = 0
    blocked = 0
    promoted_batches: list[str] = []
    batch_rows: list[dict[str, Any]] = []
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []

    for t in range(init_end, len(batches)):
        batch = batches[t]
        avail_label_end = t - label_delay_batches  # exclusive index of labeled batches available before batch t
        latest_unlabeled_idx = t - 1
        latest_labeled_idx = avail_label_end - 1

        triggered = False
        action = "keep"
        gate_inc_brier: float | None = None
        gate_cand_brier: float | None = None

        if t >= init_end + 1 and avail_label_end >= init_end:
            if spec.trigger == "every_1":
                triggered = True
            elif spec.trigger == "every_3":
                triggered = ((t - init_end + spec.phase) % 3) == 0
            elif spec.trigger == "psi":
                uni = univariate_drift_report(
                    last_ref, batches[latest_unlabeled_idx].frame, NUMERIC_FEATURES, CATEGORICAL_FEATURES
                )
                triggered = uni["max_psi"] >= 0.20
            elif spec.trigger == "perf_cal":
                if latest_labeled_idx >= init_end:
                    db = batches[latest_labeled_idx].frame
                    dp = cur_model.predict_proba(db[feat_cols])[:, 1]
                    dy = db["target"].to_numpy()
                    if brier_score_loss(dy, dp) > 0.12 or abs(float(dp.mean() - dy.mean())) > 0.05:
                        triggered = True
            elif spec.trigger == "hybrid":
                if latest_labeled_idx >= init_end:
                    db = batches[latest_labeled_idx].frame
                    dp = cur_model.predict_proba(db[feat_cols])[:, 1]
                    dy = db["target"].to_numpy()
                    if brier_score_loss(dy, dp) > 0.12 or abs(float(dp.mean() - dy.mean())) > 0.05:
                        triggered = True
                if not triggered:
                    corr = numeric_correlation_drift(
                        last_ref, batches[latest_unlabeled_idx].frame, NUMERIC_FEATURES
                    )
                    if corr["max_abs_delta"] >= 0.35:
                        triggered = True

        if triggered and avail_label_end >= init_end:
            triggers += 1
            if spec.window == "expanding":
                tr_batches = batches[:avail_label_end]
            elif spec.window == "sliding_3":
                tr_batches = batches[max(0, avail_label_end - 3) : avail_label_end]
            else:
                raise ValueError(f"Unsupported window: {spec.window}")

            tr_df = pd.concat([x.frame for x in tr_batches], ignore_index=True)

            if spec.gated and len(tr_batches) >= 2:
                val_df = tr_batches[-1].frame
                fit_df = pd.concat([x.frame for x in tr_batches[:-1]], ignore_index=True)
                cand_check = make_model(seed=seed).fit(fit_df[feat_cols], fit_df["target"])
                gate_inc_brier = float(
                    brier_score_loss(val_df["target"], cur_model.predict_proba(val_df[feat_cols])[:, 1])
                )
                gate_cand_brier = float(
                    brier_score_loss(val_df["target"], cand_check.predict_proba(val_df[feat_cols])[:, 1])
                )
                if gate_cand_brier < gate_inc_brier - gate_margin:
                    cur_model = make_model(seed=seed).fit(tr_df[feat_cols], tr_df["target"])
                    last_ref = tr_df
                    promotions += 1
                    promoted_batches.append(batch.label)
                    action = "promoted"
                else:
                    blocked += 1
                    action = "blocked"
            else:
                cur_model = make_model(seed=seed).fit(tr_df[feat_cols], tr_df["target"])
                last_ref = tr_df
                promotions += 1
                promoted_batches.append(batch.label)
                action = "promoted"

        probs = cur_model.predict_proba(batch.frame[feat_cols])[:, 1]
        y_true = batch.frame["target"].to_numpy()
        all_y.append(y_true)
        all_p.append(probs)

        per_row_val, threshold = campaign_value_per_row(
            y_true, probs, deposit_margin_eur=deposit_margin_eur, call_cost_eur=call_cost_eur
        )
        calls = int(np.sum(probs >= threshold))
        batch_rows.append({
            "policy": spec.name,
            "batch_index": batch.index,
            "batch_label": batch.label,
            "n_rows": int(len(y_true)),
            "actual_pos_rate": round(float(y_true.mean()), 4),
            "mean_pred_prob": round(float(probs.mean()), 4),
            "brier": round(float(brier_score_loss(y_true, probs)), 4),
            "calls": calls,
            "gross_value_eur": round(float(per_row_val.sum()), 2),
            "action": action,
            "gate_inc_brier": round(gate_inc_brier, 4) if gate_inc_brier is not None else None,
            "gate_cand_brier": round(gate_cand_brier, 4) if gate_cand_brier is not None else None,
        })

    ay = np.concatenate(all_y)
    ap = np.concatenate(all_p)
    row_vals, threshold = campaign_value_per_row(
        ay, ap, deposit_margin_eur=deposit_margin_eur, call_cost_eur=call_cost_eur
    )
    gross_eur = float(row_vals.sum())
    total_calls = int(np.sum(ap >= threshold))
    total_hits = int(np.sum((ap >= threshold) & (ay == 1)))
    net_eur = gross_eur - promotions * deploy_cost_eur - blocked * eval_cost_eur
    elapsed_s = time.perf_counter() - t_start

    summary = {
        "name": spec.name,
        "label": spec.label,
        "trigger": spec.trigger,
        "window": spec.window,
        "gated": spec.gated,
        "triggers": triggers,
        "promotions": promotions,
        "blocked_by_gate": blocked,
        "promoted_batches": promoted_batches,
        "roc_auc": round(float(roc_auc_score(ay, ap)), 4),
        "pr_auc": round(float(average_precision_score(ay, ap)), 4),
        "brier": round(float(brier_score_loss(ay, ap)), 4),
        "ece": round(expected_calibration_error(ay, ap), 4),
        "mean_pred_prob": round(float(ap.mean()), 4),
        "actual_pos_rate": round(float(ay.mean()), 4),
        "calls": total_calls,
        "call_precision": round(total_hits / total_calls, 4) if total_calls > 0 else 0.0,
        "gross_value_eur": round(gross_eur, 2),
        "net_value_eur_at_500_deploy": round(net_eur, 2),
        "net_sensitivity_eur": {
            "deploy_0": round(gross_eur, 2),
            "deploy_500": round(gross_eur - promotions * 500 - blocked * 100, 2),
            "deploy_1500": round(gross_eur - promotions * 1500 - blocked * 100, 2),
            "deploy_3000": round(gross_eur - promotions * 3000 - blocked * 100, 2),
        },
        "runtime_seconds": round(elapsed_s, 3),
    }
    return summary, batch_rows, ay, ap


def paired_bootstrap_delta(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    deposit_margin_eur: float = 40.0,
    call_cost_eur: float = 8.0,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI comparing policy A minus policy B on gross EUR and Brier score."""
    rng = np.random.default_rng(seed)
    val_a, _ = campaign_value_per_row(y_true, p_a, deposit_margin_eur, call_cost_eur)
    val_b, _ = campaign_value_per_row(y_true, p_b, deposit_margin_eur, call_cost_eur)
    brier_a = (p_a - y_true) ** 2
    brier_b = (p_b - y_true) ** 2

    diff_val = val_a - val_b
    diff_brier = brier_a - brier_b
    n = len(y_true)

    val_deltas = np.empty(n_resamples, dtype=float)
    brier_deltas = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        val_deltas[i] = float(diff_val[idx].sum())
        brier_deltas[i] = float(diff_brier[idx].mean())

    return {
        "gross_eur_delta": round(float(diff_val.sum()), 2),
        "gross_eur_ci95": [
            round(float(np.quantile(val_deltas, 0.025)), 2),
            round(float(np.quantile(val_deltas, 0.975)), 2),
        ],
        "brier_delta": round(float(diff_brier.mean()), 5),
        "brier_ci95": [
            round(float(np.quantile(brier_deltas, 0.025)), 5),
            round(float(np.quantile(brier_deltas, 0.975)), 5),
        ],
        "p_value_gross_a_beats_b": round(float(np.mean(val_deltas <= 0.0)), 4),
        "n_resamples": n_resamples,
    }


def run_full_benchmark(df: pd.DataFrame, batches: list[TimeBatch], init_end: int = 3) -> tuple[dict[str, Any], pd.DataFrame]:
    """Execute the full reproducible benchmark: real drift timeline, policy comparison, CIs, sensitivity, and joint-shift test."""
    ref_df = pd.concat([b.frame for b in batches[:init_end]], ignore_index=True)
    late_df = pd.concat([b.frame for b in batches[8:]], ignore_index=True)

    # 1. Real timeline drift profile (each live batch vs initial 2008-05..2008-07 reference)
    timeline_drift: list[dict[str, Any]] = []
    for batch in batches[init_end:]:
        chk = check_table_drift(
            ref_df, batch.frame, num_cols=NUMERIC_FEATURES, cat_cols=CATEGORICAL_FEATURES, seed=0
        )
        timeline_drift.append({
            "batch_index": batch.index,
            "batch_label": batch.label,
            "n_rows": int(len(batch.frame)),
            "pos_rate": round(float(batch.frame["target"].mean()), 4),
            "mean_euribor3m": round(float(batch.frame["euribor3m"].mean()), 3),
            "cellular_share": round(float((batch.frame["contact"] == "cellular").mean()), 4),
            "max_psi": chk["univariate"]["max_psi"],
            "top_psi_feature": chk["univariate"]["top_psi_feature"],
            "features_psi_ge_020": chk["univariate"]["features_psi_ge_020"],
            "max_abs_spearman_delta": chk["cross_variable"]["numeric_spearman"]["max_abs_delta"],
            "max_abs_cramers_v_delta": chk["cross_variable"]["categorical_cramers_v"]["max_abs_delta"],
            "domain_classifier_auc": chk["cross_variable"]["domain_classifier_auc"],
            "verdict": chk["verdict"],
        })

    # 2. Real cross-variable regime shift (2008-05..07 vs 2009-06..2010-11)
    regime_check = check_table_drift(
        ref_df, late_df, num_cols=NUMERIC_FEATURES, cat_cols=CATEGORICAL_FEATURES, seed=0
    )

    # 3. Synthetic marginal-preserving joint-shift stress test
    joint_stress = run_joint_shift_stress_test(ref_df, seed=42)

    # 4. Main retraining policy benchmark (1-batch label delay)
    policy_summaries: list[dict[str, Any]] = []
    all_trace_rows: list[dict[str, Any]] = []
    preds_by_policy: dict[str, np.ndarray] = {}
    eval_y: np.ndarray | None = None

    for spec in DEFAULT_POLICIES:
        summary, rows, ay, ap = evaluate_policy(
            batches, spec, init_end=init_end, label_delay_batches=1, seed=0
        )
        policy_summaries.append(summary)
        all_trace_rows.extend(rows)
        preds_by_policy[spec.name] = ap
        eval_y = ay

    assert eval_y is not None

    # 5. Paired bootstrap CIs for headline comparisons
    paired_tests = {
        "perf_cal_gated_vs_psi_ungated": paired_bootstrap_delta(
            eval_y,
            preds_by_policy["perf_cal_expanding_gated"],
            preds_by_policy["psi_expanding_ungated"],
            n_resamples=1000,
            seed=0,
        ),
        "perf_cal_gated_vs_static": paired_bootstrap_delta(
            eval_y,
            preds_by_policy["perf_cal_expanding_gated"],
            preds_by_policy["static"],
            n_resamples=1000,
            seed=1,
        ),
        "expanding_gated_vs_sliding3_gated": paired_bootstrap_delta(
            eval_y,
            preds_by_policy["perf_cal_expanding_gated"],
            preds_by_policy["perf_cal_sliding3_gated"],
            n_resamples=1000,
            seed=2,
        ),
    }

    # 6. Label-delay sensitivity (0-batch immediate labels vs 1-batch delay) on 4 key policies
    delay0_specs = [
        p
        for p in DEFAULT_POLICIES
        if p.name in ("static", "psi_expanding_ungated", "perf_cal_expanding_gated", "perf_cal_sliding3_gated")
    ]
    delay0_summaries = []
    for spec in delay0_specs:
        s0, _, _, _ = evaluate_policy(batches, spec, init_end=init_end, label_delay_batches=0, seed=0)
        delay0_summaries.append({
            "name": s0["name"],
            "triggers": s0["triggers"],
            "promotions": s0["promotions"],
            "pr_auc": s0["pr_auc"],
            "brier": s0["brier"],
            "calls": s0["calls"],
            "gross_value_eur": s0["gross_value_eur"],
            "net_value_eur_at_500_deploy": s0["net_value_eur_at_500_deploy"],
        })

    # 7. Threshold / unit-economics sensitivity (p* = 0.15, 0.20, 0.25)
    threshold_sensitivity: dict[str, dict[str, float]] = {}
    for p_name in ("static", "psi_expanding_ungated", "perf_cal_expanding_gated", "perf_cal_sliding3_gated"):
        ap = preds_by_policy[p_name]
        threshold_sensitivity[p_name] = {}
        for call_cost, lbl in ((6.0, "p_star_015_c6_v40"), (8.0, "p_star_020_c8_v40"), (10.0, "p_star_025_c10_v40")):
            rv, _ = campaign_value_per_row(eval_y, ap, deposit_margin_eur=40.0, call_cost_eur=call_cost)
            threshold_sensitivity[p_name][lbl] = round(float(rv.sum()), 2)

    metrics = {
        "dataset": {
            "name": "UCI Bank Marketing (bank-additional-full.csv)",
            "doi": "10.24432/C5K306",
            "licence": "CC BY 4.0",
            "total_rows": int(len(df)),
            "dropped_leakage_columns": ["duration"],
            "baseline_batches": [b.label for b in batches[:init_end]],
            "baseline_rows": int(len(ref_df)),
            "baseline_pos_rate": round(float(ref_df["target"].mean()), 4),
            "live_batches": int(len(batches) - init_end),
            "live_rows": int(len(eval_y)),
            "live_pos_rate": round(float(eval_y.mean()), 4),
            "unit_economics": {
                "deposit_margin_eur": 40.0,
                "call_cost_eur": 8.0,
                "break_even_threshold": 0.20,
                "deploy_cost_eur": 500.0,
                "rejected_eval_cost_eur": 100.0,
                "label_delay_batches": 1,
                "gate_brier_margin": 0.005,
            },
        },
        "timeline_drift": timeline_drift,
        "real_regime_cross_variable_drift": {
            "reference_period": "2008-05..2008-07",
            "late_period": "2009-06..2010-11",
            "top_numeric_spearman_shifts": regime_check["cross_variable"]["numeric_spearman"]["top_pairs"],
            "top_categorical_cramers_v_shifts": regime_check["cross_variable"]["categorical_cramers_v"]["top_pairs"],
            "domain_classifier_auc": regime_check["cross_variable"]["domain_classifier_auc"],
        },
        "joint_shift_stress_test": joint_stress,
        "policies": policy_summaries,
        "paired_bootstrap": paired_tests,
        "label_delay_0_sensitivity": delay0_summaries,
        "threshold_sensitivity_gross_eur": threshold_sensitivity,
    }
    trace_df = pd.DataFrame(all_trace_rows)
    return metrics, trace_df
