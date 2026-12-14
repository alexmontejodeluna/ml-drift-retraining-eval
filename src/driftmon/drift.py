"""Univariate and cross-variable (multivariate) drift detectors."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index for numeric arrays using reference quantiles."""
    ref_arr = np.asarray(ref, dtype=float)
    cur_arr = np.asarray(cur, dtype=float)
    ref_arr = ref_arr[~np.isnan(ref_arr)]
    cur_arr = cur_arr[~np.isnan(cur_arr)]
    if len(ref_arr) == 0 or len(cur_arr) == 0:
        return 0.0

    quantiles = np.unique(np.quantile(ref_arr, np.linspace(0.0, 1.0, bins + 1)))
    if len(quantiles) < 3:
        vals = sorted(set(np.unique(ref_arr)) | set(np.unique(cur_arr)))
        r_p = np.array([max(float(np.mean(ref_arr == v)), eps) for v in vals])
        c_p = np.array([max(float(np.mean(cur_arr == v)), eps) for v in vals])
        return float(np.sum((c_p - r_p) * np.log(c_p / r_p)))

    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    r_cnt, _ = np.histogram(ref_arr, bins=quantiles)
    c_cnt, _ = np.histogram(cur_arr, bins=quantiles)
    r_p = np.clip(r_cnt / len(ref_arr), eps, 1.0)
    c_p = np.clip(c_cnt / len(cur_arr), eps, 1.0)
    return float(np.sum((c_p - r_p) * np.log(c_p / r_p)))


def psi_categorical(ref: pd.Series, cur: pd.Series, eps: float = 1e-6) -> float:
    """Population Stability Index for categorical series."""
    r_s = ref.fillna("__MISSING__").astype(str)
    c_s = cur.fillna("__MISSING__").astype(str)
    cats = sorted(set(r_s.unique()) | set(c_s.unique()))
    r_freq = r_s.value_counts(normalize=True)
    c_freq = c_s.value_counts(normalize=True)
    r_p = np.array([max(float(r_freq.get(c, 0.0)), eps) for c in cats])
    c_p = np.array([max(float(c_freq.get(c, 0.0)), eps) for c in cats])
    return float(np.sum((c_p - r_p) * np.log(c_p / r_p)))


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-uncorrected Cramér's V association in [0, 1] between two categorical series."""
    ct = pd.crosstab(x.fillna("__MISSING__").astype(str), y.fillna("__MISSING__").astype(str))
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    chi2 = float(chi2_contingency(ct, correction=False)[0])
    n = float(ct.to_numpy().sum())
    denom = n * (min(ct.shape) - 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0


def infer_column_types(df: pd.DataFrame, exclude: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Infer numeric and categorical feature columns for arbitrary user CSV tables."""
    skip = exclude or set()
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for col in df.columns:
        if col in skip:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            num_cols.append(col)
        else:
            cat_cols.append(col)
    return num_cols, cat_cols


def univariate_drift_report(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    num_cols: list[str] | tuple[str, ...],
    cat_cols: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Compute column-by-column PSI, KS (numeric), missingness delta, and unseen categories."""
    per_feature: dict[str, dict[str, Any]] = {}
    for col in num_cols:
        r_vals = pd.to_numeric(ref_df[col], errors="coerce").to_numpy(dtype=float)
        c_vals = pd.to_numeric(cur_df[col], errors="coerce").to_numpy(dtype=float)
        psi_val = psi_numeric(r_vals, c_vals)
        r_clean = r_vals[~np.isnan(r_vals)]
        c_clean = c_vals[~np.isnan(c_vals)]
        ks_stat = float(ks_2samp(r_clean, c_clean).statistic) if len(r_clean) > 0 and len(c_clean) > 0 else 0.0
        per_feature[col] = {
            "type": "numeric",
            "psi": round(psi_val, 6),
            "ks_stat": round(ks_stat, 6),
            "missing_delta": round(float(np.isnan(c_vals).mean() - np.isnan(r_vals).mean()), 6),
        }

    for col in cat_cols:
        psi_val = psi_categorical(ref_df[col], cur_df[col])
        ref_set = set(ref_df[col].dropna().astype(str).unique())
        cur_set = set(cur_df[col].dropna().astype(str).unique())
        unseen = sorted(cur_set - ref_set)
        per_feature[col] = {
            "type": "categorical",
            "psi": round(psi_val, 6),
            "unseen_categories": unseen,
            "missing_delta": round(float(cur_df[col].isna().mean() - ref_df[col].isna().mean()), 6),
        }

    if per_feature:
        top_col = max(per_feature, key=lambda k: per_feature[k]["psi"])
        max_psi = float(per_feature[top_col]["psi"])
        n_psi_above_020 = sum(1 for v in per_feature.values() if v["psi"] >= 0.20)
    else:
        top_col, max_psi, n_psi_above_020 = "", 0.0, 0

    return {
        "max_psi": round(max_psi, 6),
        "top_psi_feature": top_col,
        "features_psi_ge_020": n_psi_above_020,
        "per_feature": per_feature,
    }


def numeric_correlation_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    num_cols: list[str] | tuple[str, ...],
    top_k: int = 5,
) -> dict[str, Any]:
    """Compare pairwise Spearman correlation matrices between reference and current data."""
    cols = list(num_cols)
    if len(cols) < 2:
        return {"max_abs_delta": 0.0, "frobenius_norm": 0.0, "top_pairs": []}

    r1 = ref_df[cols].corr(method="spearman").fillna(0.0)
    r2 = cur_df[cols].corr(method="spearman").fillna(0.0)
    diff = np.abs(r2.to_numpy() - r1.to_numpy())
    np.fill_diagonal(diff, 0.0)

    pairs: list[dict[str, Any]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            v1 = float(r1.loc[c1, c2])
            v2 = float(r2.loc[c1, c2])
            pairs.append({
                "col_a": c1,
                "col_b": c2,
                "ref_spearman": round(v1, 4),
                "cur_spearman": round(v2, 4),
                "abs_delta": round(abs(v2 - v1), 4),
            })
    pairs.sort(key=lambda item: item["abs_delta"], reverse=True)
    return {
        "max_abs_delta": round(float(diff.max()), 4),
        "frobenius_norm": round(float(np.linalg.norm(diff, "fro")), 4),
        "top_pairs": pairs[:top_k],
    }


def categorical_association_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    cat_cols: list[str] | tuple[str, ...],
    top_k: int = 5,
) -> dict[str, Any]:
    """Compare pairwise Cramér's V association matrices between reference and current data."""
    cols = list(cat_cols)
    if len(cols) < 2:
        return {"max_abs_delta": 0.0, "top_pairs": []}

    pairs: list[dict[str, Any]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            v1 = cramers_v(ref_df[c1], ref_df[c2])
            v2 = cramers_v(cur_df[c1], cur_df[c2])
            pairs.append({
                "col_a": c1,
                "col_b": c2,
                "ref_cramers_v": round(v1, 4),
                "cur_cramers_v": round(v2, 4),
                "abs_delta": round(abs(v2 - v1), 4),
            })
    pairs.sort(key=lambda item: item["abs_delta"], reverse=True)
    max_delta = pairs[0]["abs_delta"] if pairs else 0.0
    return {"max_abs_delta": round(float(max_delta), 4), "top_pairs": pairs[:top_k]}


def domain_classifier_auc(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    num_cols: list[str] | tuple[str, ...],
    cat_cols: list[str] | tuple[str, ...],
    max_per_side: int = 1500,
    seed: int = 0,
) -> float:
    """3-fold CV ROC-AUC of a classifier distinguishing reference vs current rows (0.5 = no shift)."""
    rng = np.random.default_rng(seed)
    n = min(len(ref_df), len(cur_df), max_per_side)
    if n < 30:
        return 0.5

    r_idx = rng.choice(len(ref_df), size=n, replace=False) if len(ref_df) > n else np.arange(len(ref_df))
    c_idx = rng.choice(len(cur_df), size=n, replace=False) if len(cur_df) > n else np.arange(len(cur_df))
    cols = list(cat_cols) + list(num_cols)
    x_all = pd.concat([ref_df.iloc[r_idx][cols], cur_df.iloc[c_idx][cols]], ignore_index=True)
    y_dom = np.concatenate([np.zeros(len(r_idx), dtype=int), np.ones(len(c_idx), dtype=int)])

    transformers: list[tuple[str, Any, list[str]]] = []
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat_cols))
        )
    if num_cols:
        transformers.append(("num", "passthrough", list(num_cols)))

    pipe = Pipeline([
        ("pre", ColumnTransformer(transformers)),
        ("clf", HistGradientBoostingClassifier(max_depth=4, max_iter=60, random_state=seed)),
    ])
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    preds = cross_val_predict(pipe, x_all, y_dom, cv=skf, method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y_dom, preds)), 4)


def check_table_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    num_cols: list[str] | tuple[str, ...] | None = None,
    cat_cols: list[str] | tuple[str, ...] | None = None,
    target_col: str | None = None,
    pred_col: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Run full univariate + cross-variable relationship drift check on two tabular datasets."""
    exclude = {c for c in (target_col, pred_col) if c}
    if num_cols is None or cat_cols is None:
        shared = [c for c in ref_df.columns if c in cur_df.columns]
        inf_num, inf_cat = infer_column_types(ref_df[shared], exclude=exclude)
        num_list = list(num_cols) if num_cols is not None else inf_num
        cat_list = list(cat_cols) if cat_cols is not None else inf_cat
    else:
        num_list = list(num_cols)
        cat_list = list(cat_cols)

    uni = univariate_drift_report(ref_df, cur_df, num_list, cat_list)
    num_rel = numeric_correlation_drift(ref_df, cur_df, num_list)
    cat_rel = categorical_association_drift(ref_df, cur_df, cat_list)
    dom_auc = domain_classifier_auc(ref_df, cur_df, num_list, cat_list, seed=seed)

    reasons: list[str] = []
    if uni["max_psi"] >= 0.20:
        reasons.append(f"univariate_psi ({uni['top_psi_feature']}={uni['max_psi']:.3f} >= 0.20)")
    if num_rel["max_abs_delta"] >= 0.25:
        p0 = num_rel["top_pairs"][0]
        reasons.append(f"numeric_corr_shift ({p0['col_a']} x {p0['col_b']} |d_rho|={p0['abs_delta']:.3f})")
    if cat_rel["max_abs_delta"] >= 0.15:
        c0 = cat_rel["top_pairs"][0]
        reasons.append(f"categorical_assoc_shift ({c0['col_a']} x {c0['col_b']} |d_V|={c0['abs_delta']:.3f})")
    if dom_auc >= 0.65:
        reasons.append(f"domain_classifier_auc ({dom_auc:.3f} >= 0.65)")

    label_metrics: dict[str, Any] | None = None
    if target_col and target_col in ref_df.columns and target_col in cur_df.columns:
        r_y = pd.to_numeric(ref_df[target_col], errors="coerce").dropna().to_numpy(dtype=float)
        c_y = pd.to_numeric(cur_df[target_col], errors="coerce").dropna().to_numpy(dtype=float)
        label_metrics = {
            "ref_positive_rate": round(float(r_y.mean()), 4),
            "cur_positive_rate": round(float(c_y.mean()), 4),
            "positive_rate_delta": round(float(c_y.mean() - r_y.mean()), 4),
        }
        if pred_col and pred_col in cur_df.columns:
            c_p = pd.to_numeric(cur_df[pred_col], errors="coerce").to_numpy(dtype=float)
            cal_gap = abs(float(c_p.mean() - c_y.mean()))
            brier = float(brier_score_loss(c_y, c_p))
            label_metrics["cur_mean_pred"] = round(float(c_p.mean()), 4)
            label_metrics["calibration_gap"] = round(cal_gap, 4)
            label_metrics["brier_score"] = round(brier, 4)
            if cal_gap >= 0.05:
                reasons.append(f"calibration_gap ({cal_gap:.3f} >= 0.05)")

    if len(reasons) >= 2 or dom_auc >= 0.75 or num_rel["max_abs_delta"] >= 0.35:
        verdict = "DRIFT_ALERT"
    elif reasons:
        verdict = "WATCH"
    else:
        verdict = "OK"

    return {
        "rows": {"reference": int(len(ref_df)), "current": int(len(cur_df))},
        "verdict": verdict,
        "reasons": reasons,
        "univariate": uni,
        "cross_variable": {
            "numeric_spearman": num_rel,
            "categorical_cramers_v": cat_rel,
            "domain_classifier_auc": dom_auc,
        },
        "label_metrics": label_metrics,
    }


def run_joint_shift_stress_test(ref_df: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """Synthetic marginal-preserving joint-shift test on real reference rows.

    Splits real 2008 reference rows into two halves, then constructs a synthetic
    perturbation by independently permuting correlated columns so EVERY univariate
    marginal histogram remains identical while cross-variable relationships break.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ref_df))
    half = len(ref_df) // 2
    ref_a = ref_df.iloc[perm[:half]].reset_index(drop=True)
    ref_b_clean = ref_df.iloc[perm[half : 2 * half]].reset_index(drop=True)

    permuted_cols = ["euribor3m", "emp.var.rate", "nr.employed", "contact", "job", "marital", "housing"]
    ref_b_joint = ref_b_clean.copy()
    for col in permuted_cols:
        ref_b_joint[col] = rng.permutation(ref_b_joint[col].to_numpy())

    clean_check = check_table_drift(
        ref_a, ref_b_clean, num_cols=NUMERIC_FEATURES, cat_cols=CATEGORICAL_FEATURES, seed=0
    )
    joint_check = check_table_drift(
        ref_a, ref_b_joint, num_cols=NUMERIC_FEATURES, cat_cols=CATEGORICAL_FEATURES, seed=0
    )

    # Measure downstream impact on a model trained on ref_a
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_FEATURES)),
        ("num", "passthrough", list(NUMERIC_FEATURES)),
    ])
    model = Pipeline([
        ("pre", pre),
        ("clf", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=100, random_state=0)),
    ])
    model.fit(ref_a[list(ALL_FEATURES)], ref_a["target"])
    p_clean = model.predict_proba(ref_b_clean[list(ALL_FEATURES)])[:, 1]
    p_joint = model.predict_proba(ref_b_joint[list(ALL_FEATURES)])[:, 1]

    job_edu_ref = cramers_v(ref_a["job"], ref_a["education"])
    job_edu_clean = cramers_v(ref_b_clean["job"], ref_b_clean["education"])
    job_edu_joint = cramers_v(ref_b_joint["job"], ref_b_joint["education"])

    return {
        "data_provenance": "synthetic_marginal_preserving_permutation_on_real_2008_reference_rows",
        "rows_per_split": int(half),
        "permuted_columns": permuted_cols,
        "clean_control": {
            "max_psi": clean_check["univariate"]["max_psi"],
            "top_psi_feature": clean_check["univariate"]["top_psi_feature"],
            "max_abs_spearman_delta": clean_check["cross_variable"]["numeric_spearman"]["max_abs_delta"],
            "max_abs_cramers_v_delta": clean_check["cross_variable"]["categorical_cramers_v"]["max_abs_delta"],
            "job_education_cramers_v": round(job_edu_clean, 4),
            "domain_classifier_auc": clean_check["cross_variable"]["domain_classifier_auc"],
            "model_roc_auc": round(float(roc_auc_score(ref_b_clean["target"], p_clean)), 4),
            "model_brier": round(float(brier_score_loss(ref_b_clean["target"], p_clean)), 4),
            "verdict": clean_check["verdict"],
        },
        "joint_shift_trap": {
            "max_psi": joint_check["univariate"]["max_psi"],
            "top_psi_feature": joint_check["univariate"]["top_psi_feature"],
            "max_abs_spearman_delta": joint_check["cross_variable"]["numeric_spearman"]["max_abs_delta"],
            "max_abs_cramers_v_delta": joint_check["cross_variable"]["categorical_cramers_v"]["max_abs_delta"],
            "job_education_cramers_v": round(job_edu_joint, 4),
            "ref_job_education_cramers_v": round(job_edu_ref, 4),
            "domain_classifier_auc": joint_check["cross_variable"]["domain_classifier_auc"],
            "model_roc_auc": round(float(roc_auc_score(ref_b_joint["target"], p_joint)), 4),
            "model_brier": round(float(brier_score_loss(ref_b_joint["target"], p_joint)), 4),
            "verdict": joint_check["verdict"],
        },
    }
