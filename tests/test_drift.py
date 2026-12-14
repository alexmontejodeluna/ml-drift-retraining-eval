"""Unit tests for univariate and cross-variable drift detectors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from driftmon.drift import (
    categorical_association_drift,
    check_table_drift,
    cramers_v,
    domain_classifier_auc,
    numeric_correlation_drift,
    psi_categorical,
    psi_numeric,
)


def test_psi_zero_for_identical_distributions() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(loc=10.0, scale=2.0, size=2000)
    assert psi_numeric(x, x) < 1e-9

    cats = pd.Series(["a"] * 400 + ["b"] * 600)
    assert psi_categorical(cats, cats) < 1e-9


def test_psi_detects_mean_shift_and_unseen_category() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(0.0, 1.0, size=2000)
    cur = rng.normal(1.5, 1.0, size=2000)
    assert psi_numeric(ref, cur) > 0.50

    s_ref = pd.Series(["tel"] * 500 + ["cell"] * 500)
    s_cur = pd.Series(["tel"] * 100 + ["cell"] * 600 + ["whatsapp"] * 300)
    assert psi_categorical(s_ref, s_cur) > 0.50


def test_cross_variable_detectors_catch_marginal_preserving_joint_shift() -> None:
    """When two correlated columns are broken without changing marginals, PSI is ~0 but multivariate catches it."""
    rng = np.random.default_rng(7)
    n = 1500
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = 0.92 * x1 + rng.normal(0.0, 0.35, size=n)
    cat_a = np.where(x1 > 0, "high", "low")
    cat_b = np.where((x1 + rng.normal(0, 0.25, size=n)) > 0, "yes_grp", "no_grp")

    ref = pd.DataFrame({"x1": x1, "x2": x2, "cat_a": cat_a, "cat_b": cat_b})
    cur = ref.copy()
    # Permute x2 and cat_b independently: every single column histogram stays IDENTICAL!
    cur["x2"] = rng.permutation(cur["x2"].to_numpy())
    cur["cat_b"] = rng.permutation(cur["cat_b"].to_numpy())

    report = check_table_drift(ref, cur, num_cols=["x1", "x2"], cat_cols=["cat_a", "cat_b"], seed=0)

    # Univariate PSI is blind (exact same histograms -> 0.0)
    assert report["univariate"]["max_psi"] < 1e-6
    # Cross-variable detectors catch it decisively
    assert report["cross_variable"]["numeric_spearman"]["max_abs_delta"] > 0.70
    assert report["cross_variable"]["categorical_cramers_v"]["max_abs_delta"] > 0.50
    assert report["cross_variable"]["domain_classifier_auc"] > 0.75
    assert report["verdict"] == "DRIFT_ALERT"


def test_cramers_v_bounds_and_constant_series() -> None:
    s1 = pd.Series(["a", "a", "b", "b"] * 50)
    s2 = pd.Series(["x", "x", "y", "y"] * 50)
    const = pd.Series(["same"] * 200)
    assert abs(cramers_v(s1, s2) - 1.0) < 1e-9
    assert cramers_v(s1, const) == 0.0


def test_numeric_and_categorical_drift_helpers_on_clean_split() -> None:
    rng = np.random.default_rng(11)
    n = 1200
    x1 = rng.normal(size=n)
    x2 = 0.8 * x1 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({
        "x1": x1,
        "x2": x2,
        "c1": np.where(x1 > 0, "A", "B"),
        "c2": np.where(x2 > 0, "P", "Q"),
    })
    ref = df.iloc[:600].reset_index(drop=True)
    cur = df.iloc[600:].reset_index(drop=True)

    nd = numeric_correlation_drift(ref, cur, ["x1", "x2"])
    cd = categorical_association_drift(ref, cur, ["c1", "c2"])
    auc = domain_classifier_auc(ref, cur, ["x1", "x2"], ["c1", "c2"], seed=0)
    assert nd["max_abs_delta"] < 0.15
    assert cd["max_abs_delta"] < 0.15
    assert 0.42 <= auc <= 0.58
