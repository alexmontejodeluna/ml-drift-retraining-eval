"""Integration and reproducibility tests for data loading, retraining policies, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from driftmon.cli import main as cli_main
from driftmon.data import (
    ALL_FEATURES,
    build_chronological_batches,
    csv_path_in,
    load_bank_marketing,
)
from driftmon.drift import run_joint_shift_stress_test
from driftmon.policies import PolicySpec, evaluate_policy

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "results" / "metrics.json"


def _dataset_available() -> bool:
    p = csv_path_in(REPO_ROOT / "data")
    alt = REPO_ROOT / "data" / "raw_additional" / "bank-additional" / "bank-additional-full.csv"
    return p.exists() or alt.exists()


def test_cli_check_on_temporary_csvs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ref = pd.DataFrame({
        "age": [25, 30, 35, 40, 45, 50] * 40,
        "income": [20, 25, 30, 35, 40, 45] * 40,
        "segment": ["a", "a", "b", "b", "c", "c"] * 40,
    })
    cur = ref.copy()
    cur["income"] = list(reversed(cur["income"].tolist()))

    ref_p = tmp_path / "ref.csv"
    cur_p = tmp_path / "cur.csv"
    ref.to_csv(ref_p, index=False)
    cur.to_csv(cur_p, index=False)

    rc = cli_main(["check", str(ref_p), str(cur_p), "--json", "--fail-on-alert"])
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert rc == 2
    assert payload["univariate"]["max_psi"] < 1e-6
    assert payload["cross_variable"]["numeric_spearman"]["max_abs_delta"] > 1.5
    assert payload["verdict"] == "DRIFT_ALERT"


@pytest.mark.skipif(not _dataset_available(), reason="UCI Bank Marketing not downloaded yet")
def test_leakage_guard_and_chronological_order() -> None:
    df = load_bank_marketing(csv_path_in(REPO_ROOT / "data"))
    assert len(df) == 41_188
    assert "duration" not in df.columns
    assert "duration" not in ALL_FEATURES
    assert df["ym"].iloc[0] == "2008-05"
    assert df["ym"].iloc[-1] == "2010-11"
    batches = build_chronological_batches(df, min_rows=250)
    assert len(batches) == 18
    assert sum(len(b.frame) for b in batches) == 41_188


@pytest.mark.skipif(not _dataset_available(), reason="UCI Bank Marketing not downloaded yet")
def test_reproducibility_against_committed_metrics() -> None:
    """Verify key headline policies and joint-shift stress test match committed results/metrics.json."""
    assert RESULTS_JSON.exists(), "results/metrics.json must be committed"
    committed = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    committed_policies = {p["name"]: p for p in committed["policies"]}

    df = load_bank_marketing(csv_path_in(REPO_ROOT / "data"))
    batches = build_chronological_batches(df, min_rows=250)

    for spec in (
        PolicySpec("static", "Static", "none", "expanding", False),
        PolicySpec("psi_expanding_ungated", "PSI ungated", "psi", "expanding", False),
        PolicySpec("perf_cal_expanding_gated", "Delayed cal + gate", "perf_cal", "expanding", True),
    ):
        summary, _, _, _ = evaluate_policy(batches, spec, init_end=3, label_delay_batches=1, seed=0)
        ref_pol = committed_policies[spec.name]
        assert abs(summary["promotions"] - ref_pol["promotions"]) <= 1
        assert abs(summary["brier"] - ref_pol["brier"]) < 0.005
        assert abs(summary["gross_value_eur"] - ref_pol["gross_value_eur"]) <= 2500.0

    # Verify the promotion gate strictly beats ungated PSI on net value and fewer deployments
    assert (
        committed_policies["perf_cal_expanding_gated"]["net_value_eur_at_500_deploy"]
        > committed_policies["psi_expanding_ungated"]["net_value_eur_at_500_deploy"]
    )
    assert (
        committed_policies["perf_cal_expanding_gated"]["promotions"]
        < committed_policies["psi_expanding_ungated"]["promotions"]
    )

    # Verify synthetic joint-shift stress test matches committed numbers
    ref_df = pd.concat([b.frame for b in batches[:3]], ignore_index=True)
    js = run_joint_shift_stress_test(ref_df, seed=42)
    c_js = committed["joint_shift_stress_test"]
    assert abs(js["joint_shift_trap"]["max_psi"] - c_js["joint_shift_trap"]["max_psi"]) < 1e-6
    assert abs(js["joint_shift_trap"]["domain_classifier_auc"] - c_js["joint_shift_trap"]["domain_classifier_auc"]) < 0.02
    assert js["joint_shift_trap"]["max_psi"] < 0.01
    assert js["joint_shift_trap"]["domain_classifier_auc"] > 0.90
