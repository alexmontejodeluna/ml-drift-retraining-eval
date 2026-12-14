"""Command-line interface for driftmon: download, run, report, plot, check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .data import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_chronological_batches,
    download_bank_marketing,
    load_bank_marketing,
)
from .drift import check_table_drift
from .plot import generate_overview_plot
from .policies import run_full_benchmark


def _cmd_download(args: argparse.Namespace) -> int:
    path = download_bank_marketing(data_dir=Path(args.data_dir), force=args.force)
    print(f"Verified dataset ready: {path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    csv_path = download_bank_marketing(data_dir=data_dir)
    df = load_bank_marketing(csv_path)
    batches = build_chronological_batches(df, min_rows=250)
    metrics, trace_df = run_full_benchmark(df, batches, init_end=3)

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    trace_path = out_dir / "per_batch_trace.csv"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    trace_df.to_csv(trace_path, index=False)
    print(f"Wrote {metrics_path} and {trace_path}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    metrics_path = Path(args.results_dir) / "metrics.json"
    if not metrics_path.exists():
        print(f"Missing {metrics_path}. Run `driftmon run` first.", file=sys.stderr)
        return 1
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    print("Policy summary (15 live batches, 22,366 contacts, 1-batch label delay):")
    header = f"{'Policy':44s} {'Trig':>4s} {'Prom':>4s} {'PR-AUC':>7s} {'Brier':>7s} {'ECE':>6s} {'Calls':>6s} {'Gross €':>9s} {'Net €':>9s}"
    print(header)
    print("-" * len(header))
    for p in m["policies"]:
        print(
            f"{p['label']:44s} {p['triggers']:4d} {p['promotions']:4d} "
            f"{p['pr_auc']:7.3f} {p['brier']:7.4f} {p['ece']:6.4f} {p['calls']:6d} "
            f"{p['gross_value_eur']:9,.0f} {p['net_value_eur_at_500_deploy']:9,.0f}"
        )
    js = m["joint_shift_stress_test"]
    print("\nSynthetic marginal-preserving joint-shift stress test:")
    print(
        f"  Clean control   : max_PSI={js['clean_control']['max_psi']:.4f} | "
        f"max_|d_rho|={js['clean_control']['max_abs_spearman_delta']:.3f} | "
        f"domain_AUC={js['clean_control']['domain_classifier_auc']:.3f} | "
        f"verdict={js['clean_control']['verdict']}"
    )
    print(
        f"  Joint-shift trap: max_PSI={js['joint_shift_trap']['max_psi']:.4f} | "
        f"max_|d_rho|={js['joint_shift_trap']['max_abs_spearman_delta']:.3f} | "
        f"domain_AUC={js['joint_shift_trap']['domain_classifier_auc']:.3f} | "
        f"verdict={js['joint_shift_trap']['verdict']}"
    )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    out = generate_overview_plot(
        metrics_path=results_dir / "metrics.json",
        trace_path=results_dir / "per_batch_trace.csv",
        output_path=Path(args.output),
    )
    print(f"Wrote chart: {out}")
    return 0


def _print_check_summary(report: dict) -> None:
    uni = report["univariate"]
    cv = report["cross_variable"]
    print(f"Rows: reference={report['rows']['reference']:,}, current={report['rows']['current']:,}")
    print(f"Verdict: {report['verdict']}")
    print(
        f"Univariate: max_PSI={uni['max_psi']:.4f} ({uni['top_psi_feature']}), "
        f"features_ge_0.20={uni['features_psi_ge_020']}"
    )
    print(
        f"Cross-variable: max_|d_Spearman|={cv['numeric_spearman']['max_abs_delta']:.4f}, "
        f"max_|d_CramersV|={cv['categorical_cramers_v']['max_abs_delta']:.4f}, "
        f"domain_AUC={cv['domain_classifier_auc']:.4f}"
    )
    if cv["numeric_spearman"]["top_pairs"]:
        p0 = cv["numeric_spearman"]["top_pairs"][0]
        print(
            f"Top numeric pair shift: {p0['col_a']} x {p0['col_b']} "
            f"({p0['ref_spearman']:+.3f} -> {p0['cur_spearman']:+.3f}, |delta|={p0['abs_delta']:.3f})"
        )
    if cv["categorical_cramers_v"]["top_pairs"]:
        c0 = cv["categorical_cramers_v"]["top_pairs"][0]
        print(
            f"Top categorical pair shift: {c0['col_a']} x {c0['col_b']} "
            f"({c0['ref_cramers_v']:.3f} -> {c0['cur_cramers_v']:.3f}, |delta|={c0['abs_delta']:.3f})"
        )
    if report["reasons"]:
        print("Triggers: " + "; ".join(report["reasons"]))


def _cmd_check(args: argparse.Namespace) -> int:
    ref_df = pd.read_csv(args.reference, sep=args.sep)
    cur_df = pd.read_csv(args.current, sep=args.sep)
    report = check_table_drift(
        ref_df,
        cur_df,
        target_col=args.target,
        pred_col=args.pred_col,
        seed=0,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_check_summary(report)
    if args.fail_on_alert and report["verdict"] == "DRIFT_ALERT":
        return 2
    return 0


def _cmd_check_bank(args: argparse.Namespace) -> int:
    csv_path = download_bank_marketing(data_dir=Path(args.data_dir))
    df = load_bank_marketing(csv_path)
    ref_df = df[df["ym"] <= args.ref_end].reset_index(drop=True)
    cur_df = df[df["ym"] >= args.cur_start].reset_index(drop=True)
    report = check_table_drift(
        ref_df,
        cur_df,
        num_cols=NUMERIC_FEATURES,
        cat_cols=CATEGORICAL_FEATURES,
        target_col="target",
        seed=0,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_check_summary(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="driftmon",
        description="Local CPU ML drift monitoring (univariate + cross-variable) and retraining benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download UCI Bank Marketing and verify SHA-256.")
    p_dl.add_argument("--data-dir", default="data")
    p_dl.add_argument("--force", action="store_true")
    p_dl.set_defaults(func=_cmd_download)

    p_run = sub.add_parser("run", help="Run the full benchmark and write results/metrics.json.")
    p_run.add_argument("--data-dir", default="data")
    p_run.add_argument("--results-dir", default="results")
    p_run.set_defaults(func=_cmd_run)

    p_rep = sub.add_parser("report", help="Print a summary table from results/metrics.json.")
    p_rep.add_argument("--results-dir", default="results")
    p_rep.set_defaults(func=_cmd_report)

    p_plt = sub.add_parser("plot", help="Generate assets/drift_retraining_overview.png from results.")
    p_plt.add_argument("--results-dir", default="results")
    p_plt.add_argument("--output", default="assets/drift_retraining_overview.png")
    p_plt.set_defaults(func=_cmd_plot)

    p_chk = sub.add_parser("check", help="Check univariate + cross-variable drift on any two CSV files.")
    p_chk.add_argument("reference", help="Path to reference CSV file.")
    p_chk.add_argument("current", help="Path to current/production CSV file.")
    p_chk.add_argument("--sep", default=",", help="CSV delimiter (default ',').")
    p_chk.add_argument("--target", default=None, help="Optional binary target column (0/1).")
    p_chk.add_argument("--pred-col", default=None, help="Optional predicted probability column.")
    p_chk.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_chk.add_argument("--fail-on-alert", action="store_true", help="Exit with code 2 on DRIFT_ALERT.")
    p_chk.set_defaults(func=_cmd_check)

    p_cb = sub.add_parser("check-bank", help="Run drift check between two calendar periods of UCI Bank Marketing.")
    p_cb.add_argument("--data-dir", default="data")
    p_cb.add_argument("--ref-end", default="2008-07")
    p_cb.add_argument("--cur-start", default="2009-06")
    p_cb.add_argument("--json", action="store_true")
    p_cb.set_defaults(func=_cmd_check_bank)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
