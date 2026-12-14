"""Generate publication-grade visualisations from reproducible benchmark outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_overview_plot(
    metrics_path: Path,
    trace_path: Path,
    output_path: Path,
) -> Path:
    """Create a 2-panel engineering overview chart directly from committed metrics & trace."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    trace = pd.read_csv(trace_path)

    policies = {p["name"]: p for p in metrics["policies"]}
    q_vals = [
        policies["quarterly_p0_ungated"]["net_value_eur_at_500_deploy"],
        policies["quarterly_p1_ungated"]["net_value_eur_at_500_deploy"],
        policies["quarterly_p2_ungated"]["net_value_eur_at_500_deploy"],
    ]
    q_med = float(np.median(q_vals))
    q_min, q_max = float(min(q_vals)), float(max(q_vals))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 6.6), gridspec_kw={"width_ratios": [1.08, 1.12]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ---- Panel A: Net campaign value (€) after €500/deploy + deployment counts ----
    labels = [
        "Static\n(0 deploys)",
        f"Univariate PSI ≥ 0.20\nungated ({policies['psi_expanding_ungated']['promotions']} deploys)",
        "Fixed every 3 batches\nungated (3 start dates)",
        f"Delayed cal + gate\nsliding-3 ({policies['perf_cal_sliding3_gated']['promotions']} deploys)",
        f"Delayed cal + gate\nexpanding ({policies['perf_cal_expanding_gated']['promotions']} deploys)",
    ]
    values = [
        policies["static"]["net_value_eur_at_500_deploy"],
        policies["psi_expanding_ungated"]["net_value_eur_at_500_deploy"],
        q_med,
        policies["perf_cal_sliding3_gated"]["net_value_eur_at_500_deploy"],
        policies["perf_cal_expanding_gated"]["net_value_eur_at_500_deploy"],
    ]
    colors = ["#94A3B8", "#DC2626", "#F59E0B", "#3B82F6", "#0F766E"]
    y_pos = np.arange(len(labels))

    bars = ax1.barh(y_pos, values, height=0.58, color=colors, edgecolor="none", zorder=3)
    # Show start-month range errorbar for quarterly schedule
    ax1.errorbar(
        [q_med],
        [2],
        xerr=[[q_med - q_min], [q_max - q_med]],
        fmt="none",
        ecolor="#92400E",
        elinewidth=2.2,
        capsize=5,
        zorder=4,
    )

    ax1.axvline(0, color="#64748B", linewidth=1.0, zorder=2)
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.8, fontweight="normal")
    ax1.set_xlabel("Net campaign value (EUR, after €500/deploy & €100/rejected eval)", fontsize=9.8)
    ax1.set_title("A. Retraining policies on 22,366 live contacts (2008–2010)", fontsize=11.5, fontweight="bold", pad=12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    xmax = max(max(values), q_max) * 1.32
    ax1.set_xlim(-3000, xmax)

    for i, (bar, val) in enumerate(zip(bars, values)):
        if i == 2:
            txt = f"€{q_med:,.0f}\n(€{q_min/1000:.1f}k–€{q_max/1000:.1f}k)"
            x_txt = q_max + 850
        else:
            txt = f"-€{abs(val):,.0f}" if val < 0 else f"€{val:,.0f}"
            x_txt = max(val, 0) + 850
        ax1.text(x_txt, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=9.2, fontweight="bold")

    # ---- Panel B: Cumulative gross campaign value across the 15 chronological batches ----
    series_cfg = [
        ("perf_cal_expanding_gated", "Delayed cal + holdout gate (3 deploys)", "#0F766E", 2.6, "-"),
        ("perf_cal_sliding3_gated", "Delayed cal + gate, sliding-3 (4 deploys)", "#3B82F6", 2.0, "--"),
        ("psi_expanding_ungated", "Univariate PSI ≥ 0.20, ungated (14 deploys)", "#DC2626", 2.3, "-"),
        ("static", "Static 2008 model (0 deploys)", "#64748B", 1.8, ":"),
    ]
    x_labels = None
    may_idx = None
    for pname, lbl, col, lw, ls in series_cfg:
        sub = trace[trace["policy"] == pname].sort_values("batch_index")
        cum = sub["gross_value_eur"].cumsum().to_numpy() / 1000.0
        xs = np.arange(len(sub))
        if x_labels is None:
            x_labels = sub["batch_label"].tolist()
            if "2009-05" in x_labels:
                may_idx = x_labels.index("2009-05")
        ax2.plot(xs, cum, label=lbl, color=col, linewidth=lw, linestyle=ls, marker="o", markersize=4, zorder=4)
        # Mark promoted batches for the gated expanding model
        if pname == "perf_cal_expanding_gated":
            prom_mask = (sub["action"] == "promoted").to_numpy()
            ax2.scatter(
                xs[prom_mask],
                cum[prom_mask],
                s=64,
                facecolor="#FFFFFF",
                edgecolor="#0F766E",
                linewidth=2.0,
                zorder=6,
                label="Gate-approved deploy (expanding)",
            )

    if may_idx is not None:
        ax2.axvspan(may_idx - 0.35, may_idx + 0.35, color="#FEE2E2", alpha=0.65, zorder=1)
        psi_sub = trace[trace["policy"] == "psi_expanding_ungated"].sort_values("batch_index")
        psi_may_val = float(psi_sub.iloc[may_idx]["gross_value_eur"])
        psi_may_cum = float(psi_sub["gross_value_eur"].cumsum().iloc[may_idx]) / 1000.0
        psi_may_txt = f"-€{abs(psi_may_val):,.0f}" if psi_may_val < 0 else f"€{psi_may_val:,.0f}"
        ax2.annotate(
            f"2009-05 blowup\nUngated PSI: {psi_may_txt}\nHoldout gate blocks retrain",
            xy=(may_idx, psi_may_cum),
            xytext=(may_idx + 1.3, psi_may_cum - 1.5),
            fontsize=8.6,
            fontweight="bold",
            color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3),
            zorder=7,
        )

    ax2.axhline(0, color="#64748B", linewidth=0.9, zorder=2)
    ax2.grid(True, linestyle="--", alpha=0.38, color="#CBD5E1", zorder=0)
    assert x_labels is not None
    tick_idx = list(range(0, len(x_labels), 2))
    ax2.set_xticks(tick_idx)
    ax2.set_xticklabels([x_labels[i].split("..")[0] for i in tick_idx], rotation=32, ha="right", fontsize=8.8)
    ax2.set_ylabel("Cumulative gross campaign value (k EUR)", fontsize=9.8)
    ax2.set_xlabel("Production batch (chronological, 1-batch label delay)", fontsize=9.8)
    ax2.set_title("B. Cumulative value over time & May 2009 gate save", fontsize=11.5, fontweight="bold", pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")

    # ---- Footer callout with exact joint-shift & data provenance summary ----
    js = metrics["joint_shift_stress_test"]
    jt = js["joint_shift_trap"]
    jc = js["clean_control"]
    fig.suptitle(
        "When should you retrain a production ML model? (UCI Bank Marketing, 41,188 real records)",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    footer = (
        f"Cross-variable stress test (synthetic permutation preserving every column's histogram): "
        f"univariate max PSI = {jt['max_psi']:.3f} (identical to clean {jc['max_psi']:.3f}, blind)\n"
        f"Spearman max |Δρ| = {jt['max_abs_spearman_delta']:.2f}, Cramér's V (job × education) "
        f"{jc['job_education_cramers_v']:.2f} → {jt['job_education_cramers_v']:.2f}, "
        f"Domain AUC = {jt['domain_classifier_auc']:.3f} (caught)  ·  "
        f"Leakage guard: duration dropped · €40 margin / €8 call (p* = 0.20) · Alejandro Montejo de Luna"
    )
    fig.text(
        0.5,
        0.014,
        footer,
        ha="center",
        va="bottom",
        fontsize=8.5,
        linespacing=1.4,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    plt.tight_layout(rect=[0.0, 0.088, 1.0, 0.935])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)
    return output_path
