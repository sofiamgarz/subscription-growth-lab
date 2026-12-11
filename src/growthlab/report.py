"""Pipeline runner that writes structured JSON summaries and SVG charts."""

from __future__ import annotations

import json
from pathlib import Path

from growthlab.figures import generate_all_figures
from growthlab.scenarios import run_all_studies


def run_pipeline(
    results_dir: Path,
    figures_dir: Path,
    seed: int = 42,
) -> dict:
    """Execute all studies, persist results/summary.json, and render SVG figures."""
    summary = run_all_studies(seed=seed)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    generate_all_figures(summary, figures_dir)
    return summary


def format_terminal_report(summary: dict) -> str:
    """Render a compact text table of headline metrics."""
    lines = ["=== Subscription Growth & Experimentation Lab ===", ""]
    lines.append("1. Channel Unit Economics (sBG Retention, 24-Month Horizon)")
    for ch in summary["channel_economics"]:
        pb = f"{ch['payback_months']:.1f} mo" if ch["payback_months"] is not None else ">36 mo"
        lines.append(
            f"  - {ch['channel']:<14} | Conv {ch['install_to_paid']*100:4.2f}% "
            f"| CAC/Paid ${ch['cac_per_paid']:5.1f} | 24m LTV ${ch['ltv_24m_per_paid']:5.1f} "
            f"| LTV/CAC {ch['ltv_to_cac_24m']:.2f}x | Payback {pb}"
        )

    cup = summary["paywall_cuped_experiment"]["cuped"]
    lines.extend([
        "",
        "2. Experiment A: Annual-First Paywall (CUPED Variance Reduction)",
        f"  - Raw Welch : lift {cup['raw']['absolute_lift']:+.3f} USD ({cup['raw']['relative_lift']*100:+.2f}%), p = {cup['raw']['p_value']:.4f} -> {summary['paywall_cuped_experiment']['decision_without_cuped']}",
        f"  - CUPED     : lift {cup['cuped']['absolute_lift']:+.3f} USD ({cup['cuped']['relative_lift']*100:+.2f}%), p = {cup['cuped']['p_value']:.4f} -> {summary['paywall_cuped_experiment']['decision_with_cuped']}",
        f"  - Efficiency: rho = {cup['pre_post_corr']:.3f}, variance cut {cup['variance_reduction']*100:.1f}%, speedup {cup['runtime_speedup']:.2f}x",
    ])

    srm = summary["srm_trap_experiment"]
    lines.extend([
        "",
        "3. Experiment B: Onboarding Redesign (SRM Guardrail Trap)",
        f"  - Logged traffic : control={srm['srm']['observed'][0]}, treatment={srm['srm']['observed'][1]} (SRM p = {srm['srm']['p_value']:.2e})",
        f"  - Naive test     : lift {srm['naive_conversion_test']['relative_lift']*100:+.2f}%, p = {srm['naive_conversion_test']['p_value']:.4f} -> {srm['decision_naive']}",
        f"  - Guardrail      : {srm['decision_with_srm_guardrail']}",
    ])

    pk = summary["peeking_study"]
    lines.extend([
        "",
        "4. Peeking Trap vs. O'Brien-Fleming Sequential Spending (2,000 A/A sims, 14 daily looks)",
        f"  - Naive daily peeking FPR : {pk['naive_final_fpr']*100:.2f}%",
        f"  - O'Brien-Fleming FPR     : {pk['obf_final_fpr']*100:.2f}%",
    ])

    be = summary["pricing_sweep"]["breakeven_elasticity_plus20pct"]
    lines.extend([
        "",
        f"5. Pricing Elasticity Breakeven (+20% Price Hike): epsilon* = {be:.3f}",
    ])
    return "\n".join(lines)
