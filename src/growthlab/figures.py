"""Pure-SVG publication-grade chart generator (zero external plotting dependencies)."""

from __future__ import annotations

import math
from pathlib import Path

BG = "#ffffff"
TEXT = "#111827"
MUTED = "#6b7280"
GRID = "#e5e7eb"
AXIS = "#374151"
BLUE = "#2563eb"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"
SLATE = "#475569"


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="{BG}"/>',
        f'<text x="48" y="34" font-family="Inter, -apple-system, Helvetica, Arial, sans-serif" font-size="16" font-weight="700" fill="{TEXT}">{_esc(title)}</text>',
        f'<text x="48" y="54" font-family="Inter, -apple-system, Helvetica, Arial, sans-serif" font-size="11.5" fill="{MUTED}">{_esc(subtitle)}</text>',
    ]


def _polyline(points: list[tuple[float, float]], color: str, width: float = 2.4, dash: str = "") -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{dash_attr} points="{pts}"/>'


def chart_retention_and_payback(summary: dict, out_path: Path) -> None:
    """Two-panel figure: (left) retention models, (right) cumulative net revenue vs CAC payback."""
    w, h = 920, 400
    parts = _svg_header(
        w,
        h,
        "Cohort Retention Models & Channel CAC Payback",
        "Shifted Beta-Geometric (sBG) vs. Weibull vs. Geometric survival (left) and 24-month payback by channel (right)",
    )

    # Panel 1: Retention curves
    x0, y0, pw, ph = 64, 88, 360, 240
    parts.append(f'<text x="{x0}" y="{y0 - 12}" font-family="Inter, Arial, sans-serif" font-size="12" font-weight="600" fill="{TEXT}">Monthly Plan Survival S(t)</text>')
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y0 + ph - tick * ph
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">{int(tick * 100)}%</text>')
    for m in (0, 6, 12, 18, 24):
        xx = x0 + (m / 24.0) * pw
        parts.append(f'<text x="{xx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">M{m}</text>')
    parts.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" stroke="{AXIS}" stroke-width="1.2"/>')

    rc = summary["retention_curves"]
    for key, color, dash, label, ly in [
        ("sbg", BLUE, "", "sBG (heterogeneous)", 102),
        ("weibull", TEAL, "6,3", "Weibull (k=0.68)", 118),
        ("geometric", RED, "3,3", "Geometric (constant churn)", 134),
    ]:
        pts = [(x0 + (m / 24.0) * pw, y0 + ph - val * ph) for m, val in zip(rc["months"], rc[key])]
        parts.append(_polyline(pts, color, 2.3, dash))
        parts.append(f'<line x1="{x0 + 185}" y1="{ly}" x2="{x0 + 205}" y2="{ly}" stroke="{color}" stroke-width="2.3" {"stroke-dasharray=" + repr(dash) if dash else ""}/>')
        parts.append(f'<text x="{x0 + 211}" y="{ly + 4}" font-family="Inter, Arial, sans-serif" font-size="10.5" fill="{TEXT}">{_esc(label)}</text>')

    # Panel 2: Cumulative net revenue per paid subscriber vs CAC
    rx0, ry0, rpw, rph = 508, 88, 360, 240
    parts.append(f'<text x="{rx0}" y="{ry0 - 12}" font-family="Inter, Arial, sans-serif" font-size="12" font-weight="600" fill="{TEXT}">24-Month Cumulative Net LTV vs. Paid CAC ($)</text>')
    econ = summary["channel_economics"]
    max_y = max(max(e["cumulative_net_per_paid"][:24]) for e in econ)
    max_y = max(max_y, max(e["cac_per_paid"] for e in econ)) * 1.12
    step = 20.0
    ymax = math.ceil(max_y / step) * step

    for val in range(0, int(ymax) + 1, int(step)):
        yy = ry0 + rph - (val / ymax) * rph
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rpw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{rx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">${val}</text>')
    for m in (1, 6, 12, 18, 24):
        xx = rx0 + ((m - 1) / 23.0) * rpw
        parts.append(f'<text x="{xx:.1f}" y="{ry0 + rph + 16}" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">M{m}</text>')
    parts.append(f'<line x1="{rx0}" y1="{ry0 + rph}" x2="{rx0 + rpw}" y2="{ry0 + rph}" stroke="{AXIS}" stroke-width="1.2"/>')

    colors = [TEAL, BLUE, AMBER]
    for idx, (e, color) in enumerate(zip(econ, colors)):
        cum = e["cumulative_net_per_paid"][:24]
        pts = [(rx0 + (i / 23.0) * rpw, ry0 + rph - (v / ymax) * rph) for i, v in enumerate(cum)]
        parts.append(_polyline(pts, color, 2.3))
        # CAC horizontal dashed line
        cac_y = ry0 + rph - (e["cac_per_paid"] / ymax) * rph
        parts.append(f'<line x1="{rx0}" y1="{cac_y:.1f}" x2="{rx0 + rpw}" y2="{cac_y:.1f}" stroke="{color}" stroke-width="1.3" stroke-dasharray="4,3" opacity="0.75"/>')
        pb = f'{e["payback_months"]:.1f}m' if e["payback_months"] is not None else ">36m"
        ly = 358 + idx * 14
        parts.append(f'<circle cx="{rx0 + 6}" cy="{ly - 3}" r="3.5" fill="{color}"/>')
        parts.append(
            f'<text x="{rx0 + 15}" y="{ly}" font-family="Inter, Arial, sans-serif" font-size="10.2" fill="{TEXT}">'
            f'{_esc(e["channel"])}: 24m LTV ${e["ltv_24m_per_paid"]:.1f} | CAC ${e["cac_per_paid"]:.1f} | Payback {pb}</text>'
        )

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def chart_cuped_comparison(summary: dict, out_path: Path) -> None:
    """Visualize Raw vs. CUPED 95% confidence intervals and theoretical variance reduction curve."""
    w, h = 920, 380
    cup = summary["paywall_cuped_experiment"]["cuped"]
    parts = _svg_header(
        w,
        h,
        "CUPED Variance Reduction on Annual-First Paywall Test",
        f"Pre-experiment engagement correlation rho = {cup['pre_post_corr']:.2f} cuts SE^2 by {cup['variance_reduction'] * 100:.1f}% ({cup['runtime_speedup']:.2f}x faster readout)",
    )

    # Left panel: 95% CI forest plot (Raw vs. CUPED)
    x0, y0, pw, ph = 90, 96, 350, 210
    parts.append(f'<text x="{x0}" y="{y0 - 14}" font-family="Inter, Arial, sans-serif" font-size="12" font-weight="600" fill="{TEXT}">90-Day Net Revenue Lift ($ / User, 95% CI)</text>')
    xmin, xmax = -0.15, 0.60
    for tick in (-0.15, 0.0, 0.15, 0.30, 0.45, 0.60):
        xx = x0 + ((tick - xmin) / (xmax - xmin)) * pw
        stroke = AXIS if tick == 0.0 else GRID
        sw = 1.5 if tick == 0.0 else 1.0
        dash = ' stroke-dasharray="4,3"' if tick == 0.0 else ""
        parts.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0 + ph}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        parts.append(f'<text x="{xx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">${tick:+.2f}</text>')

    rows = [
        ("Raw Welch", cup["raw"], SLATE, y0 + 62),
        ("CUPED", cup["cuped"], BLUE, y0 + 144),
    ]
    for label, res, color, yy in rows:
        x_lo = x0 + ((res["ci_low"] - xmin) / (xmax - xmin)) * pw
        x_hi = x0 + ((res["ci_high"] - xmin) / (xmax - xmin)) * pw
        x_pt = x0 + ((res["absolute_lift"] - xmin) / (xmax - xmin)) * pw
        parts.append(f'<text x="{x0 - 10}" y="{yy + 4}" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="11" font-weight="600" fill="{TEXT}">{label}</text>')
        parts.append(f'<line x1="{x_lo:.1f}" y1="{yy}" x2="{x_hi:.1f}" y2="{yy}" stroke="{color}" stroke-width="3.2"/>')
        parts.append(f'<line x1="{x_lo:.1f}" y1="{yy - 7}" x2="{x_lo:.1f}" y2="{yy + 7}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<line x1="{x_hi:.1f}" y1="{yy - 7}" x2="{x_hi:.1f}" y2="{yy + 7}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x_pt:.1f}" cy="{yy}" r="5.5" fill="{color}"/>')
        verdict = f'p = {res["p_value"]:.4f} ({"sig" if res["significant"] else "n.s."})'
        parts.append(f'<text x="{x_pt:.1f}" y="{yy - 14}" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="10.5" fill="{color}">{res["absolute_lift"]:+.2f} | {verdict}</text>')

    # Right panel: Theoretical sample size savings vs correlation rho
    rx0, ry0, rpw, rph = 520, 96, 350, 210
    parts.append(f'<text x="{rx0}" y="{ry0 - 14}" font-family="Inter, Arial, sans-serif" font-size="12" font-weight="600" fill="{TEXT}">Sample Size Saved vs. Pre-Experiment Correlation</text>')
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = ry0 + rph - tick * rph
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rpw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{rx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">{int(tick * 100)}%</text>')
    for r in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        xx = rx0 + r * rpw
        parts.append(f'<text x="{xx:.1f}" y="{ry0 + rph + 16}" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">{r:.1f}</text>')
    parts.append(f'<line x1="{rx0}" y1="{ry0 + rph}" x2="{rx0 + rpw}" y2="{ry0 + rph}" stroke="{AXIS}" stroke-width="1.2"/>')

    pts = [(rx0 + (i / 50.0) * rpw, ry0 + rph - ((i / 50.0) ** 2) * rph) for i in range(51)]
    parts.append(_polyline(pts, TEAL, 2.5))
    rho = abs(cup["pre_post_corr"])
    vr = cup["variance_reduction"]
    px = rx0 + rho * rpw
    py = ry0 + rph - vr * rph
    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{BLUE}"/>')
    parts.append(f'<text x="{px - 8:.1f}" y="{py - 10:.1f}" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="10.5" font-weight="600" fill="{BLUE}">This test: -{vr * 100:.1f}% N</text>')
    parts.append(f'<text x="{rx0 + rpw / 2:.1f}" y="{ry0 + rph + 36}" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="10.5" fill="{MUTED}">|Corr(X_pre, Y_post)|</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def chart_peeking_vs_sequential(summary: dict, out_path: Path) -> None:
    """Plot cumulative A/A false-positive rate over 14 daily peeks."""
    w, h = 760, 360
    pk = summary["peeking_study"]
    parts = _svg_header(
        w,
        h,
        "The Peeking Trap: Naive Daily Checks vs. O'Brien-Fleming Spending",
        f"{pk['n_simulations']} simulated A/A null experiments peeked daily over {pk['looks']} days (target alpha = {pk['alpha']:.2f})",
    )
    x0, y0, pw, ph = 66, 86, 640, 215
    ymax = max(0.30, math.ceil(pk["naive_final_fpr"] * 20) / 20.0 + 0.02)

    for i in range(7):
        val = ymax * i / 6.0
        yy = y0 + ph - (val / ymax) * ph
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">{val * 100:.0f}%</text>')

    # Nominal 5% line
    y5 = y0 + ph - (pk["alpha"] / ymax) * ph
    parts.append(f'<line x1="{x0}" y1="{y5:.1f}" x2="{x0 + pw}" y2="{y5:.1f}" stroke="{AXIS}" stroke-width="1.3" stroke-dasharray="5,3"/>')
    parts.append(f'<text x="{x0 + pw - 4}" y="{y5 - 6:.1f}" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="10" fill="{AXIS}">Nominal 5% alpha</text>')

    looks = pk["looks"]
    for day in range(1, looks + 1):
        xx = x0 + ((day - 1) / (looks - 1)) * pw
        parts.append(f'<text x="{xx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">D{day}</text>')
    parts.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" stroke="{AXIS}" stroke-width="1.2"/>')

    naive_pts = [(x0 + (i / (looks - 1)) * pw, y0 + ph - (v / ymax) * ph) for i, v in enumerate(pk["naive_fpr_by_look"])]
    obf_pts = [(x0 + (i / (looks - 1)) * pw, y0 + ph - (v / ymax) * ph) for i, v in enumerate(pk["obf_fpr_by_look"])]
    parts.append(_polyline(naive_pts, RED, 2.6))
    parts.append(_polyline(obf_pts, BLUE, 2.6))

    parts.append(f'<circle cx="{naive_pts[-1][0]:.1f}" cy="{naive_pts[-1][1]:.1f}" r="4.5" fill="{RED}"/>')
    parts.append(f'<text x="{naive_pts[-1][0] - 8:.1f}" y="{naive_pts[-1][1] - 10:.1f}" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="11" font-weight="700" fill="{RED}">Naive daily peeking: {pk["naive_final_fpr"] * 100:.1f}% FPR</text>')
    parts.append(f'<circle cx="{obf_pts[-1][0]:.1f}" cy="{obf_pts[-1][1]:.1f}" r="4.5" fill="{BLUE}"/>')
    parts.append(f'<text x="{obf_pts[-1][0] - 8:.1f}" y="{obf_pts[-1][1] + 18:.1f}" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="11" font-weight="700" fill="{BLUE}">O\'Brien-Fleming sequential: {pk["obf_final_fpr"] * 100:.1f}% FPR</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def chart_pricing_elasticity(summary: dict, out_path: Path) -> None:
    """Plot 24-month net LTV per installer across price changes and elasticities."""
    w, h = 760, 370
    ps = summary["pricing_sweep"]
    be = ps["breakeven_elasticity_plus20pct"]
    parts = _svg_header(
        w,
        h,
        "Paywall Pricing Sensitivity: 24-Month Net LTV per Installer",
        f"Search Ads baseline funnel | Exact breakeven elasticity for +20% price hike: epsilon* = {be:.2f}",
    )
    x0, y0, pw, ph = 66, 86, 620, 215

    curves = ps["curves"]
    all_vals = [v for pts in curves.values() for _, v in pts]
    ymin = math.floor(min(all_vals) * 10) / 10.0 - 0.1
    ymax = math.ceil(max(all_vals) * 10) / 10.0 + 0.1

    for i in range(6):
        val = ymin + (ymax - ymin) * i / 5.0
        yy = y0 + ph - ((val - ymin) / (ymax - ymin)) * ph
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">${val:.2f}</text>')

    # Vertical reference at 1.0x (current price)
    x_base = x0 + ((1.0 - 0.8) / 0.6) * pw
    parts.append(f'<line x1="{x_base:.1f}" y1="{y0}" x2="{x_base:.1f}" y2="{y0 + ph}" stroke="{AXIS}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x_base:.1f}" y="{y0 - 6}" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="10" fill="{AXIS}">Current Price (1.0x)</text>')

    for mult in (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4):
        xx = x0 + ((mult - 0.8) / 0.6) * pw
        pct = int(round((mult - 1.0) * 100))
        lbl = f"{pct:+d}%" if pct != 0 else "0%"
        parts.append(f'<text x="{xx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="10" fill="{MUTED}">{lbl}</text>')
    parts.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" stroke="{AXIS}" stroke-width="1.2"/>')

    palette = [TEAL, BLUE, AMBER, RED]
    for (eps_str, raw_pts), color in zip(curves.items(), palette):
        pts = [
            (x0 + ((m - 0.8) / 0.6) * pw, y0 + ph - ((v - ymin) / (ymax - ymin)) * ph)
            for m, v in raw_pts
        ]
        parts.append(_polyline(pts, color, 2.4))
        ex, ey = pts[-1]
        parts.append(f'<text x="{ex + 6:.1f}" y="{ey + 4:.1f}" font-family="Inter, Arial, sans-serif" font-size="10.5" font-weight="600" fill="{color}">e={eps_str}</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def generate_all_figures(summary: dict, out_dir: Path) -> list[Path]:
    """Write all 4 SVG figures to out_dir and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        (out_dir / "01_retention_payback.svg", chart_retention_and_payback),
        (out_dir / "02_cuped_variance_reduction.svg", chart_cuped_comparison),
        (out_dir / "03_peeking_vs_sequential.svg", chart_peeking_vs_sequential),
        (out_dir / "04_pricing_elasticity_ltv.svg", chart_pricing_elasticity),
    ]
    paths: list[Path] = []
    for path, fn in outputs:
        fn(summary, path)
        paths.append(path)
    return paths
