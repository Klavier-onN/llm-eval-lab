"""Zero-dependency pure SVG charts with solid white backgrounds for dark-mode safety."""

from __future__ import annotations

from html import escape

import pandas as pd

from .judge import JudgeAudit
from .router import CascadePoint
from .stats import PairedComparison

FONT = "'SF Pro Text', 'Helvetica Neue', Arial, sans-serif"


def _svg_open(width: int, height: int, aria: str) -> list[str]:
    return [
        (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="{escape(aria)}" '
        f'style="max-width:{width}px;font-family:{FONT}">'),
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]


def paired_diff_chart(comparisons: list[PairedComparison], mde_pp: float) -> str:
    """Horizontal forest plot of paired accuracy lifts (pp) vs baseline with 95% CI and MDE."""
    width = 740
    row_h = 40
    top, bottom = 52, 42
    left, right = 180, 120
    height = top + bottom + max(len(comparisons), 1) * row_h

    lo_vals = [c.ci_lo_pp for c in comparisons] + [-mde_pp, 0.0]
    hi_vals = [c.ci_hi_pp for c in comparisons] + [mde_pp, 0.0]
    xmin = min(lo_vals) - 2.0
    xmax = max(hi_vals) + 2.0
    plot_w = width - left - right

    def sx(val: float) -> float:
        return left + (val - xmin) / (xmax - xmin) * plot_w

    parts = _svg_open(width, height, "Paired accuracy lift vs baseline (95% Bootstrap CI)")
    parts.append(
        '<text x="20" y="24" font-size="13.5" font-weight="700" fill="#111827">'
        "Paired Accuracy Lift vs Baseline (pp, 95% Bootstrap CI)</text>"
    )
    parts.append(
        f'<text x="20" y="40" font-size="10.5" fill="#6b7280">'
        f"Shaded band = ±{mde_pp:.1f}pp MDE (80% power) · Green = significant after Holm</text>"
    )

    # Shaded MDE band around 0
    x_mde_l, x_mde_r = sx(-mde_pp), sx(mde_pp)
    parts.append(
        f'<rect x="{x_mde_l:.1f}" y="{top - 6}" width="{x_mde_r - x_mde_l:.1f}" '
        f'height="{height - top - bottom + 12}" fill="#f3f4f6"/>'
    )
    x0 = sx(0.0)
    parts.append(
        f'<line x1="{x0:.1f}" y1="{top - 6}" x2="{x0:.1f}" y2="{height - bottom + 6}" '
        f'stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )

    for idx, comp in enumerate(comparisons):
        y = top + idx * row_h + row_h / 2
        color = "#059669" if comp.significant_holm else "#6b7280"
        x_lo, x_pt, x_hi = sx(comp.ci_lo_pp), sx(comp.diff_pp), sx(comp.ci_hi_pp)
        parts.append(
            f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" font-size="11.5" '
            f'fill="#1f2937">{escape(comp.candidate)}</text>'
        )
        parts.append(
            f'<line x1="{x_lo:.1f}" y1="{y:.1f}" x2="{x_hi:.1f}" y2="{y:.1f}" '
            f'stroke="{color}" stroke-width="2.6"/>'
        )
        parts.append(f'<circle cx="{x_pt:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
        label = f"{comp.diff_pp:+.1f}pp (p={comp.p_holm:.3g})"
        parts.append(
            f'<text x="{width - right + 10}" y="{y + 4:.1f}" font-size="10.5" '
            f'fill="{color}">{escape(label)}</text>'
        )

    # X axis ticks
    ticks = [xmin, 0.0, xmax]
    for tv in ticks:
        tx = sx(tv)
        parts.append(
            f'<text x="{tx:.1f}" y="{height - 14}" text-anchor="middle" font-size="10" '
            f'fill="#6b7280">{tv:+.1f}pp</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def pareto_cascade_chart(
    summary: pd.DataFrame,
    sweep: list[CascadePoint],
    recommended: CascadePoint,
) -> str:
    """Scatter of single systems + cascade routing trade-off curve (cost vs accuracy)."""
    width, height = 740, 360
    left, right, top, bottom = 70, 175, 52, 52
    plot_w = width - left - right
    plot_h = height - top - bottom

    costs = list(summary["cost_per_1k_usd"]) + [p.cost_per_1k_usd for p in sweep]
    accs = [a * 100.0 for a in summary["accuracy"]] + [p.accuracy * 100.0 for p in sweep]
    c_max = max(costs) * 1.12 or 1.0
    a_min = max(0.0, min(accs) - 5.0)
    a_max = min(100.0, max(accs) + 4.0)

    def sx(cost: float) -> float:
        return left + (cost / c_max) * plot_w

    def sy(acc_pct: float) -> float:
        return top + plot_h - ((acc_pct - a_min) / (a_max - a_min)) * plot_h

    parts = _svg_open(width, height, "Cost vs accuracy Pareto frontier and cascade routing")
    parts.append(
        '<text x="20" y="24" font-size="13.5" font-weight="700" fill="#111827">'
        "Cost vs Accuracy: Single Models vs Confidence/Schema Cascade</text>"
    )
    parts.append(
        '<text x="20" y="40" font-size="10.5" fill="#6b7280">'
        "Dashed line = cascade sweep (cheap → frontier) · Star = recommended operating point</text>"
    )

    # Grid & axes
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = top + frac * plot_h
        val = a_max - frac * (a_max - a_min)
        parts.append(
            f'<line x1="{left}" y1="{gy:.1f}" x2="{width - right}" y2="{gy:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="10" '
            f'fill="#6b7280">{val:.0f}%</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" '
        f'stroke="#9ca3af" stroke-width="1.2"/>'
    )
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = left + frac * plot_w
        parts.append(
            f'<text x="{gx:.1f}" y="{height - 28}" text-anchor="middle" font-size="10" '
            f'fill="#6b7280">${frac * c_max:.2f}</text>'
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" '
        f'font-size="11" fill="#374151">Cost per 1,000 calls (USD)</text>'
    )

    # Cascade curve
    sorted_sweep = sorted(sweep, key=lambda p: p.cost_per_1k_usd)
    pts = " ".join(f"{sx(p.cost_per_1k_usd):.1f},{sy(p.accuracy * 100.0):.1f}" for p in sorted_sweep)
    parts.append(
        f'<polyline fill="none" stroke="#2563eb" stroke-width="2.2" '
        f'stroke-dasharray="5 3" points="{pts}"/>'
    )

    # Single systems
    for _, row in summary.iterrows():
        cx = sx(float(row["cost_per_1k_usd"]))
        cy = sy(float(row["accuracy"]) * 100.0)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#1f2937"/>')
        parts.append(
            f'<text x="{cx + 8:.1f}" y="{cy + 4:.1f}" font-size="10.2" '
            f'fill="#1f2937">{escape(str(row["system_id"]))}</text>'
        )

    # Recommended cascade point
    rx = sx(recommended.cost_per_1k_usd)
    ry = sy(recommended.accuracy * 100.0)
    parts.append(
        f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="6.5" fill="#059669" '
        f'stroke="#ffffff" stroke-width="2"/>'
    )
    parts.append(
        f'<text x="{rx + 10:.1f}" y="{ry - 8:.1f}" font-size="10.5" font-weight="700" '
        f'fill="#059669">Cascade (τ={recommended.threshold:.2f}, '
        f"-{recommended.cost_saving_vs_strong_pct:.0f}% cost)</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def judge_calibration_chart(audit: JudgeAudit) -> str:
    """Bar/interval comparison: Raw LLM Judge vs Rogan-Gladen Calibrated vs Human Gold."""
    width, height = 740, 210
    left, right, top, _bottom = 195, 110, 52, 34
    plot_w = width - left - right
    rows = [
        ("Raw LLM Judge", audit.raw_judge_rate * 100.0, None, None, "#dc2626"),
        (
            "Calibrated (Rogan-Gladen)",
            audit.calibrated_rate * 100.0,
            audit.calibrated_ci_lo * 100.0,
            audit.calibrated_ci_hi * 100.0,
            "#2563eb",
        ),
        ("Human Gold Rate", audit.true_gold_rate * 100.0, None, None, "#059669"),
    ]

    def sx(pct: float) -> float:
        return left + (pct / 100.0) * plot_w

    parts = _svg_open(width, height, "LLM-as-a-Judge bias calibration vs human gold")
    parts.append(
        '<text x="20" y="24" font-size="13.5" font-weight="700" fill="#111827">'
        "LLM-as-a-Judge Calibration Audit (vs Human Gold)</text>"
    )
    parts.append(
        f'<text x="20" y="40" font-size="10.5" fill="#6b7280">'
        f"N={audit.n_gold} gold · Cohen's κ={audit.cohens_kappa:.2f} · "
        f"Position Bias Flip={audit.position_flip_rate * 100:.1f}%</text>"
    )

    row_h = 38
    for idx, (label, val, lo, hi, color) in enumerate(rows):
        y = top + idx * row_h + 18
        parts.append(
            f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" font-size="11.5" '
            f'fill="#1f2937">{escape(label)}</text>'
        )
        bar_w = sx(val) - left
        parts.append(
            f'<rect x="{left}" y="{y - 9:.1f}" width="{bar_w:.1f}" height="18" '
            f'rx="3" fill="{color}" fill-opacity="0.82"/>'
        )
        if lo is not None and hi is not None:
            parts.append(
                f'<line x1="{sx(lo):.1f}" y1="{y:.1f}" x2="{sx(hi):.1f}" y2="{y:.1f}" '
                f'stroke="#1e3a8a" stroke-width="2.2"/>'
            )
        parts.append(
            f'<text x="{sx(val) + 8:.1f}" y="{y + 4:.1f}" font-size="11" font-weight="600" '
            f'fill="{color}">{val:.1f}%</text>'
        )
    parts.append("</svg>")
    return "".join(parts)
