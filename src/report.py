"""Render a self-contained single-page HTML evaluation report."""

from __future__ import annotations

from html import escape

import pandas as pd

from .diagnostics import diagnostics_html
from .judge import JudgeAudit
from .router import CascadePoint
from .stats import PairedComparison


def render_html_report(
    summary: pd.DataFrame,
    comparisons: list[PairedComparison],
    mde_pp: float,
    judge: JudgeAudit | None,
    recommended: CascadePoint,
    pareto_ids: list[str],
    charts: dict[str, str],
    data_label: str,
    diagnostics: dict | None = None,
    audit_summary: dict | None = None,
) -> str:
    summary_rows = []
    for _, r in summary.iterrows():
        sid = str(r["system_id"])
        badge = " ★ Pareto" if sid in pareto_ids else ""
        summary_rows.append(
            "<tr>"
            f"<td><strong>{escape(sid)}</strong>{badge}</td>"
            f"<td>{r['accuracy'] * 100:.1f}%</td>"
            f"<td>{r['schema_pass_rate'] * 100:.1f}%</td>"
            f"<td>{r['latency_p50_ms']:.0f} / {r['latency_p95_ms']:.0f} ms</td>"
            f"<td>${r['cost_per_1k_usd']:.2f}</td>"
            "</tr>"
        )

    comp_rows = []
    for c in comparisons:
        sig = "Yes" if c.significant_holm else "No"
        comp_rows.append(
            "<tr>"
            f"<td>{escape(c.candidate)}</td>"
            f"<td>{c.diff_pp:+.2f}pp</td>"
            f"<td>[{c.ci_lo_pp:+.2f}, {c.ci_hi_pp:+.2f}]</td>"
            f"<td>{c.discordant_cand_wins} / {c.discordant_base_wins}</td>"
            f"<td>{c.p_holm:.4g}</td>"
            f"<td><strong>{sig}</strong></td>"
            "</tr>"
        )

    audit_section = (
        f"""  <h2>3. LLM-as-a-Judge 偏差审计与 Rogan-Gladen 校准</h2>
  <p>在 {judge.n_gold} 条审计标签上，Judge 原始通过率为 <strong>{judge.raw_judge_rate * 100:.1f}%</strong>
     （标签正例率为 {judge.true_gold_rate * 100:.1f}%），Cohen's κ = <strong>{judge.cohens_kappa:.2f}</strong>，
     A/B 顺序互换位置翻转率为 <strong>{judge.position_flip_rate * 100:.1f}%</strong>。
     同样本拟合，仅用于展示。经 Rogan-Gladen 校正后估计值为 <strong>{judge.calibrated_rate * 100:.1f}%</strong>
     （95% CI [{judge.calibrated_ci_lo * 100:.1f}%, {judge.calibrated_ci_hi * 100:.1f}%]）。</p>
  <div class="chart">{charts["judge_calibration"]}</div>

"""
        if judge
        else "<p>未提供裁判审计数据。</p>"
    )
    if audit_summary:
        a = audit_summary
        corrected = a["heldout_calibrated"]
        estimate = "校准样本类别不足或判别能力过低" if corrected is None else f"{corrected:.1%}"
        audit_section = f"""<h2>3. 双向裁判与留出验证</h2>
        <p>共 {int(a["n"])} 对，κ = {a["kappa"]:.3f}，换序翻转率 {a["position_flip_rate"]:.1%}。
        留出集候选胜率由 {a["heldout_raw"]:.1%} 校准为 {estimate}，人工胜率 {a["heldout_gold"]:.1%}。</p>"""
    decision = f"""  <div class="callout">
    <strong>核心决策结论：</strong>在保证保留 <strong>{recommended.accuracy_retained_pct:.1f}%</strong> 后备配置准确率的前提下，
    使用 Schema + 置信度级联路由（τ = {recommended.threshold:.2f}，仅升级 {recommended.escalation_rate * 100:.1f}% 请求）可将每千次调用成本降至
    <strong>${recommended.cost_per_1k_usd:.2f}</strong>，较全量后备配置节省 <strong>{recommended.cost_saving_vs_strong_pct:.1f}%</strong>。
  </div>

"""
    if summary["cost_per_1k_usd"].max() == 0:
        decision = "<p>本次各配置计价均为零，不估计成本节省比例。请比较准确率和延迟。</p>"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>LLM / Agent 统计评测与成本路由决策报告</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", Arial, sans-serif;
           max-width: 920px; margin: 28px auto; padding: 0 20px; color: #1f2937; line-height: 1.55; }}
    h1 {{ font-size: 24px; margin-bottom: 6px; color: #111827; }}
    h2 {{ font-size: 17px; margin-top: 28px; border-bottom: 1px solid #e5e7eb; padding-bottom: 6px; }}
    .meta {{ color: #6b7280; font-size: 13px; margin-bottom: 18px; }}
    .callout {{ background: #f0fdf4; border-left: 4px solid #059669; padding: 12px 16px; border-radius: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13.5px; }}
    th, td {{ border-bottom: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; }}
    td {{ overflow-wrap: anywhere; }}
    th {{ background: #f9fafb; font-weight: 600; }}
    .chart {{ margin: 16px 0; border: 1px solid #e5e7eb; border-radius: 6px; padding: 8px; background: #fff; }}
  </style>
</head>
<body>
  <h1>LLM / Agent 统计评测与成本路由决策报告</h1>
  <div class="meta">数据来源：{escape(data_label)} · 配对 MDE (80% 功效)：±{mde_pp:.2f}pp</div>

  {decision}
  <h2>1. 系统总览（DuckDB SQL 口径）</h2>
  <table>
    <thead><tr><th>System</th><th>Accuracy</th><th>Schema Pass</th><th>Latency P50 / P95</th><th>Cost / 1k</th></tr></thead>
    <tbody>{"".join(summary_rows)}</tbody>
  </table>

  <h2>2. 配对显著性与多重比较（McNemar + Bootstrap + Holm）</h2>
  <table>
    <thead><tr><th>Candidate vs Baseline</th><th>Lift</th><th>95% Bootstrap CI</th><th>Wins / Losses</th><th>Holm p</th><th>Sig?</th></tr></thead>
    <tbody>{"".join(comp_rows)}</tbody>
  </table>
  <div class="chart">{charts["paired_diff"]}</div>

  {audit_section}
  <h2>4. 成本-质量帕累托前沿与 Cascade 级联路由</h2>
  <div class="chart">{charts["pareto_cascade"]}</div>
  {diagnostics_html(diagnostics) if diagnostics else ""}
</body>
</html>
"""
