"""End-to-end CLI entrypoint: SQL metrics, paired stats, Judge audit, Cascade router, and report."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import charts
from .diagnostics import diagnose
from .judge import audit_judge
from .report import render_html_report
from .router import pareto_frontier, pick_recommended_cascade, sweep_cascade
from .schema import load_jsonl, load_traces
from .stats import compare_systems_to_baseline, paired_mde_pp
from .warehouse import summarize_with_sql

ROOT = Path(__file__).resolve().parent.parent


def run_pipeline(
    traces_path: Path,
    judge_path: Path | None,
    out_html: Path,
    baseline_id: str = "small-zero-shot",
    cheap_id: str = "small-schema-v2",
    strong_id: str = "frontier-structured",
    save_figures_dir: Path | None = None,
    audit_summary: dict | None = None,
) -> dict:
    traces = load_traces(traces_path)
    summary = summarize_with_sql(traces)
    n_tasks = int(summary["n_tasks"].iloc[0])

    comparisons = compare_systems_to_baseline(traces, baseline_id=baseline_id)
    avg_disc = sum(
        (c.discordant_cand_wins + c.discordant_base_wins) / c.n_tasks for c in comparisons
    ) / max(len(comparisons), 1)
    mde_pp = paired_mde_pp(n_tasks=n_tasks, discordant_rate=avg_disc)

    import pandas as pd

    judge_res = audit_judge(pd.DataFrame(load_jsonl(judge_path))) if judge_path else None
    diagnostics = diagnose(traces)

    pareto_ids = pareto_frontier(summary)
    sweep = sweep_cascade(traces, cheap_id=cheap_id, strong_id=strong_id)
    recommended = pick_recommended_cascade(sweep, min_accuracy_retained_pct=97.0)

    svg_charts = {
        "paired_diff": charts.paired_diff_chart(comparisons, mde_pp),
        "pareto_cascade": charts.pareto_cascade_chart(summary, sweep, recommended),
    }

    if judge_res:
        svg_charts["judge_calibration"] = charts.judge_calibration_chart(judge_res)

    if save_figures_dir is not None:
        save_figures_dir.mkdir(parents=True, exist_ok=True)
        for name, svg in svg_charts.items():
            (save_figures_dir / f"{name}.svg").write_text(svg + "\n", encoding="utf-8")

    out_html.parent.mkdir(parents=True, exist_ok=True)
    html = render_html_report(
        summary=summary,
        diagnostics=diagnostics,
        audit_summary=audit_summary,
        comparisons=comparisons,
        mde_pp=mde_pp,
        judge=judge_res,
        recommended=recommended,
        pareto_ids=pareto_ids,
        charts=svg_charts,
        data_label=str(traces_path.relative_to(ROOT))
        if traces_path.is_relative_to(ROOT)
        else str(traces_path),
    )
    out_html.write_text(html, encoding="utf-8")

    payload = {
        "n_tasks": n_tasks,
        "paired_mde_pp": round(mde_pp, 3),
        "pareto_frontier": pareto_ids,
        "summary": summary.to_dict(orient="records"),
        "comparisons": [asdict(c) for c in comparisons],
        "diagnostics": diagnostics,
        "judge_audit": asdict(judge_res) if judge_res else audit_summary,
        "recommended_cascade": asdict(recommended),
    }
    results_json = out_html.parent / "results.json"
    results_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full LLM statistical evaluation pipeline.")
    parser.add_argument("--traces", type=Path, default=ROOT / "data/demo/traces.jsonl")
    judges = parser.add_mutually_exclusive_group()
    judges.add_argument("--judge", type=Path)
    judges.add_argument("--audit-summary", type=Path)
    parser.add_argument("--baseline", default="small-zero-shot")
    parser.add_argument("--cheap", default="small-schema-v2")
    parser.add_argument("--strong", default="frontier-structured")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/report.html")
    parser.add_argument("--save-figures", type=Path, default=ROOT / "docs/figures")
    args = parser.parse_args()

    if (
        not args.audit_summary
        and args.judge is None
        and args.traces.resolve() == ROOT / "data/demo/traces.jsonl"
    ):
        args.judge = ROOT / "data/demo/judge_audit.jsonl"
    res = run_pipeline(
        baseline_id=args.baseline,
        cheap_id=args.cheap,
        strong_id=args.strong,
        traces_path=args.traces,
        judge_path=args.judge,
        audit_summary=json.loads(args.audit_summary.read_text()) if args.audit_summary else None,
        out_html=args.out,
        save_figures_dir=args.save_figures,
    )
    rec = res["recommended_cascade"]
    print(f"tasks               {res['n_tasks']}")
    print(f"paired MDE (80%)    ±{res['paired_mde_pp']:.2f}pp")
    print(
        f"cascade threshold   τ={rec['threshold']:.2f} (escalate {rec['escalation_rate'] * 100:.1f}%)"
    )
    print(
        f"cascade accuracy    {rec['accuracy'] * 100:.1f}% ({rec['accuracy_retained_pct']:.1f}% retained)"
    )
    print(
        f"cost saving         -{rec['cost_saving_vs_strong_pct']:.1f}% (${rec['cost_per_1k_usd']:.2f}/1k)"
    )
    print(f"report              {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
