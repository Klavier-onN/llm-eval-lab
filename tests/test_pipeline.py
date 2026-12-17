"""End-to-end pipeline smoke and invariant tests."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from scripts.generate_demo_traces import generate_all
from src.main import run_pipeline


def test_end_to_end_pipeline_generates_valid_report_and_svgs(tmp_path):
    paths = generate_all(out_dir=tmp_path / "demo", seed=2026)
    fig_dir = tmp_path / "figures"
    out_html = tmp_path / "reports" / "report.html"

    res = run_pipeline(
        traces_path=paths["traces"],
        judge_path=paths["judge_audit"],
        out_html=out_html,
        save_figures_dir=fig_dir,
    )

    assert out_html.exists()
    assert (out_html.parent / "results.json").exists()
    assert res["n_tasks"] == 400
    assert res["paired_mde_pp"] > 0
    assert len(res["pareto_frontier"]) >= 2

    for name in ("paired_diff.svg", "judge_calibration.svg", "pareto_cascade.svg"):
        svg_path = fig_dir / name
        assert svg_path.exists()
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")
