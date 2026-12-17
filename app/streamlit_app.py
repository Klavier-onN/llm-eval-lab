"""Interactive Streamlit simulator for LLM Cascade Routing & Cost-Quality trade-offs."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.router import evaluate_cascade, pareto_frontier
from src.schema import load_traces
from src.warehouse import summarize_with_sql

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACES = ROOT / "data/demo/traces.jsonl"

st.set_page_config(page_title="LLM Eval & Cascade Simulator", layout="wide")
st.title("LLM / Agent 统计评测与级联路由模拟器")

if not DEFAULT_TRACES.exists():
    st.error("未找到评测 Trace 文件，请先运行 `python scripts/generate_demo_traces.py`。")
    st.stop()

traces = load_traces(DEFAULT_TRACES)
summary = summarize_with_sql(traces)
systems = list(summary["system_id"])

col1, col2, col3 = st.columns(3)
with col1:
    cheap_id = st.selectbox("轻量模型（第一层）", systems, index=min(2, len(systems) - 1))
with col2:
    strong_id = st.selectbox("前沿模型（兜底升级）", systems, index=0)
with col3:
    threshold = st.slider("置信度升级阈值 τ", min_value=0.0, max_value=1.0, value=0.80, step=0.05)

escalate_schema = st.checkbox("Schema 校验失败时强制升级前沿模型", value=True)
pt = evaluate_cascade(
    traces,
    cheap_id=cheap_id,
    strong_id=strong_id,
    threshold=threshold,
    escalate_on_schema_fail=escalate_schema,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("级联准确率", f"{pt.accuracy * 100:.1f}%", f"保留 {pt.accuracy_retained_pct:.1f}%")
m2.metric("每千次成本", f"${pt.cost_per_1k_usd:.2f}", f"-{pt.cost_saving_vs_strong_pct:.1f}%")
m3.metric("升级比例", f"{pt.escalation_rate * 100:.1f}%")
m4.metric("P95 延迟", f"{pt.latency_p95_ms:.0f} ms")

st.subheader("单模型总览（DuckDB SQL 口径）")
pareto_ids = set(pareto_frontier(summary))
display = summary.copy()
display["pareto"] = display["system_id"].isin(pareto_ids)
st.dataframe(display, use_container_width=True)
