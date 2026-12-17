"""Cost-quality Pareto frontier and schema/confidence cascade router."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CascadePoint:
    threshold: float
    escalation_rate: float
    accuracy: float
    cost_per_1k_usd: float
    latency_p95_ms: float
    cost_saving_vs_strong_pct: float
    accuracy_retained_pct: float


def pareto_frontier(summary: pd.DataFrame) -> list[str]:
    """Return system_ids on the non-dominated (higher accuracy, lower cost) frontier."""
    ordered = summary.sort_values(by=["cost_per_1k_usd", "accuracy"], ascending=[True, False])
    frontier: list[str] = []
    best_acc = -1.0
    for _, row in ordered.iterrows():
        acc = float(row["accuracy"])
        if acc > best_acc + 1e-12:
            frontier.append(str(row["system_id"]))
            best_acc = acc
    return frontier


def evaluate_cascade(
    traces: pd.DataFrame,
    cheap_id: str,
    strong_id: str,
    threshold: float,
    escalate_on_schema_fail: bool = True,
) -> CascadePoint:
    """Evaluate a two-tier cascade: run cheap model first, escalate when uncertain or invalid."""
    cheap = traces[traces["system_id"] == cheap_id].set_index("task_id").sort_index()
    strong = traces[traces["system_id"] == strong_id].set_index("task_id").sort_index()
    if not cheap.index.equals(strong.index):
        raise ValueError("Cheap and strong models must share identical task_ids")

    low_conf = cheap["confidence"].to_numpy() < threshold
    if escalate_on_schema_fail:
        bad_schema = cheap["schema_valid"].to_numpy() == 0
        escalate = low_conf | bad_schema
    else:
        escalate = low_conf

    cheap_ok = cheap["is_correct"].to_numpy(dtype=float)
    strong_ok = strong["is_correct"].to_numpy(dtype=float)
    final_ok = np.where(escalate, strong_ok, cheap_ok)

    # Escalated requests incur both cheap attempt cost/latency and strong fallback cost/latency.
    cheap_cost = cheap["cost_usd"].to_numpy(dtype=float)
    strong_cost = strong["cost_usd"].to_numpy(dtype=float)
    final_cost = cheap_cost + np.where(escalate, strong_cost, 0.0)

    cheap_lat = cheap["latency_ms"].to_numpy(dtype=float)
    strong_lat = strong["latency_ms"].to_numpy(dtype=float)
    final_lat = cheap_lat + np.where(escalate, strong_lat, 0.0)

    strong_cost_1k = float(strong_cost.mean() * 1000.0)
    cascade_cost_1k = float(final_cost.mean() * 1000.0)
    strong_acc = float(strong_ok.mean())
    cascade_acc = float(final_ok.mean())

    saving_pct = (1.0 - cascade_cost_1k / strong_cost_1k) * 100.0 if strong_cost_1k > 0 else 0.0
    retained_pct = (cascade_acc / strong_acc) * 100.0 if strong_acc > 0 else 0.0

    return CascadePoint(
        threshold=float(threshold),
        escalation_rate=float(escalate.mean()),
        accuracy=cascade_acc,
        cost_per_1k_usd=cascade_cost_1k,
        latency_p95_ms=float(np.quantile(final_lat, 0.95)),
        cost_saving_vs_strong_pct=float(saving_pct),
        accuracy_retained_pct=float(retained_pct),
    )


def sweep_cascade(
    traces: pd.DataFrame,
    cheap_id: str,
    strong_id: str,
    thresholds: list[float] | None = None,
) -> list[CascadePoint]:
    """Sweep confidence thresholds from 0.0 to 1.0 to trace the cascade trade-off curve."""
    grid = thresholds or [0.0, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01]
    return [evaluate_cascade(traces, cheap_id, strong_id, t) for t in grid]


def pick_recommended_cascade(
    sweep: list[CascadePoint],
    min_accuracy_retained_pct: float = 97.0,
) -> CascadePoint:
    """Pick the cheapest cascade operating point that retains at least the target accuracy."""
    feasible = [pt for pt in sweep if pt.accuracy_retained_pct >= min_accuracy_retained_pct]
    if not feasible:
        return max(sweep, key=lambda p: p.accuracy)
    return min(feasible, key=lambda p: p.cost_per_1k_usd)
