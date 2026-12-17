"""Unit tests for LLM-as-a-Judge calibration and cascade routing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.judge import audit_judge, cohens_kappa, rogan_gladen
from src.router import evaluate_cascade, pareto_frontier
from src.schema import validate_tool_payload


def test_validate_tool_payload_catches_invalid_or_missing_keys():
    ok, parsed = validate_tool_payload('{"intent": "refund", "answer": "ok"}', ("intent", "answer"))
    assert ok is True
    assert parsed["intent"] == "refund"

    bad_json, _ = validate_tool_payload("not json", ("intent",))
    assert bad_json is False

    missing_key, _ = validate_tool_payload('{"intent": "refund"}', ("intent", "answer"))
    assert missing_key is False


def test_rogan_gladen_recovers_true_prevalence_algebraically():
    true_theta = 0.70
    q1, q0 = 0.90, 0.75
    raw_p = true_theta * q1 + (1.0 - true_theta) * (1.0 - q0)
    assert np.isclose(rogan_gladen(raw_p, q1, q0), true_theta, atol=1e-9)


def test_cohens_kappa_perfect_agreement():
    y = np.array([1, 0, 1, 1, 0, 0])
    assert np.isclose(cohens_kappa(y, y), 1.0)


def test_audit_judge_detects_position_flip_rate():
    df = pd.DataFrame(
        {
            "human_label": [1, 1, 1, 1, 0, 0, 0, 0],
            "judge_label_ab": [1, 1, 1, 0, 0, 0, 0, 1],
            "judge_label_ba": [1, 1, 0, 0, 0, 0, 0, 1],
        }
    )
    res = audit_judge(df, n_boot=200, seed=1)
    assert np.isclose(res.position_flip_rate, 1 / 8)
    assert res.calibrated_ci_lo <= res.calibrated_rate <= res.calibrated_ci_hi


def test_pareto_frontier_filters_dominated_models():
    summary = pd.DataFrame(
        [
            {"system_id": "cheap", "accuracy": 0.70, "cost_per_1k_usd": 0.20},
            {"system_id": "dominated", "accuracy": 0.68, "cost_per_1k_usd": 0.50},
            {"system_id": "strong", "accuracy": 0.90, "cost_per_1k_usd": 2.00},
        ]
    )
    assert pareto_frontier(summary) == ["cheap", "strong"]


def test_cascade_extremes_match_cheap_and_strong_accuracy():
    traces = pd.DataFrame(
        [
            {
                "task_id": "T1",
                "system_id": "cheap",
                "is_correct": 1,
                "schema_valid": 1,
                "confidence": 0.9,
                "latency_ms": 100.0,
                "cost_usd": 0.001,
            },
            {
                "task_id": "T2",
                "system_id": "cheap",
                "is_correct": 0,
                "schema_valid": 1,
                "confidence": 0.3,
                "latency_ms": 100.0,
                "cost_usd": 0.001,
            },
            {
                "task_id": "T1",
                "system_id": "strong",
                "is_correct": 1,
                "schema_valid": 1,
                "confidence": 0.95,
                "latency_ms": 500.0,
                "cost_usd": 0.010,
            },
            {
                "task_id": "T2",
                "system_id": "strong",
                "is_correct": 1,
                "schema_valid": 1,
                "confidence": 0.95,
                "latency_ms": 500.0,
                "cost_usd": 0.010,
            },
        ]
    )
    pt = evaluate_cascade(traces, "cheap", "strong", threshold=0.5)
    assert np.isclose(pt.escalation_rate, 0.5)
    assert np.isclose(pt.accuracy, 1.0)
    assert pt.cost_saving_vs_strong_pct > 30.0
