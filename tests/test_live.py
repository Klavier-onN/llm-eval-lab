import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.check_gate import check
from scripts.run_eval import run_live
from scripts.run_judge import audit, judge_pair, prepare
from src.diagnostics import diagnose, diagnostics_html, score
from src.main import run_pipeline
from src.schema import load_jsonl


@pytest.mark.parametrize(
    "raw,kind",
    [
        ("oops", "invalid_json"),
        ("[]", "invalid_object"),
        ("{}", "missing_field"),
        ('{"answer":3}', "wrong_answer"),
        ('{"answer":"2.00","confidence":"bad"}', None),
    ],
)
def test_math(raw, kind):
    row = score({"category": "gsm8k", "required_keys": ["answer"], "expected_answer": "2"}, raw)
    assert row["error_type"] == kind
    assert row["is_correct"] == (kind is None)


def test_tool_failures():
    task = {
        "required_keys": ["tool", "arguments"],
        "expected_tool": "sum",
        "expected_arguments": [1],
    }
    for tool, kind in [("subtract", "wrong_tool"), ("sum", "wrong_arguments")]:
        assert score(task, json.dumps({"tool": tool, "arguments": []}))["error_type"] == kind


def test_swap():
    pair = {
        "task_id": "x",
        "question": "q",
        "reference": "r",
        "A": "left",
        "B": "right",
        "human_winner": "A",
    }

    def ask(content):
        obj = json.loads(content)
        assert "human_winner" not in obj
        return json.dumps({"winner": "A" if obj["A"] == "right" else "B"})

    row = judge_pair(pair, "B", ask)
    assert row["judge_label_ab"] == row["judge_label_ba"] == 1
    row = judge_pair(pair, "A", lambda _: '{"winner":"A"}')
    assert row["judge_label_ab"] != row["judge_label_ba"]
    with pytest.raises(ValueError):
        judge_pair(pair, "A", lambda _: '{"winner":"unknown"}')


def test_holdout():
    rows = [
        {"judge_label_ab": p, "human_label": y, "winner_ab": "A", "winner_ba": "B"}
        for p, y in [(1, 1), (0, 0), (1, 0), (1, 0)]
    ]
    result = audit(rows)
    assert result["heldout_calibrated"] == 1 and result["heldout_gold"] == 0
    assert result["position_flip_rate"] == 1
    assert audit(rows[::-1])["heldout_calibrated"] is None


def test_gate():
    rows = [
        {
            "task_id": i,
            "system_id": s,
            "is_correct": int(s == "a"),
            "latency_ms": 10,
            "cost_usd": 0.001,
        }
        for i in range(10)
        for s in "ab"
    ]
    assert check(rows, "a", "b", 9, 0.9)["failures"] == ["accuracy", "p95_ms", "cost_1k_usd"]
    assert not check(rows, "b", "a", 10, 1.01)["failures"]
    for bad in (rows[:-1], rows + rows[:1], [{**rows[0], "cost_usd": float("nan")}, *rows[1:]]):
        with pytest.raises(ValueError):
            check(bad, "a", "b", 10, 1)


def test_mock_run(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    out = tmp_path / "traces"
    tasks.write_text(
        "".join(
            json.dumps(
                {
                    "task_id": str(i),
                    "prompt": "<script>",
                    "category": "gsm8k",
                    "expected_answer": "2",
                    "required_keys": ["answer"],
                }
            )
            + "\n"
            for i in range(8)
        )
    )
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content='{"answer":2}' if len(calls) % 3 else "bad")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: client))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    for variant in ("direct", "steps", "steps"):
        run_live(tasks, out, "glm-4.7-flash", variant, variant, 0, 0)
    rows = load_jsonl(out)
    assert len(rows) == len(calls) == 16
    assert len(list(prepare(rows, "steps", "direct", 5))) == 5
    assert "<script>" not in diagnostics_html(diagnose(pd.DataFrame(rows)))
    result = run_pipeline(out, None, tmp_path / "report.html", "direct", "direct", "steps")
    assert result["judge_audit"] is None
    assert len(result["diagnostics"]["slices"]) == 2


def test_blind_review_cli(tmp_path, monkeypatch):
    from scripts.run_judge import main

    traces = tmp_path / "traces.jsonl"
    pairs = [
        {
            "task_id": str(i),
            "system_id": s,
            "prompt": "question",
            "expected_answer": "2",
            "raw_response": "correct" if (s == "steps") == bool(i % 2) else "wrong",
        }
        for i in range(8)
        for s in ("direct", "steps")
    ]
    traces.write_text("".join(json.dumps(row) + "\n" for row in pairs))

    def run(action):
        monkeypatch.setattr(
            sys,
            "argv",
            ["judge", action, "--dir", str(tmp_path), "--traces", str(traces), "--n", "8"],
        )
        main()

    run("prepare")
    review = tmp_path / "review.jsonl"
    blind = load_jsonl(review)
    assert all(p["human_winner"] is None and "candidate_slot" not in p for p in blind)

    def create(**kwargs):
        payload = json.loads(kwargs["messages"][1]["content"])
        assert set(payload) == {"question", "reference", "A", "B"}
        winner = "A" if payload["A"] == "correct" else "B"
        message = SimpleNamespace(content=json.dumps({"winner": winner}))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: client))
    monkeypatch.setenv("GLM_API_KEY", "dummy")
    run("judge")
    run("judge")
    assert len(load_jsonl(tmp_path / "votes.jsonl")) == 8
    with pytest.raises(ValueError):
        run("audit")
    for row in blind:
        row["human_winner"] = "A" if row["A"] == "correct" else "B"
    review.write_text("".join(json.dumps(row) + "\n" for row in blind))
    run("audit")
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["position_flip_rate"] == 0 and result["kappa"] == 1
