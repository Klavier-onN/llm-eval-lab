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

    def run(action, *extra):
        monkeypatch.setattr(
            sys,
            "argv",
            ["judge", action, "--dir", str(tmp_path), "--traces", str(traces), "--n", "8", *extra],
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
    run("judge", "--limit", "3")
    assert len(load_jsonl(tmp_path / "votes.jsonl")) == 3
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


def test_rotating_flash_resume():
    from scripts.run_flash import MODEL, pending

    tasks = [{"task_id": str(i), "prompt": str(i), "expected_answer": "3"} for i in range(3)]
    first = list(pending(tasks, [], 1))
    assert [name for _, name in first] == ["direct", "steps", "verify"]
    previous = [
        {**t, "model_name": MODEL, "system_id": name, "prompt_version": name} for t, name in first
    ]
    assert [name for _, name in pending(tasks, previous, 3)] == [
        "steps",
        "verify",
        "direct",
        "verify",
        "direct",
        "steps",
    ]
    with pytest.raises(ValueError):
        list(pending(tasks, previous * 2, 3))


def test_batch_protocol():
    from scripts.batch_flash import extract, payload, schedule
    from scripts.report_batches import gather, stats
    from scripts.run_flash import MODEL, PROMPTS

    tasks = [
        {
            "task_id": str(i),
            "prompt": str(i),
            "expected_answer": "2",
            "category": "gsm8k",
            "required_keys": ["answer"],
        }
        for i in range(200)
    ]
    meta = {
        "model_name": MODEL,
        "response_model": MODEL,
        "latency_ms": 100,
        "input_tokens": 3,
        "output_tokens": 2,
    }
    singles = [
        {
            **meta,
            **task,
            **score(task, '{"answer":2}'),
            "system_id": name,
            "prompt_version": name,
            "request_id": name + task["task_id"],
        }
        for task in tasks[:30]
        for name in PROMPTS
    ]
    calls = [
        {
            **meta,
            "request_id": f"batch-{i}-{v}",
            "messages": payload(group, v),
            "batch": i,
            "system_id": v,
            "raw_response": json.dumps({t["task_id"]: {"answer": 2} for t in reversed(group)}),
        }
        for i, v, group in schedule(tasks)
    ]
    rows = gather(tasks, singles, calls)
    assert len(rows) == 600
    assert stats(rows[90:], calls)["systems"][0]["correct"] == 170
    with pytest.raises(ValueError):
        gather(tasks, singles, calls[:-1])
    with pytest.raises(ValueError):
        extract("{}", tasks[:5])


def test_judge_blocks():
    from scripts.batch_judge import decode, jobs, messages

    pairs = [
        {
            "task_id": str(i),
            "question": "q",
            "reference": "2",
            "A": "a",
            "B": "b",
            "human_winner": "A",
        }
        for i in range(60)
    ]
    singles = [{"task_id": str(i // 2), "order": ("ab", "ba")[i % 2]} for i in range(19)]
    planned = list(jobs(pairs, singles))
    assert len(planned) == 21 and planned[0] == ("ba", [pairs[9]])
    assert sum(len(g) for _, g in planned) == 101
    for a, b in zip(planned[1::2], planned[2::2]):
        assert a[1] == b[1] and len(a[1]) == 5
        for order, group in (a, b):
            payload = json.loads(messages(group, order)[1]["content"])
            for p in payload.values():
                assert (p["A"], p["B"]) == tuple(order)
                assert "human_winner" not in p
    with pytest.raises(ValueError):
        decode('{"a":"A"}', ["a", "b"])


def test_judge_metrics_ties():
    from scripts.report_judge import metrics

    rows = [
        {
            "candidate_slot": "B",
            "candidate": "steps",
            "baseline": "direct",
            "human_winner": h,
            "winner_ab": a,
            "winner_ba": b,
        }
        for h, a, b in [("A", "A", "A"), ("B", "B", "A"), ("tie", "tie", "tie")]
    ]
    result = metrics(rows)
    assert result["kappa3"] == 1 and result["flips"] == 1 and result["reverse_matches"] == 2
    assert result["first"] == 1 and result["second"] == 3
