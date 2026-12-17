"""Validate the full paired Flash run and report observable prompt adherence."""

import json
from collections import Counter

from scripts.run_flash import MODEL, PROMPTS, ROOT, pending
from src.diagnostics import score
from src.main import run_pipeline
from src.schema import load_jsonl


def adherence(rows):
    result = {}
    for name, field in (("steps", "work"), ("verify", "check")):
        counts = Counter()
        for row in rows:
            if row["system_id"] != name:
                continue
            group = "missing"
            if row["schema_valid"]:
                obj = json.loads(row["raw_response"])
                if obj.get(field):
                    group = (
                        "before" if list(obj).index(field) < list(obj).index("answer") else "after"
                    )
            counts[group] += 1
            counts[group + "_correct"] += row["is_correct"]
        result[name] = dict(counts)
    return result


def main():
    tasks = load_jsonl(ROOT / "eval_tasks.jsonl")
    rows = load_jsonl(ROOT / "traces.jsonl")
    if len(tasks) != 200 or len(rows) != 200 * len(PROMPTS) or list(pending(tasks, rows, 200)):
        raise ValueError("Incomplete run")
    ids = {r["request_id"] for r in rows}
    if len(ids) != len(rows) or not all(ids):
        raise ValueError("Missing or duplicate API request ID")
    by_id = {t["task_id"]: t for t in tasks}
    for r in rows:
        if r["response_model"].lower() != MODEL or r["cost_usd"] != 0:
            raise ValueError("Unexpected model or price")
        rescored = score(by_id[r["task_id"]], r["raw_response"])
        if not rescored.items() <= r.items():
            raise ValueError(f"Score mismatch on {r['task_id']}")
    details = {
        "responses": len(rows),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
        "adherence": adherence(rows),
    }
    (ROOT / "validation.json").write_text(json.dumps(details, indent=2) + "\n")
    res = run_pipeline(
        ROOT / "traces.jsonl",
        None,
        ROOT / "report.html",
        "direct",
        "direct",
        "steps",
        ROOT / "figures",
    )
    print(json.dumps([details, res["summary"], res["comparisons"]], indent=2))


if __name__ == "__main__":
    main()
