"""Classify observable failures without inferring hidden reasoning."""

import json
import math
from decimal import Decimal, InvalidOperation

from .schema import validate_tool_payload


def matches(answer, task):
    expected = task["expected_answer"]
    if task.get("category") != "gsm8k":
        return str(answer).strip() == str(expected)
    try:
        return Decimal(str(answer)) == Decimal(expected)
    except InvalidOperation:
        return False


def score(task, raw):
    keys = tuple(task.get("required_keys", ["intent", "entities", "answer"]))
    valid, obj = validate_tool_payload(raw, keys)
    error = None
    if not valid:
        try:
            error = "missing_field" if isinstance(json.loads(raw), dict) else "invalid_object"
        except ValueError:
            error = "invalid_json"
    elif "expected_tool" in task and obj.get("tool") != task["expected_tool"]:
        error = "wrong_tool"
    elif "expected_arguments" in task and obj.get("arguments") != task["expected_arguments"]:
        error = "wrong_arguments"
    elif "expected_answer" in task and not matches(obj.get("answer"), task):
        error = "wrong_answer"
    conf = obj.get("confidence")
    if type(conf) not in (float, int) or not 0 <= conf <= 1 or not math.isfinite(conf):
        conf = 0.5
    return {
        "raw_response": raw,
        "error_type": error,
        "schema_valid": int(valid),
        "tool_correct": int(valid and error not in ("wrong_tool", "wrong_arguments")),
        "confidence": conf if valid else 0.1,
        "is_correct": int(error is None),
    }


def diagnose(traces):
    slices = []
    examples = []
    for keys, group in traces.groupby(["system_id", "category", "difficulty"]):
        errors = {}
        for row in group[group.is_correct == 0].to_dict("records"):
            kind = row.get("error_type")
            if not isinstance(kind, str):
                kind = (
                    "schema_failure"
                    if not row["schema_valid"]
                    else "tool_failure"
                    if not row["tool_correct"]
                    else "unclassified"
                )
            if kind not in errors:
                example = {
                    k: str(row[k])[:400]
                    for k in ("system_id", "task_id", "prompt", "raw_response", "expected_answer")
                    if k in row
                }
                examples.append(dict(example, error_type=kind))
            errors[kind] = errors.get(kind, 0) + 1
        slices.append(
            {
                "system_id": keys[0],
                "category": keys[1],
                "difficulty": keys[2],
                "n": len(group),
                "accuracy": float(group.is_correct.mean()),
                "errors": errors,
            }
        )
    return {"slices": slices, "examples": examples}


def diagnostics_html(diagnostics):
    import pandas as pd

    def table(key):
        return pd.DataFrame(diagnostics[key]).to_html(index=False, escape=True, border=0)

    examples = table("examples") if diagnostics["examples"] else "无错误样本"
    return f"<h2>5. 分场景诊断</h2>{table('slices')}<details><summary>各切片每类首个失败样本</summary>{examples}</details>"
