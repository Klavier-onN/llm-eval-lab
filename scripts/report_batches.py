"""Validate both protocols and render separate paired estimates with request-level resampling."""

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.batch_flash import DIR, LOG, extract, payload, schedule
from scripts.report_flash import adherence
from scripts.run_flash import MODEL, PROMPTS, ROOT, pending
from src.diagnostics import score
from src.schema import load_jsonl


def require(test, msg):
    if not test:
        raise ValueError(msg)


def gather(tasks, singles, requests):
    require(len(singles) == 90 and not list(pending(tasks, singles, 30)), "Incomplete first 30")
    by_id = {t["task_id"]: t for t in tasks}
    rows = []
    for r in singles:
        check = score(by_id[r["task_id"]], r["raw_response"])
        require(
            check.items() <= r.items() and r["response_model"] == MODEL, "Invalid single result"
        )
        rows.append({**r, "batch_size": 1, "cluster": r["task_id"]})
    expected = {(i, v): group for i, v, group in schedule(tasks)}
    for r in requests:
        i, v = r["batch"], r["system_id"]
        group = expected.pop((i, v))
        require(r["messages"] == payload(group, v) and r["model_name"] == MODEL, "Batch mismatch")
        for t, sc in zip(group, extract(r["raw_response"], group)):
            rows.append(
                {
                    **t,
                    **sc,
                    "system_id": v,
                    "model_name": MODEL,
                    "prompt_version": v,
                    "request_id": r["request_id"],
                    "batch_size": 5,
                    "cluster": i,
                    "batch_latency_ms": r["latency_ms"],
                    "cost_usd": 0,
                }
            )
    require(
        not expected
        and len(rows) == 600
        and len({(r["task_id"], r["system_id"]) for r in rows}) == 600,
        "Incomplete pairs",
    )
    ids = {r["request_id"] for r in singles + requests}
    require(len(ids) == 192 and all(ids), "Invalid request IDs")
    return rows


def stats(rows, requests):
    df = pd.DataFrame(rows)
    summaries = []
    paired = df.pivot(index=["cluster", "task_id"], columns="system_id", values="is_correct")
    rng = np.random.default_rng(2026)
    for name in PROMPTS:
        calls = [r for r in requests if r["system_id"] == name]
        subset = df[df.system_id == name]
        diff = paired[name] - paired.direct
        means = diff.groupby(level=0).mean().to_numpy()
        samples = rng.choice(means, size=(10000, len(means))).mean(axis=1)
        lo, hi = np.quantile(samples * 100, [0.025, 0.975])
        p50, p95 = np.quantile([r["latency_ms"] / 1000 for r in calls], [0.5, 0.95])
        summaries.append(
            {
                "prompt": name,
                "correct": int(subset.is_correct.sum()),
                "n": len(subset),
                "accuracy": float(subset.is_correct.mean()),
                "valid": int(subset.schema_valid.sum()),
                "wins": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()),
                "lift_pp": float(diff.mean() * 100),
                "interval_pp": [float(lo), float(hi)],
                "p50_sec": float(p50),
                "p95_sec": float(p95),
                "input_tokens": sum(r["input_tokens"] for r in calls),
                "output_tokens": sum(r["output_tokens"] for r in calls),
            }
        )
    return {"systems": summaries, "adherence": adherence(rows)}


def section(title, values, rows):
    html = f"<h2>{title}</h2><table><tr><th>提示词</th><th>答对</th><th>准确率</th><th>有效答案字段</th><th>胜 / 负</th><th>提升与 95% 区间（百分点）</th><th>请求 P50 / P95（秒）</th></tr>"
    for r in values["systems"]:
        lo, hi = r["interval_pp"]
        lift = f"{r['lift_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}]" if r["prompt"] != "direct" else "基线"
        html += f"""<tr><td>{r["prompt"]}</td><td>{r["correct"]}/{r["n"]}</td><td><b>{r["accuracy"]:.1%}</b></td><td>{r["valid"]}</td><td>{r["wins"]} / {r["losses"]}</td><td>{lift}</td><td>{r["p50_sec"]:.2f} / {r["p95_sec"]:.2f}</td></tr>"""
    html += "</table>"
    for v, a in values["adherence"].items():
        html += f"<p>{v} 的计算或复核字段在答案前出现 {a.get('before', 0)} 次，在答案后出现 {a.get('after', 0)} 次，缺失 {a.get('missing', 0)} 次。</p>"
    html += "<details><summary>查看所有错题和模型回答</summary>"
    for r in rows:
        if not r["is_correct"]:
            html += f"""<h3>{escape(r["task_id"])} · {r["system_id"]} · 标准答案 {escape(r["expected_answer"])}</h3><p>{escape(r["prompt"])}</p><pre>{escape(r["raw_response"])}</pre>"""
    return html + "</details>"


def write_rows(path: Path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main():
    singles = load_jsonl(ROOT / "traces.jsonl")
    requests = load_jsonl(LOG)
    rows = gather(load_jsonl(ROOT / "eval_tasks.jsonl"), singles, requests)
    results = {"single": stats(rows[:90], singles), "batch5": stats(rows[90:], requests)}
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>GSM8K · GLM-4.7-Flash</title>
    <style>body{max-width:1080px;margin:4% auto;padding:0 2%;font:16px/1.6 system-ui;color:#183248}h2{margin-top:2em;border-top:2px solid #07665a;padding-top:1em}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px;border-bottom:1px solid #cddde1}th,pre{background:#eef6f6}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:12px}b,summary{color:#07665a}summary{cursor:pointer}</style>
    <h1>GLM-4.7-Flash 在 GSM8K 上的三组提示词对照</h1>
    <p>200 道题 · 600 条题级回答 · 192 个已匹配请求。direct 直接作答，steps 分步计算，verify 列式复核。关闭思考模式，温度 0。按 JSON 中 answer 与标准答案的数值是否相等判分。未要求计算字段通过格式门禁。</p>
    <p>换用批量请求后，题目与上下文同时改变。请只在各表内比较提示词。胜负及准确率差以 direct 为基线。区间按题或整批做配对 Bootstrap，重复 10,000 次。延迟按成功请求记录，首段部分含 SDK 重试，后段不含失败退避时间。</p>"""
    html += section("单题请求 · 每组 30 题", results["single"], rows[:90])
    html += section("五题请求 · 每组 34 批，共 170 题", results["batch5"], rows[90:])
    write_rows(DIR / "traces.jsonl", rows[90:])
    write_rows(ROOT / "all_traces.jsonl", rows)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
    (ROOT / "report.html").write_text(html + "</html>")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
