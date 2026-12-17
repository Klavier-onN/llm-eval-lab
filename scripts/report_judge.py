"""Check raw votes, restore identities and audit single and grouped requests separately."""

import hashlib
import json
from collections import Counter
from html import escape

from scripts.batch_judge import MODEL, ROOT, decode, messages
from scripts.run_judge import RUBRIC, audit
from src.schema import load_jsonl


def check(ok):
    if not ok:
        raise ValueError("Unmatched task, vote or response")


def metrics(rows):
    def names(r, key):
        value = r[key]
        if value == "tie":
            return value
        return r["candidate"] if value == r["candidate_slot"] else r["baseline"]

    n = len(rows)
    humans = [names(r, "human_winner") for r in rows]
    pred = [names(r, "winner_ab") for r in rows]
    matches = sum(x == y for x, y in zip(humans, pred))
    expected = sum(humans.count(x) * pred.count(x) for x in set(humans)) / n**2
    return {
        "n": n,
        "matches": matches,
        "kappa3": (matches / n - expected) / (1 - expected) if expected < 1 else None,
        "human": dict(Counter(humans)),
        "judge": dict(Counter(pred)),
        "reverse_matches": sum(r["winner_ba"] == r["human_winner"] for r in rows),
        "flips": sum(r["winner_ab"] != r["winner_ba"] for r in rows),
        "first": sum((r["winner_ab"] == "A") + (r["winner_ba"] == "B") for r in rows),
        "second": sum((r["winner_ab"] == "B") + (r["winner_ba"] == "A") for r in rows),
    }


def main():
    def read(name):
        return load_jsonl(ROOT / (name + ".jsonl"))

    pairs = {p["task_id"]: p for p in read("review")}
    raw = {}
    singles = read("requests")
    batches = read("batch_requests")
    check(len({r["request_id"] for r in singles + batches}) == len(singles + batches) == 40)
    for r in singles + batches:
        check(r["request_id"] and r["model"].lower() == MODEL)
        ids = r["ids"] if "ids" in r else [r["task_id"]]
        order = r["order"]
        msg = messages([pairs[k] for k in ids], order)
        if "messages" in r:
            check(msg == r["messages"])
        else:
            check(
                hashlib.sha256((ids[0] + order + RUBRIC + msg[1]["content"]).encode()).hexdigest()
                == r["digest"]
            )
        for k, w in decode(r["reply"], ids).items():
            check((k, order) not in raw)
            raw[k, order] = (w if w == "tie" else order["AB".index(w)].upper(), ids)
    check(len(raw) == 120)
    votes = {r["task_id"]: r for r in read("votes")}
    human = {r["task_id"]: r for r in read("human_labels")}
    rows = []
    for m in read("mapping"):
        t = m["task_id"]
        p = human[t]
        check(
            p["human_winner"] in ("A", "B", "tie")
            and all(p[k] == pairs[t][k] for k in ("question", "reference", "A", "B"))
        )
        check(raw[t, "ab"][1] == raw[t, "ba"][1])
        for o in ("ab", "ba"):
            check(votes[t]["winner_" + o] == raw[t, o][0])
            check(votes[t]["judge_label_" + o] == int(raw[t, o][0] == m["candidate_slot"]))
        rows.append(
            {
                **m,
                **votes[t],
                "human_winner": p["human_winner"],
                "human_label": int(p["human_winner"] == m["candidate_slot"]),
                "group": raw[t, "ab"][1],
            }
        )
    check(
        len(rows)
        == len(votes)
        == len(human)
        == len(pairs)
        == len({r["task_id"] for r in rows})
        == 60
    )
    one = [r for r in rows if len(r["group"]) == 1]
    five = [r for r in rows if len(r["group"]) == 5]
    check(len(one) == 10 and len(five) == 50)
    ordered = one[:5] + five[:25] + one[5:] + five[25:]
    check(not {tuple(r["group"]) for r in ordered[:30]} & {tuple(r["group"]) for r in ordered[30:]})
    summary = audit(ordered)
    report = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>双向 Judge 审计</title>
<style>body{font:16px/1.7 system-ui;color:#19313a;margin:4% auto;max-width:960px;padding:12px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px;border-bottom:1px solid #cfdad7}th{background:#e6f1ed}h2{color:#075b50}pre{white-space:pre-wrap}</style>
<h1>GSM8K · 双向 Judge 与人工盲审</h1>
<p>GLM-4.7-Flash 同源裁判。正反序均还原到原回答身份。κ 按 steps、direct、平局三类计算。换序变化包括平局变化，也可能受模型随机性影响。</p>
<table><tr><th>每次请求</th><th>正序与人工一致</th><th>反序与人工一致</th><th>正序 κ</th><th>换序变化</th><th>首位胜 / 次位胜</th></tr>"""
    for key, label, group in [
        ("single", "1 对", one),
        ("batch5", "5 对", five),
        ("all", "合计", rows),
    ]:
        s = metrics(group)
        summary[key] = s
        report += f"""<tr><td>{label}</td><td>{s["matches"]}/{s["n"]}</td><td>{s["reverse_matches"]}/{s["n"]}</td><td>{s["kappa3"]:.3f}</td><td>{s["flips"]}/{s["n"]}</td><td>{s["first"]} / {s["second"]}</td></tr>"""
    report += "</table><h2>Steps 胜率校准</h2><p>平局计为未胜。按原抽样顺序，每种模式各取前半用于拟合，后半留出，每部分均含 5 个单对和 5 个五对请求组。样本小，混合两种请求方式，仅作探索。两种模式题目不同，不能据此断定批量请求的影响。</p>"
    for key, label in [
        ("heldout_gold", "留出人工胜率"),
        ("heldout_raw", "留出正序裁判胜率"),
        ("heldout_calibrated", "Rogan–Gladen 校准胜率"),
        ("sensitivity", "灵敏度"),
        ("specificity", "特异度"),
    ]:
        value = summary.get(key)
        report += f"<p>{label}　" + ("不可估计" if value is None else f"{value:.1%}") + "</p>"
    report += (
        "<h2>复核清单</h2><p>列出换序不一致或与人工意见不同的样本。A、B 对应原始盲审页面。</p>"
    )
    for i, r in enumerate(rows, 1):
        h, x, y = r["human_winner"], r["winner_ab"], r["winner_ba"]
        if h == x == y:
            continue
        p = pairs[r["task_id"]]
        report += f"<details><summary>第 {i} 题 · 人工 {h}，正序 {x}，反序还原 {y}</summary>"
        for k in ("question", "reference", "A", "B"):
            report += f"<pre>{k}　{escape(str(p[k]))}</pre>"
        report += "</details>"
    (ROOT / "report.html").write_text(report + "</html>")
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "audit.jsonl").write_text(
        "".join(
            json.dumps(dict(r, split="fit" if i < 30 else "holdout")) + "\n"
            for i, r in enumerate(ordered)
        )
    )
    print(summary)


if __name__ == "__main__":
    main()
