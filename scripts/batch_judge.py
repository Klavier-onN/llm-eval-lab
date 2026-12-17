"""Resume independent votes and judge remaining pairs in matched blocks of five."""

import json
import os
import time
from collections import deque
from pathlib import Path

from scripts.run_judge import RUBRIC, judge_pair
from src.schema import load_jsonl

ROOT = Path("data/live/review")
MODEL = "glm-4.7-flash"
RULE = RUBRIC.split("Return JSON")[0] + (
    'Evaluate each ID independently. Return a single JSON object keyed by the supplied IDs. Each value must be exactly "A", "B" or "tie".'
)


def jobs(pairs, singles):
    seen = {(r["task_id"], r["order"]) for r in singles}
    rest = []
    for p in pairs:
        missing = [o for o in ("ab", "ba") if (p["task_id"], o) not in seen]
        if len(missing) == 1:
            yield missing[0], [p]
        elif len(missing) == 2:
            rest.append(p)
    for start in range(0, len(rest), 5):
        for order in ("ab", "ba"):
            yield order, rest[start : start + 5]


def messages(group, order):
    items = {
        p["task_id"]: {
            "question": p["question"],
            "reference": p["reference"],
            "A": p[order[0].upper()],
            "B": p[order[1].upper()],
        }
        for p in group
    }
    single = len(group) == 1
    payload = next(iter(items.values())) if single else items
    return [
        {"role": "system", "content": RUBRIC if single else RULE},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def decode(content, ids):
    obj = json.loads(content)
    if len(ids) == 1:
        obj = {ids[0]: obj["winner"]}
    if not isinstance(obj, dict) or set(obj) != set(ids):
        raise ValueError("IDs differ")
    votes = {k: v.get("winner") if isinstance(v, dict) else v for k, v in obj.items()}
    if any(v not in ("A", "B", "tie") for v in votes.values()):
        raise ValueError("Invalid verdict")
    return votes


def main():
    from openai import APIError, OpenAI

    pairs = load_jsonl(ROOT / "review.jsonl")
    single = load_jsonl(ROOT / "requests.jsonl")
    raw = {(r["task_id"], r["order"]): r["reply"] for r in single}
    log = ROOT / "batch_requests.jsonl"

    def ingest(r):
        for tid, v in decode(r["reply"], r["ids"]).items():
            key = (tid, r["order"])
            if key in raw:
                raise ValueError("Duplicate judgment")
            raw[key] = json.dumps({"winner": v})

    if log.exists():
        for r in load_jsonl(log):
            ingest(r)
    queue = deque(
        (o, g) for o, g in jobs(pairs, single) if not all((p["task_id"], o) in raw for p in g)
    )
    client = OpenAI(
        api_key=os.environ["GLM_API_KEY"].strip(),
        base_url="https://open.bigmodel.cn/api/paas/v4",
        max_retries=0,
        timeout=90,
    )
    streak = 0
    while queue:
        o, g = queue.popleft()
        ids = [p["task_id"] for p in g]
        msg = messages(g, o)
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                extra_body={"thinking": {"type": "disabled"}},
                response_format={"type": "json_object"},
                messages=msg,
            )
        except APIError as e:
            status = getattr(e, "status_code", None)
            if status not in (None, 408, 429, 500, 502, 503, 504) or streak >= 120:
                raise
            queue.append((o, g))
            streak += 1
            print(f"Retry {status} {e.code}", flush=True)
            time.sleep(min(30, 5 * streak))
            continue
        if resp.model.lower() != MODEL:
            raise ValueError("Unexpected model")
        r = {
            "ids": ids,
            "order": o,
            "request_id": resp.id,
            "model": resp.model,
            "messages": msg,
            "reply": resp.choices[0].message.content,
        }
        ingest(r)
        with log.open("a") as f:
            print(json.dumps(r), file=f)
        streak = 0
        print(f"{len(raw)}/120 saved", flush=True)
    if len(raw) != 120:
        raise ValueError("Incomplete run")
    slots = {m["task_id"]: m["candidate_slot"] for m in load_jsonl(ROOT / "mapping.jsonl")}
    path = ROOT / "votes.jsonl"
    done = {r["task_id"] for r in load_jsonl(path)}
    with path.open("a") as f:
        for p in pairs:
            tid = p["task_id"]
            if tid not in done:
                replies = iter([raw[tid, "ab"], raw[tid, "ba"]])
                print(json.dumps(judge_pair(p, slots[tid], lambda _, it=replies: next(it))), file=f)


if __name__ == "__main__":
    main()
