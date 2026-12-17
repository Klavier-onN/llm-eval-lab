"""Five matched GSM8K problems per call. Preserve request metrics at batch level."""

import json
import os
import time

from scripts.run_flash import MODEL, PROMPTS, ROOT
from src.diagnostics import score
from src.schema import load_jsonl

DIR = ROOT / "batch5"
LOG = DIR / "requests.jsonl"


def schedule(tasks):
    if len(tasks) != 200 or len({t["task_id"] for t in tasks}) != 200:
        raise ValueError("Expected 200 unique tasks")
    names = list(PROMPTS)
    for i in range(34):
        group = tasks[30 + 5 * i : 35 + 5 * i]
        for j in range(3):
            yield i + 1, names[(i + j) % 3], group


def payload(group, name):
    system = (
        "Solve each of the five independent questions. Return one valid JSON object keyed by the exact supplied IDs. Each value must be an object with answer and numeric confidence in [0,1]. For each value: "
        + PROMPTS[name]
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps({t["task_id"]: t["prompt"] for t in group})},
    ]


def extract(raw, group):
    try:
        obj = json.loads(raw)
    except ValueError:
        obj = None
    if not isinstance(obj, dict) or set(obj) != {t["task_id"] for t in group}:
        raise ValueError("Cannot match response IDs")
    return [score(t, json.dumps(obj[t["task_id"]], ensure_ascii=False)) for t in group]


def main():
    from openai import APIError, OpenAI

    DIR.mkdir(exist_ok=True)
    tasks = load_jsonl(ROOT / "eval_tasks.jsonl")
    done = {(r["batch"], r["system_id"]) for r in load_jsonl(LOG)} if LOG.exists() else set()
    client = OpenAI(
        api_key=os.environ["GLM_API_KEY"].strip(),
        base_url="https://open.bigmodel.cn/api/paas/v4",
        max_retries=0,
        timeout=240,
    )
    with LOG.open("a") as out:
        from collections import Counter, deque

        queue = deque(job for job in schedule(tasks) if job[:2] not in done)
        queue.rotate(-1)
        counts = Counter()
        streak = 0
        while queue:
            batch, name, group = queue.popleft()
            if (batch, name) in done:
                continue
            messages = payload(group, name)
            failures = counts[batch, name]
            while True:
                start = time.monotonic()
                try:
                    resp = client.chat.completions.create(
                        model=MODEL,
                        temperature=0,
                        extra_body={"thinking": {"type": "disabled"}},
                        response_format={"type": "json_object"},
                        messages=messages,
                    )
                except APIError as e:
                    status = getattr(e, "status_code", None)
                    if status not in (None, 408, 429, 500, 502, 503, 504) or failures >= 120:
                        raise SystemExit(f"HTTP {status}, code {e.code}") from None
                    counts[batch, name] += 1
                    queue.append((batch, name, group))
                    streak += 1
                    delay = min(30, 5 * streak)
                    print(f"HTTP {status} {e.code}, waiting {delay}s", flush=True)
                    time.sleep(delay)
                    break
                if resp.model.lower() != MODEL:
                    raise SystemExit("Unexpected model")
                r = {
                    "batch": batch,
                    "system_id": name,
                    "model_name": resp.model,
                    "request_id": resp.id,
                    "messages": messages,
                    "raw_response": resp.choices[0].message.content or "",
                    "latency_ms": round((time.monotonic() - start) * 1000, 1),
                    "input_tokens": resp.usage.prompt_tokens,
                    "output_tokens": resp.usage.completion_tokens,
                    "finish_reason": resp.choices[0].finish_reason,
                    "cost_usd": 0,
                    "retries": failures,
                }
                try:
                    extract(r["raw_response"], group)
                except ValueError:
                    with (DIR / "unmatched.jsonl").open("a") as err:
                        print(json.dumps(r), file=err)
                    raise
                print(json.dumps(r), file=out, flush=True)
                streak = 0
                done.add((batch, name))
                print(f"{len(done)}/102 matched batches", flush=True)
                break


if __name__ == "__main__":
    main()
