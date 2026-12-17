"""Run matched GSM8K prompts with rotated order, a single fixed model and resumable output."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.run_eval import PROMPTS, evaluate_one
from src.schema import load_jsonl

ROOT = Path("data/live")
MODEL = "glm-4.7-flash"


def pending(tasks, previous, limit):
    by_id = {t["task_id"]: t for t in tasks}
    if len(tasks) != len(by_id) or not 1 <= limit <= len(tasks):
        raise ValueError("Invalid sample size or duplicate tasks")
    done = set()
    for r in previous:
        tid, variant = r["task_id"], r["system_id"]
        if (
            (tid, variant) in done
            or variant not in PROMPTS
            or r["model_name"] != MODEL
            or r["prompt_version"] != variant
        ):
            raise ValueError("Duplicate or incompatible trace")
        if any(r[k] != by_id[tid][k] for k in ("prompt", "expected_answer")):
            raise ValueError("Task changed since previous run")
        done.add((tid, variant))
    names = list(PROMPTS)
    for i, task in enumerate(tasks[:limit]):
        start = i % len(names)
        for name in names[start:] + names[:start]:
            if (task["task_id"], name) not in done:
                yield task, name


def main():
    from openai import APIError, OpenAI

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    tasks = load_jsonl(ROOT / "eval_tasks.jsonl")
    out = ROOT / "traces.jsonl"
    previous = load_jsonl(out) if out.exists() else []
    jobs = list(pending(tasks, previous, args.limit))
    if not jobs:
        print("All requested traces already recorded.")
        return
    key = os.environ.get("GLM_API_KEY", "").strip()
    if not key:
        raise SystemExit("Missing GLM_API_KEY")
    with (
        OpenAI(
            api_key=key, base_url="https://open.bigmodel.cn/api/paas/v4", timeout=90, max_retries=0
        ) as client,
        out.open("a", encoding="utf-8") as f,
    ):

        def request(job):
            task, name = job
            return evaluate_one(client, task, MODEL, name, name, 0, 0)

        completed = 0
        width = args.workers
        retries = 0
        last_success = time.monotonic()
        with ThreadPoolExecutor(max_workers=width) as pool:
            while jobs:
                batch, jobs = jobs[:width], jobs[width:]
                futures = [pool.submit(request, job) for job in batch]
                retry = []
                for job, future in zip(batch, futures):
                    try:
                        row = future.result()
                    except APIError as exc:
                        status = getattr(exc, "status_code", None)
                        if status in (None, 408, 429, 500, 502, 503, 504):
                            print(f"Transient HTTP {status}, code {exc.code}", flush=True)
                            retry.append(job)
                            continue
                        raise SystemExit(
                            f"{type(exc).__name__} HTTP {status}. Previous results saved."
                        ) from None
                    if row["response_model"] and row["response_model"].lower() != MODEL:
                        raise SystemExit("Unexpected response model. Stopping.")
                    print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
                    last_success = time.monotonic()
                    completed += 1
                    if completed <= 3 or completed % 10 == 0 or not jobs:
                        print(f"{len(previous) + completed} total", flush=True)
                if retry:
                    retries += 1
                    if time.monotonic() - last_success > 3600:
                        raise SystemExit("Repeated API failures. Previous results saved.")
                    width = max(1, width - 1)
                    print(f"Retrying {len(retry)} requests with concurrency {width}", flush=True)
                    jobs = retry + jobs
                    time.sleep(min(120, 5 * 2**min(retries, 5)))
                else:
                    retries = 0


if __name__ == "__main__":
    main()
