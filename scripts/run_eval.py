#!/usr/bin/env python3
"""Live OpenAI-compatible evaluation runner (Qwen / DeepSeek / OpenAI / Gemini).

Records real model responses into the exact same traces.jsonl schema consumed by
src.main, so live evaluations plug directly into the statistical & routing pipeline.

Example:
    export OPENAI_API_KEY="sk-..."
    export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
    python scripts/run_eval.py --model qwen-plus --system-id qwen-plus-v1 \
        --tasks data/demo/eval_tasks.jsonl --out data/live/traces.jsonl --limit 20
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from src.schema import load_jsonl, validate_tool_payload


def run_live(
    tasks_path: Path,
    out_path: Path,
    model: str,
    system_id: str,
    prompt_version: str,
    price_in_1m: float,
    price_out_1m: float,
    limit: int | None = None,
) -> int:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Install live dependencies first: pip install -e '.[live]'") from exc

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY environment variable is required for live runs.")

    client = OpenAI(
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )
    tasks = load_jsonl(tasks_path)
    if limit is not None:
        tasks = tasks[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        for task in tasks:
            req_keys = tuple(task.get("required_keys", ["intent", "entities", "answer"]))
            sys_prompt = (
                "Return strictly valid JSON with keys: "
                f"{', '.join(req_keys)}, and a numeric field 'confidence' in [0, 1]."
            )
            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": task["prompt"]},
                ],
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            content = resp.choices[0].message.content or ""
            schema_ok, parsed = validate_tool_payload(content, req_keys)

            usage = resp.usage
            in_tok = int(usage.prompt_tokens) if usage else 0
            out_tok = int(usage.completion_tokens) if usage else 0
            cost = (in_tok * price_in_1m + out_tok * price_out_1m) / 1_000_000.0

            expected = task.get("expected_answer")
            if expected is not None:
                is_correct = int(schema_ok and str(parsed.get("answer")).strip() == str(expected))
            else:
                is_correct = int(schema_ok)

            conf = float(parsed.get("confidence", 0.5)) if schema_ok else 0.1
            conf = max(0.0, min(1.0, conf))

            record = {
                "task_id": task["task_id"],
                "category": task.get("category", "general"),
                "difficulty": task.get("difficulty", "medium"),
                "system_id": system_id,
                "model_name": model,
                "prompt_version": prompt_version,
                "is_correct": is_correct,
                "schema_valid": int(schema_ok),
                "tool_correct": int(schema_ok),
                "confidence": round(conf, 4),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_ms": round(elapsed_ms, 1),
                "cost_usd": round(cost, 7),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Recorded {len(tasks)} live traces for '{system_id}' -> {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live LLM evaluation and record traces.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--system-id", required=True)
    parser.add_argument("--prompt-version", default="v1")
    parser.add_argument("--price-in-1m", type=float, default=0.50)
    parser.add_argument("--price-out-1m", type=float, default=1.50)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    return run_live(
        tasks_path=args.tasks,
        out_path=args.out,
        model=args.model,
        system_id=args.system_id,
        prompt_version=args.prompt_version,
        price_in_1m=args.price_in_1m,
        price_out_1m=args.price_out_1m,
        limit=args.limit,
    )


if __name__ == "__main__":
    raise SystemExit(main())
