#!/usr/bin/env bash
set -eu
export OPENAI_API_KEY="${GLM_API_KEY:?missing GLM_API_KEY}"
export OPENAI_BASE_URL=https://open.bigmodel.cn/api/paas/v4
for variant in direct steps verify; do
    python -m scripts.run_eval --tasks data/live/eval_tasks.jsonl --out data/live/traces.jsonl \
        --model glm-4.7-flash --prompt-version "$variant" --system-id "$variant" \
        --price-in-1m 0 --price-out-1m 0 "$@"
done
