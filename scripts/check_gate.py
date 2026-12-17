"""Fail on paired accuracy regression or an absolute candidate budget breach."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.schema import load_jsonl
from src.stats import mcnemar_test


def check(rows, baseline, candidate, max_p95_ms, max_cost_1k):
    if baseline == candidate or not all(
        math.isfinite(x) and x >= 0 for x in (max_p95_ms, max_cost_1k)
    ):
        raise ValueError("Need distinct systems and finite nonnegative limits")
    df = pd.DataFrame(rows)
    pair = df[df.system_id.isin([baseline, candidate])]
    if pair.task_id.isna().any() or not pair.is_correct.isin([0, 1]).all():
        raise ValueError("Invalid task ID or binary label")
    wide = pair.pivot(index="task_id", columns="system_id", values="is_correct")
    if len(wide.columns) != 2 or wide.isna().any().any():
        raise ValueError("Need complete matched pairs")
    wins, losses, p = mcnemar_test(wide[candidate], wide[baseline])
    metrics = pair[["latency_ms", "cost_usd"]].astype(float)
    if not np.isfinite(metrics.values).all() or (metrics < 0).any().any():
        raise ValueError("Invalid latency or cost")
    cand = metrics[pair.system_id == candidate]
    p95 = float(cand.latency_ms.quantile(0.95))
    cost = float(cand.cost_usd.mean() * 1000)
    failures = []
    if losses > wins and p < 0.05:
        failures.append("accuracy")
    if p95 > max_p95_ms:
        failures.append("p95_ms")
    if cost > max_cost_1k:
        failures.append("cost_1k_usd")
    return {
        "n": len(wide),
        "diff_pp": 100 * (wins - losses) / len(wide),
        "p_value": p,
        "p95_ms": p95,
        "cost_1k_usd": cost,
        "failures": failures,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--max-p95-ms", type=float, required=True)
    parser.add_argument("--max-cost-1k", type=float, required=True)
    args = vars(parser.parse_args())
    result = check(load_jsonl(args.pop("traces")), **args)
    print(json.dumps(result))
    raise SystemExit(int(bool(result["failures"])))
