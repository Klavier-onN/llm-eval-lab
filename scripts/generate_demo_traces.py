#!/usr/bin/env python3
"""Generate reproducible offline benchmark tasks, recorded traces, and Judge audit data.

Clearly separated under data/demo/ so offline CI and reviewers can reproduce every
statistical test, calibration estimate, and cascade curve without requiring API keys.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "data" / "demo"
SEED = 20261217
N_TASKS = 400
N_GOLD = 120


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_all(out_dir: Path = DEMO_DIR, seed: int = SEED) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    categories = np.array(["json_extraction", "tool_calling", "sql_reasoning", "policy_qa"])
    cat_probs = np.array([0.30, 0.30, 0.20, 0.20])
    difficulties = np.array(["easy", "medium", "hard"])
    diff_probs = np.array([0.45, 0.35, 0.20])

    task_cats = rng.choice(categories, size=N_TASKS, p=cat_probs)
    task_diffs = rng.choice(difficulties, size=N_TASKS, p=diff_probs)
    # Latent task hardness shared across all systems (creates realistic paired correlation)
    diff_offset = np.where(task_diffs == "easy", -1.1, np.where(task_diffs == "medium", 0.0, 1.35))
    latent_hardness = diff_offset + rng.normal(0.0, 0.85, size=N_TASKS)

    tasks_path = out_dir / "eval_tasks.jsonl"
    with tasks_path.open("w", encoding="utf-8") as fh:
        for i in range(N_TASKS):
            rec = {
                "task_id": f"T{i + 1:04d}",
                "category": str(task_cats[i]),
                "difficulty": str(task_diffs[i]),
                "required_keys": ["intent", "entities", "answer"],
                "prompt": f"[{task_cats[i]}/{task_diffs[i]}] Structured evaluation task #{i + 1}",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 5 candidate systems spanning cheap-fast to frontier-expensive
    systems = [
        {
            "system_id": "small-zero-shot",
            "model_name": "qwen-mini",
            "prompt_version": "v1-zero-shot",
            "skill": 0.95,
            "schema_skill": 2.10,
            "in_tok": 420,
            "out_tok": 120,
            "price_in_1m": 0.15,
            "price_out_1m": 0.60,
            "lat_med": 480.0,
            "lat_sigma": 0.32,
        },
        {
            "system_id": "small-cot",
            "model_name": "qwen-mini",
            "prompt_version": "v2-cot",
            "skill": 1.05,
            "schema_skill": 1.95,
            "in_tok": 560,
            "out_tok": 280,
            "price_in_1m": 0.15,
            "price_out_1m": 0.60,
            "lat_med": 820.0,
            "lat_sigma": 0.35,
        },
        {
            "system_id": "small-schema-v2",
            "model_name": "qwen-mini",
            "prompt_version": "v3-schema-guard",
            "skill": 1.48,
            "schema_skill": 2.85,
            "in_tok": 510,
            "out_tok": 150,
            "price_in_1m": 0.15,
            "price_out_1m": 0.60,
            "lat_med": 540.0,
            "lat_sigma": 0.30,
        },
        {
            "system_id": "mid-structured",
            "model_name": "deepseek-chat",
            "prompt_version": "v3-schema-guard",
            "skill": 1.95,
            "schema_skill": 3.40,
            "in_tok": 510,
            "out_tok": 170,
            "price_in_1m": 0.55,
            "price_out_1m": 1.65,
            "lat_med": 980.0,
            "lat_sigma": 0.36,
        },
        {
            "system_id": "frontier-structured",
            "model_name": "frontier-pro",
            "prompt_version": "v3-schema-guard",
            "skill": 2.45,
            "schema_skill": 4.00,
            "in_tok": 510,
            "out_tok": 190,
            "price_in_1m": 2.50,
            "price_out_1m": 10.00,
            "lat_med": 1450.0,
            "lat_sigma": 0.42,
        },
    ]

    traces_path = out_dir / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as fh:
        for sys_cfg in systems:
            p_schema = _sigmoid(sys_cfg["schema_skill"] - 0.55 * latent_hardness)
            schema_valid = (rng.random(N_TASKS) < p_schema).astype(int)

            p_correct = _sigmoid(sys_cfg["skill"] - 0.95 * latent_hardness)
            is_correct = ((rng.random(N_TASKS) < p_correct) & (schema_valid == 1)).astype(int)
            tool_correct = np.where(
                task_cats == "tool_calling",
                is_correct,
                schema_valid,
            )

            # Calibrated-but-noisy confidence score usable by the cascade router
            raw_conf = np.clip(
                p_correct + rng.normal(0.0, 0.08, size=N_TASKS),
                0.02,
                0.99,
            )
            confidence = np.where(schema_valid == 1, raw_conf, np.minimum(raw_conf, 0.45))

            in_tokens = np.maximum(
                80,
                rng.normal(sys_cfg["in_tok"], sys_cfg["in_tok"] * 0.15, size=N_TASKS).astype(int),
            )
            out_tokens = np.maximum(
                30,
                rng.normal(sys_cfg["out_tok"], sys_cfg["out_tok"] * 0.22, size=N_TASKS).astype(int),
            )
            latency = rng.lognormal(
                mean=np.log(sys_cfg["lat_med"]),
                sigma=sys_cfg["lat_sigma"],
                size=N_TASKS,
            )
            cost = (
                in_tokens * sys_cfg["price_in_1m"] + out_tokens * sys_cfg["price_out_1m"]
            ) / 1_000_000.0

            for i in range(N_TASKS):
                rec = {
                    "task_id": f"T{i + 1:04d}",
                    "category": str(task_cats[i]),
                    "difficulty": str(task_diffs[i]),
                    "system_id": sys_cfg["system_id"],
                    "model_name": sys_cfg["model_name"],
                    "prompt_version": sys_cfg["prompt_version"],
                    "is_correct": int(is_correct[i]),
                    "schema_valid": int(schema_valid[i]),
                    "tool_correct": int(tool_correct[i]),
                    "confidence": round(float(confidence[i]), 4),
                    "input_tokens": int(in_tokens[i]),
                    "output_tokens": int(out_tokens[i]),
                    "latency_ms": round(float(latency[i]), 1),
                    "cost_usd": round(float(cost[i]), 7),
                }
                fh.write(json.dumps(rec) + "\n")

    # Judge gold audit set: demonstrates optimistic raw judge + position bias flip rate
    judge_path = out_dir / "judge_audit.jsonl"
    human_true = (rng.random(N_GOLD) < 0.72).astype(int)
    # Judge has high sensitivity (0.93) but lower specificity (0.68) -> overstates raw pass rate
    judge_ab = np.where(
        human_true == 1,
        (rng.random(N_GOLD) < 0.93).astype(int),
        (rng.random(N_GOLD) < 0.32).astype(int),
    )
    # Swapping A/B order flips ~11% of borderline judgments
    flip_mask = rng.random(N_GOLD) < 0.11
    judge_ba = np.where(flip_mask, 1 - judge_ab, judge_ab)

    with judge_path.open("w", encoding="utf-8") as fh:
        for i in range(N_GOLD):
            rec = {
                "task_id": f"T{i + 1:04d}",
                "human_label": int(human_true[i]),
                "judge_label_ab": int(judge_ab[i]),
                "judge_label_ba": int(judge_ba[i]),
            }
            fh.write(json.dumps(rec) + "\n")

    return {
        "tasks": tasks_path,
        "traces": traces_path,
        "judge_audit": judge_path,
    }


def main() -> int:
    paths = generate_all()
    for name, path in paths.items():
        print(f"wrote {name}: {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
