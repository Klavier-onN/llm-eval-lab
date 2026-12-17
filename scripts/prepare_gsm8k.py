"""Build a deterministic sample of OpenAI's GSM8K test split."""

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def sample(data):
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected GSM8K test file checksum")
    lines = data.splitlines()
    for i in random.Random(2026).sample(range(len(lines)), 200):
        row = json.loads(lines[i])
        solution, answer = row["answer"].rsplit("#### ", 1)
        steps = solution.count("<<")
        yield {
            "task_id": f"gsm8k-test-{i + 1}",
            "category": "gsm8k",
            "difficulty": "easy" if steps <= 2 else "medium" if steps <= 4 else "hard",
            "required_keys": ["answer"],
            "prompt": row["question"],
            "expected_answer": answer.strip().replace(",", ""),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    data = (
        args.source.read_bytes() if args.source else urllib.request.urlopen(URL, timeout=30).read()
    )
    path = Path("data/live/eval_tasks.jsonl")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(t) + "\n" for t in sample(data)))
