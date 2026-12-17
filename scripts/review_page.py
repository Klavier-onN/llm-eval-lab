"""Build a local, offline annotation page containing only the blinded review data."""

import hashlib
import json
from pathlib import Path

from src.schema import load_jsonl

ROOT = Path("data/live/review")


def build(root):
    rows = load_jsonl(root / "review.jsonl")
    fields = ("task_id", "question", "reference", "A", "B")
    public = [{k: r[k] for k in fields} for r in rows]
    data = json.dumps(public, ensure_ascii=False).replace("<", "\\u003c")
    version = hashlib.sha256(data.encode()).hexdigest()[:16]
    template = Path(__file__).with_name("review.html").read_text()
    (root / "index.html").write_text(
        template.replace("__HASH__", version).replace("__PAIRS__", data)
    )


if __name__ == "__main__":
    build(ROOT)
