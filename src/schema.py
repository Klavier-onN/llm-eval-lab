"""Task schema validation and JSONL trace ingestion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_TRACE_COLUMNS = (
    "task_id",
    "category",
    "difficulty",
    "system_id",
    "model_name",
    "prompt_version",
    "is_correct",
    "schema_valid",
    "tool_correct",
    "confidence",
    "input_tokens",
    "output_tokens",
    "latency_ms",
    "cost_usd",
)


def validate_tool_payload(raw_text: str, required_keys: tuple[str, ...]) -> tuple[bool, dict[str, Any]]:
    """Validate that a model output parses as a JSON object with all required keys."""
    try:
        parsed = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return False, {}

    if not isinstance(parsed, dict):
        return False, {}

    missing = [key for key in required_keys if key not in parsed or parsed[key] in (None, "")]
    if missing:
        return False, parsed
    return True, parsed


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load newline-delimited JSON records, ignoring blank lines."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")
    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def load_traces(path: str | Path) -> pd.DataFrame:
    """Load evaluation traces into a validated DataFrame."""
    records = load_jsonl(path)
    if not records:
        raise ValueError(f"No trace records found in {path}")
    df = pd.DataFrame(records)
    missing = set(REQUIRED_TRACE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Trace file missing required columns: {sorted(missing)}")

    for col in ("is_correct", "schema_valid", "tool_correct", "input_tokens", "output_tokens"):
        df[col] = df[col].astype(int)
    for col in ("confidence", "latency_ms", "cost_usd"):
        df[col] = df[col].astype(float)
    return df
