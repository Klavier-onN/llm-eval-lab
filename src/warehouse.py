"""DuckDB SQL metrics layer for reproducible KPI aggregation."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def summarize_with_sql(traces: pd.DataFrame) -> pd.DataFrame:
    """Execute the staging and model summary SQL queries in an in-memory DuckDB instance."""
    con = duckdb.connect(":memory:")
    try:
        con.register("raw_traces", traces)
        stg_sql = (SQL_DIR / "01_stg_traces.sql").read_text(encoding="utf-8")
        summary_sql = (SQL_DIR / "02_model_summary.sql").read_text(encoding="utf-8")
        con.execute(stg_sql)
        return con.execute(summary_sql).df()
    finally:
        con.close()
