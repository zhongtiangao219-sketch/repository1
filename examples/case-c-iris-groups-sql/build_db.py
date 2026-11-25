#!/usr/bin/env python3
"""Build the SQLite database this example reads, from the text CSV next to it.

The submission must consist of UTF-8 text only, so the database is generated at
run time instead of being shipped as a binary file:

    python3 examples/case-c-iris-groups-sql/build_db.py
    python3 scripts/run_analysis.py --case examples/case-c-iris-groups-sql/case.json --out /tmp/out-c
"""

from __future__ import annotations

import os
import sqlite3

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "iris.csv")
DB = os.path.join(HERE, "iris.db")


def main() -> int:
    frame = pd.read_csv(CSV)
    if os.path.exists(DB):
        os.remove(DB)
    with sqlite3.connect(DB) as conn:
        frame.to_sql("iris_measurements", conn, index=False)
        counts = frame.groupby("species", as_index=False).size().rename(columns={"size": "n"})
        counts.to_sql("species_counts", conn, index=False)
    print(f"built {DB}: {len(frame)} rows, {frame.shape[1]} columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
