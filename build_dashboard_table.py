"""Dashboard step 2: per source, one table with a status per window (run make_dashboard_data.py first).

Usage (from the project root):  PYTHONPATH=src python scripts/build_dashboard_table.py
"""
from pathlib import Path

from traffic_anomaly import dashboard_data as dd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "dashboard"

for source in dd.SOURCES:
    table = dd.table_of_source(source, OUT)
    print(f"\n=== {source}: {len(table)} windows")
    print(table["status"].value_counts().to_string())
    if table["stat_flag"].notna().any() or table["stat_unclassified"].any():
        print(f"statistical flags {int(table.stat_flag.eq(True).sum())}, Isolation Forest flags "
              f"{int(table.if_flag.eq(True).sum())}, statistical unclassified {int(table.stat_unclassified.sum())}")
