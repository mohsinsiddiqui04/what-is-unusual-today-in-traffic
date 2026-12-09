"""Dashboard step 1: per source, the detector input table and (with enough data) both detector outputs.

Usage (from the project root):  PYTHONPATH=src python scripts/make_dashboard_data.py
"""
from pathlib import Path

from traffic_anomaly import dashboard_data as dd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "dashboard"    # one sub-folder per source (never mixed)

for source in dd.SOURCES:
    note = dd.make_source(ROOT, source, OUT)
    print(f"{source}: {note or 'both detectors run'}")
