"""Data behind the dashboard (``dashboard/app.py``), built PER SOURCE so that NewSense and Ouster are never mixed.

Each source gets its own folder ``data/processed/dashboard/<source>/`` with its own feature table, detector outputs,
``dashboard_table.csv``, ``dashboard_drivers.csv`` and ``info.json``. Only 5-minute matrices are read, and every file
must say in its ``source`` column that it belongs to that source.

A source with fewer than ``MIN_DAYS`` local days cannot form a baseline (the detectors' ``min_days``): its detectors
are NOT run and the dashboard says so. The detector code is only called, never changed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from traffic_anomaly.detection.pd02_adapter import convert_pd02_files
from traffic_anomaly.detection.pipeline import run_isolation_forest_detection, run_statistical_detection

MATRIX_DIR = "reports/feature_matricies"
SOURCES = {                                   # source name -> label and the folder of its 5-minute matrices
    "json_5min_aggregation": {"label": "NewSense (21-25 Oct)", "folder": MATRIX_DIR},
    "ouster_log": {"label": "Ouster (29 Oct)", "folder": f"{MATRIX_DIR}/ouster_2026-10-29"},
}
MIN_DAYS = 3                                  # the default ``min_days`` of the detector pipeline
DETAILS_DIR = "reports/final_matrices/details"      # per-zone 5-minute values of the final matrices (local, not in git)
LANE_ZONES, CROSSWALK_ZONES = tuple(range(1, 12)), tuple(range(12, 24))     # zone numbers of the D lanes and the F crossing parts
LOCAL_TZ = "Europe/Berlin"
KEYS = ["window_start", "window_end", "intersection_id", "source_system", "region_id"]
DRIVER_COLUMNS = ["feature", "observed_value", "median", "mad", "robust_z", "baseline_source", "baseline_status", "is_anomaly"]


def files_of_source(root: Path, source: str) -> list[Path]:
    """The 5-minute matrices of one source (its folder only, not the sub-folders). Stops if a file is of another source."""
    folder = Path(root) / SOURCES[source]["folder"]
    files = sorted(folder.glob("feature_matrix*_5min.csv"))
    if not files:
        raise FileNotFoundError(f"no 5-minute feature matrix for {source} in {folder}")
    for f in files:
        found = pd.read_csv(f, usecols=["source"])["source"].unique().tolist()
        if found != [source]:
            raise ValueError(f"{f.name}: expected only rows of {source}, found {found} (sources are never mixed)")
    return files


def build_table(features: pd.DataFrame, stat: pd.DataFrame | None, iso: pd.DataFrame | None) -> pd.DataFrame:
    """One row per window: the features, both detector results and a ``status``.

    ``stat`` / ``iso`` = None means the detectors were not run for this source (status ``no_detector``).
    A window is ``unclassified`` when neither detector flags it and the statistical detector could not decide; the
    column ``stat_unclassified`` marks every such window, also those the Isolation Forest flags."""
    df = features.copy()
    no_data = df["is_low_coverage"].eq(True) | df["traffic_volume"].isna()
    if stat is None or iso is None:
        for c in ("stat_score", "stat_flag", "stat_triggered", "if_score", "if_flag"):
            df[c] = np.nan
        df["stat_unclassified"] = False
        df["status"] = np.where(no_data, "no_data", "no_detector")
        return df
    s = stat[KEYS + ["anomaly_score", "is_anomaly", "triggered_features"]].rename(
        columns={"anomaly_score": "stat_score", "is_anomaly": "stat_flag", "triggered_features": "stat_triggered"})
    i = iso[KEYS + ["anomaly_score", "is_anomaly"]].rename(columns={"anomaly_score": "if_score", "is_anomaly": "if_flag"})
    df = df.merge(s.assign(stat_row=True), on=KEYS, how="left", validate="one_to_one")
    df = df.merge(i, on=KEYS, how="left", validate="one_to_one")
    no_data = df["is_low_coverage"].eq(True) | df["traffic_volume"].isna()
    has_stat = df.pop("stat_row").eq(True)
    stat_on, if_on = df["stat_flag"].eq(True), df["if_flag"].eq(True)
    df["stat_unclassified"] = has_stat & df["stat_flag"].isna()
    unscored = ~has_stat & df["if_score"].isna()
    df["status"] = np.select(
        [no_data, unscored, stat_on & if_on, stat_on, if_on, df["stat_unclassified"]],
        ["no_data", "not_scored", "flagged_both", "flagged_statistical", "flagged_isolation_forest", "unclassified"],
        default="normal")
    return df


def _times(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("window_start", "window_end"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df


def zone_columns() -> list[str]:
    """The per-zone columns the map view needs: lane volume and queue, crossing near misses (PET <= 1 s)."""
    return ([f"{k}_lane_{z}" for z in LANE_ZONES for k in ("volume", "queue", "queue_m")]
            + [f"queue_lane_{z}_lower_bound" for z in LANE_ZONES]
            + [f"near_miss_cw{z}_pet_le_1s" for z in CROSSWALK_ZONES])


def zone_table_of_source(root: Path, source: str) -> tuple[pd.DataFrame | None, str]:
    """The per-zone values of ONE source, one row per 5-minute window (``window_start`` in UTC), and a note.

    They come from the ``feature_details_*_5min.csv`` files of ``reports/final_matrices/details`` (built by
    ``scripts/build_final_matrices.py``, not in git); only files whose ``source`` column says ``source`` are used, so
    sources are never mixed. Returns (None, note) when the files are not there: the map view then shows no zone values."""
    folder = Path(root) / DETAILS_DIR
    frames = []
    for f in sorted(folder.glob("feature_details_*_5min.csv")):
        d = pd.read_csv(f)
        if d["source"].dropna().unique().tolist() == [source]:
            frames.append(d)
    if not frames:
        return None, (f"No per-zone values: no 5-minute feature_details file of this source in {DETAILS_DIR}. Build the final "
                      "matrices (scripts/build_final_matrices.py), then run make_dashboard_data.py again.")
    d = pd.concat(frames, ignore_index=True)
    d["window_start"] = pd.to_datetime(d["window_start_utc"], utc=True)
    if d["window_start"].duplicated().any():
        raise ValueError(f"{DETAILS_DIR}: a window of {source} is in more than one file")
    missing = [c for c in zone_columns() if c not in d.columns]
    if missing:
        raise ValueError(f"{DETAILS_DIR}: columns missing {missing[:3]}...")
    return d[["window_start"] + zone_columns()].sort_values("window_start").reset_index(drop=True), ""


def make_source(root: Path, source: str, out_dir: Path) -> str:
    """Step 1 (``scripts/make_dashboard_data.py``): feature table and, if there is enough data, both detectors of ONE
    source into ``out_dir/<source>/``. Returns the note shown when the detectors were not run ("" = they ran)."""
    out = Path(out_dir) / source
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.csv"):                        # no file of an earlier run may survive
        old.unlink()
    feature_file = out / "pd03_features.csv"
    # near_miss_count follows config.NEAR_MISS_COUNT_AS_MODEL_INPUT (the delivered default of the adapter)
    convert_pd02_files(files_of_source(root, source), feature_file, source_system=source)
    days = _times(pd.read_csv(feature_file))["window_start"].dt.tz_convert(LOCAL_TZ).dt.date.nunique()
    note = ""
    if days < MIN_DAYS:
        note = (f"No detector results: not enough data. This source has {days} day(s); the baselines need at least "
                f"{MIN_DAYS} days.")
    else:
        statistical = run_statistical_detection(feature_file)
        forest = run_isolation_forest_detection(feature_file)
        for name, frame in (("stat_windows", statistical["window_anomalies"]),
                            ("stat_features", statistical["feature_anomalies"]),
                            ("if_anomalies", forest["window_anomalies"])):
            frame.to_csv(out / f"{name}.csv", index=False)
    zones, zone_note = zone_table_of_source(root, source)        # per-zone values for the map view (local file)
    if zones is not None:
        zones.to_csv(out / "zone_features.csv", index=False)
    (out / "info.json").write_text(json.dumps(
        {"source": source, "label": SOURCES[source]["label"], "days": int(days), "detector_note": note,
         "zone_note": zone_note}, indent=2) + "\n")
    return note


def table_of_source(source: str, out_dir: Path) -> pd.DataFrame:
    """Step 2 (``scripts/build_dashboard_table.py``): ``dashboard_table.csv`` and ``dashboard_drivers.csv`` of one source."""
    out = Path(out_dir) / source
    features = _times(pd.read_csv(out / "pd03_features.csv"))
    if features["source_system"].unique().tolist() != [source]:
        raise ValueError(f"{out}: the feature table is not only {source}")
    if json.loads((out / "info.json").read_text())["detector_note"]:
        stat = iso = None
        drivers = pd.DataFrame(columns=KEYS + DRIVER_COLUMNS)
    else:
        stat, iso = (_times(pd.read_csv(out / f"{n}.csv")) for n in ("stat_windows", "if_anomalies"))
        drivers = _times(pd.read_csv(out / "stat_features.csv"))[KEYS + DRIVER_COLUMNS]
    table = build_table(features, stat, iso)
    table.to_csv(out / "dashboard_table.csv", index=False)
    drivers.to_csv(out / "dashboard_drivers.csv", index=False)
    return table
