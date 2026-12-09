"""F8: the final feature matrices of the six days (21-25 Oct NewSense, 29 Oct Ouster) at 1, 2 and 5 minutes.

Writes ONLY to ``reports/final_matrices/``; the matrices that are tracked in git (``reports/feature_matricies/``) are
NOT touched. Each window length has its own folder, so that a reader of "all CSVs of a folder" cannot mix them.

    <N>min/feature_matrix_combined_<first>_<last>_<N>min.csv      the matrix
    details/feature_details_combined_..._<N>min.csv               per D zone / per F zone
    events/near_misses_<day>.csv                                  every counted near miss, for the check against video
    summaries/<day>.json                                          settings, notes and the numbers of the report
    report_days.csv, report_zones.csv                             (``--report``) the tables of the report

Re-ID stitching is OFF. The tables of a day are built in ``--work`` (a temporary folder) and removed afterwards.

Usage:  PYTHONPATH=src python scripts/build_final_matrices.py --work DIR [--day 2026-10-25 ...]
        PYTHONPATH=src python scripts/build_final_matrices.py --report
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

from traffic_anomaly import config, feature_matrix as fm, loader, near_miss, zone_features, zones

OUT = config.REPORTS_DIR / "final_matrices"
WINDOWS_MIN = (1, 2, 5)
NEWSENSE_DAYS = ("2026-10-21", "2026-10-22", "2026-10-23", "2026-10-24", "2026-10-25")
OUSTER_DAY = "2026-10-29"
DAYS = NEWSENSE_DAYS + (OUSTER_DAY,)
OLD_TRACKED = "reports/feature_matricies"                  # the old 21-25 Oct matrices as committed in git
OLD_LOCAL = config.PROCESSED_DIR / "feature_matrix"        # the old runs on disk (old 20 zones, previous poses)
EVENT_COLUMNS = ["event_time_utc", "event_time_local", "crossing_zone", "crossing_name", "pet_s", "vehicle_first",
                 "veh_class", "veh_track_uid", "ped_track_uid", "veh_speed_kmh", "other_speed_kmh", "cell_x_m", "cell_y_m",
                 "frame_transition"]


def input_files(day: str) -> list[Path]:
    if day == OUSTER_DAY:
        return loader.find_log_files(config.LIDAR_LOG_DIR)
    return sorted((config.RAW_DIR / f"k305_object_list_{day}_aggregation_5min").glob("*.json"))


def stem(files: list[Path]) -> str:
    return f"combined_{fm.file_stem(files[0])}_{fm.file_stem(files[-1])}"


def counted_near_misses(events: pd.DataFrame) -> pd.DataFrame:
    """The events behind the near-miss column: vehicle-pedestrian, cell inside an F zone, PET <= the configured limit."""
    keep = ((events["pair_type"] == "pedestrian-vehicle") & events["crossing_zone"].isin(zone_features.CROSSWALKS)
            & (events["pet_s"] <= config.NEAR_MISS_PET_S))
    e = events[keep].copy()
    t = pd.to_datetime(e["event_time_utc"], utc=True)
    e["event_time_local"] = fm.local_time_columns(t)["time_local"]
    e["frame_transition"] = fm.overlaps_transition(t, t + pd.Timedelta(microseconds=1))       # the span lies on 29 Oct
    return e.sort_values("event_time_utc").reindex(columns=EVENT_COLUMNS)


def build_day(day: str, work: Path) -> None:
    files = input_files(day)
    if not files:
        raise FileNotFoundError(f"no input files for {day}")
    if config.MERGE_REID_CHAINS:
        raise ValueError("config.MERGE_REID_CHAINS must stay off for the final matrices")
    tables = work / day
    shutil.rmtree(tables, ignore_errors=True)
    started = time.time()
    fm.build_dataset(files, tables, merge_reid_chains=False)
    tracks = loader.load_tracks(data_dir=tables)
    summary = {"day": day, "files": len(files), "first_file": files[0].name, "last_file": files[-1].name,
               "merge_reid_chains": False, "ouster_frame_fix": config.OUSTER_FRAME_FIX, "near_miss_pet_s": config.NEAR_MISS_PET_S,
               "tracks": int(len(tracks)), "longest_track_s": float(tracks["duration_s"].max()), "windows": {}}
    counted = {}
    for minutes in WINDOWS_MIN:
        matrix, events, info, _, details = fm.build_matrix(tables, minutes)
        for folder, name, table in ((f"{minutes}min", "feature_matrix", matrix), ("details", "feature_details", details)):
            (OUT / folder).mkdir(parents=True, exist_ok=True)
            base = OUT / folder / f"{name}_{stem(files)}_{minutes}min"
            table.to_csv(f"{base}.csv", index=False)
            table.to_parquet(f"{base}.parquet", index=False)
        e = counted_near_misses(events)
        counted[minutes] = len(e)
        usable = matrix[~matrix["is_low_coverage"]]
        summary["windows"][str(minutes)] = {
            "rows": int(len(matrix)), "low_coverage_rows": int(matrix["is_low_coverage"].sum()),
            "nan_share_pct": round(100 * float(matrix[fm.MATRIX_FEATURES].isna().to_numpy().mean()), 2),
            "frame_transition_rows": int(matrix["frame_transition"].sum()),
            "volume_total": int(usable["volume_total"].sum()), "near_miss_in_matrix": int(usable["near_miss_ped_veh_pet_le_1s"].sum()),
            "volume_per_zone": {int(z): int(details[f"volume_lane_{z}"].sum()) for z in zone_features.LANES},
            "utc_offsets": matrix["utc_offset"].value_counts().to_dict()}
        if minutes == 5:
            (OUT / "events").mkdir(parents=True, exist_ok=True)
            e.to_csv(OUT / "events" / f"near_misses_{day}.csv", index=False)
            summary.update({"near_misses_all_windows": int(len(e)),
                            "near_misses_per_zone": {str(k): int(v) for k, v in e["crossing_name"].value_counts().items()},
                            "pose": info["pose"], "source": info["source"], "notes": info["notes"],
                            "queue_lower_bound_lanes": info["queue_lower_bound_lanes"]})
        print(f"{day} {minutes} min: {len(matrix)} rows, volume {summary['windows'][str(minutes)]['volume_total']}, near misses {len(e)}, "
              f"{time.time() - started:.0f} s", flush=True)
    if len(set(counted.values())) != 1:
        raise RuntimeError(f"{day}: the window lengths do not agree on the near misses: {counted}")
    summary["seconds"] = round(time.time() - started)
    (OUT / "summaries").mkdir(parents=True, exist_ok=True)
    (OUT / "summaries" / f"{day}.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    shutil.rmtree(tables)


# --------------------------------------------------------------------------- #
# Old against new
# --------------------------------------------------------------------------- #
def old_matrix(day: str) -> pd.DataFrame | None:
    """The previous 5-minute matrix of a day: from git for 21-25 Oct, from the old run on disk for 29 Oct."""
    if day == OUSTER_DAY:
        found = sorted(OLD_LOCAL.glob(f"{day}_06-20-00_to_*/feature_matrix_combined_*_5min.csv"))
        return pd.read_csv(found[0]) if found else None
    name = f"{OLD_TRACKED}/feature_matrix_combined_{day}_00-00-00_{day}_23-55-00_5min.csv"
    shown = subprocess.run(["git", "show", f"HEAD:{name}"], capture_output=True, text=True, cwd=config.ROOT)
    return pd.read_csv(io.StringIO(shown.stdout)) if shown.returncode == 0 else None


def old_lane_volumes(day: str) -> dict:
    """Volume per OLD lane zone of the old run on disk (other zones, other numbers: not comparable zone by zone)."""
    found = sorted(OLD_LOCAL.glob(f"{day}_*_to_*/feature_details_combined_*_5min.csv"))
    if not found:
        return {}
    d = pd.read_csv(found[0])
    return {int(c.rsplit("_", 1)[1]): int(d[c].sum()) for c in d.columns if c.startswith("volume_lane_")}


def report() -> None:
    names = {p["zone_no"]: p["name"] for p in zones.load().props}
    rows, per_zone = [], []
    for day in DAYS:
        s = json.loads((OUT / "summaries" / f"{day}.json").read_text())
        old, w5 = old_matrix(day), s["windows"]["5"]
        new = pd.read_csv(next((OUT / "5min").glob(f"*{day}*_5min.csv")))
        row = {"day": day, "source": s["source"], **{f"rows_{m}min": s["windows"][str(m)]["rows"] for m in WINDOWS_MIN},
               **{f"nan_share_pct_{m}min": s["windows"][str(m)]["nan_share_pct"] for m in WINDOWS_MIN},
               "frame_transition_rows_5min": w5["frame_transition_rows"], "volume_new": w5["volume_total"],
               "near_misses": s["near_misses_all_windows"], "near_misses_in_usable_windows_5min": w5["near_miss_in_matrix"]}
        if old is not None:
            # the same windows in both: usable (not low coverage) in the old and in the new matrix
            key = lambda t: pd.to_datetime(t["window_start_utc"], utc=True)
            both = old.assign(k=key(old))[["k", "volume_total", "is_low_coverage"]].merge(
                new.assign(k=key(new))[["k", "volume_total", "is_low_coverage"]], on="k", suffixes=("_old", "_new"))
            use = both[~both.is_low_coverage_old.astype(bool) & ~both.is_low_coverage_new.astype(bool)]
            row.update({"rows_old_5min": len(old), "windows_compared": len(use), "volume_old_same_windows": int(use.volume_total_old.sum()),
                        "volume_new_same_windows": int(use.volume_total_new.sum()),
                        "near_misses_old_matrix_pet1s": int(old["near_miss_ped_veh_pet_le_1s"].sum())})
        rows.append(row)
        old_lanes = old_lane_volumes(day)
        per_zone += [{"day": day, "zones": "new", "zone": f"{z} {names[int(z)]}", "volume": v} for z, v in w5["volume_per_zone"].items()]
        per_zone += [{"day": day, "zones": "old (20-zone set)", "zone": str(z), "volume": v} for z, v in old_lanes.items()]
    days, zone_table = pd.DataFrame(rows), pd.DataFrame(per_zone)
    days.to_csv(OUT / "report_days.csv", index=False)
    zone_table.to_csv(OUT / "report_zones.csv", index=False)
    pd.set_option("display.width", 200)
    print(days.set_index("day").T.to_string())
    for label, part in zone_table.groupby("zones"):
        print(f"\nvolume per zone, {label}:")
        wide = part.pivot(index="zone", columns="day", values="volume")
        print(wide.reindex(sorted(wide.index, key=lambda z: int(str(z).split()[0]))).to_string())
    for day in DAYS:
        s = json.loads((OUT / "summaries" / f"{day}.json").read_text())
        print(day, "near misses per F zone:", s["near_misses_per_zone"], "| longest track s:", round(s["longest_track_s"]), "| offsets 5 min:", s["windows"]["5"]["utc_offsets"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", help="temporary folder for the tables of one day at a time")
    ap.add_argument("--day", nargs="*", default=list(DAYS))
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    if args.report:
        return report()
    if not args.work:
        ap.error("--work is needed to build")
    for day in args.day:
        build_day(day, Path(args.work))


if __name__ == "__main__":
    main()
