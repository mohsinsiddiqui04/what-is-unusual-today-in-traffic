"""Tests for traffic_anomaly.features.

Unit tests use SMALL SYNTHETIC tables with the same columns as the PD-01.5 loader
output; they never touch the real data. A ``Scenario`` object collects tracks,
observations and zone entries and hands them out as DataFrames (for the pure
functions) or writes them as a loader-output folder (for ``build_features``).
One integration test (marker ``integration``) runs on the real loader output and is
skipped when it has not been built.

All scenarios start at T0 = 2026-10-29 06:10:00 UTC, so the 5-minute windows are
06:10-06:15 (window 0), 06:15-06:20 (window 1), 06:20-06:25 (window 2).
"""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from traffic_anomaly import config, features, loader

S = 1_000_000                                                  # microseconds per second
T0 = int(pd.Timestamp("2026-10-29 06:10:00", tz="UTC").timestamp()) * S
NO_GAPS = pd.DataFrame({"start_utc": pd.Series(dtype="datetime64[us, UTC]"),
                        "end_utc": pd.Series(dtype="datetime64[us, UTC]")})


# --------------------------------------------------------------------------- #
# Synthetic data helpers
# --------------------------------------------------------------------------- #
def _us(seconds: float) -> int:
    """Microseconds of a time ``seconds`` after T0."""
    return T0 + int(round(seconds * S))


class Scenario:
    """Collects synthetic tracks, observations and zone entries in loader format."""

    def __init__(self):
        self.tracks, self.obs, self.zone = [], [], []

    def add(self, uid, cls, start_s, speeds, zones=(), zone_class=None, reid=False, short=False,
            length=4.0, dt_s=0.1):
        """Add one track with one observation per entry of ``speeds`` (km/h), ``dt_s`` apart.

        zones: zone names the track is in at EVERY observation, or a function
            ``i -> list of zone names`` for the i-th observation.
        zone_class: class written in zone_objects (default: ``cls``; use "PROSPECT" to test it).
        """
        ts = [_us(start_s + i * dt_s) for i in range(len(speeds))]
        for i, (t, v) in enumerate(zip(ts, speeds)):
            self.obs.append({"ts_us": t, "track_uid": uid, "classification": cls, "speed_kmh": float(v),
                             "is_speed_outlier": v > config.SPEED_OUTLIER_KMH, "length_m": length})
            for z in (zones(i) if callable(zones) else zones):
                self.zone.append({"ts_us": t, "zone_name": z, "track_uid": uid,
                                  "classification": zone_class or cls})
        if cls != "PROSPECT":
            self.tracks.append({"track_uid": uid, "dominant_class": cls, "is_short": short,
                                "is_possible_reid": reid, "first_ts_us": ts[0], "last_ts_us": ts[-1],
                                "n_observations": len(ts)})

    def add_zone_only(self, uid, zone, start_s, n, cls):
        """Zone entries without any object row (like PROSPECT candidates)."""
        for i in range(n):
            self.zone.append({"ts_us": _us(start_s + i * 0.1), "zone_name": zone,
                              "track_uid": uid, "classification": cls})

    def frames(self, *spans, step_s=0.1):
        """Frames table with one frame every ``step_s`` in each (start_s, end_s) span (end excluded)."""
        ts = np.concatenate([np.arange(_us(a), _us(b), int(step_s * S)) for a, b in spans])
        return pd.DataFrame({"ts_us": ts})

    def tables(self):
        """(tracks, zone_objects, objects) DataFrames as the pure functions expect them."""
        zo = pd.DataFrame(self.zone, columns=["ts_us", "zone_name", "track_uid", "classification"])
        return pd.DataFrame(self.tracks), zo, pd.DataFrame(self.obs)


def _grid(n_windows=2, minutes=5):
    """Window grid of ``n_windows`` full windows from T0 without gaps (full coverage)."""
    return features.window_coverage(T0, T0 + n_windows * minutes * 60 * S - 1, NO_GAPS, minutes)


def _vs(sc, grid):
    """volume_and_speed on a scenario."""
    tr, zo, ob = sc.tables()
    return features.volume_and_speed(grid, tr, zo, ob)


def _gaps(*spans):
    """Gaps DataFrame from (start_s, end_s) seconds after T0."""
    return pd.DataFrame({"start_utc": pd.to_datetime([_us(a) for a, _ in spans], unit="us", utc=True),
                         "end_utc": pd.to_datetime([_us(b) for _, b in spans], unit="us", utc=True)})


def _write_table(df, schema, path):
    """Write ``df`` with the loader's schema; columns the scenario does not have become null."""
    df = df.copy()
    for f in schema:
        if f.name not in df.columns:
            df[f.name] = None
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False), path)


def _write_loader_output(sc, frames, gaps, out):
    """Write a scenario as a PD-01.5 loader-output folder (same schemas, one part per table)."""
    tr, zo, ob = sc.tables()
    tid = lambda s: s.str.split("_").str[1].astype("int64")
    ts_col = lambda df: pd.to_datetime(df["ts_us"], unit="us", utc=True)
    tr = tr.assign(track_id=tid(tr["track_uid"]), segment_id=1, duration_s=1.0, in_stray_segment=False)
    ob = ob.assign(track_id=tid(ob["track_uid"]), timestamp_utc=ts_col(ob))
    zo = zo.assign(track_id=tid(zo["track_uid"]), timestamp_utc=ts_col(zo))
    fr = frames.assign(timestamp_utc=ts_col(frames), segment_id=1, is_stray_segment=False, n_objects=0)
    _write_table(tr, loader.TRACKS_SCHEMA, out / "tracks.parquet")
    _write_table(ob, loader.OBJECTS_FINAL_SCHEMA, out / "objects" / "part.parquet")
    _write_table(zo, loader.ZONE_OBJECTS_FINAL_SCHEMA, out / "zone_objects" / "part.parquet")
    _write_table(fr, loader.FRAMES_SCHEMA, out / "frames.parquet")
    g = gaps.assign(duration_s=(gaps["end_utc"] - gaps["start_utc"]).dt.total_seconds(),
                    segment_id=1, is_segment_break=False)
    _write_table(g, loader.GAPS_SCHEMA, out / "gaps.parquet")
    (out / "manifest.json").write_text(json.dumps({"build_time_utc": "2026-01-01T00:00:00+00:00",
                                                   "rows": {"objects": len(ob), "frames": len(fr)},
                                                   "input_files": [{"name": "a.log.gz", "size_bytes": 1}]}))


# --------------------------------------------------------------------------- #
# Windows and coverage
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("minutes", [1, 2, 3, 4, 5])
def test_windows_aligned_to_the_clock(minutes):
    size = minutes * 60 * S
    g = features.window_coverage(_us(104), _us(1000), NO_GAPS, minutes)
    assert (g["window_start_us"] % size == 0).all()                  # on a clock boundary
    assert (g["window_end_us"] - g["window_start_us"] == size).all()
    assert (g["window_start_us"].iloc[1:].to_numpy() == g["window_end_us"].iloc[:-1].to_numpy()).all()
    assert g["window_start_us"].iloc[0] <= _us(104) < g["window_end_us"].iloc[0]
    assert g["window_start_us"].iloc[-1] <= _us(1000) < g["window_end_us"].iloc[-1]
    # a 5-minute window starting at 06:10 for data starting at 06:11:44
    five = features.window_coverage(_us(104), _us(1000), NO_GAPS, 5)
    assert five["window_start_us"].iloc[0] == T0


@pytest.mark.parametrize("bad", [0, 6, 2.5, -1, True, "5", None])
def test_invalid_window_size_rejected(bad):
    with pytest.raises(ValueError):
        features.check_window_minutes(bad)
    with pytest.raises(ValueError):
        features.window_coverage(T0, T0 + 10 * S, NO_GAPS, bad)


@pytest.mark.parametrize("gap_s, ratio, low", [(30, 0.9, False), (60, 0.8, False), (100, 200 / 300, True)])
def test_coverage_subtracts_gaps(gap_s, ratio, low):
    # data covers 06:10-06:20 exactly; a gap inside window 1 (06:15-06:20). Data ending exactly on the
    # border adds an empty window 2 (coverage 0), which this test ignores.
    g = features.window_coverage(T0, T0 + 600 * S, _gaps((360, 360 + gap_s)), 5)
    assert g["coverage_ratio"].iloc[0] == pytest.approx(1.0, abs=1e-5)
    assert g["coverage_ratio"].iloc[1] == pytest.approx(ratio, abs=1e-5)
    assert bool(g["is_low_coverage"].iloc[1]) is low          # exactly 0.8 is NOT low (< MIN_COVERAGE)


def test_edge_window_is_partial_and_low():
    # data starts 06:11:44 -> the first 5-minute window is only 65 % covered
    g = features.window_coverage(_us(104), T0 + 600 * S - 1, NO_GAPS, 5)
    assert g["coverage_ratio"].iloc[0] == pytest.approx(196 / 300, abs=1e-5)
    assert g["is_low_coverage"].tolist() == [True, False]


def test_low_coverage_gives_nan_not_zero():
    t = pd.DataFrame({"coverage_ratio": [0.5, 1.0], "is_low_coverage": [True, False],
                      "volume_vc_zone": [7, 0], "avg_speed_kmh": [30.0, np.nan]})
    m = features.mask_low_coverage(t, ["volume_vc_zone", "avg_speed_kmh"])
    assert np.isnan(m.loc[0, "volume_vc_zone"]) and np.isnan(m.loc[0, "avg_speed_kmh"])
    assert m.loc[1, "volume_vc_zone"] == 0.0                    # data present, nothing observed = 0
    assert m["coverage_ratio"].tolist() == [0.5, 1.0]            # coverage itself is kept
    assert t.loc[0, "volume_vc_zone"] == 7                       # input not changed


# --------------------------------------------------------------------------- #
# Volume and speed
# --------------------------------------------------------------------------- #
def test_window_with_data_but_no_vehicles():
    sc = Scenario()
    sc.add("1_1", "PERSON", 10, [4.0] * 20, zones=("CW-NB",))     # only a pedestrian in window 0
    sc.add("1_2", "VEHICLE", 400, [30.0] * 20, zones=("VC-NB",))  # a vehicle in window 1
    v = _vs(sc, _grid())
    assert v.loc[0, ["volume_vc_zone", "volume_vc_nb", "n_vehicles_for_speed"]].tolist() == [0, 0, 0]
    assert np.isnan(v.loc[0, "avg_speed_kmh"])                    # no vehicle -> no speed, not 0
    assert v.loc[1, "volume_vc_zone"] == 1 and v.loc[1, "avg_speed_kmh"] == pytest.approx(30.0)


def test_only_motorized_classes_are_counted():
    sc = Scenario()
    for i, cls in enumerate(["VEHICLE", "LARGE_VEHICLE", "PERSON", "BICYCLE", "UNKNOWN"]):
        sc.add(f"1_{i}", cls, 10, [30.0] * 20, zones=("VC-NB",))
    sc.add_zone_only("1_999", "VC-NB", 10, 20, "PROSPECT")        # unconfirmed candidate, not a track
    # a real vehicle whose id is ALSO used by a PROSPECT candidate in a VC zone: must not count for VC
    sc.add("1_50", "VEHICLE", 100, [30.0] * 20)
    sc.add_zone_only("1_50", "VC-NB", 100, 20, "PROSPECT")
    v = _vs(sc, _grid())
    assert v.loc[0, "volume_vc_zone"] == 2          # VEHICLE + LARGE_VEHICLE only
    assert v.loc[0, "n_vehicles_for_speed"] == 3    # the two plus the vehicle 1_50 seen in the objects


def test_vc_volume_counts_first_entry_once_and_skips_reid():
    sc = Scenario()
    # 'a' enters VC-NB at 06:14:58 and VC-EB 2 s later, already in the next window
    sc.add("1_1", "VEHICLE", 298, [30.0] * 40, zones=lambda i: ["VC-NB"] if i < 20 else ["VC-EB"])
    sc.add("1_2", "VEHICLE", 100, [30.0] * 20, zones=("VC-WB",), reid=True)   # re-ID: excluded
    sc.add("1_3", "VEHICLE", 360, [30.0] * 20, zones=("VC-WB",))
    v = _vs(sc, _grid())
    assert v["volume_vc_zone"].tolist() == [1, 1]   # 'a' once, in the window of its first entry
    assert v["volume_vc_nb"].tolist() == [1, 0]
    assert v["volume_vc_eb"].tolist() == [0, 0]     # its later EB entry is not counted again
    assert v["volume_vc_wb"].tolist() == [0, 1]
    assert (v[["volume_vc_nb", "volume_vc_eb", "volume_vc_wb"]].sum(axis=1) == v["volume_vc_zone"]).all()


def test_speed_vehicles_exclude_short_and_reid():
    sc = Scenario()
    sc.add("1_1", "VEHICLE", 60, [30.0] * 20)
    sc.add("1_2", "VEHICLE", 61, [30.0] * 20, short=True)
    sc.add("1_3", "VEHICLE", 62, [30.0] * 20, reid=True)
    sc.add("1_4", "VEHICLE", 290, [30.0] * 200)                   # 06:14:50-06:15:10: present in both windows
    v = _vs(sc, _grid())
    assert v["n_vehicles_for_speed"].tolist() == [2, 1]


def test_speed_above_70_changes_the_average():
    # Same vehicle twice; only one run has a 100 km/h row. Outliers are no longer dropped,
    # so the average must change (before: both runs gave 30.0).
    def avg(speeds):
        sc = Scenario()
        sc.add("1_1", "VEHICLE", 10, speeds)
        return _vs(sc, _grid()).loc[0, "avg_speed_kmh"]
    assert avg([30.0] * 10) == pytest.approx(30.0)
    assert avg([30.0] * 9 + [100.0]) == pytest.approx(37.0)


def test_average_speed_is_per_vehicle_and_includes_outliers():
    sc = Scenario()
    sc.add("1_1", "VEHICLE", 10, [10.0] * 100)                    # many slow observations
    sc.add("1_2", "VEHICLE", 30, [50.0] * 10)                     # few fast observations
    sc.add("1_3", "VEHICLE", 40, [20.0, 20.0, 100.0])             # 100 km/h is an outlier row, still used
    v = _vs(sc, _grid())
    assert v.loc[0, "avg_speed_kmh"] == pytest.approx((10 + 50 + (20 + 20 + 100) / 3) / 3)   # per-vehicle means, outlier kept
    assert v.loc[0, "n_vehicles_for_speed"] == 3
    assert np.isnan(v.loc[1, "avg_speed_kmh"])


# --------------------------------------------------------------------------- #
# Stops, parked vehicles, queues
# --------------------------------------------------------------------------- #
def _obs(speeds, dt_s=0.1, start_s=0.0, uid="1_1"):
    return pd.DataFrame({"track_uid": uid, "ts_us": [_us(start_s + i * dt_s) for i in range(len(speeds))],
                         "speed_kmh": speeds})


@pytest.mark.parametrize("n_slow, is_stop", [(9, False), (11, True), (13, True)])
def test_stop_needs_one_second_below_two_kmh(n_slow, is_stop):
    # n_slow observations 0.1 s apart last (n_slow - 1) * 0.1 s: 0.8 s no, 1.0 s and 1.2 s yes
    events, stopped = features.find_stops(_obs([30.0] * 5 + [1.0] * n_slow + [30.0] * 5))
    assert (len(events) == 1) is is_stop
    assert (len(stopped) == n_slow) is is_stop


def test_stop_duration_uses_timestamps_not_frame_counts():
    # only 3 observations, but 0.6 s apart: the stop lasts 1.2 s
    events, _ = features.find_stops(_obs([1.0, 1.0, 1.0], dt_s=0.6))
    assert len(events) == 1 and events["end_us"].iloc[0] - events["start_us"].iloc[0] == 1_200_000
    # speed exactly STOP_SPEED_KMH is not slow
    assert features.find_stops(_obs([2.0] * 20))[0].empty


def test_stop_is_not_bridged_over_missing_data():
    # slow at 0.0, 0.5 and 3.0, 3.5 s: two runs of 0.5 s; the 2.5 s hole must not join them
    o = pd.concat([_obs([1.0, 1.0], dt_s=0.5), _obs([1.0, 1.0], dt_s=0.5, start_s=3.0)])
    assert features.find_stops(o)[0].empty


def test_parked_tracks_are_not_counted_as_stopped():
    sc = Scenario()
    sc.add("1_1", "VEHICLE", 10, [3.0] * 30)                       # max speed 3 < 5: parked
    sc.add("1_2", "VEHICLE", 10, [30.0] * 10 + [0.0] * 20)         # drives, then stands 1.9 s
    sc.add("1_3", "VEHICLE", 10, [30.0] * 10 + [1.0] * 9 + [30.0] * 5)  # stands only 0.8 s
    tr, zo, ob = sc.tables()
    s = features.stops_and_queues(_grid(), tr, zo, ob, sc.frames((0, 100)))
    assert s["stopped_vehicles"].tolist() == [1, 0]


def test_parked_test_still_ignores_outlier_rows():
    # A parked car (3 km/h) with one glitch row of 90 km/h (an outlier row). The glitch must NOT hide
    # that it is parked: if it counted, this track would have a 2.8 s "stop" and be reported as stopped.
    sc = Scenario()
    sc.add("1_1", "VEHICLE", 10, [3.0] * 15 + [90.0] + [3.0] * 14)
    tr, zo, ob = sc.tables()
    assert ob["is_speed_outlier"].sum() == 1
    s = features.stops_and_queues(_grid(), tr, zo, ob, sc.frames((0, 100)))
    assert s["stopped_vehicles"].tolist() == [0, 0]


def test_queue_length_hand_example():
    sc = Scenario()
    for uid, length in (("1_1", 4.0), ("1_2", 6.0)):               # drive 1.1 s, then stand 1.9 s in Q-SB
        sc.add(uid, "VEHICLE", 0, [30.0] * 11 + [0.0] * 20, zones=("Q-SB",), length=length)
    sc.add("1_3", "PERSON", 0, [30.0] * 11 + [0.0] * 20, zones=("Q-SB",))      # not a vehicle
    sc.add("1_4", "VEHICLE", 0, [30.0] * 11 + [0.0] * 20, zones=("PET",))      # stopped, but not in a Q zone
    tr, zo, ob = sc.tables()
    # window 0: 31 frames, 20 of them with both cars standing; window 1: 10 frames, no queue; window 2: no frames
    frames = sc.frames((0, 3.1), (300, 301))
    s = features.stops_and_queues(_grid(3), tr, zo, ob, frames)
    standing = 20 / 31
    assert s.loc[0, "queue_length_veh"] == 2 and s.loc[0, "queue_veh_mean"] == pytest.approx(2 * standing)
    assert s.loc[0, "queue_m_max"] == pytest.approx(4 + 6 + 2 * config.QUEUE_GAP_M)   # lengths + 2 m gap each
    assert s.loc[0, "queue_m_mean"] == pytest.approx(14 * standing)
    assert s.loc[0, "queue_veh_max_q_sb"] == 2 and s.loc[0, "queue_veh_max_q_eb1"] == 0
    assert s.loc[1, ["queue_length_veh", "queue_veh_mean", "queue_m_max"]].tolist() == [0, 0, 0]  # data, no queue
    assert s.loc[2, ["queue_length_veh", "queue_m_mean", "queue_veh_max_q_sb"]].isna().all()      # no frames: NaN
    assert s.loc[0, "stopped_vehicles"] == 3                        # the two queued cars and the one in PET


# --------------------------------------------------------------------------- #
# Table, API and reproducibility
# --------------------------------------------------------------------------- #
# The two tables are written out in full here (not built from features.*) so that a change of the
# layout makes a test fail.
KEYS_AND_QUALITY = ["intersection_id", "window_start_utc", "window_end_utc", "coverage_ratio", "is_low_coverage"]
MAIN_COLUMNS = KEYS_AND_QUALITY + ["volume_vc_zone", "avg_speed_kmh", "stopped_vehicles", "queue_length_veh"]
DETAIL_COLUMNS = KEYS_AND_QUALITY + ["volume_vc_nb", "volume_vc_eb", "volume_vc_wb", "n_vehicles_for_speed",
                                     "queue_veh_mean", "queue_m_max", "queue_m_mean",
                                     "queue_veh_max_q_eb1", "queue_veh_max_q_eb2", "queue_veh_max_q_sb"]

@pytest.fixture(scope="module")
def synthetic_dataset(tmp_path_factory):
    """Loader-output folder: 06:10-06:20 with a 100 s gap in the second window (-> low coverage)."""
    sc = Scenario()
    sc.add("1_1", "VEHICLE", 30, [30.0] * 11 + [0.0] * 20, zones=("VC-NB", "Q-SB"))
    sc.add("1_2", "LARGE_VEHICLE", 60, [20.0] * 50, zones=("VC-EB",))
    sc.add("1_3", "VEHICLE", 400, [25.0] * 50, zones=("VC-WB",))   # inside the gap-affected window
    frames = sc.frames((0, 360), (460, 600), step_s=0.1)          # no frames from 06:16:00 to 06:17:40
    out = tmp_path_factory.mktemp("lidar")
    _write_loader_output(sc, frames, _gaps((359.9, 460)), out)
    return out


def test_build_reproducible_and_well_formed(synthetic_dataset, tmp_path):
    a = features.build_features(5, data_dir=synthetic_dataset, output_dir=tmp_path / "a")
    b = features.build_features(5, data_dir=synthetic_dataset, output_dir=tmp_path / "b")
    pd.testing.assert_frame_equal(a, b)                              # two builds, identical
    loaded = features.load_features(5, output_dir=tmp_path / "a")
    pd.testing.assert_frame_equal(a, loaded)
    assert list(a.columns) == MAIN_COLUMNS                           # exactly these 10, in this order
    d = features.load_feature_details(5, output_dir=tmp_path / "a")
    pd.testing.assert_frame_equal(d, features.load_feature_details(5, output_dir=tmp_path / "b"))
    assert list(d.columns) == DETAIL_COLUMNS
    # same keys, quality columns, row count and order in both tables
    assert len(d) == len(a) and d[KEYS_AND_QUALITY].equals(a[KEYS_AND_QUALITY])
    assert d["is_low_coverage"].tolist() == a["is_low_coverage"].tolist() == [False, True]
    assert d.loc[1, DETAIL_COLUMNS[5:]].isna().all()                 # same low-coverage NaN rule
    assert d.loc[0, "volume_vc_nb"] == 1 and d.loc[0, "volume_vc_eb"] == 1 and not d.loc[0, DETAIL_COLUMNS[5:]].isna().any()
    assert a["window_start_utc"].is_unique and a["window_start_utc"].is_monotonic_increasing
    assert (a["intersection_id"] == config.INTERSECTION_ID).all()
    assert a["is_low_coverage"].tolist() == [False, True]
    assert a.loc[0, "volume_vc_zone"] == 2 and not a.loc[0, MAIN_COLUMNS[5:]].isna().any()
    assert a.loc[1, MAIN_COLUMNS[5:]].isna().all()                  # low coverage: NaN, not 0
    meta = json.loads((tmp_path / "a" / f"features_{config.INTERSECTION_ID}_5min.meta.json").read_text())
    assert meta["window_minutes"] == 5 and meta["n_low_coverage_windows"] == 1
    assert meta["thresholds"]["STOP_SPEED_KMH"] == config.STOP_SPEED_KMH
    assert meta["input"]["manifest_build_time_utc"] == "2026-01-01T00:00:00+00:00"
    assert [c["name"] for c in meta["files"]["main"]["columns"]] == MAIN_COLUMNS
    assert [c["name"] for c in meta["files"]["details"]["columns"]] == DETAIL_COLUMNS
    assert meta["files"]["main"]["file"].endswith("5min.parquet") and meta["files"]["details"]["file"].endswith("5min_details.parquet")
    assert meta["input"]["files"] == [{"name": "a.log.gz", "size_bytes": 1}] and meta["input"]["n_files"] == 1


def test_command_line_with_other_folders(synthetic_dataset, tmp_path, capsys):
    out = tmp_path / "elsewhere"
    code = features.main(["build", "--window", "5", "--data-dir", str(synthetic_dataset), "--output-dir", str(out)])
    assert code == 0 and (out / f"features_{config.INTERSECTION_ID}_5min.parquet").exists()
    assert (out / f"features_{config.INTERSECTION_ID}_5min_details.parquet").exists()
    shown = capsys.readouterr().out
    assert "low coverage: 1" in shown and "queue_length_veh" in shown   # summary shows the main table ...
    assert "volume_vc_nb" not in shown                                  # ... and only the main table
    assert features.main(["build", "--window", "5", "--data-dir", str(tmp_path / "missing"), "--output-dir", str(out)]) == 1


def test_build_guards(synthetic_dataset, tmp_path):
    features.build_features(5, data_dir=synthetic_dataset, output_dir=tmp_path)
    with pytest.raises(FileExistsError):
        features.build_features(5, data_dir=synthetic_dataset, output_dir=tmp_path)
    details = tmp_path / f"features_{config.INTERSECTION_ID}_5min_details.parquet"
    details.write_bytes(b"old")                                       # --overwrite must replace this file too
    with pytest.raises(FileExistsError):
        features.build_features(5, data_dir=synthetic_dataset, output_dir=tmp_path)
    features.build_features(5, overwrite=True, data_dir=synthetic_dataset, output_dir=tmp_path)
    assert list(features.load_feature_details(5, output_dir=tmp_path).columns) == DETAIL_COLUMNS
    with pytest.raises(ValueError):
        features.build_features(6, data_dir=synthetic_dataset, output_dir=tmp_path)
    with pytest.raises(ValueError):                                   # never write under data/raw
        features.build_features(5, data_dir=synthetic_dataset, output_dir=config.RAW_DIR / "x")
    with pytest.raises(FileNotFoundError):
        features.load_features(2, output_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        features.load_feature_details(2, output_dir=tmp_path)


# --------------------------------------------------------------------------- #
# Integration (real loader output)
# --------------------------------------------------------------------------- #
@pytest.mark.integration
@pytest.mark.skipif(not (config.PROCESSED_LIDAR_DIR / "frames.parquet").exists(),
                    reason="loader output not built (run `python -m traffic_anomaly.loader build`)")
def test_real_data_five_minute_build(tmp_path):
    t = features.build_features(5, output_dir=tmp_path)
    fr = loader.load_frames()
    size = 5 * 60 * S
    expected = int(fr["ts_us"].max() // size - fr["ts_us"].min() // size + 1)   # windows touching the data
    assert len(t) == expected
    assert t["window_start_utc"].is_unique and t["window_start_utc"].is_monotonic_increasing
    d = features.load_feature_details(5, output_dir=tmp_path)
    assert list(t.columns) == MAIN_COLUMNS and list(d.columns) == DETAIL_COLUMNS
    assert len(d) == len(t) and d[KEYS_AND_QUALITY].equals(t[KEYS_AND_QUALITY])
    assert not (t[features.MAIN_FEATURE_COLUMNS] < 0).any().any() and not (d[DETAIL_COLUMNS[5:]] < 0).any().any()
    assert t["coverage_ratio"].between(0, 1).all()
    low = t["is_low_coverage"]
    assert t.loc[low, MAIN_COLUMNS[5:]].isna().all().all() and d.loc[low, DETAIL_COLUMNS[5:]].isna().all().all()  # low coverage -> NaN
    assert not t.loc[~low, MAIN_COLUMNS[5:]].drop(columns="avg_speed_kmh").isna().any().any()
