"""Tests for traffic_anomaly.loader.

Unit tests run on SMALL SYNTHETIC .gz logs generated in a temporary folder, so they
never depend on the real data. One integration test (marker ``integration``) runs on
the real logs and is skipped when they are not present.

Synthetic scenario (see ``_write_scenario``), frames every 100 ms:

    stray segment : 5 frames, track 900, then a 1000 s gap (> SEGMENT_BREAK_S)
    main segment  : 150 s (> STRAY_SEGMENT_MAX_S), with a 2.6 s gap at 40.0-42.5 s
        track 1  k 10..100   moves 10 m/s (36 km/h), empty sub_classification
        track 2  k 105..150  starts 0.5 s after track 1 ended, 2 m away   -> re-ID
        track 3  k 200..300  starts 5 s after track 2 ended, 0.5 m away    -> not re-ID
        track 4  k 305..350  starts 0.5 s after track 3 ended, 10 m away   -> not re-ID
        track 5  k 500..550  moves 20 m/s (72 km/h)                        -> speed outlier
    plus a duplicated line pair at k=10 and PROSPECT object 777 in a zone.
"""

import gzip
import json

import pandas as pd
import pyarrow.parquet as pq
import pytest

from traffic_anomaly import config, loader


@pytest.fixture(autouse=True, scope="module")
def _no_frame_fix():
    """The synthetic logs here are stamped in the old-frame period of 29 Oct, but their positions are made up and belong to no
    world frame, so the frame fix (on by default; tested in test_frame_fix.py) is switched off for this whole file, also for
    tables that module-wide fixtures build."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "OUSTER_FRAME_FIX", False)
        yield

STEP = 100_000                       # 100 ms in microseconds
T_STRAY = 1_793_254_799_832_712      # 2026-10-29 06:19:59.832712 UTC
T_MAIN = T_STRAY + 1000 * 1_000_000  # main segment starts 1000 s later
MAIN_FRAMES = [k for k in range(1501) if not 400 <= k <= 424]  # 150 s, one 2.6 s gap


# --------------------------------------------------------------------------- #
# Synthetic data helpers
# --------------------------------------------------------------------------- #
def _obj(oid, cls, x, y, vx=0.0, vy=0.0, sub="car"):
    """A full raw object dict as found in the logs (including fields to be dropped)."""
    return {
        "id": oid, "classification": cls, "uuid": f"uuid-{oid}", "num_points": 50,
        "classification_ts": 1, "classification_confidence": 0.9,
        "sub_classification": sub, "sub_classification_ts": 1,
        "sub_classification_confidence": 0.8,
        "user_defined_classification": "car", "user_defined_classification_ts": 1,
        "initial_position": {"x": 0.0, "y": 0.0, "z": 0.0},
        "position": {"x": x, "y": y, "z": 0.5},
        "position_uncertainty": {"x": 0.01, "y": 0.01, "z": 0.01},
        "velocity": {"x": vx, "y": vy, "z": 0.0},
        "velocity_uncertainty": {"x": 1.0, "y": 1.0, "z": 1.0},
        "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0},
        "heading": 90.0, "dimensions": {"length": 4.0, "width": 2.0, "height": 1.5},
        "frame_count": 1, "creation_ts": 1, "update_ts": 2,
        "primary_sensor": "992519001027", "distance_to_primary_sensor": 10.0,
        "num_points_from_primary_sensor": 50, "num_failed_returns": 0,
        "ahead_id": None, "behind_id": None, "total_chained_object_length": 4.0,
        "refind_time": None, "refind_confidence": None,
    }


def _o_line(ts, fc, objs):
    return {"timestamp": ts, "frame_count": fc, "objects": objs}


def _p_line(ts, fc, objs):
    """Occupation line: three zones holding full copies of their objects."""
    prospect = _obj(777, "PROSPECT", 1.0, 1.0)
    zones = {"PET": [o for o in objs if o["classification"] == "VEHICLE"],
             "Intersection": [o for o in objs if o["classification"] == "PERSON"],
             "Q-SB": [prospect]}
    return {"timestamp": ts, "frame_count": fc, "occupations": [
        {"id": 11 + i, "name": name, "num_objects": len(members), "num_points": -1,
         "point_statistics": None, "objects": members}
        for i, (name, members) in enumerate(zones.items())]}


def _objs_at(k):
    """Objects present in main-segment frame k (see module docstring)."""
    out = []
    if 10 <= k <= 100:
        out.append(_obj(1, "VEHICLE", (k - 10) * 1.0, 0.0, vx=10.0, sub=""))
    if 105 <= k <= 150:
        out.append(_obj(2, "VEHICLE", 92.0, 0.0))
    if 200 <= k <= 300:
        out.append(_obj(3, "PERSON", 92.5, 0.0))
    if 305 <= k <= 350:
        out.append(_obj(4, "PERSON", 102.5, 0.0))
    if 500 <= k <= 550:
        out.append(_obj(5, "VEHICLE", 300.0 + 2 * (k - 500), 0.0, vx=20.0))
    return out


def _write_gz(path, lines):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for d in lines:
            fh.write(json.dumps(d) + "\n")


def _name(hhmmss):
    return f"object_list+occupations.log.2026-10-29_{hhmmss}.000.gz"


def _write_scenario(raw_dir):
    """Write the three synthetic log files; return the number of expected object rows."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    # --- stray segment: consecutive same-type lines (O, O, P, P) on purpose
    a = lambda j: T_STRAY + j * STEP
    obj900 = lambda: [_obj(900, "VEHICLE", 5.0, 5.0)]
    lines = [_o_line(a(0), 100, obj900()), _o_line(a(1), 101, obj900()),
             _p_line(a(0), 100, obj900()), _p_line(a(1), 101, obj900())]
    for j in (2, 3, 4):
        lines += [_o_line(a(j), 100 + j, obj900()), _p_line(a(j), 100 + j, obj900())]
    _write_gz(raw_dir / _name("06-05-00"), lines)

    # --- main segment split over two files
    def frame_lines(k):
        ts, objs = T_MAIN + k * STEP, _objs_at(k)
        lines = [_o_line(ts, 5000 + k, objs)]
        if k == 10:  # duplicate timestamp: second line must win ("keep last")
            moved = _objs_at(k)
            moved[0]["position"]["x"] = 0.25
            lines.append(_o_line(ts, 5000 + k, moved))
            lines += [_p_line(ts, 5000 + k, objs), _p_line(ts, 5000 + k, moved)]
        else:
            lines.append(_p_line(ts, 5000 + k, objs))
        return lines
    first = [l for k in MAIN_FRAMES if k <= 750 for l in frame_lines(k)]
    second = [l for k in MAIN_FRAMES if k > 750 for l in frame_lines(k)]
    _write_gz(raw_dir / _name("06-10-00"), first)
    _write_gz(raw_dir / _name("06-15-00"), second)
    return 5 + sum(len(_objs_at(k)) for k in MAIN_FRAMES)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Build the synthetic dataset once; returns (raw_dir, out_dir, manifest, n_objects)."""
    base = tmp_path_factory.mktemp("lidar")
    raw, out = base / "raw", base / "processed"
    n_objects = _write_scenario(raw)
    manifest = loader.build_lidar_dataset(raw, out)
    return raw, out, manifest, n_objects


def _tracks(out):
    return loader.load_tracks(include_stray=True, data_dir=out).set_index("track_uid")


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def test_both_line_types_paired_by_timestamp(tmp_path):
    """Two same-type lines in a row must not break the pairing (it is by timestamp)."""
    f = tmp_path / _name("06-05-00")
    objs = [_obj(1, "VEHICLE", 1.0, 1.0)]
    # order O O P P: pairing by line order would be wrong, by timestamp it is exact
    _write_gz(f, [_o_line(T_STRAY, 1, objs), _o_line(T_STRAY + STEP, 2, objs),
                  _p_line(T_STRAY, 1, objs), _p_line(T_STRAY + STEP, 2, objs)])
    stats = loader.parse_file(f, tmp_path / "out")
    name = loader.part_name(f)
    ob = pq.read_table(tmp_path / "out" / "objects" / name).to_pandas()
    zc = pq.read_table(tmp_path / "out" / "zone_counts" / name).to_pandas()
    assert stats["lines_objects"] == 2 and stats["lines_occupations"] == 2
    assert sorted(ob["ts_us"]) == [T_STRAY, T_STRAY + STEP]
    assert sorted(zc["ts_us"].unique()) == [T_STRAY, T_STRAY + STEP]
    assert len(zc) == 2 * 3  # three zones per frame, zero counts included


def test_timestamp_converted_to_utc(tmp_path):
    f = tmp_path / _name("06-05-00")
    _write_gz(f, [_o_line(T_STRAY, 1, [_obj(1, "VEHICLE", 0.0, 0.0)])])
    loader.parse_file(f, tmp_path / "out")
    ob = pq.read_table(tmp_path / "out" / "objects" / loader.part_name(f)).to_pandas()
    assert str(ob["timestamp_utc"].dt.tz) == "UTC"
    assert ob["timestamp_utc"].iloc[0] == pd.Timestamp("2026-10-29 06:19:59.832712", tz="UTC")


def test_duplicate_ts_and_track_removed_keep_last(tmp_path):
    f = tmp_path / _name("06-05-00")
    first, second = _obj(1, "VEHICLE", 1.0, 0.0), _obj(1, "VEHICLE", 2.0, 0.0)
    _write_gz(f, [_o_line(T_STRAY, 1, [first]), _o_line(T_STRAY, 1, [second]),
                  _p_line(T_STRAY, 1, [first]), _p_line(T_STRAY, 1, [second])])
    stats = loader.parse_file(f, tmp_path / "out")
    ob = pq.read_table(tmp_path / "out" / "objects" / loader.part_name(f)).to_pandas()
    assert len(ob) == 1 and ob["pos_x"].iloc[0] == 2.0
    assert stats["dup_objects"] == 1
    assert stats["dup_zone_counts"] == 3  # all three zones of the repeated line


# --------------------------------------------------------------------------- #
# Gaps and segments
# --------------------------------------------------------------------------- #
def test_gap_above_threshold_in_gaps(built):
    _, out, _, _ = built
    gaps = loader.load_gaps(data_dir=out)  # default: without the stray -> main jump
    assert len(gaps) == 1
    assert gaps["duration_s"].iloc[0] == pytest.approx(2.6)
    assert gaps["start_utc"].iloc[0] == pd.Timestamp(T_MAIN + 399 * STEP, unit="us", tz="UTC")
    all_gaps = loader.load_gaps(include_stray=True, data_dir=out)
    assert len(all_gaps) == 2 and all_gaps["is_segment_break"].sum() == 1


def test_stray_segment_flagged_and_hidden(built):
    _, out, _, n_objects = built
    fr = loader.load_frames(include_stray=True, data_dir=out)
    assert fr["segment_id"].nunique() == 2
    assert fr.loc[fr["segment_id"] == 0, "is_stray_segment"].all()
    assert not fr.loc[fr["segment_id"] == 1, "is_stray_segment"].any()
    # hidden by default, present on request
    assert len(loader.load_frames(data_dir=out)) == len(MAIN_FRAMES)
    assert "0_900" not in set(loader.load_objects(["track_uid"], data_dir=out)["track_uid"])
    assert len(loader.load_objects(include_stray=True, data_dir=out)) == n_objects
    assert len(loader.load_objects(data_dir=out)) == n_objects - 5
    assert loader.load_zone_counts(data_dir=out)["ts_us"].min() >= T_MAIN
    assert loader.load_zone_objects(data_dir=out)["ts_us"].min() >= T_MAIN


# --------------------------------------------------------------------------- #
# Speed
# --------------------------------------------------------------------------- #
def test_speed_computed_and_outliers_flagged_not_removed(built):
    _, out, _, _ = built
    ob = loader.load_objects(["track_uid", "speed_kmh", "is_speed_outlier"], data_dir=out)
    t1, t5 = ob[ob["track_uid"] == "1_1"], ob[ob["track_uid"] == "1_5"]
    assert t1["speed_kmh"].iloc[0] == pytest.approx(36.0)   # 10 m/s
    assert t5["speed_kmh"].iloc[0] == pytest.approx(72.0)   # 20 m/s
    assert not ob[ob["track_uid"] != "1_5"]["is_speed_outlier"].any()
    assert t5["is_speed_outlier"].all() and len(t5) == 51   # flagged, all rows kept


# --------------------------------------------------------------------------- #
# Re-ID flag
# --------------------------------------------------------------------------- #
def test_reid_flags(built):
    _, out, _, _ = built
    tr = _tracks(out)
    assert bool(tr.loc["1_2", "is_possible_reid"]) and tr.loc["1_2", "reid_candidate_prev_id"] == "1_1"
    assert not tr.loc["1_3", "is_possible_reid"]  # 5 s later
    assert not tr.loc["1_4", "is_possible_reid"]  # 10 m away
    assert not tr.loc["1_1", "is_possible_reid"] and not tr.loc["1_5", "is_possible_reid"]
    assert pd.isna(tr.loc["1_3", "reid_candidate_prev_id"])


def test_track_flags_and_uid(built):
    _, out, _, _ = built
    tr = _tracks(out)
    assert set(tr.index) == {"0_900", "1_1", "1_2", "1_3", "1_4", "1_5"}
    assert tr.loc["0_900", "in_stray_segment"] and not tr.loc["1_1", "in_stray_segment"]
    assert tr.loc["1_1", "duration_s"] == pytest.approx(9.0)
    assert tr.loc["1_1", "n_observations"] == 91
    assert tr.loc["0_900", "is_short"] and not tr.loc["1_1", "is_short"]  # 0.4 s vs 9 s
    assert tr.loc["1_3", "dominant_class"] == "PERSON"
    assert len(loader.load_tracks(data_dir=out)) == 5  # stray track hidden by default


def test_raw_ids_repeating_across_segments_detected(built):
    _, out, manifest, _ = built
    # PROSPECT 777 appears in zones of both segments -> raw id repeats, track_uid differs
    assert manifest["track_ids"]["n_zone_ids_repeating_across_segments"] == 1
    zo = loader.load_zone_objects(include_stray=True, data_dir=out)
    assert {"0_777", "1_777"} <= set(zo["track_uid"])


# --------------------------------------------------------------------------- #
# Fields and schemas
# --------------------------------------------------------------------------- #
def test_empty_sub_classification_is_null_and_dropped_fields_absent(built):
    _, out, _, _ = built
    ob = loader.load_objects(data_dir=out)
    assert ob.loc[ob["track_uid"] == "1_1", "sub_classification"].isna().all()
    assert (ob.loc[ob["track_uid"] == "1_2", "sub_classification"] == "car").all()
    dropped = {"refind_confidence", "user_defined_classification",
               "user_defined_classification_ts", "num_points_from_primary_sensor"}
    assert not dropped & set(ob.columns)
    zc, zo = loader.load_zone_counts(data_dir=out), loader.load_zone_objects(data_dir=out)
    assert not {"num_points", "point_statistics", "objects"} & (set(zc.columns) | set(zo.columns))
    assert set(zo.columns) == {"ts_us", "timestamp_utc", "zone_name", "track_id",
                               "track_uid", "classification"}


def test_identical_schema_across_part_files(built):
    _, out, _, _ = built
    for table, schema in (("objects", loader.OBJECTS_FINAL_SCHEMA),
                          ("zone_counts", loader.ZONE_COUNTS_SCHEMA),
                          ("zone_objects", loader.ZONE_OBJECTS_FINAL_SCHEMA)):
        parts = sorted((out / table).glob("*.parquet"))
        assert len(parts) == 3, table  # one part per input file
        assert all(pq.read_schema(p).equals(schema) for p in parts), table
    assert not (out / "frame_index").exists()  # intermediate table is cleaned up


def test_manifest_row_counts_match_tables(built):
    _, out, manifest, n_objects = built
    rows = manifest["rows"]
    assert rows["objects"] == n_objects == len(loader.load_objects(include_stray=True, data_dir=out))
    assert rows["zone_counts"] == 3 * (len(MAIN_FRAMES) + 5)
    assert rows["zone_counts"] == len(loader.load_zone_counts(True, data_dir=out))
    assert rows["zone_objects"] == len(loader.load_zone_objects(True, data_dir=out))
    assert rows["frames"] == len(MAIN_FRAMES) + 5 == len(loader.load_frames(True, data_dir=out))
    assert rows["gaps"] == 2 and rows["tracks"] == 6
    assert sum(v["objects"] for v in manifest["rows_per_source_file"].values()) == n_objects
    assert manifest["duplicates_removed"]["objects"] == 1
    assert manifest["thresholds"]["SPEED_OUTLIER_KMH"] == config.SPEED_OUTLIER_KMH
    assert (out / "manifest.json").exists()


# --------------------------------------------------------------------------- #
# Safety
# --------------------------------------------------------------------------- #
def test_overwrite_and_raw_guard(built, tmp_path, monkeypatch):
    raw, _, _, _ = built
    out = tmp_path / "out"
    loader.build_lidar_dataset(raw, out)
    with pytest.raises(FileExistsError):
        loader.build_lidar_dataset(raw, out)
    loader.build_lidar_dataset(raw, out, overwrite=True)  # allowed
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "rawzone")
    with pytest.raises(ValueError):
        loader.build_lidar_dataset(raw, tmp_path / "rawzone" / "out")


def _plain_copy(raw_dir, dest, ext):
    """Write an uncompressed copy of every gzip log of raw_dir into dest (name ends in ext)."""
    dest.mkdir()
    for gz in sorted(raw_dir.glob("*.gz")):
        name = gz.name.removesuffix(".gz") + ext
        (dest / name).write_bytes(gzip.decompress(gz.read_bytes()))


@pytest.mark.parametrize("ext", [".json", ""])
def test_plain_json_gives_same_tables_as_gzip(built, tmp_path, ext):
    """Uncompressed logs (.json or no extension) must produce identical tables."""
    raw_dir, out_dir, manifest, _ = built
    plain = tmp_path / "plain"
    _plain_copy(raw_dir, plain, ext)
    out2 = tmp_path / "out"
    m2 = loader.build_lidar_dataset(plain, out2)
    assert m2["rows"] == manifest["rows"]
    for load in (loader.load_objects, loader.load_zone_counts, loader.load_zone_objects):
        # source_file holds the input file name, which differs by design
        drop = lambda df: df.drop(columns=["source_file"], errors="ignore")
        pd.testing.assert_frame_equal(drop(load(data_dir=out_dir)), drop(load(data_dir=out2)))
    pd.testing.assert_frame_equal(loader.load_tracks(data_dir=out_dir), loader.load_tracks(data_dir=out2))


def test_file_type_is_detected_from_content(tmp_path):
    """A gzip file named .json and a plain file named .gz are both read correctly."""
    raw = tmp_path / "raw"
    raw.mkdir()
    obj = [_obj(1, "VEHICLE", 0.0, 0.0)]
    lines = [_o_line(T_MAIN + k * STEP, k, obj) for k in range(3)]
    _write_gz(raw / "object_list+occupations.log.2026-10-29_06-10-00.000.json", lines)
    (raw / "object_list+occupations.log.2026-10-29_06-15-00.000.gz").write_text(
        "".join(json.dumps(d) + "\n" for d in lines))
    m = loader.build_lidar_dataset(raw, tmp_path / "out")
    assert m["rows"]["objects"] == 6 and not m["warnings"]


def test_same_log_compressed_and_plain_is_refused(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    lines = [_o_line(T_MAIN, 1, [_obj(1, "VEHICLE", 0.0, 0.0)])]
    _write_gz(raw / _name("06-10-00"), lines)
    (raw / (_name("06-10-00").removesuffix(".gz") + ".json")).write_text(json.dumps(lines[0]) + "\n")
    with pytest.raises(ValueError, match="twice"):
        loader.build_lidar_dataset(raw, tmp_path / "out")


def test_no_input_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        loader.build_lidar_dataset(tmp_path, tmp_path / "out")


# --------------------------------------------------------------------------- #
# Integration (real data)
# --------------------------------------------------------------------------- #
REAL_FILES = loader.find_log_files(config.LIDAR_LOG_DIR) if config.LIDAR_LOG_DIR.is_dir() else []
EXPECTED_ZONES = {"Intersection", "PET", "Q-EB1", "Q-EB2", "Q-SB", "VC-NB", "VC-EB", "VC-WB",
                  "CW-NB", "CW-SB", "CW-WB", "OCW-NB", "OCW-WB", "Bike-EB"}


@pytest.mark.integration
@pytest.mark.skipif(not REAL_FILES, reason="no real LiDAR logs in config.LIDAR_LOG_DIR")
def test_real_data(tmp_path_factory):
    """Build the real dataset into a temporary folder and check the key properties."""
    out = tmp_path_factory.mktemp("real") / "lidar"
    manifest = loader.build_lidar_dataset(config.LIDAR_LOG_DIR, out)
    assert len(manifest["input_files"]) == 14
    zc = loader.load_zone_counts(include_stray=True, columns=["zone_name"], data_dir=out)
    assert set(zc["zone_name"].unique()) == EXPECTED_ZONES
    fr = loader.load_frames(include_stray=True, data_dir=out)
    assert fr["ts_us"].is_monotonic_increasing and fr["ts_us"].is_unique
    ob = loader.load_objects(["ts_us", "pos_x", "pos_y", "vel_x", "vel_y", "classification"],
                             include_stray=True, data_dir=out)
    assert ob["ts_us"].is_monotonic_increasing          # monotonic per frame
    assert not ob.isna().any().any()                    # no nulls in key columns
