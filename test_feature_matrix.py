"""Tests for traffic_anomaly.feature_matrix: the reduced matrix with the near-miss column (synthetic + one real-data test)."""
import numpy as np
import pandas as pd
import pytest

from traffic_anomaly import config, features, feature_matrix as fm, near_miss as nm

S = 1_000_000
T0 = int(pd.Timestamp("2026-10-29 06:10:00", tz="UTC").timestamp()) * S
NO_GAPS = pd.DataFrame({"start_utc": pd.Series(dtype="datetime64[us, UTC]"), "end_utc": pd.Series(dtype="datetime64[us, UTC]")})


def grid_with_gap():
    """Three 5-minute windows 06:10-06:25; a 150 s hole in the third makes it low coverage (50 %)."""
    gaps = pd.DataFrame({"start_utc": pd.to_datetime([T0 + 600 * S + 100 * S], unit="us", utc=True),
                         "end_utc": pd.to_datetime([T0 + 600 * S + 250 * S], unit="us", utc=True)})
    g = features.window_coverage(T0, T0 + 900 * S - 1, gaps, 5)
    g.insert(0, "intersection_id", config.INTERSECTION_ID)
    g.insert(1, "window_start_utc", pd.to_datetime(g["window_start_us"], unit="us", utc=True))
    g.insert(2, "window_end_utc", pd.to_datetime(g["window_end_us"], unit="us", utc=True))
    return g


def events(*rows):
    """Section 1 table from (seconds after T0, pet_s)."""
    df = pd.DataFrame({"event_time_utc": [pd.Timestamp(T0 + s * S, unit="us", tz="UTC") for s, _ in rows], "pet_s": [p for _, p in rows]})
    for th in nm.PET_THRESHOLDS_S:
        df[f"pet_le_{th:g}s"] = df["pet_s"] <= th
    return df


def pieces(grid):
    """(volume_speed, stops_queues, zone_main) as the three feature functions give them (only some columns are used)."""
    n = len(grid)
    vs = pd.DataFrame({"volume_vc_zone": np.arange(n) + 5.0, "avg_speed_kmh": np.full(n, 30.0)})
    sq = pd.DataFrame({"stopped_vehicles": np.ones(n), "queue_veh_mean": np.full(n, 2.5)})
    return vs, sq


def zone_main(grid, events_table):
    """The zone_features main columns for a test: volume 10, queue 4, near-miss counts from ``events_table``."""
    n = len(grid)
    out = pd.DataFrame({"volume_total": np.full(n, 10.0), "queue_length_veh": np.full(n, 4.0)})
    return pd.concat([out, nm.count_per_window(events_table, grid, thresholds=fm.MATRIX_PET_S)], axis=1)


def test_columns_and_order():
    g = grid_with_gap()
    m = fm.assemble_matrix(g, *pieces(g), zone_main(g, events((10, 0.5))))
    assert list(m.columns) == ["intersection_id", "source", "time_utc", "time_local", "utc_offset", "window_start_utc",
                               "window_end_utc", "coverage_ratio", "is_low_coverage",
                               "volume_total", "avg_speed_kmh", "stopped_vehicles", "queue_length_veh",
                               "near_miss_ped_veh_pet_le_1s", "frame_transition", "queue_lower_bound"]
    assert (m["time_utc"] == m["window_start_utc"]).all()
    assert "volume_vc_zone" not in m.columns                          # the Ouster-zone volume is gone from the matrix


def test_volume_and_queue_come_from_the_zone_features_speed_and_stops_stay():
    g = grid_with_gap()
    m = fm.assemble_matrix(g, *pieces(g), zone_main(g, events()))
    assert m.loc[0, "volume_total"] == 10.0 and m.loc[0, "queue_length_veh"] == 4.0   # not the old volume_vc_zone / queue_veh_mean
    assert m.loc[0, "avg_speed_kmh"] == 30.0 and m.loc[0, "stopped_vehicles"] == 1.0  # unchanged features


def test_near_misses_count_pet_up_to_one_second_inclusive():
    g = grid_with_gap()
    # window 0: 0.5 s, exactly 1.0 s (counts: inclusive), 1.01 s and 2.5 s (do not); window 1: 0.4 s
    m = fm.assemble_matrix(g, *pieces(g), zone_main(g, events((10, 0.5), (20, 1.0), (25, 1.01), (30, 2.5), (400, 0.4))))
    assert config.NEAR_MISS_PET_S == 1.0 and fm.NEAR_MISS_COLUMNS == ["near_miss_ped_veh_pet_le_1s"]
    assert m["near_miss_ped_veh_pet_le_1s"].tolist()[:2] == [2.0, 1.0]


def test_zero_when_data_but_no_event_and_nan_when_low_coverage():
    g = grid_with_gap()
    m = fm.assemble_matrix(g, *pieces(g), zone_main(g, events((10, 0.5))))
    assert m["is_low_coverage"].tolist() == [False, False, True]
    assert m.loc[1, "near_miss_ped_veh_pet_le_1s"] == 0.0           # data, no event: 0, not NaN
    assert m.loc[2, fm.MATRIX_FEATURES].isna().all()                 # low coverage: everything NaN
    assert m.loc[2, "coverage_ratio"] == pytest.approx(0.5)


def test_event_in_low_coverage_window_is_not_counted_as_a_value():
    g = grid_with_gap()
    m = fm.assemble_matrix(g, *pieces(g), zone_main(g, events((700, 0.3))))        # window 2 is low coverage
    assert np.isnan(m.loc[2, "near_miss_ped_veh_pet_le_1s"])


def test_details_table_has_the_same_rows_and_the_same_nan_rule():
    from traffic_anomaly import zone_features as zf
    g = grid_with_gap()
    det = pd.DataFrame(0.0, index=g.index, columns=zf.details_columns())
    m, d = fm.assemble_matrix(g, *pieces(g), zone_main(g, events()), det)
    assert list(d.columns) == fm.DETAIL_COLUMNS and len(d) == len(m)
    assert d["window_start_utc"].tolist() == m["window_start_utc"].tolist()
    assert d.loc[2, zf.details_columns()].isna().all() and (d.loc[0, zf.details_columns()] == 0).all()


@pytest.mark.integration
@pytest.mark.skipif(not (config.PROCESSED_LIDAR_DIR / "frames.parquet").exists(), reason="loader output not built")
def test_real_data(tmp_path):
    m, ev, info, excl, det = fm.build_matrix(window_minutes=5)
    assert list(m.columns) == fm.MATRIX_COLUMNS
    assert m["window_start_utc"].is_unique and m["window_start_utc"].is_monotonic_increasing
    low = m["is_low_coverage"]
    assert m.loc[low, fm.MATRIX_FEATURES].isna().all().all()
    assert not m.loc[~low, "near_miss_ped_veh_pet_le_1s"].isna().any()
    assert len(det) == len(m) and list(det.columns) == fm.DETAIL_COLUMNS
    pv, _ = nm.split_events(ev)
    assert m.loc[~low, "near_miss_ped_veh_pet_le_1s"].sum() <= pv["pet_le_1s"].sum()


# --------------------------------------------------------------------------- #
# F8: local time, flags
# --------------------------------------------------------------------------- #
def windows(start_utc: str, n: int, minutes: int):
    start = pd.Series(pd.date_range(start_utc, periods=n, freq=f"{minutes}min", tz="UTC"))
    return start, start + pd.Timedelta(minutes=minutes)


def test_local_time_across_the_end_of_summer_time_on_25_october():
    """At 01:00 UTC the clocks go from 03:00 (UTC+2) back to 02:00 (UTC+1): the local hour 02 occurs twice."""
    start, _ = windows("2026-10-24 23:55", 28, 5)                          # 23:55 UTC ... 02:10 UTC
    t = fm.local_time_columns(start).set_index(start.dt.strftime("%H:%M"))
    assert t.loc["00:00", "time_local"] == "2026-10-25T02:00:00+02:00" and t.loc["00:55", "time_local"] == "2026-10-25T02:55:00+02:00"
    assert t.loc["01:00", "time_local"] == "2026-10-25T02:00:00+01:00" and t.loc["02:00", "time_local"] == "2026-10-25T03:00:00+01:00"
    assert set(t["utc_offset"]) == {"+02:00", "+01:00"} and t["time_local"].is_unique and t["time_utc"].is_unique
    assert (pd.to_datetime(t["time_local"], utc=True) == t["time_utc"]).all()   # the text says the same instant


def test_a_whole_local_day_on_25_october_has_25_hours():
    start, _ = windows("2026-10-24 22:00", 25 * 12, 5)                    # local 25 Oct 00:00 -> 23:55
    local = fm.local_time_columns(start)["time_local"]
    assert local.str.startswith("2026-10-25").all() and local.str[11:13].value_counts()["02"] == 24


def test_29_october_is_utc_plus_one():
    start, _ = windows("2026-10-29 06:30", 1, 5)
    assert fm.local_time_columns(start).iloc[0][["time_local", "utc_offset"]].tolist() == ["2026-10-29T07:30:00+01:00", "+01:00"]


@pytest.mark.parametrize("minutes,flagged", [(1, ["07:13", "07:14"]), (2, ["07:12", "07:14"]), (5, ["07:10"])])
def test_windows_overlapping_the_frame_transition_are_flagged(minutes, flagged):
    start, end = windows("2026-10-29 07:00", 30 // minutes, minutes)
    assert start[fm.overlaps_transition(start, end)].dt.strftime("%H:%M").tolist() == flagged


def test_flags_change_no_value_and_belong_to_the_ouster_logs_only():
    g = grid_with_gap()
    # move the three windows onto the transition: 07:05-07:20
    shift = pd.Timedelta(minutes=55)
    g = g.assign(window_start_utc=g.window_start_utc + shift, window_end_utc=g.window_end_utc + shift)
    plain = fm.assemble_matrix(g, *pieces(g), zone_main(g, events()), source="json_5min_aggregation")
    ouster = fm.assemble_matrix(g, *pieces(g), zone_main(g, events()), source="ouster_log", lower_bound_lanes=[9, 10])
    assert plain["frame_transition"].tolist() == [False, False, False] and ouster["frame_transition"].tolist() == [False, True, False]
    assert not plain["queue_lower_bound"].any() and ouster["queue_lower_bound"].all()
    pd.testing.assert_frame_equal(plain[fm.MATRIX_FEATURES], ouster[fm.MATRIX_FEATURES])
    from traffic_anomaly import zone_features as zf
    det = pd.DataFrame(0.0, index=g.index, columns=zf.details_columns())
    d = fm.assemble_matrix(g, *pieces(g), zone_main(g, events()), det, source="ouster_log", lower_bound_lanes=[9, 10])[1]
    assert d["queue_lane_9_lower_bound"].all() and not d["queue_lane_1_lower_bound"].any() and (d["source"] == "ouster_log").all()


def test_lower_bound_lanes_come_from_the_zone_file():
    from traffic_anomaly import zone_features as zf, zones
    zs = zones.load()
    assert zf.lower_bound_lanes(zs, "ouster_log") == [9, 10, 11]                       # D11.1, D5.2, D5.1
    assert zf.lower_bound_lanes(zs, "json_5min_aggregation") == [3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert zf.lower_bound_lanes(zs, "some_other_source") == list(range(1, 12))         # unmeasured: not trusted


# --------------------------------------------------------------------------- #
# File checks (notebooks 1 and 2)
# --------------------------------------------------------------------------- #
import gzip


def log(tmp_path, name, start_s, n=50, gz=True):
    """Tiny log file: ``n`` frames every 0.1 s from ``start_s`` seconds after T0 (no objects)."""
    lines = "".join('{"timestamp":%d,"frame_count":%d,"objects":[]}\n' % (T0 + int((start_s + 0.1 * i) * S), i) for i in range(n))
    p = tmp_path / name
    if gz:
        with gzip.open(p, "wt") as fh:
            fh.write(lines)
    else:
        p.write_text(lines)
    return p


def test_format_is_detected_by_content_not_by_name(tmp_path):
    a = log(tmp_path, "object_list+occupations.log.2026-10-29_06-15-00.000.gz", 0, gz=False)       # plain file with a .gz name
    b = log(tmp_path, "object_list+occupations.log.2026-10-29_06-20-00.000", 300, gz=True)          # gzip without the extension
    assert fm.detect_format(a) == "JSON lines" and fm.detect_format(b) == "gzip"


def test_run_folder_name():
    one = ["/x/object_list+occupations.log.2026-10-29_07-15-00.000.gz"]
    many = ["/x/object_list+occupations.log.2026-10-29_06-20-00.000.gz", "/x/object_list+occupations.log.2026-10-29_07-35-00.000.gz"]
    assert fm.run_folder_name(one) == "2026-10-29_07-15-00"
    assert fm.run_folder_name(many) == "2026-10-29_06-20-00_to_2026-10-29_07-35-00"


def test_file_stem():
    assert fm.file_stem("/x/object_list+occupations.log.2026-10-29_07-15-00.000.gz") == "2026-10-29_07-15-00"
    assert fm.file_stem("my_log.json") == "my_log"


def test_check_files_sorts_and_reports_a_covered_missing_name(tmp_path):
    a = log(tmp_path, "object_list+occupations.log.2026-10-29_06-15-00.000.gz", 0, n=3000)          # 06:10:00 - 06:15:00
    b = log(tmp_path, "object_list+occupations.log.2026-10-29_06-25-00.000.gz", 300, n=6000)        # a 10-minute file, no gap
    t, msgs = fm.check_files([b, a])                                                                # wrong order on purpose
    assert [p.name for p in t["path"]] == [a.name, b.name]
    assert any("NOT sorted" in m for m in msgs)
    assert t["names_skipped"][1] == ["06:20:00"] and bool(t["covered"][1])
    assert any("covered" in m for m in msgs)


def test_check_files_reports_a_real_gap(tmp_path):
    a = log(tmp_path, "object_list+occupations.log.2026-10-29_06-15-00.000.gz", 0, n=3000)
    b = log(tmp_path, "object_list+occupations.log.2026-10-29_06-30-00.000.gz", 600, n=3000)       # 06:20 - 06:25 missing
    t, msgs = fm.check_files([a, b])
    assert not bool(t["covered"][1]) and any("data gap" in m and "06:20:00" in m for m in msgs)


def test_check_files_rejects_missing_duplicate_and_unreadable(tmp_path):
    a = log(tmp_path, "object_list+occupations.log.2026-10-29_06-15-00.000.gz", 0)
    with pytest.raises(ValueError, match="not found"):
        fm.check_files([a, tmp_path / "nope.gz"])
    with pytest.raises(ValueError, match="twice"):
        fm.check_files([a, a])
    broken = tmp_path / "broken.gz"
    broken.write_bytes(b"\x1f\x8b not really gzip")
    with pytest.raises(ValueError, match="cannot be read"):
        fm.check_files([a, broken])
    empty = tmp_path / "empty.json"
    empty.write_text("")
    with pytest.raises(ValueError, match="cannot be read"):
        fm.check_files([empty])


def test_build_dataset_refuses_dangerous_folders():
    with pytest.raises(ValueError):
        fm.build_dataset([], config.PROCESSED_LIDAR_DIR)
    with pytest.raises(ValueError):
        fm.build_dataset([], config.RAW_DIR / "tmp")


def test_resolve_inputs_from_a_folder(tmp_path):
    a = log(tmp_path, "object_list+occupations.log.2026-10-29_06-15-00.000.gz", 0)
    b = log(tmp_path, "object_list+occupations.log.2026-10-29_06-20-00.000", 300, gz=False)
    (tmp_path / "notes.txt").write_text("not a log")                                  # other files in the folder are ignored
    (tmp_path / "sub").mkdir()
    log(tmp_path / "sub", "object_list+occupations.log.2026-10-29_06-25-00.000.gz", 600)   # sub-folders are not searched
    assert fm.resolve_inputs(input_folder=tmp_path) == [a, b]
    assert fm.resolve_inputs(input_paths=[b, a]) == [b, a]                            # a list is kept as given (check_files sorts it)


def test_resolve_inputs_errors(tmp_path):
    a = log(tmp_path, "object_list+occupations.log.2026-10-29_06-15-00.000.gz", 0)
    assert fm.resolve_inputs([tmp_path / "other.gz"], tmp_path) == [a]               # both given: the folder wins
    with pytest.raises(ValueError, match="nothing to process"):
        fm.resolve_inputs([], None)
    with pytest.raises(ValueError, match="not a folder"):
        fm.resolve_inputs(input_folder=tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no input files"):
        fm.resolve_inputs(input_folder=tmp_path / "empty")


def test_stray_piece_in_a_file_is_ignored_by_the_check(tmp_path):
    # 5 minutes of main data + 20 s of a stray piece one day earlier in the SAME file
    p = tmp_path / "object_list+occupations.log.2026-10-29_06-15-00.000"
    main = ['{"timestamp":%d,"frame_count":%d,"objects":[]}\n' % (T0 + i * 100_000, i) for i in range(3000)]
    stray = ['{"timestamp":%d,"frame_count":%d,"objects":[]}\n' % (T0 - 86_400 * S + i * 100_000, i) for i in range(200)]
    p.write_text("".join(stray + main))
    t, msgs = fm.check_files([p])
    assert t["first_utc"][0] == pd.Timestamp(T0, unit="us", tz="UTC") and t["lines"][0] == 3000
    assert any("stray piece" in m and "200 frames" in m for m in msgs)
    assert not any("different days" in m for m in msgs)


def test_folder_files_are_recognised_by_content_not_by_name(tmp_path, capsys):
    a = log(tmp_path, "day_part1.json", 0, gz=False)                      # plain JSON lines, any name
    b = log(tmp_path, "part2.jsonl", 300, gz=False)
    c = log(tmp_path, "part3.gz", 600, gz=True)                           # gzip
    (tmp_path / "sensor.json").write_text('{"serial": "992519001027", "lidar_mode": "1024x10"}')   # a JSON file that is no log
    (tmp_path / "zones.json").write_text("{}")
    assert fm.resolve_inputs(input_folder=tmp_path) == [a, b, c]
    assert "skipped 2 file(s)" in capsys.readouterr().out and fm.looks_like_log(c) and not fm.looks_like_log(tmp_path / "zones.json")
    t, msgs = fm.check_files(fm.resolve_inputs(input_folder=tmp_path))      # names without a time stamp work in the check too
    assert len(t) == 3
