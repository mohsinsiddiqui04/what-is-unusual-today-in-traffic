"""Tests for traffic_anomaly.loader_aggregated (second data source) and its use in feature_matrix, with SMALL SYNTHETIC files
in the new format: one JSON document per file, ``frames`` with ``frame_timestamp`` {seconds, nanosec} and ``objects``."""
import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from traffic_anomaly import feature_matrix as fm, loader, loader_aggregated as agg, near_miss

T0 = int(pd.Timestamp("2026-10-21 06:10:00", tz="UTC").timestamp())          # whole minute, in seconds


def obj(tid, cls, x, y, vx=0.0, vy=0.0, yaw=0.0, size=(4.0, 1.8, 1.5)):
    return {"track_id": tid, "class_name": cls, "score": 1.0,
            "bounding_box": {"position": {"x": x, "y": y, "z": -1.0}, "yaw": yaw,
                             "scale": {"x": size[0], "y": size[1], "z": size[2]}},
            "velocity": {"x": vx, "y": vy}}


def frame(t_s, objects, nanosec=0):
    """Frame at t_s seconds after T0 (t_s may be fractional: the fraction goes into nanosec)."""
    whole = int(math.floor(t_s))
    return {"frame_timestamp": {"seconds": T0 + whole, "nanosec": nanosec or int(round((t_s - whole) * 1e9))},
            "timestamp_local": "2026-10-21T08:10:00+02:00", "objects": objects}


def write(tmp_path, name, frames):
    p = tmp_path / name
    p.write_text(json.dumps({"intersection_id": "k305", "topic": "object_list", "aggregation_minutes": 5,
                             "aggregation_start_local": "2026-10-21T08:10:00+02:00", "frames": frames}))
    return p


def steps(a, b, dt=0.1):
    return np.round(np.arange(a, b, dt), 3)


# --------------------------------------------------------------------------- #
# format detection and conversion
# --------------------------------------------------------------------------- #
def test_format_is_detected_by_content(tmp_path):
    a = write(tmp_path, "anything.txt", [frame(0, [])])
    ouster = tmp_path / "x.json"
    ouster.write_text('{"timestamp":1793257799836800,"frame_count":1,"objects":[]}\n')
    sensor = tmp_path / "sensor.json"
    sensor.write_text('{"serial": "1"}')
    assert fm.detect_kind(a) == fm.KIND_AGGREGATED and fm.detect_kind(ouster) == fm.KIND_OUSTER and fm.detect_kind(sensor) is None
    assert agg.is_aggregated_json(a) and not agg.is_aggregated_json(ouster)


def test_conversion_to_the_standard_object_table(tmp_path):
    o = [obj(7, "Car", 1.5, -2.5, vx=3.0, vy=4.0, yaw=math.pi / 2, size=(4.2, 1.7, 1.4))]
    p = write(tmp_path, "a.json", [frame(1.25, o)])
    stats = agg.parse_file(p, tmp_path / "out")
    t = pq.read_table(tmp_path / "out" / "objects" / loader.part_name(p))
    assert t.schema.equals(loader.OBJECTS_SCHEMA)                                       # the SAME columns as the Ouster tables
    r = t.to_pandas().iloc[0]
    assert r.ts_us == (T0 + 1) * 1_000_000 + 250_000                                    # epoch seconds + nanoseconds -> microseconds
    assert (r.classification, r.source_class, r.source) == ("VEHICLE", "Car", agg.SOURCE_AGGREGATED)
    assert r.speed_kmh == pytest.approx(5.0 * 3.6) and r.heading_deg == pytest.approx(90.0)
    assert (r.length_m, r.width_m, r.height_m) == pytest.approx((4.2, 1.7, 1.4))
    assert (r.pos_x, r.pos_y, r.pos_z) == pytest.approx((1.5, -2.5, -1.0))
    for empty in ("uuid", "classification_confidence", "sub_classification", "num_points", "primary_sensor", "frame_count", "vel_z"):
        assert pd.isna(r[empty]), empty                                                 # missing fields stay empty, never invented
    assert stats["rows_objects"] == 1 and stats["rows_zone_counts"] == 0 and stats["rows_zone_objects"] == 0


@pytest.mark.parametrize("name, standard", [("Car", "VEHICLE"), ("Van", "VEHICLE"), ("Motorcycle", "VEHICLE"), ("Truck", "LARGE_VEHICLE"),
                                            ("Bus", "LARGE_VEHICLE"), ("Pedestrian", "PERSON"), ("Cyclist", "BICYCLE")])
def test_class_mapping(tmp_path, name, standard):
    p = write(tmp_path, "a.json", [frame(0, [obj(1, name, 0, 0)])])
    agg.parse_file(p, tmp_path / "out")
    r = pq.read_table(tmp_path / "out" / "objects").to_pandas().iloc[0]
    assert (r.classification, r.source_class) == (standard, name)


def test_unknown_class_becomes_unknown_and_is_reported(tmp_path):
    p = write(tmp_path, "a.json", [frame(0, [obj(1, "Tractor", 0, 0)])])
    stats = agg.parse_file(p, tmp_path / "out")
    r = pq.read_table(tmp_path / "out" / "objects").to_pandas().iloc[0]
    assert (r.classification, r.source_class) == ("UNKNOWN", "Tractor") and stats["warnings"]


# --------------------------------------------------------------------------- #
# track ids that are reused during the day
# --------------------------------------------------------------------------- #
def test_reused_track_ids_get_unique_numbers(tmp_path):
    f1 = [frame(t, [obj(5, "Car", t, 0, vx=1)] if t < 10 else []) for t in steps(0, 150)]               # id 5, first life
    f2 = [frame(t, [obj(5, "Car", 0, 20, vy=1)] if 200 <= t < 210 else []) for t in steps(150, 300)]     # id 5 again after a long hole
    a, b = write(tmp_path, "a.json", f1), write(tmp_path, "b.json", f2)
    state = agg.new_id_state()
    for p in (a, b):
        agg.parse_file(p, tmp_path / "out", state)
    ids = sorted(set(pq.read_table(tmp_path / "out" / "objects").to_pandas()["track_id"]))
    assert ids == [5, 5 + agg.ID_STRIDE]                                                                # second life is a new track
    assert [i % agg.ID_STRIDE for i in ids] == [5, 5]                                                   # original id recoverable


def test_an_id_that_continues_across_the_file_border_stays_one_track(tmp_path):
    f1 = [frame(t, [obj(3, "Car", t, 0, vx=10)]) for t in steps(0, 150)]
    f2 = [frame(t, [obj(3, "Car", t, 0, vx=10)]) for t in steps(150, 300)]
    state = agg.new_id_state()
    for p in (write(tmp_path, "a.json", f1), write(tmp_path, "b.json", f2)):
        agg.parse_file(p, tmp_path / "out", state)
    assert set(pq.read_table(tmp_path / "out" / "objects").to_pandas()["track_id"]) == {3}


# --------------------------------------------------------------------------- #
# whole pipeline: tables, matrix (no zones), near misses
# --------------------------------------------------------------------------- #
def crossing_frames():
    """130 s: a car along +x on y = 0.5 (10 m/s) reaches the cell (20, 0) at t = 30 s; a person along +y on x = 20.5
    (1.4 m/s) reaches it at t = 30 + 0.05 + 0.9 + 0.357 s, so PET is about 0.9 s (the person crosses AFTER the car)."""
    t_car, t_ped = 30.0, 30.0 + 0.05 + 0.9 + 0.357
    out = []
    for t in steps(0, 130):
        o = []
        if abs(t - t_car) <= 6:
            o.append(obj(1, "Car", 20.5 + 10 * (t - t_car), 0.5, vx=10.0))
        if abs(t - t_ped) <= 6:
            o.append(obj(2, "Pedestrian", 20.5, 0.5 + 1.4 * (t - t_ped), vy=1.4, yaw=math.pi / 2, size=(0.7, 0.6, 1.75)))
        out.append(frame(t, o))
    return out


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("agg")
    p = write(d, "k305_object_list_2026-10-21_08-10_to_08-14.json", crossing_frames())
    out = fm.build_dataset([p], d / "tables")
    return p, out


def test_tables_have_the_standard_columns_and_the_source(dataset):
    p, out = dataset
    tracks = loader.load_tracks(data_dir=out)
    assert set(tracks["source"]) == {agg.SOURCE_AGGREGATED} and set(tracks["track_uid"]) == {"0_1", "0_2"}
    assert set(tracks["dominant_class"]) == {"VEHICLE", "PERSON"}
    assert set(loader.load_frames(data_dir=out)["source"]) == {agg.SOURCE_AGGREGATED}
    assert len(loader.load_zone_objects(data_dir=out)) == 0 and len(loader.load_zone_counts(data_dir=out)) == 0
    assert list(pq.read_schema(next((out / "objects").glob("*.parquet"))).names) == loader.OBJECTS_FINAL_SCHEMA.names


POSE = dict(yaw_deg=0.0, offset_x_m=0.0, offset_y_m=0.0, mirrored=False, provisional=False)


def test_matrix_from_our_zones_for_the_new_format(dataset, synthetic_zones):
    """The new format needs no zones of its own: the zone features come from the shared zone code (see test_zone_features)."""
    p, out = dataset
    zs = synthetic_zones({2: (0, -2, 15, 3), 12: (19, -3, 22, 4)})
    m, ev, info, excl, det = fm.build_matrix(out, window_minutes=1, zs=zs, pose=POSE)
    assert list(m.columns) == fm.MATRIX_COLUMNS
    full = m[~m["is_low_coverage"]]
    assert len(full) >= 1 and full["stopped_vehicles"].notna().all()                                  # 0 when nothing stopped, not NaN
    assert full.iloc[0]["avg_speed_kmh"] == pytest.approx(36.0)                                       # the car: 10 m/s = 36 km/h
    assert np.isnan(full.iloc[1]["avg_speed_kmh"])                                                    # no vehicle in that minute: no speed
    assert full.iloc[0]["volume_total"] == 1.0                                                        # the car entered lane 2 once
    assert m.loc[m["is_low_coverage"], fm.MATRIX_FEATURES].isna().all().all()
    assert info["notes"] == {}                                                                        # confirmed pose: no provisional note


def test_pedestrian_vehicle_near_miss_inside_a_crosswalk(dataset, synthetic_zones):
    p, out = dataset
    zs = synthetic_zones({2: (0, -2, 15, 3), 12: (19, -3, 22, 4)})
    m, ev, info, excl, det = fm.build_matrix(out, window_minutes=1, zs=zs, pose=POSE)
    pv, other = near_miss.split_events(ev)
    assert len(pv) == 1 and len(other) == 0
    e = pv.iloc[0]
    assert (e["ped_track_uid"], e["veh_track_uid"]) == ("0_1".replace("0_1", "0_2"), "0_1") and bool(e["vehicle_first"])
    assert e["pet_s"] == pytest.approx(0.9, abs=0.1) and bool(e["pet_le_1s"])
    assert e["crossing_zone"] == 12 and e["vehicle_movement"] == "other"
    assert m.iloc[0]["near_miss_ped_veh_pet_le_1s"] == 1.0                                           # the event is in 06:10-06:11


def test_mixed_formats_are_refused(tmp_path):
    a = write(tmp_path, "a.json", [frame(0, [])])
    o = tmp_path / "o.json"
    o.write_text('{"timestamp":%d,"frame_count":1,"objects":[]}\n' % ((T0 + 5) * 1_000_000))
    with pytest.raises(ValueError, match="different formats"):
        fm.check_files([a, o])
    with pytest.raises(ValueError, match="Ouster logs or all aggregated JSON"):
        fm.build_dataset([a, o], tmp_path / "t")


def test_folder_and_stems_for_the_new_format(tmp_path):
    a = write(tmp_path, "k305_object_list_2026-10-21_08-10_to_08-14.json", [frame(0, [])])
    b = write(tmp_path, "k305_object_list_2026-10-21_08-15_to_08-19.json", [frame(300, [])])
    (tmp_path / "sensor.json").write_text("{}")
    assert fm.resolve_inputs(input_folder=tmp_path) == [a, b]
    assert fm.file_stem(a) == "2026-10-21_08-10-00" and fm.run_folder_name([a, b]) == "2026-10-21_08-10-00_to_2026-10-21_08-15-00"
    t, msgs = fm.check_files([b, a])
    assert list(t["kind"]) == [fm.KIND_AGGREGATED] * 2 and list(t["path"]) == [a, b]


def test_a_file_that_holds_two_hours_is_read_strictly_in_time_order(tmp_path):
    """25 Oct: each 02:xx file holds the same local five minutes twice, an hour apart. Two road users that reuse one raw id
    in the two hours must stay two tracks, and a user crossing from one file into the next must stay one track."""
    from traffic_anomaly import loader_aggregated as agg
    def drive(t0, tid, x0):
        return [frame(t0 + k / 10, [obj(tid, "Car", x0 + k, 0.0, vx=10.0)]) for k in range(100)]
    hour = 3600.0
    # name order: file A = 02:00-02:05 of both hours, file B = 02:05-02:10 of both hours
    a = write(tmp_path, "k305_object_list_2026-10-25_02-00_to_02-04.json", drive(290.0, 5, 0.0) + drive(hour + 1.0, 7, 0.0))
    b = write(tmp_path, "k305_object_list_2026-10-25_02-05_to_02-09.json", drive(300.0, 5, 100.0) + drive(hour + 301.0, 7, 50.0))
    work = agg.in_time_order([a, b])
    assert [p.name[-17:] for p, _ in work] == [a.name[-17:], b.name[-17:], a.name[-17:], b.name[-17:]] and all(w for _, w in work)
    state, out = agg.new_id_state(), tmp_path / "t"
    for path, between in work:
        agg.parse_file(path, out, state, between)
    o = pd.concat(pd.read_parquet(f) for f in sorted((out / "objects").glob("*.parquet")))
    assert len(o) == 400 and len(list((out / "objects").glob("*.parquet"))) == 4
    spans = o.groupby("track_id").ts_us.agg(lambda s: (s.max() - s.min()) / 1e6)
    assert len(spans) == 3 and spans.max() == pytest.approx(19.9, abs=0.01)      # id 5: one user across the file border; id 7: two users


def test_a_normal_file_is_not_cut(tmp_path):
    from traffic_anomaly import loader_aggregated as agg
    p = write(tmp_path, "k305_object_list_2026-10-21_08-00_to_08-04.json", crossing_frames())
    assert agg.in_time_order([p]) == [(p, None)]
