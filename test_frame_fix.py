"""Tests of the Ouster world-frame fix (traffic_anomaly.frame_fix): synthetic logs; one test reads the real config files."""
import json
import math
import tarfile

import numpy as np
import pyarrow.parquet as pq
import pytest

from traffic_anomaly import config, frame_fix, loader, zone_features
from traffic_anomaly.viz import georef

S = 1_000_000
T_OLD = frame_fix._us("2026-10-29T07:00:00+00:00")
T_MID = frame_fix._us("2026-10-29T07:13:50+00:00")
T_NEW = frame_fix._us("2026-10-29T07:20:00+00:00")
SENSOR_OLD = np.array([config.OUSTER_EXTRINSIC_OLD[k] for k in ("p_x", "p_y", "p_z")])
SENSOR_NEW = np.array([config.OUSTER_EXTRINSIC_NEW[k] for k in ("p_x", "p_y", "p_z")])


def obj(position, sensor, track=1, heading=30.0, speed=5.0):
    v = dict(x=speed * math.cos(math.radians(heading)), y=speed * math.sin(math.radians(heading)), z=0.0)
    return {"id": track, "classification": "VEHICLE", "position": dict(zip("xyz", map(float, position))), "velocity": v,
            "initial_position": {"x": float(position[0]), "y": float(position[1])}, "heading": heading,
            "dimensions": {"length": 4.0, "width": 1.8, "height": 1.5},
            "distance_to_primary_sensor": float(np.linalg.norm(np.asarray(position) - sensor))}


def write_log(path, frames):
    path.write_text("".join(json.dumps({"timestamp": t, "frame_count": k, "objects": o}) + "\n" for k, (t, o) in enumerate(frames)))
    return path


def parse(tmp_path, frames, fix):
    stats = loader.parse_file(write_log(tmp_path / "x.log.000", frames), tmp_path / "out", apply_frame_fix=fix)
    return pq.read_table(tmp_path / "out" / "objects").to_pandas().sort_values("ts_us"), stats


def test_setting_is_on_and_the_pose_file_belongs_to_the_new_frame():
    assert config.OUSTER_FRAME_FIX is True and georef.load_pose(georef.source_pose_path("ouster_log"))["world_frame"] == "new"


def test_borders():
    labels = [frame_fix.logged_frame(frame_fix._us(f"2026-10-29T{t}+00:00")) for t in
              ("07:13:28.236", "07:13:28.435", "07:14:16.537", "07:14:16.736")]
    assert labels == ["old", "transition", "transition", "new"]


def test_transform_moves_the_old_sensor_onto_the_new_one():
    m = frame_fix.old_to_new()
    assert m[:3, :3] @ SENSOR_OLD + m[:3, 3] == pytest.approx(SENSOR_NEW, abs=1e-9)
    assert frame_fix.yaw_deg(m) == pytest.approx(-75.01, abs=0.01) and m[2, 2] == pytest.approx(1, abs=1e-6)


def test_conversion_keeps_the_distance_to_the_sensor_and_heading_follows_velocity():
    o = obj((5.0, -8.0, 0.8), SENSOR_OLD, heading=-100.0)
    before = json.dumps(o)
    c = frame_fix.Converter()(o)
    assert json.dumps(o) == before                                                   # the input is not changed
    p = np.array([c["position"][k] for k in "xyz"])
    assert np.linalg.norm(p - SENSOR_NEW) == pytest.approx(o["distance_to_primary_sensor"], abs=1e-4)
    assert [c["initial_position"][k] for k in "xy"] == pytest.approx(p[:2], abs=0.01) and "z" not in c["initial_position"]
    turned = math.degrees(math.atan2(c["velocity"]["y"], c["velocity"]["x"]))
    assert (c["heading"] - turned + 180) % 360 - 180 == pytest.approx(0, abs=0.01)
    assert -120 <= c["heading"] < 240
    assert math.hypot(c["velocity"]["x"], c["velocity"]["y"]) == pytest.approx(5.0, abs=1e-4)


def frames_of_three_times():
    return [(T_OLD, [obj((5.0, -8.0, 0.8), SENSOR_OLD, 1)]), (T_MID, [obj((1.0, 2.0, 0.8), SENSOR_OLD, 2)]),
            (T_NEW, [obj((3.0, 4.0, 0.8), SENSOR_NEW, 3)])]


def test_off_only_labels(tmp_path):
    t, stats = parse(tmp_path, frames_of_three_times(), fix=False)
    assert list(t.world_frame) == ["old", "transition", "new"] and list(t.pos_x) == [5.0, 1.0, 3.0]
    assert stats["world_frame_rows"] == {"old": 1, "transition": 1, "new": 1}


def test_on_converts_only_old_rows_and_drops_nothing(tmp_path):
    t, _ = parse(tmp_path, frames_of_three_times(), fix=True)
    assert list(t.world_frame) == ["old_converted", "transition", "new"]
    assert t.pos_x.iloc[0] != pytest.approx(5.0) and list(t.pos_x.iloc[1:]) == [1.0, 3.0] and list(t.heading_deg.iloc[1:]) == [30.0, 30.0]


@pytest.mark.parametrize("sensor, warns", [(SENSOR_OLD, False), (SENSOR_NEW, True)])
def test_file_that_does_not_fit_its_frame_is_reported(tmp_path, sensor, warns):
    frames = [(T_OLD + k * S // 10, [obj((5.0 + 0.1 * k, -8.0, 0.8), sensor, i) for i in range(5)]) for k in range(40)]
    _, stats = parse(tmp_path, frames, fix=False)
    assert any("do not fit" in w for w in stats["warnings"]) is warns


@pytest.mark.parametrize("mirrored", [False, True])
def test_rewritten_pose_keeps_old_data_at_the_same_place(mirrored):
    pose = {"lat": 49.9, "lon": 9.1, "yaw_deg": 6.0, "offset_x_m": 7.2, "offset_y_m": -6.4, "source": "t", "mirrored": mirrored}
    new = frame_fix.pose_in_new_frame(pose)
    c = frame_fix.Converter()
    for xy in ((5.0, -8.0), (-30.0, 22.0)):
        moved = c({"position": {"x": xy[0], "y": xy[1], "z": 0.0}})["position"]
        assert georef.world_to_local(moved["x"], moved["y"], new) == pytest.approx(georef.world_to_local(*xy, pose), abs=0.01)
    assert new["world_frame"] == "new" and frame_fix.pose_in_new_frame(new) == new       # not rewritten twice


def test_pose_of_source_follows_the_setting(monkeypatch):
    saved = georef.load_pose(georef.source_pose_path("ouster_log"))
    other = zone_features.pose_of_source("json_5min_aggregation")
    assert zone_features.pose_of_source("ouster_log") == saved                  # a new-frame pose is not rewritten
    monkeypatch.setattr(config, "OUSTER_FRAME_FIX", False)
    with pytest.raises(ValueError, match="new world frame"):
        zone_features.pose_of_source("ouster_log")
    assert zone_features.pose_of_source("json_5min_aggregation") == other


def test_old_frame_pose_is_rewritten_when_the_fix_is_on(tmp_path, monkeypatch):
    previous = georef.load_pose(georef.source_pose_path("ouster_log_backup"))
    monkeypatch.setattr(config, "SENSOR_POSE_FILE", tmp_path / "sensor_pose.json")
    georef.save_pose(previous, georef.source_pose_path("ouster_log"))
    assert zone_features.pose_of_source("ouster_log")["yaw_deg"] == pytest.approx((previous["yaw_deg"] + 75.013) % 360, abs=0.01)


def test_tables_and_setting_must_match():
    frame_fix.check_tables_match({"old", "new"}, flag=False)
    frame_fix.check_tables_match({"old_converted", "transition", "new"}, flag=True)
    with pytest.raises(ValueError):
        frame_fix.check_tables_match({"old"}, flag=True)
    with pytest.raises(ValueError):
        frame_fix.check_tables_match({"old_converted"}, flag=False)


def test_pose_file_keeps_its_world_frame(tmp_path):
    pose = {"lat": 1.0, "lon": 2.0, "yaw_deg": 3.0, "offset_x_m": 0.0, "offset_y_m": 0.0, "source": "t", "world_frame": "new"}
    assert georef.load_pose(georef.save_pose(pose, tmp_path / "p.json"))["world_frame"] == "new"


@pytest.mark.parametrize("name, tar", [
    ("OUSTER_EXTRINSIC_OLD", "ouster/10_29_7_34_29/10_29__7_34_29_configuration.tar"),
    ("OUSTER_EXTRINSIC_NEW", "ouster-001/10_29__8_18_19/10_29__8_18_19_configuration.tar")])
def test_config_values_are_those_of_the_sensor_files(name, tar):
    path = config.RAW_DIR / tar
    if not path.exists():
        pytest.skip("raw configuration not available")
    with tarfile.open(path) as t:
        e = next(x for x in json.load(t.extractfile("settings/extrinsic_parameters.json"))["transforms"] if x["source_frame"] == georef.SENSOR_SN)
    assert getattr(config, name) == {k: e[k] for k in getattr(config, name)}
