"""Tests for traffic_anomaly.viz.georef (pure maths and the pose file; no data needed)."""

import json
import math

import pytest

from traffic_anomaly.viz import georef

POSE = {"lat": 49.971878, "lon": 9.158965, "yaw_deg": 0.0, "offset_x_m": 0.0, "offset_y_m": 0.0, "source": "config file"}


def test_latlon_roundtrip_within_300_m():
    for east, north in [(0, 0), (250, 0), (0, -250), (-180, 200)]:
        lat, lon = georef.local_to_latlon(east, north, POSE)
        e2, n2 = georef.latlon_to_local(lat, lon, POSE)
        assert (e2, n2) == pytest.approx((east, north), abs=1e-6)


def test_one_arc_second_of_latitude_is_about_31_metres():
    # 1 arc second of latitude = 6371008.8 * pi / 648000 = 30.89 m, independent of the longitude
    _, north = georef.latlon_to_local(POSE["lat"] + 1 / 3600, POSE["lon"], POSE)
    assert north == pytest.approx(30.89, abs=0.01)


def test_longitude_is_shortened_by_cos_latitude():
    east, _ = georef.latlon_to_local(POSE["lat"], POSE["lon"] + 1 / 3600, POSE)
    assert east == pytest.approx(30.89 * math.cos(math.radians(POSE["lat"])), abs=0.01)


def test_world_to_local_rotation_and_offset():
    pose = dict(POSE, yaw_deg=90.0, offset_x_m=5.0, offset_y_m=-2.0)
    # yaw +90 deg turns the world +x axis (1, 0) into north (0, 1); then the offset is added
    assert georef.world_to_local(1, 0, pose) == pytest.approx((5.0, -1.0), abs=1e-9)
    assert georef.local_to_world(*georef.world_to_local(12.3, -4.5, pose), pose) == pytest.approx((12.3, -4.5), abs=1e-9)


def test_yaw_zero_is_identity():
    assert georef.world_to_local(3.0, -7.0, POSE) == (3.0, -7.0)


def test_pose_file_roundtrip_and_key_check(tmp_path):
    p = georef.save_pose(POSE, tmp_path / "pose.json")
    assert georef.load_pose(p) == {**POSE, "mirrored": False, "provisional": False, "video_clock_offset_s": 0.0}   # optional keys get their defaults
    p.write_text(json.dumps({"lat": 1}))
    with pytest.raises(ValueError):
        georef.load_pose(p)


# ---- mirrored / provisional / per-source pose files (own-zones work) ---------------------------------------------
def test_mirrored_pose_roundtrip_and_meaning():
    pose = {**POSE, "yaw_deg": 30.0, "offset_x_m": 2.0, "offset_y_m": -1.0, "mirrored": True}
    # without rotation a mirrored frame turns x into -x
    flat = {**POSE, "mirrored": True}
    assert georef.world_to_local(3.0, 4.0, flat) == pytest.approx((-3.0, 4.0))
    x, y = georef.world_to_local(5.0, -2.0, pose)
    assert georef.local_to_world(x, y, pose) == pytest.approx((5.0, -2.0))
    assert georef.world_to_local(5.0, -2.0, {**pose, "mirrored": False}) != pytest.approx((x, y))


def test_old_pose_file_still_loads_and_gets_false_flags(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({k: POSE[k] for k in georef.POSE_KEYS}))
    pose = georef.load_pose(f)
    assert pose["mirrored"] is False and pose["provisional"] is False and pose["video_clock_offset_s"] == 0.0


def test_source_pose_file_has_all_keys(tmp_path, monkeypatch):
    from traffic_anomaly import config
    monkeypatch.setattr(config, "SENSOR_POSE_FILE", tmp_path / "sensor_pose.json")
    path = georef.save_source_pose("src_x", {**POSE, "provisional": True})
    assert path.name == "sensor_pose_src_x.json"
    assert set(json.loads(path.read_text())) == set(georef.ALL_POSE_KEYS)
    assert georef.load_pose(path)["provisional"] is True


def test_unknown_pose_key_is_rejected(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({**POSE, "colour": "red"}))
    with pytest.raises(ValueError, match="expected keys"):
        georef.load_pose(f)


def test_video_clock_offset_is_saved_with_the_pose(tmp_path, monkeypatch):
    from traffic_anomaly import config
    monkeypatch.setattr(config, "SENSOR_POSE_FILE", tmp_path / "sensor_pose.json")
    path = georef.save_source_pose("src_y", {**POSE, "video_clock_offset_s": -1.5})
    assert json.loads(path.read_text())["video_clock_offset_s"] == -1.5 and georef.load_pose(path)["video_clock_offset_s"] == -1.5
