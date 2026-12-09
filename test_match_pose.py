"""Tests of the pose matching (scripts/match_pose.py) on synthetic geometry; no data needed."""
import importlib.util

import numpy as np
import pytest

from traffic_anomaly import config

spec = importlib.util.spec_from_file_location("match_pose", config.ROOT / "scripts" / "match_pose.py")
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)


def lines():
    """An outline with no symmetry: three straight kerbs and one arc (map metres)."""
    t = np.linspace(0, 1, 300)[:, None]
    seg = lambda a, b: np.array(a) + t * (np.array(b) - np.array(a))
    arc = np.c_[10 + 8 * np.cos(2.2 * t[:, 0]), -12 + 8 * np.sin(2.2 * t[:, 0])]
    return np.concatenate([seg((-25, 5), (20, 9)), seg((-25, -4), (-6, -3)), seg((-6, -3), (-9, -28)), arc])


def in_sensor_frame(points, pose):
    return (points - [pose["offset_x_m"], pose["offset_y_m"]]) @ mp.turn(pose["yaw_deg"], pose["mirrored"])


def test_pose_from_sensor_puts_the_sensor_there():
    for mirrored in (False, True):
        pose = mp.pose_from_sensor(137.0, mirrored, 4.0, -7.0)
        assert mp.sensor_on_map(pose) == pytest.approx([4.0, -7.0])


@pytest.mark.parametrize("mirrored", [False, True])
def test_search_and_icp_recover_a_known_pose(mirrored, monkeypatch):
    monkeypatch.setattr(mp, "GRID", 512)
    truth = mp.pose_from_sensor(88.4, mirrored, -6.0, -16.0)
    geometry = mp.Geometry(in_sensor_frame(lines(), truth), lines())
    _, yaw, m, east, north = geometry.search(progress=lambda s: None)[0]
    found = geometry.icp(mp.pose_from_sensor(yaw, m, east, north))
    assert found["mirrored"] is mirrored and found["yaw_deg"] == pytest.approx(88.4, abs=0.5)
    assert mp.sensor_on_map(found) == pytest.approx(mp.sensor_on_map(truth), abs=0.3)


def test_candidates_are_distinct_by_turn_place_or_mirror():
    a = mp.pose_from_sensor(90, False, 0, 0)
    assert mp.same_candidate(a, mp.pose_from_sensor(95, False, 1, 1))
    for other in (mp.pose_from_sensor(105, False, 0, 0), mp.pose_from_sensor(90, False, 6, 0), mp.pose_from_sensor(90, True, 0, 0)):
        assert not mp.same_candidate(a, other)


def test_traced_areas_give_road_island_crossing_and_direction():
    a = np.array([[0.1, 0.0, 0.0], [0.0, -0.1, 0.0]])                      # 10 plan px = 1 m, y flipped
    box = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    areas = mp.Areas(a, {"free": [], "directed": [{"dir": [1, 0], "ring": box(0, 0, 200, 100)}],
                         "islands": [{"ring": box(80, 40, 120, 60)}], "crossings": [{"ring": box(150, 0, 170, 100)}]})
    road, free, crossing, lane = areas.look(np.array([[2.0, -2.0], [10.0, -5.0], [16.0, -5.0], [50.0, 50.0]]))
    assert list(road) == [True, False, True, False] and list(crossing) == [False, False, True, False] and not free.any()
    assert lane[0] == pytest.approx(0.0) and np.isnan(lane[1])
