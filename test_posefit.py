"""Tests of the pose fit building blocks (the full search takes minutes and is run from the notebook)."""
import json

import numpy as np

from traffic_anomaly.viz import georef, posefit


def _osm(tmp_path):
    """Two crossing roads (one along east, one along north) as a minimal OSM export."""
    osm = {"roads": [{"pts": [[-90, 0], [90, 0]], "width_m": 6.0}, {"pts": [[0, -90], [0, 90]], "width_m": 6.0}],
           "footways": [], "cycleways": [], "crossings": [{"pts": [[10, 0]]}]}
    p = tmp_path / "osm.json"
    p.write_text(json.dumps(osm))
    return posefit.osm_raster(p)


def test_to_local_matches_georef_convention():
    xy = np.array([[10.0, 5.0], [-3.0, 8.0]])
    pose = {"yaw_deg": 37.0, "offset_x_m": 2.0, "offset_y_m": -1.0}
    got = posefit.to_local(xy, 37.0, (2.0, -1.0))
    want = np.array([georef.world_to_local(x, y, pose) for x, y in xy])
    assert np.allclose(got, want)
    assert np.allclose(posefit.to_local(xy, 0.0, mirrored=True)[:, 0], -xy[:, 0])      # mirrored: x -> -x before the rotation


def test_score_is_highest_at_the_true_pose(tmp_path):
    osm = _osm(tmp_path)
    t = np.random.default_rng(0).uniform(-80, 80, 4000)
    lane = np.r_[np.c_[t, np.zeros_like(t)], np.c_[np.zeros_like(t), t]]               # positions on both roads (local frame)
    yaw, off = 37.0, (3.0, -2.0)
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    # LiDAR-frame points that the true pose maps onto the roads: invert  local = R(yaw) * p + offset
    xy = (lane - off) @ np.array([[c, -s], [s, c]])
    best = posefit.score(osm, xy, yaw, off)
    assert best > 0.7                     # a thin line of points vs a 6 m wide road cannot correlate perfectly
    assert best > posefit.score(osm, xy, yaw + 20, off) + 0.2        # wrong yaw
    assert best > posefit.score(osm, xy, yaw, (off[0] + 10, off[1])) + 0.2   # wrong offset
