"""Tests of the lane-centre fit and the hold-out measures of ``scripts/fit_newsense_lanes.py`` on made-up lanes."""
import importlib.util

import numpy as np
import pandas as pd
import shapely

from traffic_anomaly import config

_spec = importlib.util.spec_from_file_location("fit_newsense_lanes", config.ROOT / "scripts" / "fit_newsense_lanes.py")
fl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fl)


def lane(name, approach, start, end):
    """A 3 m wide straight D lane; ``start`` is on the stop line."""
    centre = np.linspace(start, end, 61)
    return {"name": name, "approach": approach, "centre": centre,
            "polygon": shapely.LineString(centre).buffer(1.5, cap_style="flat")}


# two arms at right angles: with one arm only, a shift along the lane could not be seen
LANES = [lane("D4.1", "south", (0, 0), (0, -30)), lane("D3.2", "south", (3, 0), (3, -30)),
         lane("D1.2", "east", (10, 10), (40, 10)), lane("D1.1", "east", (10, 13), (40, 13))]


def traffic(rng, n=600):
    """(positions, velocities) of vehicles near the lane centres, driving towards the stop line."""
    xy, vel = [], []
    for z in LANES:
        c = z["centre"]
        forward = (c[0] - c[-1]) / np.linalg.norm(c[0] - c[-1])
        sideways = np.array([-forward[1], forward[0]])
        along = rng.uniform(0.05, 0.95, n)[:, None]
        xy.append(c[-1] + along * (c[0] - c[-1]) + rng.normal(0, 0.15, n)[:, None] * sideways)
        vel.append(np.tile(forward * 8.0, (n, 1)))
    return np.vstack(xy), np.vstack(vel)


def test_fit_removes_a_known_shift():
    xy, vel = traffic(np.random.default_rng(2))
    wrong = np.array([-1.2, 0.8])                                       # the data sit this far from the truth
    engine = fl.LaneFit(fl.LaneCentres(LANES), xy + wrong, vel)
    turn, east, north = engine.best()
    np.testing.assert_allclose([east, north], -wrong, atol=0.2)
    assert abs(turn) <= 0.5 and engine.score((turn, east, north)) > 0.8 > engine.score((0.0, 0.0, 0.0)) + 0.3


def test_the_written_pose_equals_the_correction():
    xy, vel = traffic(np.random.default_rng(3))
    start = fl.mp.make_pose(184.35, -7.35, -15.65, False)
    back = np.linalg.inv(fl.mp.turn(start["yaw_deg"], False))
    sensor = (xy - [start["offset_x_m"], start["offset_y_m"]]) @ back.T
    engine = fl.LaneFit(fl.LaneCentres(LANES), fl.mp.to_map(sensor, start), vel)
    correction = (0.75, 1.3, -0.3)
    pose = engine.as_pose(start, correction)
    np.testing.assert_allclose(fl.mp.to_map(sensor, pose), engine.move(fl.mp.to_map(sensor, start), correction), atol=0.05)


def test_straddle_counts_tracks_in_two_neighbouring_lanes():
    def track(uid, x):
        return pd.DataFrame({"track_uid": uid, "kind": "vehicle", "e": x, "n": np.linspace(-20, -10, 10)})
    o = pd.concat([track("a", 0.0), track("b", 3.0), track("c", np.r_[np.zeros(5), np.full(5, 3.0)])])
    assert fl.straddle(o, LANES) == (1, 3)


def test_local_window_follows_daylight_saving():
    assert fl.window_utc("2026-10-24") == ("2026-10-24T05:30:00", "2026-10-24T06:00:00")     # summer time, UTC+2
    assert fl.window_utc("2026-10-29") == ("2026-10-29T06:30:00", "2026-10-29T07:00:00")     # winter time, UTC+1
