"""Tests of the front-crossing times (scripts/video_sync_times.py) on synthetic tracks."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from traffic_anomaly import config

spec = importlib.util.spec_from_file_location("video_sync_times", config.ROOT / "scripts" / "video_sync_times.py")
vs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vs)


def track(length=6.0, speed=5.0, n=60):
    """A vehicle driving along +x at 10 frames per second; the first second has a box that is still growing."""
    ts = np.arange(n) * 100_000
    lengths = np.where(ts < 1_000_000, 1.0, length)
    return pd.DataFrame({"ts_us": ts, "pos_x": speed * ts / 1e6, "pos_y": 0.0, "vel_x": speed, "vel_y": 0.0, "length_m": lengths})


def test_front_is_half_a_settled_length_ahead():
    front, length = vs.front_positions(track())
    assert length == 6.0 and front[20] == pytest.approx([10.0 + 3.0, 0.0])


def test_front_crossing_time_is_interpolated_and_needs_the_segment():
    t = track()
    front, _ = vs.front_positions(t)
    moving = np.ones(len(t), bool)
    p0, p1 = np.array([16.3, -5.0]), np.array([16.3, 5.0])              # the front (centre + 3 m) is there at t = 2.66 s
    when, _ = vs.crossing(front, t.ts_us.to_numpy(), p0, p1, moving)
    assert when / 1e6 == pytest.approx(2.66, abs=0.001)
    assert vs.crossing(front, t.ts_us.to_numpy(), p0 + [0, 40], p1 + [0, 40], moving) is None      # beyond the ends of the line
    assert vs.crossing(front, t.ts_us.to_numpy(), p0, p1, ~moving) is None                         # a standing vehicle
