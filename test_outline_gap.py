"""Outline-gap estimate of a near-miss event (review information only)."""
import numpy as np
import pandas as pd
import pytest

from traffic_anomaly import outline_gap as og

T0 = 1_000_000_000_000


def track(xy_of_t, heading, length=4.0, width=2.0, seconds=8.0):
    """A track sampled every 0.1 s for t in [-seconds, seconds] around T0."""
    t = np.round(np.arange(-seconds, seconds + 0.05, 0.1), 1)
    x, y = xy_of_t(t)
    return pd.DataFrame({"ts_us": T0 + (t * 1e6).astype(np.int64), "pos_x": x, "pos_y": y, "heading_deg": heading,
                         "length_m": length, "width_m": width})


def car(speed=5.0, **kw):                     # drives east, its centre is at x = 0.5 when t = 0
    return track(lambda t: (0.5 + speed * t, np.full_like(t, 0.5)), 0.0, **kw)


def walker(arrives_s, speed=1.5):             # walks north through the cell (0.5, 0.5), centre at y = 0.5 at ``arrives_s``
    return track(lambda t: (np.full_like(t, 0.5), 0.5 + speed * (t - arrives_s)), 90.0, 0.6, 0.6)


def test_rectangle_follows_size_and_heading():
    r = og.rectangles(pd.DataFrame({"pos_x": [1.0], "pos_y": [2.0], "heading_deg": [90.0], "length_m": [4.0], "width_m": [2.0]}))[0]
    assert r.bounds == pytest.approx((0.0, 0.0, 2.0, 4.0))


def test_large_gap_stays_positive_and_is_shorter_than_with_centre_points():
    out = og.estimate(car(), walker(3.0), 0.5, 0.5, T0 + int(2.65e6), vehicle_first=True)
    # the rear of the car leaves the cell at t = (2.0 + 0.5) / 5 = 0.5 s, the walker's centre enters it at 3 - 0.5 / 1.5 s
    assert out["outline_gap_s"] == pytest.approx(3.0 - 1 / 3 - 0.5, abs=0.1)
    assert out["inside_s"] == 0 and out["min_clearance_m"] > 0
    assert out["veh_length_m"] == 4.0


def test_walker_arriving_under_the_car_gives_negative_gap():
    out = og.estimate(car(), walker(0.4), 0.5, 0.5, T0 + int(0.15e6), vehicle_first=True)
    assert out["outline_gap_s"] < 0
    assert out["min_clearance_m"] == 0 and out["inside_s"] > 0


def test_pedestrian_first_gap_ends_when_the_front_arrives():
    out = og.estimate(car(), walker(-3.0), 0.5, 0.5, T0 - int(0.15e6), vehicle_first=False)
    # walker leaves the cell at -3 + 1/3 s, the front of the car reaches it at -(2.0 + 0.5) / 5 = -0.5 s
    assert out["outline_gap_s"] == pytest.approx(-0.5 - (-3.0 + 1 / 3), abs=0.1)


def test_heading_is_interpolated_the_short_way_and_gaps_are_not_bridged():
    t = pd.DataFrame({"ts_us": [0, 100_000, 5_000_000, 5_100_000], "pos_x": 0.0, "pos_y": 0.0,
                      "heading_deg": [359.0, 1.0, 0.0, 0.0], "length_m": 4.0, "width_m": 2.0})
    r = og.resample(t)
    assert np.cos(np.radians(r.heading_deg)).min() > 0.99
    assert not ((r.ts_us > 100_000) & (r.ts_us < 5_000_000)).any()
