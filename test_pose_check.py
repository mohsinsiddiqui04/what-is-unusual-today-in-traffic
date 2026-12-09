"""Tests for traffic_anomaly.pose_check with synthetic roads, zones and vehicles."""
import json

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from traffic_anomaly import pose_check as pc
from traffic_anomaly.zones import ZoneSet

ID = dict(yaw_deg=0.0, offset_x_m=0.0, offset_y_m=0.0, mirrored=False)


def _vehicles(rows):
    """rows = (track id, y, direction +1/-1): a vehicle driving 8 s at 20 m/s along x, sampled at 10 Hz."""
    out = []
    for tid, y, d in rows:
        t = np.arange(0, 8.0, 0.1)
        out.append(pd.DataFrame({"ts_us": (t * 1e6).astype(np.int64), "track_uid": tid,
                                 "pos_x": d * (-80 + 20 * t), "pos_y": y}))
    return pd.concat(out, ignore_index=True)


def _road(tmp_path):
    f = tmp_path / "osm.json"
    f.write_text(json.dumps({"roads": [{"id": "w1", "highway": "secondary", "name": "R", "oneway": False,
                                        "pts": [[-100, 0], [100, 0]]}]}))
    return pc.road_segments(f)


def test_right_hand_traffic_is_on_the_right_and_mirroring_flips_it(tmp_path):
    segs = _road(tmp_path)
    v = _vehicles([(i, -1.75, +1) for i in range(30)] + [(100 + i, +1.75, -1) for i in range(30)])   # east on the south side
    r = pc.side_test(pc.moving_steps(v, ID), segs)
    assert r["share_right_samples"] == pytest.approx(1.0) and r["lateral_gap_weighted_m"] == pytest.approx(3.5, abs=0.01)
    m = pc.side_test(pc.moving_steps(v, {**ID, "mirrored": True}), segs)       # x -> -x: eastbound becomes westbound on the south side = left
    assert m["share_right_samples"] == pytest.approx(0.0) and m["lateral_gap_weighted_m"] == pytest.approx(-3.5, abs=0.01)


def test_short_or_standing_tracks_are_ignored():
    short = _vehicles([(1, 0, 1)]); short = short[short.ts_us < 4_000_000]          # 4 s < 5 s
    assert pc.moving_steps(short, ID).empty
    standing = _vehicles([(2, 0, 1)]).assign(pos_x=0.0)
    assert pc.moving_steps(standing, ID).empty


def _zoneset():
    nums = {2: (0, 0), 3: (0, 5), 4: (0, 10), 5: (80, 0), 6: (80, 5), 8: (0, -5), 10: (0, -10), 11: (0, -15)}
    polys = [box(x - 50 if z in (2, 3, 4, 8, 10, 11) else x - 5, y, x + 50 if z in (2, 3, 4, 8, 10, 11) else x + 5, y + 4) for z, (x, y) in sorted(nums.items())]
    props = [{"zone_no": z, "name": f"z{z}", "type": "lane"} for z in sorted(nums)]
    return ZoneSet(props, polys, pose={})


def test_zone_direction_expected_axes_and_share():
    zs = _zoneset()
    ax = pc.expected_axes(zs)
    assert ax[2] == pytest.approx([1, 0]) and ax[8] == pytest.approx([-1, 0])          # 2/3/4 towards the continuation, 8/10/11 opposite
    steps = pd.DataFrame({"uid": [1, 2, 3, 4], "x": [0.0, 0.0, 0.0, 0.0], "y": [2.0, 2.0, -3.0, -3.0],
                          "dx": [20.0, -20.0, -20.0, -20.0], "dy": [0.0] * 4})
    res = pc.zone_direction_test(steps, zs).set_index("lane")
    assert res.loc[2, "share_expected_dir_steps"] == pytest.approx(0.5)               # one with, one against
    assert res.loc[8, "share_expected_dir_steps"] == pytest.approx(1.0)
