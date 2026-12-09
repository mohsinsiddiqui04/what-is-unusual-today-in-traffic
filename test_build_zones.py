"""Tests of the geometry rules and the zone-file writer of ``scripts/build_zones.py``."""
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from traffic_anomaly import config, zones
from traffic_anomaly.viz import georef

_spec = importlib.util.spec_from_file_location("build_zones", config.ROOT / "scripts" / "build_zones.py")
bz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bz)


def test_lane_zone_reaches_the_asked_length_from_the_stop_line():
    left, right = np.array([[0.0, 0.0], [0.0, 50.0]]), np.array([[3.0, 0.0], [3.0, 50.0]])
    polygon, centre = bz.lane_zone([left, right], 30.0)
    assert polygon.area == pytest.approx(90.0) and tuple(centre[0]) == (1.5, 0.0) and tuple(centre[-1]) == (1.5, 30.0)
    with pytest.raises(ValueError, match="traced line"):
        bz.lane_zone([left, right], 60.0)                              # never extended silently


def test_a_half_crossing_is_cut_in_the_middle_first_part_next_to_from():
    band, outer = np.array([[0.0, 0.0], [10.0, 0.0]]), np.array([[0.0, 4.0], [10.0, 4.0]])
    first, second = bz.split_half(band, outer)
    assert first.bounds == (0.0, 0.0, 5.0, 4.0) and second.bounds == (5.0, 0.0, 10.0, 4.0)


def lane(length=30.0):
    polygon, centre = bz.lane_zone([np.array([[0.0, 0.0], [0.0, 40.0]]), np.array([[3.0, 0.0], [3.0, 40.0]])], length)
    return {"name": "D", "type": "lane", "polygon": polygon, "centre": centre, "length_m": length}


def samples(per_metre: dict):
    """{metre from the stop line: number of different vehicle tracks seen there}."""
    rows = [{"track_uid": f"{m}-{i}", "kind": "vehicle", "e": 1.5, "n": m + 0.5} for m, n in per_metre.items() for i in range(n)]
    return pd.DataFrame(rows, columns=["track_uid", "kind", "e", "n"]).astype({"e": float, "n": float})


def test_visible_length_counts_only_slices_with_enough_tracks():
    o = samples({**{m: 20 for m in range(0, 10)}, 10: 4, **{m: 5 for m in range(20, 25)}})
    # 0-10 m fully seen, metre 10 below a quarter of the best slice, a gap, then 5 m at exactly a quarter
    assert bz.visible_length(lane(), o) == (15.0, 20)
    assert bz.visible_length(lane(), samples({})) == (0.0, 0)
    assert bz.visible_length(lane(), samples({m: 2 for m in range(30)}))[0] == 0.0      # fewer than 3 tracks is not "seen"


def test_the_writer_keeps_the_old_file_once_and_writes_loadable_zones(tmp_path):
    target, backup = tmp_path / "zones.geojson", tmp_path / "zones_v1_backup.geojson"
    target.write_text(json.dumps({"features": [{}] * 20}))
    zone = {**lane(), "zone_no": 1, "name": "D4.1", "approach": "south"}
    anchor = georef.load_pose()
    content = bz.to_geojson([zone], {"ouster_log": {"D4.1": 12.0}}, anchor)
    bz.write_zone_file(content, target, backup)
    old = backup.read_text()
    bz.write_zone_file(content, target, backup)
    assert backup.read_text() == old and len(json.loads(old)["features"]) == 20          # never overwritten
    zs = zones.load(target, anchor)
    assert zs.props[0]["visible_length_m"] == {"ouster_log": 12.0} and zs.polygons[0].area == pytest.approx(90.0, abs=0.05)
    backup.unlink()
    with pytest.raises(ValueError, match="nothing written"):
        bz.write_zone_file(content, target, backup)                     # the target is no longer the old file
