"""Tests for traffic_anomaly.zones with a small synthetic zone file (GPS polygons around the anchor of the pose)."""
import json

import numpy as np
import pytest

from traffic_anomaly import zones
from traffic_anomaly.viz import georef

POSE = {"lat": 50.0, "lon": 9.0, "yaw_deg": 0.0, "offset_x_m": 0.0, "offset_y_m": 0.0, "source": "test"}


def _ring(x0, y0, x1, y1):
    """Rectangle given in local metres, as a GeoJSON ring of (lon, lat)."""
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return [[georef.local_to_latlon(e, n, POSE)[1], georef.local_to_latlon(e, n, POSE)[0]] for e, n in pts]


def _feat(no, name, type_, rect, **over):
    p = {"zone_no": no, "name": name, "full_name": name + " full", "type": type_, "purpose": "x"}
    p.update(over)
    return {"type": "Feature", "properties": p, "geometry": {"type": "Polygon", "coordinates": [_ring(*rect)]}}


def _write(tmp_path, feats):
    f = tmp_path / "z.geojson"
    f.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return f


def _base():
    return [_feat(2, "L", "lane", (0, 0, 10, 10)), _feat(19, "CW", "crosswalk", (8, 0, 14, 10)),
            _feat(5, "T5", "turn", (20, 0, 30, 10)), _feat(9, "T9", "turn", (25, 0, 35, 10)),
            _feat(1, "CW1", "crosswalk", (50, 0, 60, 10)), _feat(18, "BX", "bike", (55, 0, 65, 10))]


def test_membership_point_inside_outside_boundary_and_nan(tmp_path):
    zs = zones.load(_write(tmp_path, _base()), POSE)
    assert zs.zone_nos == [1, 2, 5, 9, 18, 19]                      # sorted by zone_no
    m = zs.membership([5, 9, 40, 0.0, np.nan], [5, 5, 5, 5, 5])
    cols = {n: i for i, n in enumerate(zs.zone_nos)}
    assert m[0, cols[2]] and not m[0, cols[19]]                      # inside lane only
    assert m[1, cols[2]] and m[1, cols[19]]                          # overlap: in both
    assert not m[2].any()                                            # outside everything
    assert m[3, cols[2]]                                             # boundary counts as inside
    assert not m[4].any()                                            # NaN is in no zone


def test_overlaps_intended_and_unexpected(tmp_path):
    feats = _base() + [_feat(3, "L3", "lane", (5, 0, 12, 10))]       # lane x lane overlap = unexpected
    rows = zones.load(_write(tmp_path, feats), POSE).overlaps()
    got = {(r["zone_a"], r["zone_b"]): r["intended"] for r in rows}
    assert got[(2, 19)] is True
    assert got[(5, 9)] is False                                      # turn x turn is NOT intended
    assert got[(1, 18)] is False                                     # crosswalk x bike is NOT intended
    assert got[(2, 3)] is False                                      # lane x lane is NOT intended
    assert "UNEXPECTED" in zones.load(_write(tmp_path, feats), POSE).overlap_report()


def test_touching_zones_are_not_overlaps(tmp_path):
    feats = [_feat(2, "A", "lane", (0, 0, 10, 10)), _feat(3, "B", "lane", (10, 0, 20, 10))]
    assert zones.load(_write(tmp_path, feats), POSE).overlaps() == []


@pytest.mark.parametrize("change,msg", [
    (lambda f: f[1].update(properties={**f[1]["properties"], "zone_no": 2}), "not unique"),
    (lambda f: f[1].update(properties={**f[1]["properties"], "name": "L"}), "not unique"),
    (lambda f: f[0]["properties"].pop("purpose"), "lacks properties"),
    (lambda f: f[0]["properties"].update(type="road"), "type"),
    (lambda f: f[0]["geometry"].update(type="LineString"), "Polygon"),
])
def test_file_checks(tmp_path, change, msg):
    feats = _base()
    change(feats)
    with pytest.raises(zones.ZoneFileError, match=msg):
        zones.load(_write(tmp_path, feats), POSE)


def test_self_intersecting_polygon_is_rejected(tmp_path):
    f = _feat(2, "L", "lane", (0, 0, 10, 10))
    r = f["geometry"]["coordinates"][0]
    f["geometry"]["coordinates"][0] = [r[0], r[2], r[1], r[3], r[0]]  # bow tie
    with pytest.raises(zones.ZoneFileError, match="invalid polygon"):
        zones.load(_write(tmp_path, [f]), POSE)


def test_real_file_holds_the_23_city_plan_zones():
    zs = zones.load()
    assert zs.zone_nos == list(range(1, 24)) and zs.overlaps() == []
    assert [p["name"] for p in zs.props] == ["D4.1", "D3.2", "D3.1", "D2.1", "D1.2", "D1.1", "D10.1", "D10.2", "D11.1", "D5.2", "D5.1",
                                             "F8", "F7", "F6", "F5", "F4", "F3", "F2", "F1", "F15", "F14", "F13", "F12"]
    assert zs.by_type("lane") == list(zones.LANE_ZONES) and zs.by_type("crosswalk") == list(zones.CROSSWALK_ZONES)
    for p in zs.props:
        assert set(p["visible_length_m"]) == {"ouster_log", "json_5min_aggregation"}
        assert all(0 <= v <= p["length_m"] for v in p["visible_length_m"].values())
        if p["type"] == "lane":
            assert p["length_m"] == 30.0


def test_old_zone_file_is_kept_for_the_older_tools():
    zs = zones.load(zones.V1_ZONES_FILE)
    assert len(zs.polygons) == 20 and set(zones.V1_LANE_ZONES + zones.V1_CROSSWALK_ZONES + zones.V1_BIKE_ZONES) <= set(zs.zone_nos)
