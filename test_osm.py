"""Tests for traffic_anomaly.viz.osm: parsing and maths only, with a small canned Overpass answer (no network)."""

import pytest

from traffic_anomaly.viz import georef, osm

POSE = {"lat": 49.971878, "lon": 9.158965, "yaw_deg": 0.0, "offset_x_m": 0.0, "offset_y_m": 0.0, "source": "config file"}
D = 0.0001   # ~7 m of longitude / 11 m of latitude


def pt(dlat, dlon):
    return {"lat": POSE["lat"] + dlat, "lon": POSE["lon"] + dlon}


def test_building_height_rules():
    assert osm.parse_height_m({"height": "12.5"}) == (12.5, "height tag")
    assert osm.parse_height_m({"height": "9 m"}) == (9.0, "height tag")
    assert osm.parse_height_m({"building:levels": "4"}) == (12.0, "levels x 3 m")
    assert osm.parse_height_m({"height": "40 ft", "building:levels": "2"}) == (6.0, "levels x 3 m")   # unreadable height -> levels
    assert osm.parse_height_m({}) == (10.0, "default 10 m")


def test_road_width_rules():
    assert osm.road_width_m({"highway": "secondary", "width": "8"}) == (8.0, "width tag")
    assert osm.road_width_m({"highway": "secondary", "lanes": "2"}) == (6.5, "lanes x 3.25 m")
    assert osm.road_width_m({"highway": "residential"}) == (5.5, "class default")
    assert osm.road_width_m({"highway": "trunk_link"})[0] == 7.0


def test_way_classes():
    assert osm.classify_way({"highway": "footway", "footway": "crossing"}) == "crossing"
    assert osm.classify_way({"highway": "cycleway"}) == "cycleway"
    assert osm.classify_way({"highway": "steps"}) == "footway"
    assert osm.classify_way({"highway": "secondary"}) == "road"
    assert osm.classify_way({"highway": "construction"}) is None


def test_join_rings_closes_fragments():
    a, b, c, d = (0, 0), (0, 1), (1, 1), (1, 0)
    rings = osm.join_rings([[a, b, c], [d, c], [a, d]])     # fragments in mixed order and direction
    assert len(rings) == 1 and rings[0][0] == rings[0][-1] and len(rings[0]) == 5
    assert osm.join_rings([[a, b], [c, d]]) == []                                    # cannot be closed -> dropped


def test_build_osm_json_classifies_and_converts():
    ring = [pt(0, 0), pt(0, D), pt(D, D), pt(D, 0), pt(0, 0)]
    answer = {"elements": [
        {"type": "way", "id": 1, "tags": {"building": "yes", "building:levels": "3"}, "geometry": ring},
        {"type": "way", "id": 2, "tags": {"highway": "secondary", "name": "Wurzburger Strasse", "lanes": "2"}, "geometry": [pt(0, 0), pt(0, D)]},
        {"type": "way", "id": 3, "tags": {"highway": "footway"}, "geometry": [pt(0, 0), pt(D, 0)]},
        {"type": "way", "id": 4, "tags": {"highway": "cycleway"}, "geometry": [pt(0, 0), pt(D, D)]},
        {"type": "way", "id": 5, "tags": {"highway": "footway", "footway": "crossing"}, "geometry": [pt(0, 0), pt(0, D)]},
        {"type": "node", "id": 6, "lat": POSE["lat"], "lon": POSE["lon"], "tags": {"highway": "crossing"}},
        {"type": "relation", "id": 7, "tags": {"building": "yes", "height": "20"}, "members": [
            {"type": "way", "role": "outer", "geometry": ring[:3]}, {"type": "way", "role": "outer", "geometry": ring[2:]},
            {"type": "way", "role": "inner", "geometry": ring}]},
    ]}
    out = osm.build_osm_json(answer, POSE)
    assert out["meta"]["counts"] == {"buildings": 2, "roads": 1, "footways": 1, "cycleways": 1, "crossings": 2}
    b = out["buildings"][0]
    assert b["height_m"] == 9.0 and b["height_source"] == "levels x 3 m"
    # D degrees of longitude at 49.97 deg = 7.2 m east, D degrees of latitude = 11.1 m north
    assert b["ring"][1] == pytest.approx([7.16, 0.0], abs=0.05) and b["ring"][2][1] == pytest.approx(11.12, abs=0.05)
    assert out["buildings"][1]["height_m"] == 20.0                                   # relation: outer fragments joined, hole ignored
    assert out["roads"][0]["width_m"] == 6.5


def test_tile_maths_roundtrip_and_count():
    x, y = osm.tile_xy(POSE["lat"], POSE["lon"], 18)
    lat_n, lon_w = osm.tile_corner_latlon(x, y, 18)
    lat_s, lon_e = osm.tile_corner_latlon(x + 1, y + 1, 18)
    assert lat_s < POSE["lat"] < lat_n and lon_w < POSE["lon"] < lon_e              # the point is inside its tile
    xs, ys = osm.tiles_for_area(POSE, 250, 18)
    assert 4 <= len(xs) <= 8 and 4 <= len(ys) <= 8 and len(xs) * len(ys) < 60       # "only the few tiles needed"
