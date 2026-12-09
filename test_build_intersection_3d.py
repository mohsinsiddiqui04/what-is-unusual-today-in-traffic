"""Tests of the 3D page generator ``scripts/build_intersection_3d.py`` (made-up road users and a minimal scene)."""
import base64
import importlib.util
import re

import numpy as np
import pandas as pd
import pytest

from traffic_anomaly import config
from traffic_anomaly.viz import georef

_spec = importlib.util.spec_from_file_location("build_intersection_3d", config.ROOT / "scripts" / "build_intersection_3d.py")
b3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b3)


def test_the_hour_is_given_in_local_time_with_daylight_saving():
    iso = lambda us: pd.Timestamp(us, unit="us", tz="UTC").strftime("%d %H:%M")
    assert [iso(t) for t in b3.window_us("2026-10-22 07:30")] == ["22 05:30", "22 06:30"]     # summer time, UTC+2
    assert [iso(t) for t in b3.window_us("2026-10-29 07:30")] == ["29 06:30", "29 07:30"]     # winter time, UTC+1


def test_thinning_keeps_one_frame_per_step_with_all_its_rows():
    o = pd.DataFrame({"ts_us": np.repeat(np.arange(0, 1_000_000, 100_000), 2), "k": 0})
    assert sorted(b3.thin(o).ts_us.unique()) == [0, 200_000, 400_000, 600_000, 800_000] and len(b3.thin(o)) == 10


@pytest.mark.parametrize("mirrored", [False, True])
def test_map_heading_points_where_the_pose_turns_the_motion(mirrored):
    pose = {"yaw_deg": 88.41, "offset_x_m": 3.0, "offset_y_m": -2.0, "mirrored": mirrored}
    for h in (0.0, 35.0, 200.0, -90.0):
        a = np.array(georef.world_to_local(0.0, 0.0, pose))
        e = np.array(georef.world_to_local(np.cos(np.radians(h)), np.sin(np.radians(h)), pose)) - a
        got = np.radians(b3.map_heading(np.array([h]), pose))[0]
        np.testing.assert_allclose([np.cos(got), np.sin(got)], e, atol=1e-9)


def users():
    """Two frames: a car and a pedestrian, then the car alone; sizes missing for the pedestrian."""
    return pd.DataFrame({"ts_us": [1_000_000, 1_000_000, 1_200_000], "track_uid": ["1_7", "1_9", "1_7"],
                         "classification": ["VEHICLE", "PERSON", "VEHICLE"], "e": [10.12, -4.5, 11.0], "n": [-3.0, 8.25, -3.0],
                         "hd": [90.0, 180.0, 90.0], "speed_kmh": [36.0, 5.0, 36.5], "length_m": [4.4, np.nan, 4.4],
                         "width_m": [1.8, np.nan, 1.8], "height_m": [1.5, np.nan, 1.5]})


def column(packed, name, dtype):
    return np.frombuffer(base64.b64decode(packed[name]), dtype=dtype)


def test_packed_columns_give_the_values_back():
    p = b3.pack(users(), 1_000_000)
    assert (p["n_frames"], p["n_rows"], p["ids"]) == (2, 3, ["1_7", "1_9"])
    assert column(p, "frame_ms", np.uint32).tolist() == [0, 200] and column(p, "frame_start", np.uint32).tolist() == [0, 2, 3]
    assert column(p, "track", np.uint16).tolist() == [0, 1, 0] and column(p, "x", np.int16).tolist() == [1012, -450, 1100]
    assert column(p, "heading", np.int16).tolist() == [900, 1800, 900] and column(p, "speed", np.uint16).tolist() == [360, 50, 365]
    assert column(p, "length", np.uint8).tolist() == [44, 6, 44] and column(p, "height", np.uint8).tolist() == [15, 17, 15]   # default size
    assert column(p, "cls", np.uint8).tolist() == [0, 2, 0]
    with pytest.raises(ValueError, match="327 m"):
        b3.pack(users().assign(e=400.0), 1_000_000)


class Road:
    """The road is the band |n| < 5, with a crossing at 0 < e < 4."""

    def look(self, xy):
        road = np.abs(xy[:, 1]) < 5
        return road, np.zeros(len(xy), bool), road & (xy[:, 0] > 0) & (xy[:, 0] < 4), np.zeros(len(xy))


def test_shares_count_off_road_vehicles_and_pedestrians_outside_crossings():
    rows = [("v", "VEHICLE", 2, 0, 30), ("v", "VEHICLE", 2, 9, 30), ("v", "VEHICLE", 2, 0, 0), ("p", "PERSON", 2, 0, 5),
            ("p", "PERSON", 10, 0, 5), ("p", "PERSON", 10, 9, 5), ("p", "PERSON", 2, 9, 5), ("far", "VEHICLE", 300, 0, 30)]
    o = pd.DataFrame(rows, columns=["track_uid", "track_class", "e", "n", "speed_kmh"]).assign(is_short=False, world_frame="new", pos_x=0.0, pos_y=0.0)
    extra = o.iloc[[1]].assign(world_frame="transition")                     # left out
    s = b3.shares(pd.concat([o, extra, o.iloc[[1]].assign(is_short=True)]), Road(), lambda xy: 80.0, np.array([0.0, 0.0]), radius=45)
    assert (s["vehicle_samples"], s["moving_vehicle_samples"], s["pedestrian_samples"]) == (3, 2, 4)
    assert s["vehicles_off_road_pct"] == pytest.approx(100 / 3) and s["moving_vehicles_off_road_pct"] == 50
    assert s["pedestrians_on_road_outside_crossings_pct"] == 25 and s["moving_vehicles_off_osm_road_pct"] == pytest.approx(20)
    assert b3.shares(o, Road(), None, np.array([0.0, 0.0]), radius=None)["vehicle_samples"] == 4


def minimal_page(tmp_path):
    """A page with a tiny scene: two zones, two road users, no point cloud."""
    square = lambda x: [[x, 0], [x + 3, 0], [x + 3, 3], [x, 3], [x, 0]]
    zones = {"types": {"lane": "D", "crosswalk": "F"}, "zones": [
        {"zone_no": 1, "name": "D4.1", "full_name": "d", "type": "lane", "color": "#2171b5", "polygon": [[8, -4], [11, -4], [11, -1], [8, -1], [8, -4]], "length_m": 30, "visible_length_m": {"ouster_log": 12}},
        {"zone_no": 12, "name": "F8", "full_name": "f", "type": "crosswalk", "color": "#de2d26", "polygon": square(-6), "length_m": 4}]}
    start = b3.window_us("2026-10-29 07:30")[0]
    o = users().assign(ts_us=lambda d: d.ts_us + start)
    hour = {"label": "test", "source": "ouster_log", "start_utc_ms": start // 1000, "transition_ms": [1100, 1300], "provisional_pose": True, **b3.pack(o, start)}
    empty = base64.b64encode(np.zeros(3, np.int16).tobytes()).decode()
    pixel = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    data = {"datasets": {"ouster": hour}, "order": ["ouster"], "classes": b3.CLASSES, "centre": [0, 0], "zones": zones,
            "plan": {"road": [{"outer": square(0), "holes": []}], "islands": [{"outer": square(20), "holes": []}], "cycle": [{"outer": square(30), "holes": []}],
                     "markings": [square(1)], "crossing_edges": [[[0, 0], [5, 0]]], "curbs": [[[0, 0], [5, 5]]]},
            "cloud": {"poles": [{"e": 1, "n": 1, "h": 4, "w": 0.3}], "walls": [{"line": [[0, 0], [2, 2]], "h": 6}], "curb_points": empty, "raw_points": empty},
            "aerial": {"half_m": 110, "jpg": pixel, "credit": "CC BY 4.0 test"}, "buildings": [{"ring": square(40), "h": 6}], "local_tz": "Europe/Berlin"}
    return b3.build_page(data, tmp_path / "page.html")


def test_the_page_loads_nothing_from_outside(tmp_path):
    html = minimal_page(tmp_path).read_text()
    assert "{{" not in html.split("<style>")[0] and "THREE_JS" not in html and "SPDX-License-Identifier: MIT" in html
    assert not re.search(r"""<(script|link|img)[^>]+(src|href)\s*=\s*["']https?:""", html) and "importmap" not in html


@pytest.mark.integration
def test_the_page_in_a_browser_without_network(tmp_path):
    pw_api = pytest.importorskip("playwright.sync_api")
    from traffic_anomaly.viz import check
    page_file = minimal_page(tmp_path)
    with pw_api.sync_playwright() as pw:
        try:
            browser = check.launch(pw)
        except Exception as e:
            pytest.skip(f"no headless browser: {e}")
        page, errors, requests = browser.new_page(viewport={"width": 1200, "height": 800}), [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: requests.append(r.url) if r.url.startswith("http") else None)
        page.goto(page_file.as_uri())
        page.wait_for_function("window.__page !== undefined", timeout=30000)
        state = lambda: page.evaluate("window.__page.state()")
        s = state()
        assert (s["zones"], s["users"], s["frames"]) == (2, 2, 2) and "07:30:01 local (UTC+1)" in s["time"] and not s["warning"]
        assert s["layers"]["zones"] and not s["layers"]["aerial"] and not s["layers"]["osm"]
        assert page.evaluate("window.__page.setView('follow')") is False                  # nobody selected yet
        page.evaluate("window.__page.setView('top')")
        x, y = page.evaluate("window.__page.screenOf(0)")
        page.mouse.move(x, y)
        assert "track 1_7" in page.inner_text("#tip") and "36.0 km/h" in page.inner_text("#tip") and "zones: 1 D4.1" in page.inner_text("#tip")
        page.mouse.down(); page.mouse.up()
        assert page.evaluate("window.__page.setView('follow')") is True and state()["view"] == "follow"
        page.evaluate("window.__page.setFrame(1)")
        assert state()["users"] == 1 and state()["warning"]                              # 1200 ms lies in the made-up transition window
        page.check("#lyAerial")
        assert state()["layers"]["aerial"] and "CC BY 4.0 test" in page.inner_text("#credits")
        assert "seen 12 of 30 m" in page.inner_text("#zoneKey")
        browser.close()
    assert errors == [] and requests == []
