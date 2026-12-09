"""Tests for scripts/build_player.py (the verification player page): the generator with a synthetic OSM cache, and a headless-browser
smoke test of the map view (skipped when no browser is available)."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_player  # noqa: E402


def make_viz(tmp_path):
    """What the OSM step would have cached (tiny): vectors, tile picture and its extent."""
    (tmp_path / "osm_k305.json").write_text(json.dumps({
        "buildings": [{"id": "w1", "ring": [[0, 0], [10, 0], [10, 10], [0, 0]], "height_m": 6}],
        "roads": [{"id": "w2", "highway": "residential", "width_m": 5.5, "pts": [[-20, 0], [20, 0]]}],
        "footways": [], "cycleways": [], "crossings": [{"id": "n1", "pts": [[3, 3]]}],
        "meta": {"attribution": "© OpenStreetMap contributors (ODbL)"}}))
    (tmp_path / "osm_tiles_k305.png").write_bytes(b"\x89PNG-not-really")
    (tmp_path / "osm_tiles_k305.json").write_text(json.dumps({"east_min": -50, "east_max": 50, "north_min": -50, "north_max": 50}))
    return tmp_path


def embedded(html: str) -> dict:
    """The JSON that the page carries (the generator escapes '</', which JSON.parse in the browser reads back as '</')."""
    m = re.search(r'<script type="application/json" id="data-player">(.*?)</script>', html, re.S)
    return json.loads(m.group(1).replace("<\\/", "</"))


def zone_19_centre():
    """The middle of zone 19 (crossing segment F1) in map metres, read from the zone file."""
    from traffic_anomaly import zones
    zs = zones.load()
    c = zs.polygons[zs.index(19)].centroid
    return round(c.x, 2), round(c.y, 2)


def test_page_embeds_map_zones_and_poses(tmp_path):
    out = build_player.build_player(tmp_path / "p.html", viz_dir=make_viz(tmp_path))
    html = out.read_text(encoding="utf-8")
    assert "{{" not in html and "<title>K305 verification player</title>" in html
    assert html.count("</script>") == 2                              # only the two closing tags of the template (data, code): nothing escaped from the data
    d = embedded(html)
    zs = d["zones"]["zones"]
    assert [z["zone_no"] for z in zs] == list(range(1, 24))          # the 23 city-plan zones, same loader as the features
    assert {z["type"] for z in zs} == {"lane", "crosswalk"} and all(z["color"].startswith("#") for z in zs)
    assert set(d["poses"]) >= {"ouster_log", "json_5min_aggregation"}  # one pose per source, from config/sensor_pose_<source>.json
    assert d["poses"]["ouster_log"]["yaw_deg"] == 88.41 and not any(k.endswith("_backup") for k in d["poses"])
    assert d["tiles"]["png"].startswith("data:image/png;base64,") and d["osm"]["roads"][0]["width_m"] == 5.5
    assert "attribution" not in d["osm"] and "OpenStreetMap" in d["osm_attribution"]


def test_object_list_and_video_are_not_embedded(tmp_path):
    """The page must stay small and offline: no object list, no video data in it."""
    out = build_player.build_player(tmp_path / "p.html", viz_dir=make_viz(tmp_path))
    assert out.stat().st_size < 3_000_000


def test_missing_cache_is_a_clear_error(tmp_path, capsys):
    assert build_player.main(["--out", str(tmp_path / "x.html"), "--viz-dir", str(tmp_path)]) == 1
    assert "osm build" in capsys.readouterr().err


def test_template_has_each_marker_once_and_the_layout():
    text = build_player.TEMPLATE.read_text(encoding="utf-8")
    for marker in ("{{TITLE}}", "{{PLAYER_DATA}}"):
        assert text.count(marker) == 1
    for element in ("btnJson", "btnVideo", "lyMap", "lyZones", "lyKey", "lyTrails", "lyLabels", "iFile", "pYaw", "btnSavePose", "mapCanvas", "videoPane", "btnPlay", "slider", "time"):
        assert f'id="{element}"' in text                             # sidebar, view area and playback bar are all in the layout
    assert "OpenStreetMap contributors" in text


@pytest.mark.integration
def test_map_view_in_a_browser(tmp_path):
    """Load the page headless: no console errors, 23 zones, hover finds zone 19, wheel zoom and drag pan work, reset restores the view."""
    pw_api = pytest.importorskip("playwright.sync_api")
    from traffic_anomaly import config
    from traffic_anomaly.viz import check
    if not (config.VIZ_DIR / "osm_k305.json").exists():
        pytest.skip("cached OSM data not built")
    page_file = build_player.build_player(tmp_path / "player.html")
    errors = []
    with pw_api.sync_playwright() as pw:
        try:
            browser = check.launch(pw)
        except Exception as e:                                       # no browser installed
            pytest.skip(f"no headless browser: {e}")
        pg = browser.new_page(viewport={"width": 1440, "height": 900})
        pg.on("console", lambda m: errors.append(m.text) if m.type in ("error", "warning") else None)
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(page_file.as_uri())
        pg.wait_for_function("window.__player !== undefined", timeout=30000)
        pg.wait_for_function("window.__player.state().tileReady", timeout=30000)
        s0 = pg.evaluate("window.__player.state()")
        assert s0["zones"] == 23 and s0["osm"]["buildings"] > 0 and set(s0["poses"]) >= {"ouster_log", "json_5min_aggregation"}
        # hover: the centre of zone 19 on the screen finds zone 19 (hit test = the point-in-polygon rule of the page)
        left, top = pg.evaluate("(() => { const r = document.getElementById('mapCanvas').getBoundingClientRect(); return [r.left, r.top]; })()")
        sx, sy = pg.evaluate("([e, n]) => window.__player.toScreen(e, n)", list(zone_19_centre()))
        pg.uncheck("#lyKey")                                         # the key panel lies over this part of the map
        pg.mouse.move(left + sx, top + sy)
        assert pg.evaluate("window.__player.state().hoverZone") == 19
        assert "19 · F1" in pg.inner_text("#tip") and "seen over" in pg.inner_text("#tip")     # with the visible lengths
        pg.check("#lyKey")
        # zoom with the wheel (on a free spot of the map), pan with a drag, reset
        pg.mouse.move(left + 250, top + 350); pg.mouse.wheel(0, -600)
        s1 = pg.evaluate("window.__player.state().view")
        assert s1["scale"] > s0["view"]["scale"] * 1.5
        pg.mouse.down(); pg.mouse.move(left + 320, top + 380, steps=4); pg.mouse.up()
        s2 = pg.evaluate("window.__player.state().view")
        assert abs(s2["cx"] - s1["cx"]) > 0.5                        # dragging right moves the view centre to the left (map follows the mouse)
        pg.click("#btnReset")
        s3 = pg.evaluate("window.__player.state().view")
        assert abs(s3["scale"] - s0["view"]["scale"]) < 1e-9 and abs(s3["cx"] - s0["view"]["cx"]) < 1e-9
        pg.uncheck("#lyKey")
        assert not pg.is_visible("#zonekey")
        browser.close()
    assert errors == []


# =====================================================================================================================
# Step 2: object lists (synthetic files in both formats), streaming scanner, playback, off-road flag, pose
# =====================================================================================================================
import gzip
import math

T_MS = 1_793_257_500_000                      # 2026-10-29 07:05:00 UTC in ms, the start of the synthetic files


def ouster_file(path, objs_per_frame, n_frames=30, gz=False, t0_ms=None):
    """Ouster JSON lines: one object line + one occupation line per frame (the occupation lines must be skipped by the player).
    objs_per_frame: list of dicts (id, classification, x, y, heading deg, speed m/s, length, width)."""
    lines = []
    for k in range(n_frames):
        ts = ((t0_ms or T_MS) + k * 100) * 1000
        objs = [{"id": o["id"], "classification": o["classification"], "classification_confidence": 0.9, "position": {"x": o["x"] + k * o.get("speed", 0) * 0.1, "y": o["y"], "z": 0.5},
                 "velocity": {"x": o.get("speed", 0), "y": 0.0, "z": 0.0}, "heading": o.get("heading", 0.0), "dimensions": {"length": o.get("length", 4.5), "width": o.get("width", 1.8), "height": 1.5}} for o in objs_per_frame]
        lines.append(json.dumps({"timestamp": ts, "frame_count": k, "objects": objs}, separators=(",", ":")))
        lines.append(json.dumps({"timestamp": ts, "frame_count": k, "occupations": [{"name": "PET", "objects": objs}]}, separators=(",", ":")))
    data = ("\n".join(lines) + "\n").encode()
    Path(path).write_bytes(gzip.compress(data) if gz else data)
    return path


def agg_file(path, objs_per_frame, n_frames=30, gz=False, t0_ms=None):
    """21-Oct object list: ONE minified JSON document (no newline), frames with seconds + nanosec; class names Car / Pedestrian / ..."""
    frames = []
    for k in range(n_frames):
        ms = (t0_ms or T_MS) + k * 100
        frames.append({"frame_timestamp": {"seconds": ms // 1000, "nanosec": (ms % 1000) * 1_000_000}, "timestamp_local": "x",
                       "objects": [{"track_id": o["id"], "class_name": o["classification"], "score": 1.0,
                                    "bounding_box": {"position": {"x": o["x"] + k * o.get("speed", 0) * 0.1, "y": o["y"], "z": 0.0}, "yaw": math.radians(o.get("heading", 0.0)),
                                                     "scale": {"x": o.get("length", 4.5), "y": o.get("width", 1.8), "z": 1.5}}, "velocity": {"x": o.get("speed", 0), "y": 0.0}} for o in objs_per_frame]})
    data = json.dumps({"intersection_id": "k305", "topic": "object_list", "aggregation_minutes": 5, "frames": frames}, separators=(",", ":")).encode()
    Path(path).write_bytes(gzip.compress(data) if gz else data)
    return path


@pytest.fixture(scope="module")
def player_page(tmp_path_factory):
    """One browser page of the built player for the module (skips when there is no browser or no cached OSM data)."""
    pw_api = pytest.importorskip("playwright.sync_api")
    from traffic_anomaly import config
    from traffic_anomaly.viz import check
    if not (config.VIZ_DIR / "osm_k305.json").exists():
        pytest.skip("cached OSM data not built")
    d = tmp_path_factory.mktemp("player")
    # the synthetic files of these tests are stamped before the Ouster frame switch: the shared page is built with the fix
    # off, so that "sensor metres" stay as written. The fix itself has its own tests below.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "OUSTER_FRAME_FIX", False)
        page_file = build_player.build_player(d / "player.html")
    with pw_api.sync_playwright() as pw:
        try:
            browser = check.launch(pw)
        except Exception as e:
            pytest.skip(f"no headless browser: {e}")
        yield browser, page_file
        browser.close()


def open_page(player_page):
    browser, page_file = player_page
    pg = browser.new_page(viewport={"width": 1440, "height": 900}); pg.errors = []
    pg.on("console", lambda m: pg.errors.append(m.text) if m.type in ("error", "warning") else None)
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    pg.goto(page_file.as_uri()); pg.wait_for_function("window.__player !== undefined")
    return pg


def load(pg, path):
    pg.set_input_files("#fileJson", str(path))
    pg.wait_for_function("window.__player.loadState.done || window.__player.loadState.error", timeout=60000)
    return pg.evaluate("window.__player.loadState.error")


CARS = [{"id": 1, "classification": "VEHICLE", "x": 10.1, "y": 6.7, "speed": 0.0}, {"id": 2, "classification": "PERSON", "x": 11.0, "y": 7.0, "length": 0.7, "width": 0.6}]


@pytest.mark.integration
@pytest.mark.parametrize("chunk", [1, 7, 100, 100000])
def test_streaming_scanner_finds_every_frame_whatever_the_chunking(player_page, chunk):
    """Braces, brackets, quotes and escapes inside strings must not confuse the scanner; frames may be cut at any character."""
    pg = open_page(player_page)
    frames = [{"id": k, "note": 'a } ] { [ " \\ b', "objects": [{"x": k, "s": "}{"}]} for k in range(12)]
    text = json.dumps({"aggregation_minutes": 5, "extra": {"frames_not": [1]}, "frames": frames})
    got = pg.evaluate("""([text, n]) => { const out = []; const sc = window.__player.makeFrameScanner(f => out.push(f));
        for (let i = 0; i < text.length; i += n) sc.push(text.slice(i, i + n)); sc.end(); return out; }""", [text, chunk])
    assert got == frames
    pg.close()


@pytest.mark.integration
@pytest.mark.parametrize("make,gz,fmt", [(ouster_file, False, "ouster_log"), (ouster_file, True, "ouster_log"), (agg_file, False, "json_5min_aggregation"), (agg_file, True, "json_5min_aggregation")])
def test_both_formats_load_plain_and_gzipped(player_page, tmp_path, make, gz, fmt):
    pg = open_page(player_page)
    cls = "Car" if fmt == "json_5min_aggregation" else "VEHICLE"
    per = "Pedestrian" if fmt == "json_5min_aggregation" else "PERSON"
    objs = [{**CARS[0], "classification": cls}, {**CARS[1], "classification": per}]
    assert load(pg, make(tmp_path / ("a.json.gz" if gz else "a.json"), objs)) is None        # gzip is detected from the content, not the name
    st = pg.evaluate("window.__player.stats()")
    assert (st["fmt"], st["frames"], st["objects"]) == (fmt, 30, 60) and abs(st["t1"] - st["t0"] - 2900) < 0.01
    assert "Ouster" in pg.inner_text("#iFormat") or "5-minute" in pg.inner_text("#iFormat")
    assert pg.inner_text("#iNow").startswith("V 1") and "P 1" in pg.inner_text("#iNow")        # class mapping: Car -> vehicle, Pedestrian -> person
    assert pg.errors == []
    pg.close()


@pytest.mark.integration
def test_map_coordinates_equal_the_python_pose_code(player_page, tmp_path):
    """Sensor metres -> map metres in the page = georef.world_to_local, also for a mirrored pose (to within 0.01 m)."""
    from traffic_anomaly.viz import georef
    pg = open_page(player_page)
    objs = [{"id": i, "classification": "VEHICLE", "x": x, "y": y} for i, (x, y) in enumerate([(5.5, -3.25), (-40.0, 22.5), (70.1, 0.3), (0.0, 0.0), (-12.34, -56.78)], 1)]
    assert load(pg, ouster_file(tmp_path / "p.json", objs, n_frames=3)) is None
    for pose in ({"lat": 0, "lon": 0, "yaw_deg": 6.0, "offset_x_m": 7.2, "offset_y_m": -6.4, "mirrored": False},
                 {"lat": 0, "lon": 0, "yaw_deg": 185.0, "offset_x_m": -5.0, "offset_y_m": -12.8, "mirrored": True},
                 {"lat": 0, "lon": 0, "yaw_deg": -33.3, "offset_x_m": 1.5, "offset_y_m": 2.5, "mirrored": False}):
        pg.evaluate("p => window.__player.setPoseValues(p.yaw_deg, p.offset_x_m, p.offset_y_m, p.mirrored)", pose)
        for o in objs:
            s = pg.evaluate("([t, id]) => window.__player.sample(t, id)", [T_MS, o["id"]])
            e, n = georef.world_to_local(o["x"], o["y"], pose)
            assert abs(s["e"] - e) < 0.01 and abs(s["n"] - n) < 0.01, (pose, o, s, (e, n))
    pg.close()


@pytest.mark.integration
def test_errors_unknown_format_and_mixed_formats(player_page, tmp_path):
    pg = open_page(player_page)
    (tmp_path / "bad.json").write_text(json.dumps({"alpha": 1, "beta": [1, 2], "gamma": {"x": 1}}))
    err = load(pg, tmp_path / "bad.json")
    assert err and "Unknown object-list format" in err and "alpha, beta, gamma" in err        # lists the first keys found
    assert "Unknown object-list format" in pg.inner_text("#hint")                               # shown to the user
    a, o = agg_file(tmp_path / "a.json", CARS), ouster_file(tmp_path / "o.json", CARS)
    pg.set_input_files("#fileJson", [str(a), str(o)])
    pg.wait_for_function("window.__player.loadState.error", timeout=30000)
    assert "load one format at a time" in pg.evaluate("window.__player.loadState.error")
    pg.close()


@pytest.mark.integration
def test_playback_filters_hover_and_off_road(player_page, tmp_path):
    pg = open_page(player_page)
    x, y = zone_19_centre()
    objs = [{"id": 1, "classification": "VEHICLE", "x": x, "y": y},                            # in zone 19 (identity pose below): on a road
            {"id": 2, "classification": "VEHICLE", "x": -150.0, "y": -150.0},                  # far from every road and zone: off-road
            {"id": 3, "classification": "PERSON", "x": x + 0.9, "y": y + 0.3, "length": 0.7, "width": 0.6}]
    assert load(pg, ouster_file(tmp_path / "s.json", objs, n_frames=40)) is None
    pg.evaluate("window.__player.setPoseValues(0, 0, 0, false)")                                 # identity: sensor metres = map metres
    pg.evaluate("window.__player.setTime(window.__player.clock.t0 + 1000)")
    pg.wait_for_timeout(300)                                                                     # the whole-file statistics wait for a pause
    st = pg.evaluate("window.__player.stats()")
    assert (st["vehicles"], st["off"]) == (80, 40)                                               # vehicle 2 is off-road in all 40 frames, vehicle 1 never
    assert pg.inner_text("#iOffNow").startswith("1 of 2") and "50.0 %" in pg.inner_text("#iOff")
    # hover on vehicle 1: tooltip with id, class, confidence, speed and the zone it is in
    pg.set_viewport_size({"width": 1440, "height": 900})
    pg.evaluate("([e, n]) => window.__player.setView(e, n, 30)", [x, y])
    left, top = pg.evaluate("(() => { const r = document.getElementById('mapCanvas').getBoundingClientRect(); return [r.left, r.top]; })()")
    sx, sy = pg.evaluate("window.__player.objectScreen(1)")
    pg.mouse.move(left + sx, top + sy); tip = pg.inner_text("#tip")
    assert "id 1" in tip and "Vehicle" in tip and "confidence: 0.90" in tip and "19 F1" in tip and "OFF-ROAD" not in tip
    # class filter: hiding vehicles removes them from the hover
    pg.uncheck('.cf[data-cls="0"]'); pg.mouse.move(left + sx + 1, top + sy + 1)
    assert "id 1" not in (pg.inner_text("#tip") if pg.is_visible("#tip") else "")
    pg.check('.cf[data-cls="0"]')
    # road margin: a margin of 6 m does not rescue a vehicle 200 m away
    pg.evaluate("window.__player.setMargin(6)"); pg.wait_for_timeout(300)
    assert pg.evaluate("window.__player.stats()")["off"] == 40
    # playback: Play advances the shared clock, Stop goes back to the start
    t_before = pg.evaluate("window.__player.clock.t"); pg.click("#btnPlay"); pg.wait_for_timeout(600)
    assert pg.evaluate("window.__player.clock.t") > t_before + 200 and "Pause" in pg.inner_text("#btnPlay")
    pg.click("#btnStop"); assert pg.evaluate("window.__player.clock.t") == pg.evaluate("window.__player.clock.t0")
    assert "UTC" in pg.inner_text("#time") and "local" in pg.inner_text("#time")
    assert pg.errors == []
    pg.close()


@pytest.mark.integration
def test_save_pose_downloads_a_sensor_pose_json(player_page, tmp_path):
    from traffic_anomaly.viz import georef
    pg = open_page(player_page)
    assert load(pg, ouster_file(tmp_path / "s.json", CARS, n_frames=3)) is None
    pg.evaluate("(() => { const e = document.getElementById('pYaw'); e.value = 12.34; e.oninput({ target: e }); })()")      # move the yaw slider
    with pg.expect_download() as dl:
        pg.click("#btnSavePose")
    out = tmp_path / "saved.json"; dl.value.save_as(out)
    pose = json.loads(out.read_text())
    assert dl.value.suggested_filename == "sensor_pose_ouster_log.json" and pose["yaw_deg"] == 12.3 and pose["provisional"] is True   # changed by eye: provisional
    assert set(pose) == set(georef.ALL_POSE_KEYS) | {"world_frame"} and pose["world_frame"] == "new"       # the frame of the pose is kept
    assert georef.load_pose(out)["yaw_deg"] == 12.3                                                        # loads with the Python pose code
    pg.close()


@pytest.mark.integration
def test_old_frame_rows_are_converted_like_in_python_and_the_transition_is_named(player_page, tmp_path, monkeypatch):
    """With the frame fix on, the page moves old-frame Ouster rows exactly like ``frame_fix.Converter``; rows of the new
    frame and of the transition window stay as logged, and the transition is named in the info panel."""
    from traffic_anomaly import config, frame_fix
    browser, _ = player_page
    monkeypatch.setattr(config, "OUSTER_FRAME_FIX", True)
    pg = open_page((browser, build_player.build_player(tmp_path / "fix.html")))
    car = {"id": 1, "classification": "VEHICLE", "x": 12.0, "y": -7.5, "heading": 200.0}
    for t0, kind in ((1_793_257_500_000, "old"), (1_793_258_039_000, "transition"), (1_793_258_400_000, "new")):   # 07:05, 07:13:59, 07:20 UTC
        assert frame_fix.logged_frame(t0 * 1000) == kind
        assert load(pg, ouster_file(tmp_path / f"{kind}.json", [car], n_frames=3, t0_ms=t0)) is None
        got = pg.evaluate("([t, id]) => window.__player.sample(t, id)", [t0, 1])
        expected = frame_fix.Converter()({"position": {"x": 12.0, "y": -7.5, "z": 0.5}, "heading": 200.0}) if kind == "old" else None
        x, y = (expected["position"]["x"], expected["position"]["y"]) if expected else (12.0, -7.5)
        assert abs(got["x"] - x) < 1e-3 and abs(got["y"] - y) < 1e-3, (kind, got, x, y)
        pg.evaluate("t => window.__player.setTime(t)", t0); pg.wait_for_timeout(200)
        assert ("FRAME TRANSITION" in pg.inner_text("#iNow")) == (kind == "transition")
    assert pg.errors == []
    pg.close()


def test_page_settings_of_the_frame_fix():
    from traffic_anomaly import frame_fix
    assert frame_fix.page_settings(False) is None
    s = frame_fix.page_settings(True)
    m = frame_fix.old_to_new()
    assert s["old_end_ms"] < s["new_start_ms"] and s["matrix"][0] == [m[0, 0], m[0, 1], m[0, 3]] and abs(s["turn_deg"] + 75.013) < 0.01


REAL = {"ouster_log": ROOT / "data/raw/ouster-001/object_list+occupations.log.2026-10-29_07-10-00.000.gz",
        "json_5min_aggregation": ROOT / "data/raw/k305_object_list_2026-10-21_aggregation_5min/k305_object_list_2026-10-21_08-00_to_08-04.json"}


@pytest.mark.integration
@pytest.mark.parametrize("fmt", list(REAL))
def test_real_sample_file_counts_and_pose_check(player_page, fmt):
    """The real 5-minute files: frame and object counts equal a plain Python read, and 5 sample objects have the same map coordinates
    as traffic_anomaly.viz.georef.world_to_local with the pose file of the source (to within 0.01 m)."""
    if not REAL[fmt].exists():
        pytest.skip("real sample file not available")
    import numpy as np
    from traffic_anomaly.viz import georef
    frames = {}
    if fmt == "ouster_log":
        with gzip.open(REAL[fmt], "rt") as fh:
            for line in fh:
                if '"occupations"' in line[:100]:
                    continue
                d = json.loads(line)
                frames[d["timestamp"] / 1000] = [(o["id"], o["position"]["x"], o["position"]["y"]) for o in d["objects"]]
    else:
        for fr in json.loads(REAL[fmt].read_text())["frames"]:
            t = fr["frame_timestamp"]
            frames[t["seconds"] * 1000 + t["nanosec"] / 1e6] = [(o["track_id"], o["bounding_box"]["position"]["x"], o["bounding_box"]["position"]["y"]) for o in fr["objects"]]
    pg = open_page(player_page)
    assert load(pg, REAL[fmt]) is None
    st = pg.evaluate("window.__player.stats()")
    assert st["frames"] == len(frames) and st["objects"] == sum(len(v) for v in frames.values())
    pose = georef.load_pose(georef.source_pose_path(fmt)); rng = np.random.default_rng(1); ts = sorted(frames)
    for t in rng.choice(ts, 5, replace=False):
        oid, x, y = frames[t][rng.integers(len(frames[t]))]
        s = pg.evaluate("([t, id]) => window.__player.sample(t, id)", [float(t), oid]); e, n = georef.world_to_local(x, y, pose)
        assert abs(s["e"] - e) < 0.01 and abs(s["n"] - n) < 0.01
    assert pg.errors == []
    pg.close()


# =====================================================================================================================
# Step 3: video panel, file-name times, overlap check, sync, video clock offset, notices
# =====================================================================================================================
import shutil
import subprocess

VIDEO_START_MS = 1_793_257_200_000                  # 2026-10-29 07:00:00 UTC: start of part 003 of a 06:00-local (05:00Z) session


def make_video(path, seconds=6):
    """A small real H.264 video (ffmpeg test pattern, 10 fps, keyframe every 0.5 s) so that the browser can seek in it."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not available")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=320x240:rate=10", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "5", str(path)], check=True)
    return path


def load_video(pg, path):
    pg.evaluate("window.__player.loadState.videoError = null")
    pg.set_input_files("#fileVideo", str(path))
    pg.wait_for_function("(n) => (window.__player.vid.ready && window.__player.vid.name === n) || window.__player.loadState.videoError", arg=Path(path).name, timeout=60000)
    return pg.evaluate("window.__player.loadState.videoError")


@pytest.mark.integration
def test_file_name_times_and_time_zones(player_page):
    """Name -> UTC rules, with summer time (21 Oct, UTC+2), winter time (29 Oct, UTC+1) and the switch night (25 Oct)."""
    pg = open_page(player_page)
    iso = lambda ms: pg.evaluate("ms => new Date(ms).toISOString().slice(0, 19)", ms) if ms is not None else None
    ouster = pg.evaluate("window.__player.parseListName('object_list+occupations.log.2026-10-29_07-10-00.000.gz')")
    assert (iso(ouster["start"]), iso(ouster["end"])) == ("2026-10-29T07:05:00", "2026-10-29T07:10:00")                      # end of the window, UTC
    agg = pg.evaluate("window.__player.parseListName('k305_object_list_2026-10-21_08-00_to_08-04.json')")
    assert (iso(agg["start"]), iso(agg["end"])) == ("2026-10-21T06:00:00", "2026-10-21T06:05:00")                           # local start, CEST -> UTC
    agg2 = pg.evaluate("window.__player.parseListName('k305_object_list_2026-10-29_08-00_to_08-04.json')")
    assert iso(agg2["start"]) == "2026-10-29T07:00:00"                                                                      # CET after the switch
    v = pg.evaluate("window.__player.parseVideoName('Standard_SCU3K2_2026-10-29_0600.003.mp4')")
    assert (v["serial"], v["part"], iso(v["session"]), iso(v["start"]), iso(v["nominalEnd"])) == ("SCU3K2", 3, "2026-10-29T05:00:00", "2026-10-29T07:00:00", "2026-10-29T08:00:00")
    assert iso(pg.evaluate("window.__player.parseVideoName('Standard_SCU4YV_2026-10-28_0600.001.mp4')")["start"]) == "2026-10-28T05:00:00"   # the .mio of 28 Oct says 05:00Z too
    assert iso(pg.evaluate("window.__player.localToUtcMs(2026, 10, 25, 6, 0)")) == "2026-10-25T05:00:00"                    # after the switch of that night
    assert iso(pg.evaluate("window.__player.localToUtcMs(2026, 10, 24, 6, 0)")) == "2026-10-24T04:00:00"                    # before it (CEST)
    assert pg.evaluate("window.__player.parseVideoName('movie.mp4')") is None and pg.evaluate("window.__player.parseListName('data.json')") is None
    pg.close()


@pytest.mark.integration
def test_layout_follows_what_is_loaded_and_the_clock_is_shared(player_page, tmp_path):
    pg = open_page(player_page)
    shown = lambda sel: pg.evaluate("s => getComputedStyle(document.querySelector(s)).display !== 'none'", sel)
    width = lambda sel: pg.evaluate("s => document.querySelector(s).getBoundingClientRect().width", sel)
    assert shown("#mapPane") and not shown("#videoPane") and shown("#hint")                      # nothing loaded: hint over the map
    video = make_video(tmp_path / "Standard_TEST_2026-10-29_0600.003.mp4")
    assert load_video(pg, video) is None                                                         # only a video: it fills the area
    assert not shown("#mapPane") and shown("#videoPane") and abs(width("#videoPane") - width("#viewArea")) < 2
    assert not shown("#hint") and pg.evaluate("window.__player.clockRange().map(Math.round)") == [VIDEO_START_MS, VIDEO_START_MS + 6000]
    objs = [{"id": 1, "classification": "VEHICLE", "x": 10.1, "y": 6.7, "speed": 5.0}]
    assert load(pg, ouster_file(tmp_path / "a.json", objs, t0_ms=VIDEO_START_MS + 1000)) is None  # then the object list: both, 50 / 50
    assert shown("#mapPane") and shown("#videoPane") and abs(width("#mapPane") - width("#videoPane")) < 3
    # ONE clock: the range is the overlap (07:00:01 - 07:00:03.9); a scrub moves the video to the same time
    rng = pg.evaluate("window.__player.clockRange()")
    assert abs(rng[0] - (VIDEO_START_MS + 1000)) < 1 and abs(rng[1] - (VIDEO_START_MS + 3900)) < 1
    pg.evaluate("window.__player.setTime(window.__player.clock.t0 + 1000)"); pg.wait_for_timeout(500)
    assert abs(pg.evaluate("document.getElementById('video').currentTime") - 2.0) < 0.15          # video second = (T - video start) + offset 0
    assert "07:00:02.000 UTC" in pg.inner_text("#time") and "08:00:02 local" in pg.inner_text("#time")
    pg.close()


@pytest.mark.integration
def test_video_clock_offset_moves_the_video_and_is_saved_with_the_pose(player_page, tmp_path):
    from traffic_anomaly.viz import georef
    pg = open_page(player_page)
    assert load_video(pg, make_video(tmp_path / "Standard_TEST_2026-10-29_0600.003.mp4")) is None
    assert load(pg, ouster_file(tmp_path / "a.json", [{"id": 1, "classification": "VEHICLE", "x": 10.1, "y": 6.7}], t0_ms=VIDEO_START_MS + 1000)) is None
    pg.evaluate("window.__player.setTime(window.__player.clock.t0 + 1000)"); pg.wait_for_timeout(400)
    t = pg.evaluate("document.getElementById('video').currentTime")
    pg.evaluate("(() => { const e = document.getElementById('vOffset'); e.value = 1.5; e.onchange(); })()"); pg.wait_for_timeout(500)
    t2 = pg.evaluate("document.getElementById('video').currentTime")
    assert abs((t2 - t) - 1.5) < 0.2                                                              # positive offset: the video is ahead, so it shows 1.5 s later content
    with pg.expect_download() as dl:
        pg.click("#btnSavePose")
    out = tmp_path / "saved.json"; dl.value.save_as(out)
    assert json.loads(out.read_text())["video_clock_offset_s"] == 1.5 and georef.load_pose(out)["video_clock_offset_s"] == 1.5
    pg.close()


@pytest.mark.integration
def test_playing_runs_the_video_with_the_clock(player_page, tmp_path):
    pg = open_page(player_page)
    assert load_video(pg, make_video(tmp_path / "Standard_TEST_2026-10-29_0600.003.mp4")) is None
    assert load(pg, ouster_file(tmp_path / "a.json", [{"id": 1, "classification": "VEHICLE", "x": 10.1, "y": 6.7}], n_frames=40, t0_ms=VIDEO_START_MS + 500)) is None
    c0, v0 = pg.evaluate("window.__player.clock.t"), pg.evaluate("document.getElementById('video').currentTime")
    pg.click("#btnPlay"); pg.wait_for_timeout(1200); pg.click("#btnPlay")                          # play 1.2 s, then pause
    dc = (pg.evaluate("window.__player.clock.t") - c0) / 1000; dv = pg.evaluate("document.getElementById('video').currentTime") - v0
    assert dc > 0.8 and abs(dv - dc) < 0.35                                                       # video and clock advanced together
    assert pg.evaluate("document.getElementById('video').paused")                                  # paused with the clock
    pg.close()


@pytest.mark.integration
def test_windows_that_do_not_overlap_are_refused_in_both_orders(player_page, tmp_path):
    video = make_video(tmp_path / "Standard_TEST_2026-10-29_0600.003.mp4")                        # 07:00:00 - 07:00:06 UTC
    # list first, then the video
    pg = open_page(player_page)
    assert load(pg, ouster_file(tmp_path / "late.json", [{"id": 1, "classification": "VEHICLE", "x": 1, "y": 1}], t0_ms=T_MS)) is None       # 07:05:00Z: no common time
    err = load_video(pg, video)
    assert err and "do not overlap" in err and "video was not loaded" in err and "different days" not in err
    assert not pg.evaluate("window.__player.vid.ready") and pg.evaluate("window.__player.stats().frames") == 30     # the object list stays
    # video first, then the list
    pg2 = open_page(player_page)
    assert load_video(pg2, video) is None
    err2 = load(pg2, ouster_file(tmp_path / "late2.json", [{"id": 1, "classification": "VEHICLE", "x": 1, "y": 1}], t0_ms=T_MS))
    assert err2 and "do not overlap" in err2 and "object list was not loaded" in err2
    assert pg2.evaluate("window.__player.vid.ready")                                                # the video stays
    # a 21-Oct list (another day): the message says there is no video of that day
    err3 = load(pg2, agg_file(tmp_path / "k305_object_list_2026-10-21_08-00_to_08-04.json", [{"id": 1, "classification": "Car", "x": 1, "y": 1}], t0_ms=1_792_562_400_000))
    assert err3 and "different days" in err3 and "no video of the day" in err3
    pg.close(); pg2.close()


@pytest.mark.integration
def test_time_differences_are_notices_not_errors(player_page, tmp_path):
    pg = open_page(player_page)
    # the file name says: window 07:00 - 07:05; the data covers 07:00:01 - 07:00:03.9 -> notice (expected for some files), the file IS loaded
    name = "object_list+occupations.log.2026-10-29_07-05-00.000.json"
    assert load(pg, ouster_file(tmp_path / name, [{"id": 1, "classification": "VEHICLE", "x": 1, "y": 1}], t0_ms=VIDEO_START_MS + 1000)) is None
    assert pg.inner_text("#iNameList") == "2026-10-29 07:00:00 – 07:05:00 UTC"
    assert pg.is_visible("#notice") and "differs from its file name" in pg.inner_text("#notice") and "can be expected" in pg.inner_text("#notice")
    # a short video (6 s, not the nominal hour) gives a second notice, and is loaded
    assert load_video(pg, make_video(tmp_path / "Standard_TEST_2026-10-29_0600.003.mp4")) is None
    text = pg.inner_text("#notice")
    assert "not the nominal 60 min" in text and "differs from its file name" in text
    assert pg.inner_text("#iVideoTime") == "2026-10-29 07:00:00 – 07:00:06 UTC"
    pg.click("#noticeX"); assert not pg.is_visible("#notice")                                      # dismissable
    # a name without a time is no problem; a video name that cannot be read is refused with an example
    pg.evaluate("window.__player.loadState.videoError = null")
    (tmp_path / "movie.mp4").write_bytes(b"x"); pg.set_input_files("#fileVideo", str(tmp_path / "movie.mp4"))
    pg.wait_for_function("window.__player.loadState.videoError")
    assert "Cannot read the time from the video file name" in pg.evaluate("window.__player.loadState.videoError")
    pg.close()


REAL_VIDEO = ROOT / "data/raw/K305/2026_10_29/Standard_SCU3K2_2026-10-29_0600"


@pytest.mark.integration
def test_real_ouster_file_with_real_video_parts(player_page):
    """Real files: the 07:05-07:10Z Ouster file has no common time with part 002 (06:00-07:00Z) and overlaps part 003 (07:00-08:00Z)."""
    if not REAL["ouster_log"].exists() or not (REAL_VIDEO / "Standard_SCU3K2_2026-10-29_0600.003.mp4").exists():
        pytest.skip("real files not available")
    pg = open_page(player_page)
    assert load(pg, REAL["ouster_log"]) is None
    assert pg.inner_text("#iNameList") == "2026-10-29 07:05:00 – 07:10:00 UTC" and not pg.is_visible("#notice")        # name and data agree here
    err = load_video(pg, REAL_VIDEO / "Standard_SCU3K2_2026-10-29_0600.002.mp4")
    assert err and "do not overlap" in err
    assert load_video(pg, REAL_VIDEO / "Standard_SCU3K2_2026-10-29_0600.003.mp4") is None
    pg.evaluate("window.__player.setTime(window.__player.clock.t0 + 60000)"); pg.wait_for_timeout(1500)
    expected = (pg.evaluate("window.__player.clock.t") - pg.evaluate("window.__player.vid.start")) / 1000
    assert abs(pg.evaluate("document.getElementById('video').currentTime") - expected) < 0.2
    assert pg.errors == []
    pg.close()


# =====================================================================================================================
# Step 4: detections on the video and the comparison with the LiDAR (version A)
# =====================================================================================================================
# What the stand-in detector answers (same interface as COCO-SSD: detect(video) -> [{class, score, bbox: [x, y, w, h]}], bbox in video pixels)
FAKE_PREDICTIONS = [{"class": "car", "score": 0.90, "bbox": [10, 20, 80, 50]}, {"class": "car", "score": 0.20, "bbox": [100, 100, 20, 20]},          # 2nd car: below the min score
                    {"class": "bus", "score": 0.80, "bbox": [120, 30, 60, 40]}, {"class": "truck", "score": 0.70, "bbox": [200, 30, 60, 40]},
                    {"class": "person", "score": 0.75, "bbox": [30, 120, 20, 50]}, {"class": "bicycle", "score": 0.60, "bbox": [70, 120, 30, 30]},
                    {"class": "motorcycle", "score": 0.55, "bbox": [110, 120, 30, 30]}, {"class": "dog", "score": 0.95, "bbox": [150, 150, 20, 20]}]      # dog: not mapped
LIDAR_OBJECTS = [{"id": 1, "classification": "VEHICLE", "x": 1, "y": 1}, {"id": 2, "classification": "VEHICLE", "x": 3, "y": 1},
                 {"id": 3, "classification": "LARGE_VEHICLE", "x": 5, "y": 1}, {"id": 4, "classification": "PERSON", "x": 7, "y": 1, "length": 0.7, "width": 0.6}]


def prepare_with_mock(player_page, tmp_path):
    pg = open_page(player_page)
    assert load_video(pg, make_video(tmp_path / "Standard_TEST_2026-10-29_0600.003.mp4")) is None
    assert load(pg, ouster_file(tmp_path / "a.json", LIDAR_OBJECTS, n_frames=40, t0_ms=VIDEO_START_MS + 500)) is None
    pg.evaluate("window.__player.mockDetector(() => " + json.dumps(FAKE_PREDICTIONS) + ")")
    return pg


@pytest.mark.integration
def test_coco_classes_map_to_our_classes(player_page):
    pg = open_page(player_page)
    assert pg.evaluate("window.__player.COCO_TO_CLASS") == {"car": 0, "bus": 1, "truck": 1, "person": 2, "bicycle": 3, "motorcycle": 3}     # 0 vehicle, 1 large, 2 person, 3 bicycle
    pg.close()


@pytest.mark.integration
def test_detections_are_mapped_drawn_and_compared_with_the_lidar(player_page, tmp_path):
    pg = prepare_with_mock(player_page, tmp_path)
    assert not pg.is_visible("#cmp")                                                                # nothing is shown before the detection is switched on
    pg.check("#detOn"); pg.wait_for_function("window.__player.det.last !== null", timeout=30000)
    d = pg.evaluate("window.__player.det.last")
    assert d["counts"][:4] == [1, 2, 1, 2] and len(d["boxes"]) == 6                                  # car; bus + truck; person; bicycle + motorcycle. 'dog' and the 0.2 car are dropped
    rows = pg.evaluate("[...document.querySelectorAll('.cmpRow')].map(r => [r.children[0].textContent, r.children[1].textContent, r.children[2].textContent])")
    assert rows == [["Vehicle", "1", "2"], ["Large vehicle", "2", "1"], ["Person", "1", "1"], ["Bicycle", "2", "0"]]      # class | video now | LiDAR now
    assert "do not see exactly the same area" in pg.inner_text("#cmp")                              # the required note
    below = pg.evaluate("document.getElementById('cmp').getBoundingClientRect().top >= document.getElementById('viewArea').getBoundingClientRect().bottom - 1")
    assert below                                                                                     # the panel sits under the views
    # the boxes are on the canvas over the video, at the right place: the left edge of the car box (x = 10, y = 20..70 in video pixels)
    r = pg.evaluate("window.__player.videoRect()")
    px = pg.evaluate("""([x, y]) => { const c = document.getElementById('detCanvas'), d = window.devicePixelRatio || 1, g = c.getContext('2d');
        let best = 0; for (let dx = -3; dx <= 3; dx++) best = Math.max(best, g.getImageData(Math.round(x * d) + dx, Math.round(y * d), 1, 1).data[3]); return best; }""", [10 * r["s"] + r["dx"], 45 * r["s"] + r["dy"]])
    assert px > 0
    far = pg.evaluate("(([x, y]) => { const g = document.getElementById('detCanvas').getContext('2d'), d = window.devicePixelRatio || 1; return g.getImageData(Math.round(x * d), Math.round(y * d), 1, 1).data[3]; })([290 * %s + %s, 200 * %s + %s])" % (r["s"], r["dx"], r["s"], r["dy"]))
    assert far == 0                                                                                  # nothing is drawn where there is no box
    # switching off clears everything
    pg.uncheck("#detOn")
    assert not pg.is_visible("#cmp") and pg.evaluate("window.__player.det.last") is None and pg.evaluate("window.__player.det.history.length") == 0
    pg.close()


@pytest.mark.integration
def test_running_chart_keeps_the_last_10_seconds_of_the_clock(player_page, tmp_path):
    pg = prepare_with_mock(player_page, tmp_path)
    pg.check("#detOn"); pg.wait_for_function("window.__player.det.last !== null", timeout=30000)
    pg.click("#btnPlay"); pg.wait_for_timeout(1500); pg.click("#btnPlay")
    h = pg.evaluate("window.__player.det.history.map(s => s.T)"); now = pg.evaluate("window.__player.clock.t")
    assert len(h) >= 4 and all(now - 10000 - 1000 <= t <= now + 500 for t in h)                      # about 5 per second while playing, all inside the window
    assert pg.evaluate("window.__player.det.history[0].counts.slice(0, 4)") == [1, 2, 1, 2]
    blank = pg.evaluate("""[...document.querySelectorAll('.cmpRow canvas')].map(c => { const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; for (let i = 3; i < d.length; i += 4) if (d[i]) return false; return true; })""")
    assert blank == [False, False, False, False]                                                     # every chart has lines (LiDAR dashed, video solid)
    pg.close()


@pytest.mark.integration
def test_detector_that_cannot_be_loaded_is_a_clear_message_and_nothing_else_breaks(player_page, tmp_path):
    pg = open_page(player_page)
    pg.route("**/cdn.jsdelivr.net/**", lambda route: route.abort())                                   # no internet for the CDN
    assert load(pg, ouster_file(tmp_path / "a.json", LIDAR_OBJECTS, n_frames=10)) is None
    pg.check("#detOn"); pg.wait_for_function("window.__player.det.state === 'error' && !document.getElementById('detOn').checked", timeout=30000)
    assert "could not be loaded" in pg.inner_text("#detStatus") and not pg.is_checked("#detOn") and not pg.is_visible("#cmp")
    pg.evaluate("window.__player.setTime(window.__player.clock.t0 + 500)")                            # the rest of the page still works
    assert pg.inner_text("#iNow").startswith("V 2")
    pg.close()


def cdn_reachable():
    import urllib.request
    try:
        urllib.request.urlopen("https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js", timeout=8).read(10)
        return True
    except Exception:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not (REAL["ouster_log"].exists() and (REAL_VIDEO / "Standard_SCU3K2_2026-10-29_0600.003.mp4").exists()), reason="real files not available")
def test_real_coco_ssd_on_the_real_video(player_page):
    """The real detector (from the CDN) on the real video: it loads, runs, and finds mapped objects while the video plays."""
    if not cdn_reachable():
        pytest.skip("no internet for the detector")
    pg = open_page(player_page)
    assert load(pg, REAL["ouster_log"]) is None
    assert load_video(pg, REAL_VIDEO / "Standard_SCU3K2_2026-10-29_0600.003.mp4") is None
    pg.evaluate("window.__player.setTime(window.__player.clock.t0 + 60000)"); pg.wait_for_timeout(1000)
    pg.check("#detOn"); pg.wait_for_function("window.__player.det.state === 'ready' || window.__player.det.state === 'error'", timeout=180000)
    assert pg.evaluate("window.__player.det.state") == "ready"
    pg.wait_for_function("window.__player.det.last !== null", timeout=120000)
    pg.click("#btnPlay"); pg.wait_for_timeout(10000); pg.click("#btnPlay")
    hist = pg.evaluate("window.__player.det.history.map(s => s.counts.slice(0, 4))")
    assert len(hist) >= 5 and any(sum(c) > 0 for c in hist)                                          # vehicles and people pass in these 10 s
    assert pg.evaluate("window.__player.det.ms") > 0 and pg.errors == []
    pg.close()


# =====================================================================================================================
# Version B: calibration (homography from clicked point pairs), projection of video detections onto the map, pairing with LiDAR objects
# =====================================================================================================================
import numpy as np

H_TRUE = np.array([[0.15, 0.0, -24.0], [0.0, -0.2, 50.0], [0.0005, 0.004, 1.0]])           # a ground-plane homography for a 320 x 240 video: pixel -> map metres


def project(h, x, y):
    q = h @ np.array([x, y, 1.0])
    return q[0] / q[2], q[1] / q[2]


def numpy_dlt(pairs):
    """Reference solution: normalised DLT with numpy's SVD (the page uses Jacobi rotations on A^T A: must give the same mapping)."""
    def norm(pts):
        pts = np.asarray(pts, float); c = pts.mean(0); s = np.sqrt(2) / np.mean(np.hypot(*(pts - c).T))
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    src, dst = [(p[0], p[1]) for p in pairs], [(p[2], p[3]) for p in pairs]
    t1, t2 = norm(src), norm(dst); rows = []
    for (x, y), (u, v) in zip(src, dst):
        a, b, _ = t1 @ [x, y, 1]; c, d, _ = t2 @ [u, v, 1]
        rows += [[-a, -b, -1, 0, 0, 0, c * a, c * b, c], [0, 0, 0, -a, -b, -1, d * a, d * b, d]]
    h = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    h = np.linalg.inv(t2) @ h @ t1
    return h / h[2, 2]


@pytest.mark.integration
def test_homography_solver_matches_numpy_and_recovers_the_truth(player_page):
    pg = open_page(player_page)
    px = [(20, 20), (300, 20), (20, 220), (300, 220), (160, 120), (100, 200)]
    exact = [{"vx": x, "vy": y, "e": project(H_TRUE, x, y)[0], "n": project(H_TRUE, x, y)[1]} for x, y in px]
    r = pg.evaluate("p => window.__player.solveHomography(p)", exact)
    assert r["rms"] < 1e-6                                                                         # exact data: exact solution
    for x, y in [(50, 50), (250, 100), (180, 210), (10, 120)]:
        e, n = pg.evaluate("([H, x, y]) => window.__player.applyH(H, x, y).slice(0, 2)", [r["H"], x, y])
        assert abs(e - project(H_TRUE, x, y)[0]) < 1e-6 and abs(n - project(H_TRUE, x, y)[1]) < 1e-6
    rng = np.random.default_rng(3)                                                                 # noisy clicks (0.3 m on the map, 1.5 px in the picture): same answer as numpy
    noisy = [{"vx": p["vx"] + rng.normal(0, 1.5), "vy": p["vy"] + rng.normal(0, 1.5), "e": p["e"] + rng.normal(0, 0.3), "n": p["n"] + rng.normal(0, 0.3)} for p in exact]
    rj = pg.evaluate("p => window.__player.solveHomography(p)", noisy)
    ref = numpy_dlt([(p["vx"], p["vy"], p["e"], p["n"]) for p in noisy])
    for x, y in [(50, 50), (250, 100), (180, 210)]:
        e, n = pg.evaluate("([H, x, y]) => window.__player.applyH(H, x, y).slice(0, 2)", [rj["H"], x, y])
        assert abs(e - project(ref, x, y)[0]) < 1e-4 and abs(n - project(ref, x, y)[1]) < 1e-4
    assert 0.05 < rj["rms"] < 1.5 and len(rj["residuals"]) == 6
    # bad input is a message, not a wrong answer
    assert "at least 4" in pg.evaluate("p => window.__player.solveHomography(p).error", exact[:3])
    line = [{"vx": i * 40, "vy": i * 20, "e": i * 3.0, "n": i * 1.5} for i in range(6)]
    assert "line" in pg.evaluate("p => window.__player.solveHomography(p).error", line)
    pg.close()


def calibration_scene(player_page, tmp_path):
    """Both files loaded, identity pose (map = sensor metres), a stand-in detector that sees three boxes; LiDAR objects placed through H_TRUE:
    #1 car 0.5 m from the foot of box A, #2 person 0.2 m from box B, #3 car inside the picture with no box, #4 car that the camera cannot see."""
    pg = open_page(player_page)
    assert load_video(pg, make_video(tmp_path / "Standard_TEST_2026-10-29_0600.003.mp4")) is None            # 320 x 240
    A, B, C, L3, L4 = (100, 200), (200, 180), (260, 120), (60, 150), (-150, 100)
    a, b, l3, l4 = project(H_TRUE, *A), project(H_TRUE, *B), project(H_TRUE, *L3), project(H_TRUE, *L4)
    objs = [{"id": 1, "classification": "VEHICLE", "x": a[0] + 0.5, "y": a[1]}, {"id": 2, "classification": "PERSON", "x": b[0], "y": b[1] + 0.2, "length": 0.7, "width": 0.6},
            {"id": 3, "classification": "VEHICLE", "x": l3[0], "y": l3[1]}, {"id": 4, "classification": "VEHICLE", "x": l4[0], "y": l4[1]}]
    assert load(pg, ouster_file(tmp_path / "a.json", objs, n_frames=40, t0_ms=VIDEO_START_MS + 500)) is None
    pg.evaluate("window.__player.setPoseValues(0, 0, 0, false)")
    boxes = [{"class": "car", "score": 0.9, "bbox": [A[0] - 20, A[1] - 50, 40, 50]}, {"class": "person", "score": 0.8, "bbox": [B[0] - 10, B[1] - 60, 20, 60]},
             {"class": "car", "score": 0.7, "bbox": [C[0] - 20, C[1] - 40, 40, 40]}]
    pg.evaluate("window.__player.mockDetector(() => " + json.dumps(boxes) + ")")
    return pg


def click_pair(pg, video_px, map_m):
    """One calibration pair with real mouse clicks: the picture first, then the same place on the map."""
    left, top = pg.evaluate("(() => { const r = document.getElementById('detCanvas').getBoundingClientRect(); return [r.left, r.top]; })()")
    r = pg.evaluate("window.__player.videoRect()")
    pg.mouse.click(left + video_px[0] * r["s"] + r["dx"], top + video_px[1] * r["s"] + r["dy"])
    mleft, mtop = pg.evaluate("(() => { const r = document.getElementById('mapCanvas').getBoundingClientRect(); return [r.left, r.top]; })()")
    sx, sy = pg.evaluate("([e, n]) => window.__player.toScreen(e, n)", list(map_m))
    pg.mouse.click(mleft + sx, mtop + sy)


def calibrate(pg, pixels=((20, 20), (300, 20), (20, 220), (300, 220), (160, 120), (100, 200))):
    pg.evaluate("window.__player.setView(0, 25, 6)")                                              # the map shows all the points
    pg.click("#btnCalib")
    for p in pixels:
        click_pair(pg, p, project(H_TRUE, *p))
    pg.click("#btnCalib")                                                                          # stop picking


@pytest.mark.integration
def test_clicked_pairs_give_a_calibration_and_detections_are_paired_with_the_lidar(player_page, tmp_path):
    pg = calibration_scene(player_page, tmp_path)
    assert "Needs a video" not in pg.inner_text("#calibStatus") and not pg.is_disabled("#btnCalib")
    pg.click("#btnCalib"); assert "Click point 1 on the VIDEO" in pg.inner_text("#calibStatus")
    pg.click("#btnCalib")
    calibrate(pg)
    assert pg.evaluate("window.__player.calib.pairs.length") == 6 and pg.evaluate("window.__player.calib.H !== null")
    assert pg.evaluate("window.__player.calib.rms") < 0.5 and "RMS error" in pg.inner_text("#calibList")              # click rounding only (about 0.17 m per screen pixel)
    e, n = pg.evaluate("window.__player.applyH(window.__player.calib.H, 150, 100).slice(0, 2)")
    assert abs(e - project(H_TRUE, 150, 100)[0]) < 1.0 and abs(n - project(H_TRUE, 150, 100)[1]) < 1.0
    # detections: switch on, wait for one, read the matching
    pg.check("#detOn"); pg.wait_for_function("window.__player.det.last && window.__player.det.last.match", timeout=30000)
    m = pg.evaluate("(() => { const m = window.__player.det.last.match; return { pairs: m.pairs.map(p => [p.i, p.j, p.d]), vonly: m.vonly, lonly: m.lonly, far: m.far }; })()")
    assert sorted((i, j) for i, j, _ in m["pairs"]) == [(0, 0), (1, 1)]                          # box A <-> LiDAR #1, box B <-> LiDAR #2 (indexes in the frame)
    assert all(d < 1.5 for _, _, d in m["pairs"])                                                  # 0.5 m and 0.2 m apart plus the calibration error
    assert (m["vonly"], m["lonly"], m["far"]) == (1, 1, 0)                                         # box C has no LiDAR partner; LiDAR #3 is in view without a box; #4 is not in view
    text = pg.inner_text("#cmpB")
    assert "paired 2 of 3" in text and "video only 1" in text and "LiDAR only inside the camera view 1" in text
    # the LiDAR objects can also be seen on the video (a check of the points): on by default once calibrated
    assert pg.is_enabled("#lyLidarVideo") and pg.is_checked("#lyLidarVideo")
    pg.close()


@pytest.mark.integration
def test_calibration_can_be_saved_loaded_and_comes_back_in_this_browser(player_page, tmp_path):
    pg = calibration_scene(player_page, tmp_path)
    calibrate(pg)
    with pg.expect_download() as dl:
        pg.click("#btnCalibSave")
    out = tmp_path / "cal.json"; dl.value.save_as(out); saved = json.loads(out.read_text())
    assert dl.value.suggested_filename == "video_calibration_TEST.json" and saved["camera"] == "TEST" and saved["video_size"] == [320, 240] and len(saved["points"]) == 6
    H0 = pg.evaluate("window.__player.calib.H")
    pg.click("#btnCalibClear"); assert pg.evaluate("window.__player.calib.H") is None and not pg.is_enabled("#btnCalibSave")
    pg.set_input_files("#fileCalib", str(out))                                                     # load the file: the same mapping again
    pg.wait_for_function("window.__player.calib.H !== null")
    H1 = pg.evaluate("window.__player.calib.H")                                                     # the file rounds the points (0.1 px, 0.01 m): the same mapping to within a centimetre
    for x, y in [(30, 30), (160, 120), (280, 200), (100, 60)]:
        d = np.hypot(*(np.array(project(np.array(H0).reshape(3, 3), x, y)) - np.array(project(np.array(H1).reshape(3, 3), x, y))))
        assert d < 0.02
    # a calibration for another picture size is refused with the reason
    wrong = dict(saved, video_size=[640, 480]); (tmp_path / "wrong.json").write_text(json.dumps(wrong))
    pg.set_input_files("#fileCalib", str(tmp_path / "wrong.json")); pg.wait_for_function("document.getElementById('calibStatus').textContent.startsWith('Could not load')")
    assert "640 x 480" in pg.inner_text("#calibStatus")
    # reload the page and load the same camera's video again: the points come back from this browser
    pg.reload(); pg.wait_for_function("window.__player !== undefined")
    assert pg.evaluate("window.__player.calib.pairs.length") == 0
    assert load_video(pg, tmp_path / "Standard_TEST_2026-10-29_0600.003.mp4") is None
    assert pg.evaluate("window.__player.calib.pairs.length") == 6 and pg.evaluate("window.__player.calib.H !== null")     # the same camera: its points come back
    assert "RMS error" in pg.inner_text("#calibList")
    pg.close()


@pytest.mark.integration
def test_calibration_needs_both_files_and_escape_stops_picking(player_page, tmp_path):
    pg = open_page(player_page)
    assert pg.is_disabled("#btnCalib") and "Needs a video and an object list" in pg.inner_text("#calibStatus")
    assert load_video(pg, make_video(tmp_path / "Standard_TEST_2026-10-29_0600.003.mp4")) is None
    assert pg.is_disabled("#btnCalib")                                                             # only the video: still not possible
    assert load(pg, ouster_file(tmp_path / "a.json", LIDAR_OBJECTS, t0_ms=VIDEO_START_MS + 500)) is None
    assert not pg.is_disabled("#btnCalib")
    pg.click("#btnCalib"); assert pg.evaluate("window.__player.calib.mode") == "video"
    pg.keyboard.press("Escape"); assert pg.evaluate("window.__player.calib.mode") == "off"
    pg.close()


# =====================================================================================================================
# A file with a STRAY piece (like the 06-20 Ouster file: 80 s of the evening before, then an 11 hour hole, then the real 5 minutes)
# =====================================================================================================================
def ouster_with_stray_piece(path, stray_hours_before=5, stray_s=30, main_s=130):
    """Ouster lines: first a stray piece without objects (``stray_s`` seconds, ``stray_hours_before`` hours earlier), then the main recording with one car."""
    lines, n = [], 0
    for t_ms, has_obj in [(T_MS - stray_hours_before * 3600_000 + k * 100, False) for k in range(stray_s * 10)] + [(T_MS + k * 100, True) for k in range(main_s * 10)]:
        objs = [{"id": 1, "classification": "VEHICLE", "classification_confidence": 0.9, "position": {"x": 1.0 + n * 0.0, "y": 1.0, "z": 0.5}, "velocity": {"x": 0, "y": 0, "z": 0}, "heading": 0.0,
                 "dimensions": {"length": 4.5, "width": 1.8, "height": 1.5}}] if has_obj else []
        lines.append(json.dumps({"timestamp": t_ms * 1000, "frame_count": n, "objects": objs}, separators=(",", ":")))
        n += 1
    Path(path).write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.integration
def test_a_stray_piece_at_the_start_is_left_out_and_the_main_recording_is_shown(player_page, tmp_path):
    pg = open_page(player_page)
    assert load(pg, ouster_with_stray_piece(tmp_path / "object_list+occupations.log.2026-10-29_07-05-00.000.json")) is None
    st = pg.evaluate("window.__player.stats()")
    assert st["frames"] == 300 + 1300 and abs(st["kept"][0] - T_MS) < 1 and abs(st["kept"][1] - (T_MS + 129900)) < 1 and len(st["stray"]) == 1    # everything is read, the main recording is shown
    assert abs(st["t0"] - T_MS) < 1 and abs(st["t1"] - (T_MS + 129900)) < 1                        # the shared clock starts in the main recording (not 5 h earlier)
    assert pg.inner_text("#iNow").startswith("V 1")                                                  # objects are on screen at the start
    assert pg.is_visible("#notice") and "short recording piece" in pg.inner_text("#notice") and "left out" in pg.inner_text("#notice") and "0 objects" in pg.inner_text("#notice")
    assert float(pg.evaluate("document.getElementById('slider').max")) == 129900                            # the slider covers 2 minutes, not 5 hours
    pg.close()


@pytest.mark.integration
def test_a_short_file_is_never_reduced(player_page, tmp_path):
    """Nothing is long enough to be 'main': everything is kept (a 3 s test file must not lose frames)."""
    pg = open_page(player_page)
    assert load(pg, ouster_file(tmp_path / "a.json", CARS, n_frames=30)) is None
    st = pg.evaluate("window.__player.stats()")
    assert st["stray"] == [] and abs(st["kept"][1] - st["kept"][0] - 2900) < 1
    pg.close()


@pytest.mark.integration
def test_real_first_ouster_file_opens_in_its_main_recording(player_page):
    """The real 06-20 file spans 11.6 hours (an 80 s piece of 28 Oct 18:44 and then the recording at 06:11-06:19 UTC): objects must be on screen after loading."""
    f = ROOT / "data/raw/ouster-001/object_list+occupations.log.2026-10-29_06-20-00.000.gz"
    if not f.exists():
        pytest.skip("real file not available")
    pg = open_page(player_page)
    assert load(pg, f) is None
    assert pg.inner_text("#iRange") == "2026-10-29 06:11:44 – 06:19:59" and "short recording piece" in pg.inner_text("#notice")
    pg.evaluate("window.__player.setTime(window.__player.clock.t0 + 30000)")
    assert not pg.inner_text("#iNow").startswith("V 0")
    pg.close()
