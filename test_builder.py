"""Tests for traffic_anomaly.viz.builder: the page is built from the template and the cached data (no browser needed)."""

import json

from traffic_anomaly.viz import builder


def make_inputs(tmp_path, title_in_clip="</script><script>alert(1)</script>"):
    """Minimal cached data; the clip contains '</script>' to prove that embedding cannot break out of the script element."""
    (tmp_path / "clip_20261029T071300Z.json").write_text(json.dumps({"n_frames": 1, "note": title_in_clip}))
    (tmp_path / "osm_k305.json").write_text(json.dumps({"buildings": []}))
    (tmp_path / "osm_tiles_k305.png").write_bytes(b"\x89PNG-not-really")
    (tmp_path / "osm_tiles_k305.json").write_text(json.dumps({"east_min": 0, "east_max": 1, "north_min": 0, "north_max": 1}))
    tpl = tmp_path / "t.html"
    tpl.write_text("<title>{{TITLE}}</title><script id=c>{{CLIP_JSON}}</script><script id=o>{{OSM_JSON}}</script>"
                   "<script id=t>{{TILES_JSON}}</script><script id=p>{{POSE_JSON}}</script><script id=z>{{OWN_ZONES_JSON}}</script>")
    return tpl


def test_build_html_embeds_all_data_and_escapes_script_end(tmp_path):
    tpl = make_inputs(tmp_path)
    pose = {"lat": 1.0, "lon": 2.0, "yaw_deg": 0.0, "offset_x_m": 0.0, "offset_y_m": 0.0, "source": "config file"}
    out = builder.build_html(tmp_path / "clip_20261029T071300Z.json", pose=pose, out_path=tmp_path / "out.html", template=tpl)
    html = out.read_text()
    assert "{{" not in html                                                   # every marker was replaced
    assert "<title>K305 3D scene 20261029T071300Z</title>" in html
    assert html.count("</script>") == 5                                       # only the 5 closing tags of the template: nothing escaped from the data
    assert '"source":"config file"' in html and "data:image/png;base64," in html


def test_real_template_has_each_marker_once():
    text = builder.TEMPLATE.read_text()
    for marker in ("{{TITLE}}", "{{CLIP_JSON}}", "{{OSM_JSON}}", "{{TILES_JSON}}", "{{POSE_JSON}}", "{{OWN_ZONES_JSON}}"):
        assert text.count(marker) == 1
    assert "three@0.160.0" in text                                            # pinned Three.js version
    assert "OpenStreetMap contributors" in text                              # attribution is visible in the page
    assert 'id="t-petzone"' in text                                           # the PET zone can be toggled on its own
    assert 'id="zones-cycle"' in text and 'id="keypanel"' in text and 'id="compass"' in text   # zone view button, key panel, north arrow
    for abbr in ("Intersection", "PET", "Q-EB1", "Q-EB2", "Q-SB", "VC-NB", "VC-EB", "VC-WB", "CW-NB", "CW-SB", "CW-WB", "OCW-NB", "OCW-WB", "Bike-EB"):
        assert f"'{abbr}':" in text                                           # every zone has a colour and a full name
    assert 'id="t-zones"' in text and 'id="zonekey"' in text   # own zones: Zones checkbox + key panel (the old Ouster zones keep their own button, see above)


def test_own_zones_payload_uses_the_zone_file_and_colours_by_type():
    pose = {"lat": 49.971878, "lon": 9.158965, "yaw_deg": 6.0, "offset_x_m": 7.2, "offset_y_m": -6.4, "source": "t"}
    p = builder.own_zones_payload(pose)
    zs = p["zones"]
    assert [z["zone_no"] for z in zs] == list(range(1, 24)) and set(p["types"]) == {"lane", "crosswalk"}
    assert all(set(z["visible_length_m"]) == {"ouster_log", "json_5min_aggregation"} for z in zs)
    by_type = {}
    for z in zs:
        by_type.setdefault(z["type"], []).append(z["color"])
        assert z["name"] and z["full_name"] and len(z["polygon"]) >= 4 and z["polygon"][0] == z["polygon"][-1]
    assert {t: len(c) for t, c in by_type.items()} == {"lane": 11, "crosswalk": 12}
    for t, cols in by_type.items():                                           # shades of one type differ, and all come from that type's palette
        assert len(set(cols[:len(builder.TYPE_SHADES[t])])) == min(len(cols), len(builder.TYPE_SHADES[t]))
        assert set(cols) <= set(builder.TYPE_SHADES[t])
    assert all(c.startswith("#") for cols in by_type.values() for c in cols)
    assert max(abs(x) for z in zs for x, _ in z["polygon"]) < 150               # map metres around the anchor, not degrees


def test_own_zones_use_the_same_loader_as_the_features(tmp_path):
    """A different zone file gives different zones in the page: nothing is hard-coded in the builder."""
    src = json.loads((builder.zones.ZONES_FILE).read_text())
    src["features"] = src["features"][:2]
    f = tmp_path / "z.geojson"; f.write_text(json.dumps(src))
    pose = {"lat": 49.971878, "lon": 9.158965, "yaw_deg": 0.0, "offset_x_m": 0.0, "offset_y_m": 0.0, "source": "t"}
    assert len(builder.own_zones_payload(pose, f)["zones"]) == 2
