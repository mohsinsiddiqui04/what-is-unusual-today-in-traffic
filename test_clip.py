"""Tests for traffic_anomaly.viz.clip with a small synthetic gzip log (no real data needed)."""

import gzip
import json

import pandas as pd
import pytest

from traffic_anomaly.viz import clip

T0 = clip.parse_start("2026-10-29T07:13:00Z")
S = 1_000_000


def obj(i, cls, x, y, vx=1.0, vy=0.0):
    return {"id": i, "classification": cls, "position": {"x": x, "y": y, "z": 0.8}, "velocity": {"x": vx, "y": vy, "z": 0.0},
            "heading": 90.0, "dimensions": {"length": 4.0, "width": 1.8, "height": 1.5}}


def write_log(path, n_frames=30, step_us=100_000, start=T0 - S):
    """Per frame an objects line and an occupations line (as in the real log); the clip starts 1 s after the log."""
    with gzip.open(path, "wt") as fh:
        for k in range(n_frames):
            ts = start + k * step_us
            objs = [obj(1, "VEHICLE", k * 0.1, 0.0, vx=10.0), obj(2, "PERSON", 5.0, 5.0)]
            if k == 15:
                objs.append(obj(99, "PROSPECT", 9, 9))
            fh.write(json.dumps({"timestamp": ts, "frame_count": k, "objects": objs}) + "\n")
            occ = [{"name": "PET", "num_objects": len(objs), "objects": objs},
                   {"name": "Ghost", "num_objects": 0, "objects": []}]                     # zone without a polygon
            fh.write(json.dumps({"timestamp": ts, "frame_count": k, "occupations": occ}) + "\n")
        fh.write("this line is cut off and must never be read")       # after the clip: reading must stop before it


@pytest.fixture
def zones_file(tmp_path):
    p = tmp_path / "event_zones.json"
    p.write_text(json.dumps({"zones": [{"name": "PET", "vertices": [{"x": 0, "y": 0}, {"x": 10, "y": 0}, {"x": 10, "y": 5}, {"x": 0, "y": 5}]}]}))
    return p


def test_default_log_is_the_file_that_contains_the_start(tmp_path):
    write_log(tmp_path / "object_list+occupations.log.A.000.gz", start=T0 - 60 * S)   # starts a minute earlier
    write_log(tmp_path / "object_list+occupations.log.B.000.gz", start=T0 + 60 * S)   # starts a minute later
    assert clip.find_default_log(T0, tmp_path).name.endswith("A.000.gz")
    with pytest.raises(ValueError):
        clip.find_default_log(T0 - 3600 * S, tmp_path)                                 # before every file


def test_export_clip_layout_and_content(tmp_path, zones_file):
    log = tmp_path / "log.gz"; write_log(log)
    p = clip.export_clip(log, "2026-10-29T07:13:00Z", 2.0, out_dir=tmp_path, zones_file=zones_file, pet_csv=tmp_path / "none.csv")
    c = json.loads(p.read_text())
    assert p.name == "clip_20261029T071300Z.json"
    assert c["n_frames"] == 20 and c["frame_t_ms"][:3] == [0, 100, 200]                  # 10 Hz, frames before the clip skipped
    assert c["frame_n"][0] == 2 and sum(c["frame_n"]) == c["n_objects"] == len(c["obj"]["id"])
    assert c["skipped_prospect"] == 1 and 99 not in c["obj"]["id"]                       # PROSPECT is never exported
    assert c["obj"]["speed"][0] == pytest.approx(36.0)                                   # 10 m/s = 36 km/h
    assert c["zone_counts"]["PET"][5] == 2 and c["zone_counts"]["PET"][15 - 10] == 2     # counts without PROSPECT
    assert c["zone_counts"]["PET"][15 - 10 + 0] == 2
    ghost = next(z for z in c["zones"] if z["name"] == "Ghost")
    assert ghost["polygon"] is None and c["zone_counts"]["Ghost"] == [0] * 20            # "no geometry" zone
    assert next(z for z in c["zones"] if z["name"] == "PET")["area_m2"] == 50.0
    assert c["warnings"] == [] and c["pet_events"] == []


def test_prospect_is_excluded_from_zone_counts(tmp_path, zones_file):
    log = tmp_path / "log.gz"; write_log(log)
    c = json.loads(clip.export_clip(log, "2026-10-29T07:13:00Z", 2.0, out_dir=tmp_path, zones_file=zones_file).read_text())
    # the PROSPECT appears only in frame k=15 (1.5 s after the log start, 0.5 s into the clip): count stays 2, not 3
    assert max(c["zone_counts"]["PET"]) == 2


def test_short_log_gives_a_warning(tmp_path, zones_file):
    log = tmp_path / "log.gz"; write_log(log, n_frames=20)
    c = json.loads(clip.export_clip(log, "2026-10-29T07:13:00Z", 5.0, out_dir=tmp_path, zones_file=zones_file).read_text())
    assert c["warnings"] and "shorter" in c["warnings"][0]


def test_pet_events_inside_the_clip_only(tmp_path):
    csv = tmp_path / "ev.csv"
    pd.DataFrame({"time_utc": ["2026-10-29 07:13:00.500+00:00", "2026-10-29 07:20:00+00:00", "2026-10-29 07:13:01+00:00"],
                  "pet_s": [0.8, 0.5, 4.0], "pair_type": ["vehicle-vehicle"] * 3, "first_track_uid": ["1_1"] * 3, "second_track_uid": ["1_2"] * 3,
                  "first_class": ["VEHICLE"] * 3, "second_class": ["VEHICLE"] * 3, "cell_x": [1.5] * 3, "cell_y": [2.5] * 3}).to_csv(csv, index=False)
    ev = clip.pet_events_in_clip(T0, T0 + 120 * S, csv)
    assert len(ev) == 1 and ev[0]["t_ms"] == 500 and ev[0]["pet_s"] == 0.8             # other day-time and PET > 3 s dropped
    assert clip.pet_events_in_clip(T0, T0 + 120 * S, tmp_path / "missing.csv") == []


def test_the_clip_applies_the_ouster_frame_fix(monkeypatch):
    """Old-frame rows and the zone polygons of the old setting are moved into the new frame; later rows are not."""
    from traffic_anomaly import config, frame_fix
    car = {"id": 1, "classification": "VEHICLE", "position": {"x": 10.0, "y": 5.0, "z": 0.5}, "velocity": {"x": 1.0, "y": 0.0}, "heading": 0.0}
    zone = [{"name": "A", "polygon": [[10.0, 5.0], [11.0, 5.0], [11.0, 6.0]], "area_m2": 0.5}]
    old_ts, new_ts = (int(pd.Timestamp(t).value // 1000) for t in ("2026-10-29T07:05:00Z", "2026-10-29T07:20:00Z"))
    monkeypatch.setattr(config, "OUSTER_FRAME_FIX", True)
    c = clip.build_clip({old_ts: {"objects": [car]}}, old_ts, 1, zone, "x")
    want = frame_fix.Converter()(car)
    assert c["frames_converted"] == 1 and c["obj"]["x"] == [round(want["position"]["x"], 2)]
    assert c["zones"][0]["polygon"][0] == [round(want["position"]["x"], 2), round(want["position"]["y"], 2)]
    new = clip.build_clip({new_ts: {"objects": [car]}}, new_ts, 1, zone, "x")
    assert new["frames_converted"] == 0 and new["obj"]["x"] == [10.0] and new["zones"][0]["polygon"] == zone[0]["polygon"]
    monkeypatch.setattr(config, "OUSTER_FRAME_FIX", False)
    assert clip.build_clip({old_ts: {"objects": [car]}}, old_ts, 1, zone, "x")["obj"]["x"] == [10.0]


def test_a_window_without_pet_events_gives_none(tmp_path):
    """Regression: with no event in the window, every row of the CSV came back with empty values."""
    csv = tmp_path / "pet.csv"
    row = {"time_utc": "2026-10-29 06:12:42.500+00:00", "cell_x": 1.0, "cell_y": 2.0, "pet_s": 0.9, "pair_type": "pedestrian-vehicle",
           "first_track_uid": "1_1", "second_track_uid": "1_2", "first_class": "VEHICLE", "second_class": "PERSON"}
    pd.DataFrame([row, {**row, "time_utc": "2026-10-29 06:20:00+00:00"}]).to_csv(csv, index=False)
    start = int(pd.Timestamp("2026-10-29T07:13:00Z").value // 1000)
    assert clip.pet_events_in_clip(start, start + 5_000_000, csv) == []
    first = int(pd.Timestamp("2026-10-29T06:12:40Z").value // 1000)
    assert [e["t_ms"] for e in clip.pet_events_in_clip(first, first + 5_000_000, csv)] == [2500]
