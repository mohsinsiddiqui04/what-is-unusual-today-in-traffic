"""Tests for the scene command line (traffic_anomaly.scene) with synthetic data in a temporary folder: no network, no real data."""

import gzip
import json

from traffic_anomaly import scene
from traffic_anomaly.viz import clip

T0 = clip.parse_start("2026-10-29T07:13:00Z")


def write_log(path):
    with gzip.open(path, "wt") as fh:
        for k in range(30):
            ts = T0 + k * 100_000
            o = [{"id": 1, "classification": "VEHICLE", "position": {"x": k * 0.1, "y": 0, "z": 0.8}, "velocity": {"x": 5, "y": 0, "z": 0},
                  "heading": 0.0, "dimensions": {"length": 4, "width": 1.8, "height": 1.5}}]
            fh.write(json.dumps({"timestamp": ts, "frame_count": k, "objects": o}, separators=(",", ":")) + "\n")
            fh.write(json.dumps({"timestamp": ts, "frame_count": k, "occupations": [{"name": "PET", "objects": o}]}, separators=(",", ":")) + "\n")


def make_cache(d):
    """What the OpenStreetMap step would have cached; with the cache present the command must not need the network."""
    (d / "osm_k305.json").write_text(json.dumps({"buildings": [], "roads": [], "footways": [], "cycleways": [], "crossings": [], "meta": {}}))
    (d / "osm_tiles_k305.png").write_bytes(b"png")
    (d / "osm_tiles_k305.json").write_text(json.dumps({"east_min": 0, "east_max": 1, "north_min": 0, "north_max": 1}))


def test_build_uses_the_cache_and_writes_the_page(tmp_path, capsys):
    write_log(tmp_path / "log.gz"); make_cache(tmp_path)
    zones = tmp_path / "zones.json"
    zones.write_text(json.dumps({"zones": [{"name": "PET", "vertices": [{"x": 0, "y": 0}, {"x": 9, "y": 0}, {"x": 9, "y": 9}]}]}))
    pose = tmp_path / "pose.json"
    pose.write_text(json.dumps({"lat": 1.0, "lon": 2.0, "yaw_deg": 0.0, "offset_x_m": 0.0, "offset_y_m": 0.0, "source": "config file"}))
    out = tmp_path / "scene.html"
    rc = scene.main(["build", "--log", str(tmp_path / "log.gz"), "--start", "2026-10-29T07:13:00Z", "--duration", "2",
                     "--viz-dir", str(tmp_path), "--pose", str(pose), "--zones-file", str(zones), "--pet-csv", str(tmp_path / "none.csv"),
                     "--out", str(out)])
    text = capsys.readouterr().out
    assert rc == 0 and out.exists()
    assert "using the cache" in text and f"scene: {out}" in text and "no PET events" in text
    assert "K305 3D scene 20261029T071300Z" in out.read_text()
    assert (tmp_path / "clip_20261029T071300Z.json").exists()


def test_bad_log_gives_an_error_not_a_traceback(tmp_path, capsys):
    make_cache(tmp_path)
    pose = tmp_path / "pose.json"
    pose.write_text(json.dumps({"lat": 1.0, "lon": 2.0, "yaw_deg": 0.0, "offset_x_m": 0.0, "offset_y_m": 0.0, "source": "config file"}))
    rc = scene.main(["build", "--log", str(tmp_path / "missing.gz"), "--viz-dir", str(tmp_path), "--pose", str(pose), "--out", str(tmp_path / "x.html")])
    assert rc == 1 and "error:" in capsys.readouterr().err
