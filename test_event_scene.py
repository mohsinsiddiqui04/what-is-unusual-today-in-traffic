"""Tests for traffic_anomaly.viz.event_scene: the clip of an event between MERGED road users (cuts, colours, ground height, panel) from a small synthetic dataset."""
import json
from pathlib import Path

import pandas as pd
import pytest
from test_reid_chains import source_file, write_agg  # noqa: F401  (fixture and writer of the synthetic car whose id changes at 40 s)

from traffic_anomaly import feature_matrix as fm
from traffic_anomaly.viz import builder, event_scene as es

POSE = {"lat": 49.971878, "lon": 9.158965, "yaw_deg": 0.0, "offset_x_m": 0.0, "offset_y_m": 0.0, "source": "t", "mirrored": False, "provisional": True, "video_clock_offset_s": 0.0}
T0 = pd.Timestamp(1_793_257_500_000_000, unit="us", tz="UTC")


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    d = tmp_path_factory.mktemp("agg")
    return fm.build_dataset([write_agg(d / "k305_object_list_2026-10-29_08-05_to_08-09.json")], d / "tables", merge_reid_chains=True)


def event_at(sec):
    return pd.Series({"event_time_utc": T0 + pd.Timedelta(seconds=sec), "veh_track_uid": "0_1", "ped_track_uid": "0_9", "vehicle_first": False, "pet_s": 1.2,
                      "cell_x_m": 200.5, "cell_y_m": 0.5, "veh_pieces": 2, "ped_pieces": 1})


def test_clip_colours_cuts_and_ground_height(merged):
    clip = es.build_event_clip(merged, event_at(40.0), 3, 10, POSE)
    assert clip["classes"][5:] == ["EVENT VEHICLE", "EVENT PEDESTRIAN"] and len(clip["class_colors"]) == 7 and clip["class_opacity"][:5] == [0.3] * 5
    ids_by_cls = {c: set(i for i, k in zip(clip["obj"]["id"], clip["obj"]["cls"]) if k == c) for c in (5, 6)}
    assert len(ids_by_cls[5]) == 1 and len(ids_by_cls[6]) == 1                                      # the car is ONE id across the cut, the person is one id
    assert len(clip["cuts"]) == 1 and clip["cuts"][0]["user"] == "vehicle" and clip["cuts"][0]["t_ms"] == pytest.approx(10300, abs=100)   # the new piece starts 0.3 s after the event time (10 s into the clip)
    c = clip["cuts"][0]
    assert (c["x1"] - c["x0"]) == pytest.approx(3.0, abs=0.6) and c["color"] == es.COLORS[5]        # 0.3 s at 5 m/s + 1 m jump, drawn in the vehicle's colour
    assert all(z > 0 for z in clip["obj"]["z"])                                                      # every box on the ground (the 21-Oct heights are negative)
    assert clip["focus"] == {"x": 200.5, "y": 0.5} and clip["pet_events"][0]["pet_s"] == 1.2
    html = clip["event_html"]
    assert "Event 3 of 10" in html and "0_1" in html and "0_9" in html and "ONE road user of 2 pieces" in html and "✂ cut 1" in html and "No video exists for 21 Oct" in html
    assert clip["zones"] == [] and clip["n_frames"] == len(clip["frame_t_ms"]) == len(clip["frame_n"]) and sum(clip["frame_n"]) == clip["n_objects"]


def test_a_cut_outside_the_clip_is_listed_but_not_drawn(merged):
    clip = es.build_event_clip(merged, event_at(80.0), 1, 1, POSE)                                    # the cut at 40 s is 40 s before this event
    assert clip["cuts"] == [] and "outside this clip" in clip["event_html"]


def test_page_is_built_from_the_clip(merged, tmp_path):
    clip = es.build_event_clip(merged, event_at(40.0), 1, 1, POSE)
    (tmp_path / "clip_ev.json").write_text(json.dumps(clip))
    (tmp_path / "osm_k305.json").write_text(json.dumps({"buildings": []}))
    (tmp_path / "osm_tiles_k305.png").write_bytes(b"\\x89PNG")
    (tmp_path / "osm_tiles_k305.json").write_text(json.dumps({"east_min": 0, "east_max": 1, "north_min": 0, "north_max": 1}))
    out = builder.build_html(tmp_path / "clip_ev.json", pose=POSE, out_path=tmp_path / "p.html")
    html = out.read_text()
    assert "{{" not in html and "class_colors" in html and "EVENT VEHICLE" in html


def test_template_has_the_event_elements():
    text = builder.TEMPLATE.read_text()
    for needle in ('id="t-cuts"', 'id="eventinfo"', "CLIP.cuts", "CLIP.event_html", "CLIP.focus", "CLIP.class_colors"):
        assert needle in text


def test_selection_takes_events_with_merged_users_smallest_pet_first_and_spaced():
    t = pd.Timestamp("2026-10-21 10:00:00", tz="UTC")
    rows = [{"event_time_utc": t + pd.Timedelta(seconds=s), "pet_s": p, "veh_pieces": v, "ped_pieces": q} for s, p, v, q in
            [(0, 3.0, 2, 1), (30, 1.0, 3, 1), (200, 2.0, 1, 1), (400, 2.5, 1, 4), (410, 0.5, 2, 2), (900, 4.0, 1, 2)]]
    sel = es.select_events(pd.DataFrame(rows), n=3)
    # candidates with a merged user: 0.5 s @410 (taken), 1.0 s @30 (taken), 2.5 s @400 (10 s from the 0.5 s event: skipped), 3.0 s @0 (30 s from the 1.0 s event: skipped),
    # 4.0 s @900 (taken). The 2.0 s event at 200 s has no merged user and is never chosen. Result in time order.
    assert list(sel["pet_s"]) == [1.0, 0.5, 4.0]
    gaps = sorted((x - t).total_seconds() for x in sel.event_time_utc)
    assert all(b - a >= es.MIN_EVENT_GAP_S for a, b in zip(gaps, gaps[1:]))                         # at least 2 minutes apart
