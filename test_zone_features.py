"""Tests for traffic_anomaly.zone_features with a SYNTHETIC zone set and synthetic objects (both sources use this code).

Scene of ``test_loader_aggregated.crossing_frames``: a car drives along +x on y = 0.5 (10 m/s) and a pedestrian crosses at
x = 20.5; the car passes lane zone 2 (x 0..15); the crosswalk zone 12 (x 19..22) is where they meet (PET 0.9 s). Zone 5 is a
second lane zone (x 15..25), used to test the turning-movement rule, which the city-plan zones themselves do not use.
"""
import numpy as np
import pandas as pd
import pytest
from test_loader_aggregated import crossing_frames, frame, obj, steps, write

from conftest import make_zoneset
from traffic_anomaly import config, feature_matrix as fm, near_miss, zone_features as zf

POSE = dict(yaw_deg=0.0, offset_x_m=0.0, offset_y_m=0.0, mirrored=False, provisional=False)
BOXES = {2: (0, -2, 15, 3), 5: (15, -2, 25, 3), 12: (19, -3, 22, 4)}


def build(tmp_path_factory, frames):
    d = tmp_path_factory.mktemp("zf")
    p = write(d, "k305_object_list_2026-10-21_08-10_to_08-14.json", frames)
    return fm.build_dataset([p], d / "tables")


@pytest.fixture(scope="module")
def crossing(tmp_path_factory):
    return build(tmp_path_factory, crossing_frames())


def run(out, zs, pose):
    return fm.build_matrix(out, window_minutes=1, zs=zs, pose=pose)


def test_volume_and_near_miss_per_crosswalk(crossing):
    m, ev, info, excl, det = run(crossing, make_zoneset(BOXES), POSE)
    w0, d0 = m.iloc[0], det.iloc[0]
    assert w0["volume_total"] == 1 and d0["volume_lane_2"] == 1 and d0["volume_lane_3"] == 0   # each vehicle once, in total
    assert d0["volume_lane_5"] == 1                                                            # and once per lane it enters
    assert w0["near_miss_ped_veh_pet_le_1s"] == 1                                             # PET 0.9 s
    assert d0["near_miss_cw12_pet_le_1s"] == 1 and d0["near_miss_cw23_pet_le_1s"] == 0        # per crosswalk
    assert not [c for c in det.columns if c.endswith(("pet_le_3s", "pet_le_5s"))]
    e = ev.iloc[0]
    assert e["crossing_zone"] == 12 and e["crossing_name"] == "z12" and e["vehicle_movement"] == "other"
    assert not [c for c in det.columns if c.startswith(("movement_", "cyclist_"))]            # no such zones in the plan
    assert info["notes"] == {}


def test_a_movement_rule_still_counts_when_one_is_defined(crossing, monkeypatch):
    monkeypatch.setattr(zf, "MOVEMENTS", {"2_to_5": ((2,), (5,)), "3_to_5": ((3,), (5,))})
    m, ev, info, excl, det = run(crossing, make_zoneset(BOXES), POSE)
    assert det.iloc[0]["movement_2_to_5"] == 1 and det.iloc[0]["movement_3_to_5"] == 0
    assert ev.iloc[0]["vehicle_movement"] == "2_to_5"
    assert pd.DataFrame(info["movement_table"]).to_dict("records") == [
        {"crossing_zone": 12, "vehicle_movement": "2_to_5", "le_1s": 1, "le_3s": 1, "le_5s": 1}]


def test_event_outside_every_crossing_is_not_found(crossing):
    """The PET search is limited to the crossing zones, so a crossing that is somewhere else finds nothing."""
    zs = make_zoneset({**BOXES, 12: (50, -3, 53, 4)})
    m, ev, info, excl, det = run(crossing, zs, POSE)
    assert ev.empty and m.iloc[0]["near_miss_ped_veh_pet_le_1s"] == 0


def test_mirrored_pose_gives_the_same_result(crossing):
    """A mirrored sensor frame (x -> -x) with mirrored zones is the same scene: same counts."""
    m, ev, info, excl, det = run(crossing, make_zoneset(BOXES, mirror_x=True), {**POSE, "mirrored": True})
    assert m.iloc[0]["volume_total"] == 1 and m.iloc[0]["near_miss_ped_veh_pet_le_1s"] == 1
    assert det.iloc[0]["volume_lane_2"] == 1 and ev.iloc[0]["crossing_zone"] == 12


def test_provisional_pose_is_marked_in_the_notes(crossing):
    m, ev, info, excl, det = run(crossing, make_zoneset(BOXES), {**POSE, "provisional": True, "source": "test pose"})
    assert "PROVISIONAL" in info["notes"]["zone_features"]


def test_missing_pose_file_is_an_error_not_a_default(crossing):
    with pytest.raises(FileNotFoundError, match="no pose for source"):
        zf.pose_of_source("no_such_source")


def stopped_cars():
    """Four cars drive in at 10 m/s and stop: three in lane 3 (y ~ 0, x = 20, 16, 12), one in lane 4 (y = 5, x = 20)."""
    cars = [(1, 20, 0.0), (2, 16, 0.0), (3, 12, 0.0), (4, 20, 5.0)]
    out = []
    for t in steps(0, 130):                      # 130 s: shorter data is a stray segment for the loader
        o = []
        for tid, stop_x, y in cars:
            x = min(-30 + 10 * t, stop_x)
            o.append(obj(tid, "Car", x, y, vx=10.0 if x < stop_x else 0.0))
        out.append(frame(t, o))
    return out


def test_queue_is_the_largest_number_of_stopped_vehicles_in_one_lane(tmp_path_factory):
    out = build(tmp_path_factory, stopped_cars())
    zs = make_zoneset({3: (0, -2, 40, 2), 4: (0, 3, 40, 7)})
    m, ev, info, excl, det = run(out, zs, POSE)
    w0, d0 = m.iloc[0], det.iloc[0]
    assert d0["queue_lane_3"] == 3 and d0["queue_lane_4"] == 1 and d0["queue_lane_2"] == 0
    assert w0["queue_length_veh"] == 3                       # the largest single lane, NOT 4 (the sum over lanes)
    # estimated metres: the lengths of the queued cars plus the assumed gap per car, per lane
    length = obj(1, "Car", 0, 0)["bounding_box"]["scale"]["x"]
    assert d0["queue_m_lane_3"] == pytest.approx(3 * (length + config.QUEUE_GAP_M), abs=0.01)
    assert d0["queue_m_lane_4"] == pytest.approx(length + config.QUEUE_GAP_M, abs=0.01) and d0["queue_m_lane_2"] == 0
    assert w0["volume_total"] == 4 and d0["volume_lane_3"] == 3 and d0["volume_lane_4"] == 1
    assert w0["stopped_vehicles"] == 4                       # unchanged feature


def test_crossing_comparison_counts_who_passes_first_and_speeds(crossing):
    m, ev, info, excl, det = run(crossing, make_zoneset(BOXES), POSE)
    cmp_ = pd.DataFrame(info["crosswalk_comparison"]).set_index("crossing_zone")
    assert list(cmp_.index) == list(range(12, 24))                                    # the F zones; no bike crossings
    r = cmp_.loc[12]
    assert (r["events_pet_le_1s"], r["events_pet_le_3s"], r["events_pet_le_5s"]) == (1, 1, 1)
    assert r["vehicle_first_n"] == 1 and r["vehicle_first_share"] == 1.0              # the car passed the cell first
    assert r["median_vehicle_speed_kmh"] == pytest.approx(36.0, abs=0.5)              # 10 m/s
    assert r["median_other_speed_kmh"] == pytest.approx(5.04, abs=0.3)                # pedestrian 1.4 m/s
    assert r["median_pet_s"] == pytest.approx(0.9, abs=0.1)
    assert cmp_.loc[23, "events_pet_le_5s"] == 0 and pd.isna(cmp_.loc[23, "median_pet_s"])   # no events: counts 0, medians empty
    assert {"veh_speed_kmh", "other_speed_kmh"} <= set(ev.columns)


def test_note_when_lanes_lie_beyond_the_sensor_range(crossing):
    """The car is seen up to about 80 m from the sensor; lane 2 at x = 150 m is out of range, lane 3 at x = 10 m is not."""
    zs = make_zoneset({**BOXES, 2: (150, -2, 165, 3), 3: (5, -2, 15, 3)})
    m, ev, info, excl, det = run(crossing, zs, POSE)
    note = info["notes"]["sensor_range"]
    assert "lanes [2]" in note and "volumes are incomplete" in note
    m2, ev2, info2, _, _ = run(crossing, make_zoneset(BOXES), POSE)
    assert "sensor_range" not in info2["notes"]                                        # all lanes in range: no note
