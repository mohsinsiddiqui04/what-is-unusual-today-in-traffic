"""Tests for traffic_anomaly.near_miss, on small SYNTHETIC scenes (no real data).

Scene: PET zone = box 0..60 m x -20..20 m (LiDAR frame). A car drives along +x on the row y = 0.5 at 10 m/s, a person
walks along +y on the column x = 20.5 at 1.4 m/s. Both centre lines cross in the cell (20, 0). ``scene`` places the
two so that the PET in that cell is (about) the wanted value. Frames are 0.1 s apart like the real data; the PET
resolution is 0.05 s, so the checks allow 0.06 s.
"""
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from traffic_anomaly import features, near_miss as nm

S = 1_000_000
T0 = int(pd.Timestamp("2026-10-29 06:10:00", tz="UTC").timestamp()) * S
ZONE = box(0, -20, 60, 20)
CAR_V, PED_V = 10.0, 1.4                      # m/s
TOL = 0.06


def _track(uid, t0_s, xs, ys, heading=None):
    """Observations of one track, one per 0.1 s starting at t0_s (seconds after T0). Heading default: direction of motion."""
    n = len(xs)
    if heading is None:
        heading = np.degrees(np.arctan2(ys[-1] - ys[0], xs[-1] - xs[0]))
    return pd.DataFrame({"ts_us": T0 + np.round((t0_s + 0.1 * np.arange(n)) * S).astype("int64"), "track_uid": uid,
                         "pos_x": xs, "pos_y": ys, "heading_deg": heading})


def car(uid, t_cell_s, y=0.5, direction=1, x_cell=20.5):
    """Car along x, centre of the cell (20, 0) reached at t_cell_s (direction -1: drives the other way)."""
    t = np.arange(-6.0, 6.0001, 0.1)
    return _track(uid, t_cell_s - 6.0, x_cell + direction * CAR_V * t, np.full(len(t), y))


def person(uid, t_cell_s, x=20.5, y_cell=0.5):
    """Person along +y, centre of the cell (20, 0) reached at t_cell_s."""
    t = np.arange(-6.0, 6.0001, 0.1)
    return _track(uid, t_cell_s - 6.0, np.full(len(t), x), y_cell + PED_V * t)


def road_users(parts, classes):
    """RoadUsers container from observation frames and {uid: dominant_class}."""
    obs = pd.concat(parts).sort_values(["track_uid", "ts_us"], kind="stable").reset_index(drop=True)
    used = pd.DataFrame({"dominant_class": pd.Series(classes)})
    used.index.name = "track_uid"
    tracks = pd.DataFrame({"track_uid": list(classes), "reid_candidate_prev_id": [None] * len(classes)})
    return nm._pack(obs, used, tracks, pd.DataFrame())


def pet_scene(pet_s, car_first=True, car_class="VEHICLE"):
    """Car and person whose PET in the crossing cell is ``pet_s``. Times: the car is in the cell for 0.1 s, the person
    for 2 * 0.5 / 1.4 = 0.714 s, so the centre of the second one is shifted by half of both stays."""
    stay_car, stay_ped = 1.0 / CAR_V, 1.0 / PED_V
    if car_first:
        t_car = 10.0
        t_ped = t_car + stay_car / 2 + pet_s + stay_ped / 2
    else:
        t_ped = 10.0
        t_car = t_ped + stay_ped / 2 + pet_s + stay_car / 2
    return road_users([car("1_car", t_car), person("1_ped", t_ped)], {"1_car": car_class, "1_ped": "PERSON"})


def events_of(ru):
    ev, info = nm.find_events(ru, ZONE)
    return ev, info


# --------------------------------------------------------------------------- #
# pedestrian crossing in front of a car
# --------------------------------------------------------------------------- #
def test_pedestrian_crossing_in_front_of_a_car_is_counted():
    ev, info = events_of(pet_scene(0.9, car_first=False))     # the person crossed first, the car follows 0.9 s later
    assert len(ev) == 1
    e = ev.iloc[0]
    assert e["pair_type"] == "pedestrian-vehicle"
    assert (e["ped_track_uid"], e["veh_track_uid"], e["veh_class"]) == ("1_ped", "1_car", "VEHICLE")
    assert e["vehicle_first"] is False or not e["vehicle_first"]
    assert e["pet_s"] == pytest.approx(0.9, abs=TOL)
    assert (e["cell_x_m"], e["cell_y_m"]) == (20.5, 0.5)


def test_vehicle_first_is_recorded():
    ev, _ = events_of(pet_scene(1.2, car_first=True))
    assert bool(ev.iloc[0]["vehicle_first"]) is True
    assert ev.iloc[0]["pet_s"] == pytest.approx(1.2, abs=TOL)


def test_large_vehicle_counts_as_vehicle():
    ev, _ = events_of(pet_scene(1.0, car_class="LARGE_VEHICLE"))
    assert ev.iloc[0]["pair_type"] == "pedestrian-vehicle" and ev.iloc[0]["veh_class"] == "LARGE_VEHICLE"


# --------------------------------------------------------------------------- #
# side-by-side movement is not a conflict
# --------------------------------------------------------------------------- #
def test_side_by_side_movement_is_not_counted():
    # car along y = 0.3 going +x, person walking -x along y = 0.7: the same cells one after the other (a PET exists),
    # but the centre lines are parallel and never cross.
    t = np.arange(0, 12.0001, 0.1)
    x_car = 5 + CAR_V * t
    x_ped = 35 - PED_V * t * 4          # fast walker, 5.6 m/s, so both pass the same cells within 5 s
    ru = road_users([_track("1_car", 0, x_car, np.full(len(t), 0.3)), _track("1_ped", 0, x_ped, np.full(len(t), 0.7))],
                    {"1_car": "VEHICLE", "1_ped": "PERSON"})
    pairs = nm.pet_pairs(ru, ZONE)
    assert len(pairs) == 1, "the PET search itself must find the pair (otherwise this test proves nothing)"
    ev, info = events_of(ru)
    assert len(ev) == 0 and info["removed_paths_do_not_cross"] == 1


# --------------------------------------------------------------------------- #
# thresholds
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pet, le1, le3, le5", [(0.9, True, True, True), (2.5, False, True, True), (4.9, False, False, True)])
def test_threshold_flags_are_cumulative(pet, le1, le3, le5):
    ev, _ = events_of(pet_scene(pet))
    assert len(ev) == 1
    e = ev.iloc[0]
    assert (bool(e["pet_le_1s"]), bool(e["pet_le_3s"]), bool(e["pet_le_5s"])) == (le1, le3, le5)
    assert e["pet_s"] == pytest.approx(pet, abs=TOL)


def test_pet_above_5_s_is_excluded():
    ev, _ = events_of(pet_scene(5.1))
    assert len(ev) == 0


def test_overlap_is_not_an_event():
    # both in the cell at the same time: PET would be negative
    ev, _ = events_of(road_users([car("1_car", 10.0), person("1_ped", 10.0)], {"1_car": "VEHICLE", "1_ped": "PERSON"}))
    assert len(ev) == 0


# --------------------------------------------------------------------------- #
# cyclists and other pair types stay out of section 1
# --------------------------------------------------------------------------- #
def test_cyclist_never_in_section_1():
    cyc = pet_scene(1.0, car_first=False)                       # person-class ped replaced by a cyclist
    cyc.classes["1_ped"] = "BICYCLE"
    ev, _ = events_of(cyc)
    pv, other = nm.split_events(ev)
    assert len(pv) == 0 and len(other) == 1 and other.iloc[0]["pair_type"] == "cyclist-vehicle"
    o = other.iloc[0]                       # section 2: first = the one that left the cell first (here the cyclist)
    assert (o["first_track_uid"], o["first_class"], o["second_track_uid"], o["second_class"]) == ("1_ped", "BICYCLE", "1_car", "VEHICLE")
    assert "vehicle_first" not in other.columns and "ped_track_uid" not in other.columns


def test_other_pair_types():
    ru = road_users([car("1_a", 10.0), car("1_b", 11.0, y=0.5, direction=-1, x_cell=20.5)], {"1_a": "VEHICLE", "1_b": "LARGE_VEHICLE"})
    ev, _ = events_of(ru)                                       # oncoming on the SAME row: collinear paths intersect
    pv, other = nm.split_events(ev)
    assert len(pv) == 0
    assert list(other["pair_type"]) == ["vehicle-vehicle"]


# --------------------------------------------------------------------------- #
# rules added by the project lead: minimum movement, same direction (other types only), double detection
# --------------------------------------------------------------------------- #
def test_standing_road_user_is_no_conflict_partner():
    # a person that stands (0.05 m jitter) in the crossing cell right after the car has passed it: PET and crossing are
    # fine, but a road user that does not move 1 m is not counted
    t = np.arange(0, 12.0001, 0.1)
    standing = _track("1_ped", 10.5, np.full(len(t), 20.5), 0.5 + 0.05 * np.sin(t * 7), heading=90)
    ru = road_users([car("1_car", 10.0), standing], {"1_car": "VEHICLE", "1_ped": "PERSON"})
    assert len(nm.pet_pairs(ru, ZONE)) == 1
    ev, info = events_of(ru)
    assert len(ev) == 0 and info["removed_min_movement"] == 1 and info["removed_min_movement_ped_veh"] == 1


def test_same_direction_is_removed_for_other_types_only():
    # two vehicles one behind the other on the same row, same direction (heading difference 0): removed
    ev, info = events_of(road_users([car("1_a", 10.0), car("1_b", 11.0)], {"1_a": "VEHICLE", "1_b": "VEHICLE"}))
    assert len(ev) == 0 and info["removed_same_direction_other_types"] == 1 and info["removed_same_direction_other_types_ped_veh"] == 0


def test_same_direction_pedestrian_vehicle_is_kept():
    # a person walking along +x on the car's row, the car overtakes: heading difference 0, but pedestrian-vehicle pairs
    # are never removed by the same-direction rule
    t = np.arange(-6.0, 6.0001, 0.1)
    ped = _track("1_ped", 11.0 - 6.0, 20.5 + PED_V * t, np.full(len(t), 0.5))
    ev, info = events_of(road_users([car("1_car", 10.0), ped], {"1_car": "VEHICLE", "1_ped": "PERSON"}))
    assert info["removed_same_direction_other_types"] == 0
    assert len(ev) == 1 and ev.iloc[0]["pair_type"] == "pedestrian-vehicle"


def test_double_detection_flag():
    t = np.arange(0, 10.0001, 0.1)
    near = road_users([_track("1_a", 0, 10 + 2 * t, np.full(len(t), 0.0)), _track("1_b", 0, 10.5 + 2 * t, np.full(len(t), 0.0))],
                      {"1_a": "VEHICLE", "1_b": "PERSON"})
    far = road_users([_track("1_a", 0, 10 + 2 * t, np.full(len(t), 0.0)), _track("1_b", 0, 10 + 2 * t, np.full(len(t), 3.0))],
                     {"1_a": "VEHICLE", "1_b": "PERSON"})
    rows = lambda ru: (tuple(ru.bounds[0:2]), tuple(ru.bounds[1:3]))
    assert nm.double_detection(near, *rows(near)) is True
    assert nm.double_detection(far, *rows(far)) is False


def test_double_detection_is_only_a_flag():
    ev, _ = events_of(pet_scene(1.0))
    assert bool(ev.iloc[0]["possible_double_detection"]) is False       # two different road users: not flagged
    assert len(ev) == 1


def test_unknown_class_is_not_a_road_user():
    tracks = pd.DataFrame({"track_uid": list("abcdef"), "dominant_class": ["VEHICLE", "PERSON", "BICYCLE", "UNKNOWN", "PROSPECT", "LARGE_VEHICLE"],
                           "is_short": [False, False, False, False, False, True], "is_possible_reid": [False] * 5 + [False]})
    used, excl = nm.select_road_users(tracks)
    assert sorted(used.index) == ["a", "b", "c"]
    assert excl.set_index("exclusion")["tracks_removed_in_order"].sum() == 3
    assert excl.set_index("exclusion").loc["class UNKNOWN", "tracks_removed_in_order"] == 1


def test_short_and_reid_tracks_are_excluded():
    tracks = pd.DataFrame({"track_uid": ["a", "b", "c"], "dominant_class": ["VEHICLE"] * 3, "is_short": [False, True, False],
                           "is_possible_reid": [False, False, True]})
    used, excl = nm.select_road_users(tracks)
    assert list(used.index) == ["a"]


def test_a_pair_where_one_is_the_reid_of_the_other_is_dropped():
    ru = pet_scene(1.0)
    ru.reid_prev = pd.Series({"1_ped": "1_car", "1_car": ""})
    assert len(events_of(ru)[0]) == 0


# --------------------------------------------------------------------------- #
# CSV files
# --------------------------------------------------------------------------- #
def test_csv_files(tmp_path):
    ev = pd.concat([events_of(pet_scene(1.0))[0],
                    events_of(road_users([car("1_a", 10.0), car("1_b", 10.6, direction=-1)], {"1_a": "VEHICLE", "1_b": "VEHICLE"}))[0]], ignore_index=True)
    paths = nm.write_event_csvs(ev, tmp_path)
    comb = paths["combined"].read_text().splitlines()
    assert comb[0].split(",") == nm.EVENT_COLUMNS
    assert sum(line.startswith(nm.SEPARATOR) for line in comb) == 1
    k = [i for i, l in enumerate(comb) if l.startswith(nm.SEPARATOR)][0]
    assert comb[k + 1].split(",") == nm.OTHER_COLUMNS
    assert list(pd.read_csv(paths["ped_veh"]).columns) == nm.EVENT_COLUMNS
    other = pd.read_csv(paths["other"])
    assert list(other.columns) == nm.OTHER_COLUMNS
    assert len(pd.read_csv(paths["ped_veh"])) == k - 1                 # header + k-1 rows before the separator
    assert (other["pair_type"] != "pedestrian-vehicle").all()


def test_refuses_to_write_in_raw(tmp_path):
    from traffic_anomaly import config
    with pytest.raises(ValueError):
        nm.write_event_csvs(pd.DataFrame(columns=nm.OTHER_COLUMNS), config.RAW_DIR / "x")


# --------------------------------------------------------------------------- #
# per-window counts
# --------------------------------------------------------------------------- #
def test_count_per_window_is_cumulative():
    first, last = T0, T0 + 15 * 60 * S - 1                      # 06:10 - 06:25: three 5-minute windows
    grid = features.window_coverage(first, last, nm_empty_gaps(), 5)
    at = lambda sec, pet: dict(event_time_utc=pd.Timestamp(T0 + sec * S, unit="us", tz="UTC"), pet_s=pet)
    rows = [at(10, 0.9), at(20, 2.5), at(30, 4.9), at(400, 0.5)]           # three in window 0, one in window 1
    ev = pd.DataFrame(rows)
    for th in nm.PET_THRESHOLDS_S:
        ev[f"pet_le_{th:g}s"] = ev["pet_s"] <= th
    out = nm.count_per_window(ev, grid)
    assert out["near_miss_ped_veh_pet_le_1s"].tolist() == [1, 1, 0]
    assert out["near_miss_ped_veh_pet_le_3s"].tolist() == [2, 1, 0]
    assert out["near_miss_ped_veh_pet_le_5s"].tolist() == [3, 1, 0]


def nm_empty_gaps():
    return pd.DataFrame({"start_utc": pd.Series(dtype="datetime64[us, UTC]"), "end_utc": pd.Series(dtype="datetime64[us, UTC]")})


def test_data_spanning_more_than_a_day_still_works():
    # the pair search packs cell and time into one integer; a far-away track 30 h later must not break it
    ru = pet_scene(1.0)
    late = person("1_late", 30 * 3600.0)                       # 30 hours after T0
    both = road_users([ru.obs[ru.obs.track_uid == "1_car"], ru.obs[ru.obs.track_uid == "1_ped"], late],
                      {"1_car": "VEHICLE", "1_ped": "PERSON", "1_late": "PERSON"})
    ev, _ = events_of(both)
    assert len(ev) == 1 and ev.iloc[0]["pet_s"] == pytest.approx(1.0, abs=TOL)
