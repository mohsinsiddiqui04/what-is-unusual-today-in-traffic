"""Tests of the movement search (scripts/check_movement.py): the turn shape and the two levels of entry-lane evidence."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from traffic_anomaly import config

spec = importlib.util.spec_from_file_location("check_movement", config.ROOT / "scripts" / "check_movement.py")
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)


def velocities(headings_deg, speed=6.0):
    h = np.radians(headings_deg)
    return pd.DataFrame({"vel_x": speed * np.cos(h), "vel_y": speed * np.sin(h)})


def test_turn_shape_right_is_clockwise_and_two_bends_are_both_seen():
    assert cm.turn_of(velocities(np.linspace(0, -90, 60)))[0] == "right"
    assert cm.turn_of(velocities(np.linspace(0, 90, 60)))[0] == "left"
    assert cm.turn_of(velocities(np.linspace(100, 115, 60)))[0] == "straight"
    both = np.r_[np.linspace(0, 90, 50), np.linspace(90, 10, 50)]
    assert cm.turn_of(velocities(both))[0] == "left and right"
    assert cm.turn_of(velocities(np.zeros(40), speed=0.2))[0] == "standing / too short"


def test_turn_shape_does_not_depend_on_where_the_path_lies():
    h = np.linspace(170, 270, 60)                     # crosses the +-180 degree jump
    assert cm.turn_of(velocities(h))[0] == cm.turn_of(velocities(h + 88.4))[0] == "left"


@pytest.mark.parametrize("y, lane", [(1950, "D11.1"), (2070, "D5.2"), (2195, "D5.1"), (2262, "D5.1"), (2300, ""), (1840, "")])
def test_lane_of_a_track_first_seen_past_k5(y, lane):
    plan = cm.Plan.__new__(cm.Plan)                   # the rule uses plan pixels only
    p = np.c_[np.linspace(3500, 3600, 20), np.full(20, float(y))]
    assert cm.Plan.lane_past_k5(plan, p, np.zeros(20), np.full(20, 5.0)) == lane


def test_lane_past_k5_needs_the_right_place_and_direction():
    plan = cm.Plan.__new__(cm.Plan)
    at = lambda x: np.c_[np.linspace(x, x + 100, 20), np.full(20, 2195.0)]
    assert cm.Plan.lane_past_k5(plan, at(4200), np.zeros(20), np.full(20, 5.0)) == ""          # too far into the junction
    assert cm.Plan.lane_past_k5(plan, at(3500), np.full(20, 180.0), np.full(20, 5.0)) == ""    # driving the other way
    assert cm.Plan.lane_past_k5(plan, at(3500), np.zeros(20), np.full(20, 0.5)) == ""          # standing


def test_movement_can_be_limited_to_one_level_of_evidence():
    row = {"entry_arm": cm.PARK, "entry_lane": "D5.1", "exit_arm": cm.RING34, "entry_basis": cm.PAST_K5}
    assert cm.is_movement(row) and cm.is_movement(row, cm.PAST_K5) and not cm.is_movement(row, cm.SEEN)
    assert not cm.is_movement({**row, "entry_lane": "D5.2"})
