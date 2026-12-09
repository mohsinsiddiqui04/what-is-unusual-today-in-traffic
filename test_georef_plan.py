"""Tests of the plan placement (scripts/georef_plan.py): pure geometry and the committed control points; no data needed."""
import importlib.util
import json

import numpy as np
import pytest

from traffic_anomaly import config

spec_ = importlib.util.spec_from_file_location("georef_plan", config.ROOT / "scripts" / "georef_plan.py")
gp = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(gp)


def truth(turn_deg=-38.0, scale=0.026, shift=(5.0, -7.0)):
    """Plan pixels (y down) -> map metres (y up) with a known turn, scale and shift."""
    c, s = np.cos(np.radians(turn_deg)), np.sin(np.radians(turn_deg))
    return np.c_[scale * np.array([[c, s], [s, -c]]), shift]


def test_fit_recovers_a_known_similarity():
    px = np.array([[100.0, 200], [900, 250], [400, 800], [700, 600]])
    assert gp.fit_similarity(px, gp.apply(truth(), px)) == pytest.approx(truth(), abs=1e-9)


def test_fit_never_mirrors():
    px = np.array([[100.0, 200], [900, 250], [400, 800], [700, 600]])
    mirrored = gp.apply(truth(), px) * [-1, 1]
    a = gp.fit_similarity(px, mirrored)
    assert np.linalg.det(a[:, :2]) < 0                                   # y down -> y up is the only flip
    assert np.abs(gp.apply(a, px) - mirrored).max() > 1.0


def test_photo_pixels_and_metres_are_inverse():
    spec = {"half_width_m": 150.0, "size_px": 1500}
    assert gp.photo_to_map([[0, 0], [750, 750]], spec) == pytest.approx(np.array([[-150, 150], [0, 0]]))
    assert gp.map_to_photo(gp.photo_to_map([[123.4, 987.6]], spec), spec) == pytest.approx(np.array([[123.4, 987.6]]))


def test_committed_control_points_meet_the_target():
    s = json.loads(gp.POINTS_FILE.read_text())
    pts = s["fit_points"]
    a = gp.fit_similarity([p["plan_px"] for p in pts], gp.photo_to_map([p["photo_px"] for p in pts], s["photo"]))
    table = gp.residual_table(a, pts, s["photo"], "fit")
    assert len(pts) >= 6 and np.sqrt(np.mean(table.residual_m ** 2)) <= 1.0
    assert abs(gp.describe(a, s["plan"])["scale_difference_pct"]) < 2.0       # independent of the photo: the plan's scale bar
    assert np.sqrt(np.mean(gp.leave_one_out(pts, s["photo"]) ** 2)) <= 1.0
