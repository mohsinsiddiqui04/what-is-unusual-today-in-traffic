"""Tests of the road-user pose search of ``scripts/newsense_check.py`` on made-up road users."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from traffic_anomaly import config

_spec = importlib.util.spec_from_file_location("newsense_check", config.ROOT / "scripts" / "newsense_check.py")
nc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nc)
mp = nc.mp


class MadeUpAreas:
    """An L of two one-way roads around (10, -20), nothing symmetric: only one pose can put everything back."""

    def look(self, xy):
        x, y = xy[:, 0], xy[:, 1]
        east = (x > -10) & (x < 40) & (y > -24) & (y < -18)          # drive east (0 rad)
        north = (x > 34) & (x < 40) & (y >= -18) & (y < 15)          # drive north (pi/2)
        lane = np.where(east, 0.0, np.where(north, np.pi / 2, np.nan))
        return east | north, np.zeros(len(xy), bool), np.zeros(len(xy), bool), lane


class MadeUpUsers:
    """Vehicles on the two roads and people on the footway south and west of them, written in a turned and shifted frame."""

    def __init__(self, pose):
        rng = np.random.default_rng(1)
        n = 4000
        east = np.column_stack([rng.uniform(-9, 33, n), rng.uniform(-23, -19, n)])
        north = np.column_stack([rng.uniform(35, 39, n), rng.uniform(-17, 14, n)])
        walk = np.vstack([np.column_stack([rng.uniform(-9, 41.5, n), rng.uniform(-27, -24.5, n)]),
                          np.column_stack([rng.uniform(40.5, 43, n), rng.uniform(-24, 14, n)])])
        back = np.linalg.inv(mp.turn(pose["yaw_deg"], pose["mirrored"]))
        shift = np.array([pose["offset_x_m"], pose["offset_y_m"]])
        xy = (np.vstack([east, north]) - shift) @ back.T
        vel = np.vstack([np.tile([8.0, 0.0], (n, 1)), np.tile([0.0, 8.0], (n, 1))]) @ back.T
        self.vehicles = pd.DataFrame(np.column_stack([xy, vel]), columns=["pos_x", "pos_y", "vel_x", "vel_y"])
        self.vehicle_codes = np.repeat(np.arange(80), 100)
        self.people = pd.DataFrame((walk - shift) @ back.T, columns=["pos_x", "pos_y"])


@pytest.mark.parametrize("truth", [mp.make_pose(185.0, -5.0, -12.8, False), mp.make_pose(52.0, 14.5, 7.0, True)])
def test_search_recovers_a_known_pose(truth):
    best = nc.search(MadeUpUsers(truth), MadeUpAreas(), n=1)[0]
    assert best["mirrored"] == truth["mirrored"]
    assert abs((best["yaw_deg"] - truth["yaw_deg"] + 180) % 360 - 180) < 2.0
    probe = np.array([[10.0, -5.0]])
    assert np.hypot(*(mp.to_map(probe, best) - mp.to_map(probe, truth))[0]) < 1.5
