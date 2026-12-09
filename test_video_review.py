"""Tests of the pure parts of video_review (selection); the PET computation itself is covered by the notebook / lane check."""
import numpy as np
import pandas as pd

from traffic_anomaly import video_review as vr


def _cand(n=136):
    rng = np.random.default_rng(0)
    t = pd.Timestamp("2026-10-29 06:10", tz="UTC") + pd.to_timedelta(np.sort(rng.uniform(0, 80 * 60, n)), unit="s")
    return pd.DataFrame({"time_utc": t, "pet_s": rng.uniform(0, 1.5, n)})


def test_pick_events_count_ids_and_time_order():
    ev = vr.pick_events(_cand(), n=20, seed=1)
    assert list(ev["event_id"]) == [f"E{i:02d}" for i in range(1, 21)]
    assert ev["time_utc"].is_monotonic_increasing and ev["time_utc"].is_unique


def test_pick_events_is_reproducible_and_seed_dependent():
    a, b, c = (vr.pick_events(_cand(), 20, s) for s in (1, 1, 2))
    assert a["pet_s"].tolist() == b["pet_s"].tolist()
    assert a["pet_s"].tolist() != c["pet_s"].tolist()


def test_pick_events_spreads_over_time_and_pet():
    cand = _cand()
    ev = vr.pick_events(cand, 20, 1)
    # one event per equal-size time group: the picked times reach into the first and the last group
    assert ev["time_utc"].iloc[0] <= cand["time_utc"].iloc[len(cand) // 20]
    assert ev["time_utc"].iloc[-1] >= cand["time_utc"].iloc[-len(cand) // 20]
    # the PET values cover low and high values (not all in the middle)
    assert ev["pet_s"].min() < 0.3 and ev["pet_s"].max() > 1.2
