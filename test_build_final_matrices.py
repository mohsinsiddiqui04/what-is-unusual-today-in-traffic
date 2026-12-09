"""Tests of ``scripts/build_final_matrices.py``: which events stand behind the near-miss column."""
import importlib.util

import pandas as pd

from traffic_anomaly import config

_spec = importlib.util.spec_from_file_location("build_final_matrices", config.ROOT / "scripts" / "build_final_matrices.py")
bf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bf)


def test_only_vehicle_pedestrian_events_on_f_zones_up_to_one_second_are_counted():
    rows = [("pedestrian-vehicle", 12, 1.0, "2026-10-29 07:13:50"),      # counts: exactly 1.0 s, in the transition span
            ("pedestrian-vehicle", 23, 0.2, "2026-10-29 06:30:00"),      # counts
            ("pedestrian-vehicle", 12, 1.01, "2026-10-29 06:31:00"),     # PET too long
            ("cyclist-vehicle", 12, 0.5, "2026-10-29 06:32:00"),         # not a pedestrian
            ("pedestrian-vehicle", None, 0.5, "2026-10-29 06:33:00")]    # not on an F zone
    events = pd.DataFrame(rows, columns=["pair_type", "crossing_zone", "pet_s", "event_time_utc"])
    events["event_time_utc"] = pd.to_datetime(events["event_time_utc"], utc=True)
    e = bf.counted_near_misses(events.astype({"crossing_zone": "Int64"}))
    assert e["crossing_zone"].tolist() == [23, 12] and e["pet_s"].tolist() == [0.2, 1.0]
    assert e["frame_transition"].tolist() == [False, True]
    assert e["event_time_local"].tolist() == ["2026-10-29T07:30:00+01:00", "2026-10-29T08:13:50+01:00"]
    assert list(e.columns) == bf.EVENT_COLUMNS
    assert bf.counted_near_misses(events.iloc[2:].astype({"crossing_zone": "Int64"})).empty
