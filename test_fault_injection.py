
"""Basic synthetic fault-injection tests for PD-03."""

import numpy as np
import pandas as pd

from traffic_anomaly.detection.preprocessing import (
    prepare_model_features,
)


def test_missing_data_fault():
    """Verify missing sensor measurements are excluded."""

    timestamps = pd.date_range(
        "2026-10-26T08:00:00Z",
        periods=3,
        freq="5min",
    )

    # Create three valid traffic observations.
    df = pd.DataFrame({
        "window_start": timestamps,
        "window_end": timestamps + pd.Timedelta(minutes=5),
        "intersection_id": "K305",
        "source_system": "lidar",
        "region_id": "intersection_total",
        "traffic_volume": [50, 60, 55],
        "avg_speed_kmh": [40.0, 35.0, 38.0],
        "stopped_vehicle_count": [3, 5, 4],
    })

    # Inject a fault: the speed sensor stops reporting.
    df.loc[1, "avg_speed_kmh"] = np.nan

    # Run our existing preprocessing.
    prepared, features = prepare_model_features(df)

    # The invalid observation must be excluded.
    assert len(prepared) == 2

    # Remaining observations must contain valid speeds.
    assert prepared["avg_speed_kmh"].notna().all()

    # Our original feature list remains available.
    assert "avg_speed_kmh" in features


def test_stuck_sensor_fault():
    """Verify preprocessing handles repeated sensor values."""

    timestamps = pd.date_range(
        "2026-10-26T08:00:00Z",
        periods=6,
        freq="5min",
    )

    df = pd.DataFrame({
        "window_start": timestamps,
        "window_end": timestamps + pd.Timedelta(minutes=5),
        "intersection_id": "K305",
        "source_system": "lidar",
        "region_id": "intersection_total",
        "traffic_volume": [45, 52, 48, 60, 55, 63],
        "avg_speed_kmh": [40, 38, 42, 35, 37, 39],
        "stopped_vehicle_count": [3, 4, 2, 6, 5, 3],
    })

    # Inject a fault: traffic volume gets stuck at 50.
    df.loc[2:5, "traffic_volume"] = 50

    # Run existing preprocessing.
    prepared, features = prepare_model_features(df)

    # Repeated values are valid numerical measurements.
    assert len(prepared) == 6

    # Verify the injected stuck pattern remains intact.
    assert prepared.loc[2:5, "traffic_volume"].eq(50).all()

    assert "traffic_volume" in features


def test_sensor_drift_fault():
    """Verify preprocessing handles gradually drifting measurements."""

    timestamps = pd.date_range(
        "2026-10-26T08:00:00Z",
        periods=6,
        freq="5min",
    )

    df = pd.DataFrame({
        "window_start": timestamps,
        "window_end": timestamps + pd.Timedelta(minutes=5),
        "intersection_id": "K305",
        "source_system": "lidar",
        "region_id": "intersection_total",
        "traffic_volume": [50] * 6,
        "avg_speed_kmh": [40.0] * 6,
        "stopped_vehicle_count": [3] * 6,
    })

    # Inject sensor drift: reported speed increases gradually.
    df["avg_speed_kmh"] += np.linspace(0, 10, 6)

    # Run existing preprocessing.
    prepared, features = prepare_model_features(df)

    # All observations remain numerically valid.
    assert len(prepared) == 6

    # Verify the gradual drift is preserved.
    assert prepared["avg_speed_kmh"].tolist() == [
        40.0, 42.0, 44.0, 46.0, 48.0, 50.0
    ]

    assert "avg_speed_kmh" in features
