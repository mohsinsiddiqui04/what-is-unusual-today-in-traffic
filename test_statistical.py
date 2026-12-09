
import pandas as pd
import pytest

from traffic_anomaly.detection.statistical import (
    detect_statistical_anomalies,
)

from traffic_anomaly.detection.statistical import (
    aggregate_statistical_anomalies,
)


def test_statistical_z_threshold():
    deviations = pd.DataFrame({
        "feature": [
            "traffic_volume",
            "avg_speed_kmh",
            "traffic_volume",
        ],
        "robust_z": [1.2, -4.5, 5.1],
        "deviation": [10, -20, 40],
        "baseline_status": ["ok", "ok", "ok"],
    })

    result = detect_statistical_anomalies(
        deviations, z_threshold=3.5
    )

    assert result["is_anomaly"].tolist() == [
        False, True, True
    ]

    assert result["anomaly_score"].tolist() == [
        1.2, 4.5, 5.1
    ]


def test_zero_mad_threshold():
    deviations = pd.DataFrame({
        "feature": ["stopped_vehicle_count"] * 3,
        "robust_z": [float("nan")] * 3,
        "deviation": [0, 1, 5],
        "baseline_status": ["zero_mad"] * 3,
    })

    result = detect_statistical_anomalies(
        deviations,
        zero_mad_thresholds={
            "stopped_vehicle_count": 3
        },
    )

    assert result["is_anomaly"].tolist() == [
        False, False, True
    ]


def test_missing_baseline_is_unclassified():
    deviations = pd.DataFrame({
        "feature": ["traffic_volume"],
        "robust_z": [float("nan")],
        "deviation": [float("nan")],
        "baseline_status": ["no_baseline"],
    })

    result = detect_statistical_anomalies(deviations)

    assert pd.isna(result.loc[0, "is_anomaly"])
    assert pd.isna(result.loc[0, "anomaly_score"])


def test_invalid_threshold():
    deviations = pd.DataFrame({
        "feature": ["traffic_volume"],
        "robust_z": [1.0],
        "deviation": [5],
        "baseline_status": ["ok"],
    })

    with pytest.raises(ValueError, match="z_threshold"):
        detect_statistical_anomalies(
            deviations, z_threshold=-1
        )


def test_aggregate_statistical_anomalies():
    df = pd.DataFrame({
        "window_start": ["2026-10-26T08:00:00Z"] * 3,
        "window_end": ["2026-10-26T08:05:00Z"] * 3,
        "intersection_id": ["k305"] * 3,
        "source_system": ["newsense"] * 3,
        "region_id": ["intersection"] * 3,
        "feature": [
            "traffic_volume",
            "avg_speed_kmh",
            "stopped_vehicle_count",
        ],
        "is_anomaly": [True, True, False],
        "anomaly_score": [4.2, 3.8, 1.2],
    })

    result = aggregate_statistical_anomalies(df)

    assert len(result) == 1
    assert bool(result.loc[0, "is_anomaly"]) is True
    assert result.loc[0, "anomaly_score"] == 4.2
    assert result.loc[0, "triggered_feature_count"] == 2
    assert result.loc[0, "triggered_features"] == [
        "traffic_volume",
        "avg_speed_kmh",
    ]


def test_aggregate_unknown_flag():
    df = pd.DataFrame({
        "window_start": ["2026-10-26T08:00:00Z"] * 2,
        "window_end": ["2026-10-26T08:05:00Z"] * 2,
        "intersection_id": ["k305"] * 2,
        "source_system": ["newsense"] * 2,
        "region_id": ["intersection"] * 2,
        "feature": ["traffic_volume", "avg_speed_kmh"],
        "is_anomaly": [False, pd.NA],
        "anomaly_score": [1.0, float("nan")],
    })

    result = aggregate_statistical_anomalies(df)

    assert pd.isna(result.loc[0, "is_anomaly"])
    assert result.loc[0, "triggered_feature_count"] == 0


def test_aggregate_normal_window():
    df = pd.DataFrame({
        "window_start": ["2026-10-26T08:00:00Z"] * 2,
        "window_end": ["2026-10-26T08:05:00Z"] * 2,
        "intersection_id": ["k305"] * 2,
        "source_system": ["newsense"] * 2,
        "region_id": ["intersection"] * 2,
        "feature": ["traffic_volume", "avg_speed_kmh"],
        "is_anomaly": [False, False],
        "anomaly_score": [0.8, 1.2],
    })

    result = aggregate_statistical_anomalies(df)

    assert bool(result.loc[0, "is_anomaly"]) is False
    assert result.loc[0, "triggered_feature_count"] == 0
    assert result.loc[0, "triggered_features"] == []
