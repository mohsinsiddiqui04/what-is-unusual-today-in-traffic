
import pandas as pd

from traffic_anomaly.detection.pipeline import (
    run_statistical_detection,
)


def test_statistical_pipeline_end_to_end(tmp_path):
    """Verify the full statistical detection pipeline."""

    # Generate 14 days of synthetic 5-minute observations.
    timestamps = pd.date_range(
        "2026-10-05",
        periods=14 * 288,
        freq="5min",
        tz="Europe/Berlin",
    )

    df = pd.DataFrame({
        "window_start": timestamps,
        "window_end": timestamps + pd.Timedelta(minutes=5),
        "intersection_id": "k305",
        "source_system": "newsense",
        "region_id": "intersection_total",
        "traffic_volume": 50,
        "avg_speed_kmh": 40.0,
        "stopped_vehicle_count": 2,
    })

    input_path = tmp_path / "synthetic_features.csv"
    df.to_csv(input_path, index=False)

    results = run_statistical_detection(
        input_path,
        train_ratio=0.7,
        min_days=3,
        zero_mad_thresholds={"stopped_vehicle_count": 3},
    )

    # Verify expected outputs exist.
    assert "feature_anomalies" in results
    assert "window_anomalies" in results

    window_results = results["window_anomalies"]

    # One output row per evaluation window.
    assert len(window_results) == len(results["evaluation"])

    # Every result includes essential identifying information.
    required_columns = [
        "window_start",
        "window_end",
        "intersection_id",
        "source_system",
        "region_id",
        "detector",
        "anomaly_score",
        "is_anomaly",
        "triggered_features",
    ]

    assert all(
        column in window_results.columns
        for column in required_columns
    )

    # Constant traffic should not trigger anomalies.
    assert not window_results["is_anomaly"].fillna(False).any()


import numpy as np

from traffic_anomaly.detection.isolation_forest import (
    train_isolation_forest,
    detect_isolation_forest_anomalies,
)


def test_train_isolation_forest():
    """Verify that the model trains successfully."""

    train_matrix = pd.DataFrame({
        "traffic_volume_dev": [1, 2, 3, 4, 5, 6],
        "avg_speed_kmh_dev": [-1, -2, -1, 0, 1, 2],
        "stopped_vehicle_count_dev": [0, 1, 0, 1, 0, 1],
    })

    features = [
        "traffic_volume",
        "avg_speed_kmh",
        "stopped_vehicle_count",
    ]

    scaler, model = train_isolation_forest(
        train_matrix,
        features,
    )

    assert len(model.estimators_) == 100
    assert scaler.n_features_in_ == 3


def test_detect_isolation_forest_anomalies():
    """Verify the detector returns one prediction per window."""

    features = [
        "traffic_volume",
        "avg_speed_kmh",
        "stopped_vehicle_count",
    ]

    train_matrix = pd.DataFrame({
        "traffic_volume_dev": [1, 2, 3, 4, 5, 6],
        "avg_speed_kmh_dev": [-1, -2, -1, 0, 1, 2],
        "stopped_vehicle_count_dev": [0, 1, 0, 1, 0, 1],
    })

    scaler, model = train_isolation_forest(
        train_matrix,
        features,
    )

    evaluation_matrix = pd.DataFrame({
        "window_start": [
            "2026-10-26T08:00:00Z",
            "2026-10-26T08:05:00Z",
        ],
        "window_end": [
            "2026-10-26T08:05:00Z",
            "2026-10-26T08:10:00Z",
        ],
        "intersection_id": ["k305", "k305"],
        "source_system": ["newsense", "newsense"],
        "region_id": ["intersection_total", "intersection_total"],
        "traffic_volume_dev": [2.0, 100.0],
        "avg_speed_kmh_dev": [-1.0, -50.0],
        "stopped_vehicle_count_dev": [0.0, 30.0],
    })

    result = detect_isolation_forest_anomalies(
        evaluation_matrix,
        features,
        scaler,
        model,
    )

    assert len(result) == 2
    assert (result["detector"] == "isolation_forest").all()

    assert result["is_anomaly"].dtype == bool

    assert np.isfinite(result["anomaly_score"]).all()

    # Higher scores indicate more anomalous observations.
    assert result.loc[1, "anomaly_score"] > result.loc[0, "anomaly_score"]
