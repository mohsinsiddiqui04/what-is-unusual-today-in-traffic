
import pandas as pd

from traffic_anomaly.viz.anomaly_data import (
    load_visualization_data,
)


def test_load_visualization_data(tmp_path):
    identifiers = {
        "window_start": ["2026-10-25T08:00:00Z"],
        "window_end": ["2026-10-25T08:05:00Z"],
        "intersection_id": ["K305"],
        "source_system": ["json_5min_aggregation"],
        "region_id": ["intersection_total"],
    }

    features = pd.DataFrame({
        **identifiers,
        "traffic_volume": [80],
        "avg_speed_kmh": [35.0],
        "stopped_vehicle_count": [5],
        "max_queue_vehicle_count": [7],
    })

    anomalies = pd.DataFrame({
        **{
            key: values * 2
            for key, values in identifiers.items()
        },
        "detector": ["statistical", "isolation_forest"],
        "anomaly_score": [4.2, -0.1],
        "is_anomaly": pd.Series(
            [pd.NA, False],
            dtype="boolean",
        ),
    })

    feature_path = tmp_path / "features.csv"
    anomaly_path = tmp_path / "anomalies.parquet"

    features.to_csv(feature_path, index=False)
    anomalies.to_parquet(anomaly_path, index=False)

    result = load_visualization_data(
        feature_path,
        anomaly_path,
    )

    assert len(result) == 2
    assert result["traffic_volume"].eq(80).all()
    assert result["avg_speed_kmh"].eq(35).all()

    # Unknown decisions must be preserved.
    statistical = result[result["detector"] == "statistical"]
    assert statistical["is_anomaly"].isna().all()
