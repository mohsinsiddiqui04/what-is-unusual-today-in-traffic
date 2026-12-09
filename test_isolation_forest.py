
import pandas as pd
import pytest

from traffic_anomaly.detection.isolation_forest import (
    prepare_isolation_forest_matrix,
    prepare_isolation_forest_datasets,
)



def test_wide_feature_matrix():
    deviations = pd.DataFrame({
        "window_start": ["2026-10-26T08:00:00Z"] * 3,
        "window_end": ["2026-10-26T08:05:00Z"] * 3,
        "intersection_id": ["k305"] * 3,
        "source_system": ["newsense"] * 3,
        "region_id": ["intersection_total"] * 3,
        "feature": [
            "traffic_volume",
            "avg_speed_kmh",
            "stopped_vehicle_count",
        ],
        "deviation": [40.0, -20.0, 10.0],
    })

    features = [
        "traffic_volume",
        "avg_speed_kmh",
        "stopped_vehicle_count",
    ]

    result = prepare_isolation_forest_matrix(
        deviations, features
    )

    assert len(result) == 1
    assert result.loc[0, "traffic_volume_dev"] == 40
    assert result.loc[0, "avg_speed_kmh_dev"] == -20
    assert result.loc[0, "stopped_vehicle_count_dev"] == 10


def test_empty_feature_list():
    with pytest.raises(ValueError, match="No features"):
        prepare_isolation_forest_matrix(
            pd.DataFrame(), []
        )

def test_prepare_isolation_forest_datasets():
    identifiers = {
        "window_start": ["2026-10-26T08:00:00Z"] * 3,
        "window_end": ["2026-10-26T08:05:00Z"] * 3,
        "intersection_id": ["k305"] * 3,
        "source_system": ["newsense"] * 3,
        "region_id": ["intersection_total"] * 3,
        "feature": [
            "traffic_volume",
            "avg_speed_kmh",
            "stopped_vehicle_count",
        ],
    }

    train_deviations = pd.DataFrame({
        **identifiers,
        "deviation": [5.0, -2.0, 1.0],
    })

    evaluation_deviations = pd.DataFrame({
        **identifiers,
        "deviation": [40.0, -20.0, 10.0],
    })

    features = [
        "traffic_volume",
        "avg_speed_kmh",
        "stopped_vehicle_count",
    ]

    train_matrix, evaluation_matrix = (
        prepare_isolation_forest_datasets(
            train_deviations,
            evaluation_deviations,
            features,
        )
    )

    assert len(train_matrix) == 1
    assert len(evaluation_matrix) == 1

    assert train_matrix["traffic_volume_dev"].iloc[0] == 5
    assert evaluation_matrix["traffic_volume_dev"].iloc[0] == 40

    assert train_matrix.columns.tolist() == (
        evaluation_matrix.columns.tolist()
    )
