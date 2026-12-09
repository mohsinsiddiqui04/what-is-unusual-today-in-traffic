
import pandas as pd
import pytest

from traffic_anomaly.detection.evaluation import (
    compare_detector_predictions,
    evaluate_detector,
)


def make_results(flags):
    timestamps = pd.date_range(
        "2026-10-26",
        periods=len(flags),
        freq="5min",
        tz="UTC",
    )

    return pd.DataFrame({
        "window_start": timestamps,
        "window_end": timestamps + pd.Timedelta(minutes=5),
        "intersection_id": "k305",
        "source_system": "newsense",
        "region_id": "intersection_total",
        "is_anomaly": flags,
    })


def test_detector_overlap():
    statistical = make_results([True, False, True, False])
    isolation = make_results([True, True, False, False])

    result = compare_detector_predictions(
        statistical,
        isolation,
    )

    assert result["both_anomaly"].sum() == 1
    assert result["statistical_only"].sum() == 1
    assert result["isolation_forest_only"].sum() == 1


def test_different_windows_rejected():
    statistical = make_results([True, False])
    isolation = make_results([True, False])

    isolation.loc[1, "window_start"] += pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="different observation windows"):
        compare_detector_predictions(
            statistical,
            isolation,
        )


def test_duplicate_windows_rejected():
    statistical = make_results([True, False])
    isolation = make_results([True, False])

    statistical.loc[1, "window_start"] = statistical.loc[0, "window_start"]
    statistical.loc[1, "window_end"] = statistical.loc[0, "window_end"]

    with pytest.raises(ValueError, match="duplicate windows"):
        compare_detector_predictions(
            statistical,
            isolation,
        )


def test_evaluate_detector():
    predictions = make_results([
        True, True, False, False
    ])

    labels = predictions.drop(
        columns="is_anomaly"
    ).copy()

    labels["injected_anomaly"] = [
        True, False, True, False
    ]

    metrics = evaluate_detector(
        predictions,
        labels,
    )

    assert metrics["total_windows"] == 4
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_negatives"] == 1

    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1_score"] == 0.5
