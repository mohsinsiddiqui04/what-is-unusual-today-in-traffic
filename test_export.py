
import pandas as pd
import pytest

from traffic_anomaly.detection.export import (
    combine_detector_results,
    export_detector_results,
)


def test_combine_detector_results():
    identifiers = {
        "window_start": [
            pd.Timestamp("2026-10-26T08:00:00Z"),
        ],
        "window_end": [
            pd.Timestamp("2026-10-26T08:05:00Z"),
        ],
        "intersection_id": ["k305"],
        "source_system": ["newsense"],
        "region_id": ["intersection_total"],
    }

    statistical = pd.DataFrame({
        **identifiers,
        "detector": ["statistical"],
        "anomaly_score": [4.2],
        "is_anomaly": [True],
        "triggered_features": [["traffic_volume"]],
    })

    isolation = pd.DataFrame({
        **identifiers,
        "detector": ["isolation_forest"],
        "anomaly_score": [0.08],
        "is_anomaly": [True],
    })

    result = combine_detector_results(
        statistical,
        isolation,
    )

    assert len(result) == 2
    assert set(result["detector"]) == {
        "statistical",
        "isolation_forest",
    }
    assert "triggered_features" not in result.columns
    assert result["is_anomaly"].all()

def test_export_csv(tmp_path):
    """Verify CSV export and reading the file back."""

    results = pd.DataFrame({
        "detector": ["statistical", "isolation_forest"],
        "anomaly_score": [4.2, -0.15],
        "is_anomaly": [True, False],
    })

    output_path = tmp_path / "results.csv"

    export_detector_results(results, output_path)

    assert output_path.exists()

    loaded = pd.read_csv(output_path)

    assert len(loaded) == 2
    assert loaded["detector"].tolist() == [
        "statistical",
        "isolation_forest",
    ]


def test_export_parquet(tmp_path):
    """Verify Parquet export and reading the file back."""

    results = pd.DataFrame({
        "window_start": pd.to_datetime([
            "2026-10-26T08:00:00Z",
            "2026-10-26T08:05:00Z",
        ]),
        "detector": ["statistical", "isolation_forest"],
        "anomaly_score": [4.2, -0.15],
        "is_anomaly": pd.Series(
            [True, pd.NA],
            dtype="boolean",
        ),
    })

    output_path = tmp_path / "results.parquet"

    export_detector_results(results, output_path)

    assert output_path.exists()

    loaded = pd.read_parquet(output_path)

    assert len(loaded) == 2
    assert pd.api.types.is_datetime64_any_dtype(
        loaded["window_start"]
    )

    assert str(loaded["window_start"].dt.tz) == "UTC"

    pd.testing.assert_series_equal(
        loaded["window_start"],
        results["window_start"],
        check_dtype=False,
    )
    assert loaded["is_anomaly"].isna().sum() == 1


def test_unsupported_export_format(tmp_path):
    """Reject unsupported output formats."""

    results = pd.DataFrame({
        "detector": ["statistical"],
    })

    output_path = tmp_path / "results.json"

    with pytest.raises(
        ValueError,
        match="Unsupported export format",
    ):
        export_detector_results(results, output_path)



import numpy as np

from traffic_anomaly.detection.pipeline import (
    run_anomaly_export,
)


def test_anomaly_export_pipeline_end_to_end(tmp_path):
    """Verify both detectors produce consistent CSV and Parquet exports."""

    # Create 14 days of synthetic five-minute traffic observations.
    timestamps = pd.date_range(
        "2026-10-05",
        periods=14 * 288,
        freq="5min",
        tz="Europe/Berlin",
    )

    rng = np.random.default_rng(42)
    n = len(timestamps)

    features = pd.DataFrame({
        "window_start": timestamps,
        "window_end": timestamps + pd.Timedelta(minutes=5),
        "intersection_id": "k305",
        "source_system": "newsense",
        "region_id": "intersection_total",
        "traffic_volume": rng.integers(30, 100, n),
        "avg_speed_kmh": rng.normal(40, 5, n),
        "stopped_vehicle_count": rng.integers(0, 10, n),
    })

    input_path = tmp_path / "features.csv"
    features.to_csv(input_path, index=False)

    csv_path = tmp_path / "output" / "anomalies.csv"
    parquet_path = tmp_path / "output" / "anomalies.parquet"

    # Run both detectors and export their results.
    for path in [csv_path, parquet_path]:
        returned_path = run_anomaly_export(
            input_path,
            path,
            zero_mad_thresholds={"stopped_vehicle_count": 3},
        )

        assert returned_path == path
        assert path.exists()

    # Read both exported files back.
    csv_results = pd.read_csv(
        csv_path,
        parse_dates=["window_start", "window_end"],
    )
    parquet_results = pd.read_parquet(parquet_path)

    expected_columns = [
        "window_start",
        "window_end",
        "intersection_id",
        "source_system",
        "region_id",
        "detector",
        "anomaly_score",
        "is_anomaly",
    ]

    expected_rows = 2 * (n - int(n * 0.7))

    for result in [csv_results, parquet_results]:
        # Verify output schema and row counts.
        assert result.columns.tolist() == expected_columns
        assert len(result) == expected_rows

        assert set(result["detector"]) == {
            "statistical",
            "isolation_forest",
        }

        # One result per detector per observation window.
        assert not result.duplicated(
            subset=expected_columns[:5] + ["detector"]
        ).any()

        # Each evaluation window should have two detector results.
        assert result.groupby(
            expected_columns[:5]
        ).size().eq(2).all()

    # Verify both formats contain the same values.
    pd.testing.assert_frame_equal(
        csv_results,
        parquet_results,
        check_dtype=False,
        check_exact=False,
        rtol=1e-10,
        atol=1e-12,
    )



def test_combined_export_preserves_unknown_decisions(tmp_path):
    """Unknown statistical decisions must remain missing after export."""

    identifiers = {
        "window_start": [
            pd.Timestamp("2026-10-25T08:00:00Z")
        ],
        "window_end": [
            pd.Timestamp("2026-10-25T08:05:00Z")
        ],
        "intersection_id": ["K305"],
        "source_system": ["json_5min_aggregation"],
        "region_id": ["intersection_total"],
    }

    statistical = pd.DataFrame({
        **identifiers,
        "detector": ["statistical"],
        "anomaly_score": [1.5],
        "is_anomaly": pd.Series([pd.NA], dtype="boolean"),
    })

    isolation = pd.DataFrame({
        **identifiers,
        "detector": ["isolation_forest"],
        "anomaly_score": [-0.1],
        "is_anomaly": pd.Series([False], dtype="boolean"),
    })

    # Combine both detector outputs.
    combined = combine_detector_results(
        statistical,
        isolation,
    )

    # Export and read back.
    output_path = tmp_path / "anomalies.parquet"

    export_detector_results(combined, output_path)

    loaded = pd.read_parquet(output_path)

    # Statistical decision must remain unknown.
    statistical_row = loaded[
        loaded["detector"] == "statistical"
    ]

    assert statistical_row["is_anomaly"].isna().all()

    # Isolation Forest decision must remain False.
    isolation_row = loaded[
        loaded["detector"] == "isolation_forest"
    ]

    assert isolation_row["is_anomaly"].eq(False).all()

    assert len(loaded) == 2
