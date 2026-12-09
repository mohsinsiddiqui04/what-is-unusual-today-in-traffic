
import pandas as pd

from traffic_anomaly.viz.anomaly_scores import (
    plot_detector_scores,
)


def test_plot_detector_scores(tmp_path):
    """Check that both detector scores can be plotted."""

    timestamps = pd.date_range(
        "2026-10-25",
        periods=2,
        freq="5min",
        tz="UTC",
    )

    df = pd.DataFrame({
        "window_start": list(timestamps) * 2,
        "intersection_id": ["K305"] * 4,
        "detector": [
            "statistical",
            "statistical",
            "isolation_forest",
            "isolation_forest",
        ],
        "anomaly_score": [4.5, 2.0, 0.1, -0.1],
        "is_anomaly": pd.Series(
            [True, pd.NA, True, False],
            dtype="boolean",
        ),
    })

    input_file = tmp_path / "anomalies.parquet"
    output_file = tmp_path / "scores.png"

    df.to_parquet(input_file)

    result = plot_detector_scores(
        input_file,
        output_file,
    )

    assert result.exists()
    assert result.stat().st_size > 0
