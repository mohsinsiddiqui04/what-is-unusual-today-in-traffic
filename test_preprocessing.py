
import pandas as pd
import pytest

from traffic_anomaly.detection.preprocessing import validate_feature_table

from traffic_anomaly.detection.preprocessing import add_time_context

from traffic_anomaly.detection.preprocessing import fit_context_baselines

from traffic_anomaly.detection.preprocessing import transform_context_features
from traffic_anomaly.detection.preprocessing import fit_fallback_baselines


@pytest.fixture
def sample_features():
    return pd.DataFrame({
        "window_start": [
            "2026-10-21T08:00:00+02:00",
            "2026-10-21T08:05:00+02:00",
        ],
        "window_end": [
            "2026-10-21T08:05:00+02:00",
            "2026-10-21T08:10:00+02:00",
        ],
        "intersection_id": ["k305", "k305"],
        "source_system": ["newsense", "newsense"],
        "region_id": ["intersection", "intersection"],
        "traffic_volume": [30, 35],
        "avg_speed_kmh": [40.0, 38.0],
        "stopped_vehicle_count": [5, 6],
    })


def test_valid_features(sample_features):
    result = validate_feature_table(sample_features)
    assert len(result) == 2
    assert pd.api.types.is_datetime64_any_dtype(result["window_start"])


def test_missing_column(sample_features):
    df = sample_features.drop(columns=["traffic_volume"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_feature_table(df)


def test_negative_volume(sample_features):
    df = sample_features.copy()
    df.loc[0, "traffic_volume"] = -5

    with pytest.raises(ValueError, match="Negative values"):
        validate_feature_table(df)


def test_duplicate_windows(sample_features):
    df = pd.concat([sample_features, sample_features.iloc[[0]]])

    with pytest.raises(ValueError, match="Duplicate"):
        validate_feature_table(df)


from traffic_anomaly.detection.preprocessing import prepare_model_features


def test_selects_core_features(sample_features):
    prepared, features = prepare_model_features(sample_features)

    assert features == [
        "traffic_volume",
        "avg_speed_kmh",
        "stopped_vehicle_count",
    ]

    assert len(prepared) == 2


def test_excludes_missing_core_values(sample_features):
    df = sample_features.copy()

    df.loc[0, "avg_speed_kmh"] = None

    prepared, features = prepare_model_features(df)

    assert len(prepared) == 1
    assert prepared.iloc[0]["traffic_volume"] == 35


def test_excludes_unavailable_optional_features(sample_features):
    df = sample_features.copy()

    df["max_queue_vehicle_count"] = [None, None]
    df["near_miss_count"] = [None, None]

    prepared, features = prepare_model_features(df)

    assert "max_queue_vehicle_count" not in features
    assert "near_miss_count" not in features
    assert len(prepared) == 2


def test_weekday_context(sample_features):
    result = add_time_context(sample_features)

    # October 21, 2026 is a Wednesday.
    assert result.loc[0, "hour_of_day"] == 8
    assert result.loc[0, "day_of_week"] == 2
    assert result.loc[0, "day_type"] == "weekday"


def test_weekend_context(sample_features):
    df = sample_features.copy()

    # Sunday, October 25, 2026 at 08:00 German local time.
    df.loc[0, "window_start"] = "2026-10-25T08:00:00+01:00"

    result = add_time_context(df)

    assert result.loc[0, "hour_of_day"] == 8
    assert result.loc[0, "day_of_week"] == 6
    assert result.loc[0, "day_type"] == "weekend"


def test_daylight_saving_transition(sample_features):
    df = sample_features.copy()

    # These are two different instants on the DST-change Sunday.
    # The local clock shows 02:30 twice, with different offsets.
    df.loc[0, "window_start"] = "2026-10-25T02:30:00+02:00"
    df.loc[1, "window_start"] = "2026-10-25T02:30:00+01:00"

    result = add_time_context(df)

    assert result["hour_of_day"].tolist() == [2, 2]
    assert result["day_type"].tolist() == ["weekend", "weekend"]

    # They must still be distinguishable as UTC instants.
    utc_times = pd.to_datetime(
        df["window_start"], utc=True
    )

    assert utc_times.iloc[0] != utc_times.iloc[1]



from traffic_anomaly.detection.preprocessing import split_train_evaluation


def test_chronological_split(sample_features):
    train, evaluation = split_train_evaluation(
        sample_features, train_ratio=0.5
    )

    assert len(train) == 1
    assert len(evaluation) == 1

    assert train["window_start"].max() < evaluation["window_start"].min()


def test_same_timestamp_stays_together(sample_features):
    df = sample_features.copy()

    extra = df.iloc[[0]].copy()
    extra["region_id"] = "north"

    df = pd.concat([df, extra], ignore_index=True)

    train, evaluation = split_train_evaluation(df, train_ratio=0.5)

    assert len(train) == 2
    assert len(evaluation) == 1


def test_invalid_train_ratio(sample_features):
    with pytest.raises(ValueError, match="train_ratio"):
        split_train_evaluation(sample_features, train_ratio=1.0)



def test_context_baseline_median_and_mad():
    df = pd.DataFrame({
        "window_start": [
            "2026-10-21T08:00:00+02:00",
            "2026-10-22T08:00:00+02:00",
            "2026-10-23T08:00:00+02:00",
        ],
        "intersection_id": ["k305"] * 3,
        "source_system": ["newsense"] * 3,
        "region_id": ["intersection"] * 3,
        "traffic_volume": [70, 80, 100],
    })

    baselines = fit_context_baselines(
        df, selected_features=["traffic_volume"], min_days=3
    )

    assert len(baselines) == 1
    assert baselines.iloc[0]["median"] == 80
    assert baselines.iloc[0]["mad"] == 10
    assert baselines.iloc[0]["distinct_days"] == 3


def test_insufficient_historical_days():
    df = pd.DataFrame({
        "window_start": [
            "2026-10-21T08:00:00+02:00",
            "2026-10-22T08:00:00+02:00",
        ],
        "intersection_id": ["k305"] * 2,
        "source_system": ["newsense"] * 2,
        "region_id": ["intersection"] * 2,
        "traffic_volume": [70, 80],
    })

    baselines = fit_context_baselines(
        df, selected_features=["traffic_volume"], min_days=3
    )

    assert baselines.empty



def test_context_deviation():
    train_df = pd.DataFrame({
        "window_start": [
            "2026-10-21T08:00:00+02:00",
            "2026-10-22T08:00:00+02:00",
            "2026-10-23T08:00:00+02:00",
        ],
        "intersection_id": ["k305"] * 3,
        "source_system": ["newsense"] * 3,
        "region_id": ["intersection"] * 3,
        "traffic_volume": [70, 80, 90],
    })

    baselines = fit_context_baselines(
        train_df, ["traffic_volume"], min_days=3
    )

    evaluation_df = pd.DataFrame({
        "window_start": ["2026-10-26T08:15:00+01:00"],
        "window_end": ["2026-10-26T08:20:00+01:00"],
        "intersection_id": ["k305"],
        "source_system": ["newsense"],
        "region_id": ["intersection"],
        "traffic_volume": [120],
    })

    result = transform_context_features(
        evaluation_df, baselines, ["traffic_volume"]
    )

    assert len(result) == 1
    assert result.loc[0, "median"] == 80
    assert result.loc[0, "mad"] == 10
    assert result.loc[0, "deviation"] == 40
    assert result.loc[0, "robust_z"] == pytest.approx(
        40 / (1.4826 * 10)
    )
    assert result.loc[0, "baseline_status"] == "ok"


def test_context_without_baseline():
    evaluation_df = pd.DataFrame({
        "window_start": ["2026-10-25T08:00:00+01:00"],
        "window_end": ["2026-10-25T08:05:00+01:00"],
        "intersection_id": ["k305"],
        "source_system": ["newsense"],
        "region_id": ["intersection"],
        "traffic_volume": [120],
    })

    baselines = pd.DataFrame(columns=[
        "intersection_id", "source_system", "region_id",
        "day_type", "hour_of_day", "feature",
        "median", "mad",
    ])

    result = transform_context_features(
        evaluation_df, baselines, ["traffic_volume"]
    )

    assert result.loc[0, "baseline_status"] == "no_baseline"
    assert pd.isna(result.loc[0, "robust_z"])


def test_zero_mad():
    evaluation_df = pd.DataFrame({
        "window_start": ["2026-10-26T08:00:00+01:00"],
        "window_end": ["2026-10-26T08:05:00+01:00"],
        "intersection_id": ["k305"],
        "source_system": ["newsense"],
        "region_id": ["intersection"],
        "traffic_volume": [120],
    })

    baselines = pd.DataFrame([{
        "intersection_id": "k305",
        "source_system": "newsense",
        "region_id": "intersection",
        "day_type": "weekday",
        "hour_of_day": 8,
        "feature": "traffic_volume",
        "median": 80.0,
        "mad": 0.0,
    }])

    result = transform_context_features(
        evaluation_df, baselines, ["traffic_volume"]
    )

    assert result.loc[0, "deviation"] == 40
    assert result.loc[0, "baseline_status"] == "zero_mad"
    assert pd.isna(result.loc[0, "robust_z"])


def test_fallback_baseline_combines_day_types():
    df = pd.DataFrame({
        "window_start": [
            "2026-10-21T08:00:00+02:00",  # Wednesday
            "2026-10-22T08:00:00+02:00",  # Thursday
            "2026-10-25T08:00:00+01:00",  # Sunday
        ],
        "intersection_id": ["k305"] * 3,
        "source_system": ["newsense"] * 3,
        "region_id": ["intersection"] * 3,
        "traffic_volume": [70, 80, 30],
    })

    result = fit_fallback_baselines(
        df,
        selected_features=["traffic_volume"],
        min_days=3,
    )

    assert len(result) == 1
    assert result.loc[0, "median"] == 70
    assert result.loc[0, "mad"] == 10
    assert result.loc[0, "distinct_days"] == 3

    # Fallback does not separate weekday/weekend.
    assert "day_type" not in result.columns



def test_uses_fallback_when_exact_baseline_missing():
    evaluation_df = pd.DataFrame({
        "window_start": ["2026-10-25T08:00:00+01:00"],
        "window_end": ["2026-10-25T08:05:00+01:00"],
        "intersection_id": ["k305"],
        "source_system": ["newsense"],
        "region_id": ["intersection"],
        "traffic_volume": [40],
    })

    # Empty exact-context baseline.
    baselines = pd.DataFrame(columns=[
        "intersection_id", "source_system", "region_id",
        "day_type", "hour_of_day", "feature",
        "median", "mad",
    ])

    # Available broader baseline.
    fallback_baselines = pd.DataFrame([{
        "intersection_id": "k305",
        "source_system": "newsense",
        "region_id": "intersection",
        "hour_of_day": 8,
        "feature": "traffic_volume",
        "median": 75.0,
        "mad": 10.0,
    }])

    result = transform_context_features(
        evaluation_df,
        baselines,
        ["traffic_volume"],
        fallback_baselines=fallback_baselines,
    )

    assert result.loc[0, "baseline_source"] == "fallback"
    assert result.loc[0, "median"] == 75
    assert result.loc[0, "mad"] == 10
    assert result.loc[0, "deviation"] == -35
    assert result.loc[0, "baseline_status"] == "ok"


def test_exact_baseline_takes_priority():
    evaluation_df = pd.DataFrame({
        "window_start": ["2026-10-26T08:00:00+01:00"],
        "window_end": ["2026-10-26T08:05:00+01:00"],
        "intersection_id": ["k305"],
        "source_system": ["newsense"],
        "region_id": ["intersection"],
        "traffic_volume": [120],
    })

    # Exact weekday baseline.
    baselines = pd.DataFrame([{
        "intersection_id": "k305",
        "source_system": "newsense",
        "region_id": "intersection",
        "day_type": "weekday",
        "hour_of_day": 8,
        "feature": "traffic_volume",
        "median": 80.0,
        "mad": 10.0,
    }])

    # Broader baseline for hour 8.
    fallback_baselines = pd.DataFrame([{
        "intersection_id": "k305",
        "source_system": "newsense",
        "region_id": "intersection",
        "hour_of_day": 8,
        "feature": "traffic_volume",
        "median": 60.0,
        "mad": 15.0,
    }])

    result = transform_context_features(
        evaluation_df,
        baselines,
        ["traffic_volume"],
        fallback_baselines=fallback_baselines,
    )

    assert result.loc[0, "baseline_source"] == "exact"
    assert result.loc[0, "median"] == 80.0
    assert result.loc[0, "mad"] == 10.0
    assert result.loc[0, "deviation"] == 40.0
    assert result.loc[0, "baseline_status"] == "ok"


def test_zero_mad_with_changed_observation():
    evaluation_df = pd.DataFrame({
        "window_start": ["2026-10-26T08:00:00+01:00"],
        "window_end": ["2026-10-26T08:05:00+01:00"],
        "intersection_id": ["k305"],
        "source_system": ["newsense"],
        "region_id": ["intersection"],
        "stopped_vehicle_count": [15],
    })

    baselines = pd.DataFrame([{
        "intersection_id": "k305",
        "source_system": "newsense",
        "region_id": "intersection",
        "day_type": "weekday",
        "hour_of_day": 8,
        "feature": "stopped_vehicle_count",
        "median": 0.0,
        "mad": 0.0,
    }])

    result = transform_context_features(
        evaluation_df,
        baselines,
        ["stopped_vehicle_count"],
    )

    assert result.loc[0, "baseline_status"] == "zero_mad"
    assert result.loc[0, "deviation"] == 15
    assert result.loc[0, "zero_mad_change"]
    assert pd.isna(result.loc[0, "robust_z"])


def test_zero_mad_without_change():
    evaluation_df = pd.DataFrame({
        "window_start": ["2026-10-26T08:00:00+01:00"],
        "window_end": ["2026-10-26T08:05:00+01:00"],
        "intersection_id": ["k305"],
        "source_system": ["newsense"],
        "region_id": ["intersection"],
        "stopped_vehicle_count": [0],
    })

    baselines = pd.DataFrame([{
        "intersection_id": "k305",
        "source_system": "newsense",
        "region_id": "intersection",
        "day_type": "weekday",
        "hour_of_day": 8,
        "feature": "stopped_vehicle_count",
        "median": 0.0,
        "mad": 0.0,
    }])

    result = transform_context_features(
        evaluation_df,
        baselines,
        ["stopped_vehicle_count"],
    )

    assert result.loc[0, "baseline_status"] == "zero_mad"
    assert result.loc[0, "deviation"] == 0
    assert not result.loc[0, "zero_mad_change"]
    assert pd.isna(result.loc[0, "robust_z"])


def test_empty_feature_table_rejected(sample_features):
    empty_df = sample_features.iloc[0:0].copy()

    with pytest.raises(ValueError, match="Feature table is empty"):
        validate_feature_table(empty_df)


def test_missing_window_end_rejected(sample_features):
    df = sample_features.copy()
    df.loc[0, "window_end"] = None

    with pytest.raises(ValueError, match="Missing window timestamps"):
        validate_feature_table(df)

