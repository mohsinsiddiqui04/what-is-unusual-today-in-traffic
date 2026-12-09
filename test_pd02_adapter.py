"""Tests for PD-02 (Nov 23 feature_matrix) to PD-03 adapter."""
import pandas as pd
import pytest

from traffic_anomaly.detection.pd02_adapter import (
    adapt_pd02_features,
    convert_pd02_files,
)


def fixture_matrix():
    return pd.DataFrame({
        "intersection_id": ["K305", "K305"],
        "window_start_utc": ["2026-10-21T08:00:00Z", "2026-10-21T08:05:00Z"],
        "window_end_utc": ["2026-10-21T08:05:00Z", "2026-10-21T08:10:00Z"],
        "coverage_ratio": [1.0, 0.25],
        "is_low_coverage": [False, True],
        "volume_total": [12, 99],
        "avg_speed_kmh": [25.2, 99.0],
        "stopped_vehicles": [4, 99],
        "queue_length_veh": [2, 99],
        "near_miss_ped_veh_pet_le_1s": [0, 99],
        "near_miss_ped_veh_pet_le_3s": [1, 99],
        "near_miss_ped_veh_pet_le_5s": [2, 99],
    })


def test_current_matrix_mapping_and_coverage():
    original = fixture_matrix()
    result = adapt_pd02_features(original, source_system="json_5min_aggregation")
    assert len(result) == 2
    assert result.loc[0, "traffic_volume"] == 12
    assert result.loc[0, "stopped_vehicle_count"] == 4
    assert result.loc[0, "max_queue_vehicle_count"] == 2
    assert result.loc[0, "near_miss_ped_veh_pet_le_3s"] == 1
    assert result.loc[0, "source_system"] == "json_5min_aggregation"
    assert result.loc[0, "region_id"] == "intersection_total"
    assert result.loc[0, "window_start"].tzinfo is not None
    assert result.loc[1, "is_low_coverage"]
    assert pd.isna(result.loc[1, "traffic_volume"])
    assert pd.isna(result.loc[1, "max_queue_vehicle_count"])
    assert pd.isna(result.loc[1, "near_miss_ped_veh_pet_le_3s"])
    assert original.loc[1, "volume_total"] == 99


def test_pd03_validation_accepts_adapted_data():
    from traffic_anomaly.detection.preprocessing import validate_feature_table
    result = adapt_pd02_features(fixture_matrix(), source_system="lidar")
    validated = validate_feature_table(result)
    assert len(validated) == 2


def test_missing_column_fails():
    with pytest.raises(ValueError, match="missing required columns"):
        adapt_pd02_features(fixture_matrix().drop(columns="volume_total"), source_system="lidar")


def test_duplicate_windows_fail():
    df = fixture_matrix()
    with pytest.raises(ValueError, match="Duplicate observation"):
        adapt_pd02_features(pd.concat([df, df.iloc[[0]]]), source_system="lidar")


def test_file_round_trip(tmp_path):
    first = fixture_matrix().iloc[[0]]
    second = fixture_matrix().iloc[[1]]
    d = tmp_path / "feature_matrices"
    d.mkdir()
    first.to_csv(d / "feature_matrix_a.csv", index=False)
    second.to_csv(d / "feature_matrix_b.csv", index=False)
    output = tmp_path / "pd03.csv"
    adapted = convert_pd02_files([d], output, source_system="lidar")
    loaded = pd.read_csv(output)
    assert len(adapted) == len(loaded) == 2
    assert loaded["traffic_volume"].isna().sum() == 1
    assert "max_queue_vehicle_count" in loaded.columns


def test_near_miss_mapping_is_on_by_default_and_follows_the_config(monkeypatch):
    from traffic_anomaly import config
    assert config.NEAR_MISS_COUNT_AS_MODEL_INPUT is True                  # the delivered default
    assert "near_miss_count" in adapt_pd02_features(fixture_matrix(), source_system="lidar").columns
    off = adapt_pd02_features(fixture_matrix(), source_system="lidar", map_near_miss_count=False)
    assert "near_miss_count" not in off.columns                           # one run can still switch it off
    monkeypatch.setattr(config, "NEAR_MISS_COUNT_AS_MODEL_INPUT", False)
    assert "near_miss_count" not in adapt_pd02_features(fixture_matrix(), source_system="lidar").columns


def test_near_miss_mapping_copies_the_1s_count_when_switched_on(tmp_path):
    original = fixture_matrix()
    original.loc[0, "near_miss_ped_veh_pet_le_1s"] = 3
    on = adapt_pd02_features(original, source_system="lidar", map_near_miss_count=True)
    off = adapt_pd02_features(original, source_system="lidar", map_near_miss_count=False)
    assert on.loc[0, "near_miss_count"] == 3
    assert pd.isna(on.loc[1, "near_miss_count"])                  # low coverage stays missing, never zero
    pd.testing.assert_frame_equal(on.drop(columns="near_miss_count"), off)
    original.to_csv(tmp_path / "feature_matrix_a.csv", index=False)
    written = convert_pd02_files([tmp_path], tmp_path / "out.csv", source_system="lidar", map_near_miss_count=True)
    assert "near_miss_count" in written.columns


def test_near_miss_mapping_changes_the_model_inputs_only_when_on():
    from traffic_anomaly.detection.preprocessing import prepare_model_features
    complete = fixture_matrix().iloc[[0]]
    _, off = prepare_model_features(adapt_pd02_features(complete, source_system="lidar", map_near_miss_count=False))
    _, on = prepare_model_features(adapt_pd02_features(complete, source_system="lidar", map_near_miss_count=True))
    assert "near_miss_count" not in off
    assert on == off + ["near_miss_count"]


def test_near_miss_mapping_needs_the_source_column():
    with pytest.raises(ValueError, match="near_miss_ped_veh_pet_le_1s"):
        adapt_pd02_features(fixture_matrix().drop(columns="near_miss_ped_veh_pet_le_1s"),
                            source_system="lidar", map_near_miss_count=True)
