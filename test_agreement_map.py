"""Map data of the agreement view: the 23 zones in metres, the per-zone numbers of one window, the local zone table."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import shapely

from traffic_anomaly import agreement_map as am, config, dashboard_data as dd

NEWSENSE, OUSTER = "json_5min_aggregation", "ouster_log"
ZONE_FILE = config.ROOT / "zones" / "k305_zones.geojson"
DETAILS = config.ROOT / dd.DETAILS_DIR

needs_details = pytest.mark.skipif(not DETAILS.is_dir(), reason="reports/final_matrices/details is local (not in git)")


@pytest.fixture(scope="module")
def zones():
    return am.load_zones(ZONE_FILE, NEWSENSE)


@pytest.fixture(scope="module")
def table():
    t, note = dd.zone_table_of_source(config.ROOT, NEWSENSE)
    assert note == ""
    return t


# ---------------------------------------------------------------- the geometry
def test_the_23_zones_of_the_signal_plan_in_metres(zones):
    assert [z["zone_no"] for z in zones] == list(range(1, 24))
    assert [z["type"] for z in zones] == ["lane"] * 11 + ["crosswalk"] * 12
    assert len({z["name"] for z in zones}) == 23
    for z in zones:
        assert (z["x"][0], z["y"][0]) == (z["x"][-1], z["y"][-1]) and len(z["x"]) >= 4          # a closed ring
        assert shapely.Polygon(list(zip(z["x"], z["y"]))).is_valid
        assert max(abs(np.array(z["x"]))) < 120 and max(abs(np.array(z["y"]))) < 120             # metres around the centre
    assert np.isclose(sum(z["x"][0] for z in zones) / 23, 0, atol=15)                            # roughly centred


def test_metres_agree_with_the_geographic_distance(zones):
    """The distance of two zone corners in metres equals their great-circle distance from the lon/lat of the file."""
    g = json.loads(ZONE_FILE.read_text())
    a, b = g["features"][0]["geometry"]["coordinates"][0][0], g["features"][11]["geometry"]["coordinates"][0][0]
    lon1, lat1, lon2, lat2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    great_circle = 2 * 6_371_000 * np.arcsin(np.sqrt(h))
    flat = np.hypot(zones[0]["x"][0] - zones[11]["x"][0], zones[0]["y"][0] - zones[11]["y"][0])
    assert abs(flat - great_circle) / great_circle < 0.01


def test_visible_length_belongs_to_the_source(zones):
    ouster = am.load_zones(ZONE_FILE, OUSTER)
    f7 = lambda zs: next(z for z in zs if z["name"] == "F7")["visible_m"]
    assert f7(ouster) == 0.0 and f7(zones) == pytest.approx(2.4)           # Ouster sees no pedestrian in F7
    assert am.load_zones(ZONE_FILE, "no_such_source")[0]["visible_m"] is None


# ---------------------------------------------------------------- the per-zone table (local, built from the final matrices)
@needs_details
def test_zone_table_covers_every_window_of_the_source_and_only_that_source(table):
    assert len(table) == 1452 and table["window_start"].is_unique and table["window_start"].is_monotonic_increasing
    assert list(table.columns) == ["window_start"] + dd.zone_columns() and len(dd.zone_columns()) == 56
    ouster, note = dd.zone_table_of_source(config.ROOT, OUSTER)
    assert len(ouster) == 17 and ouster["window_start"].min() == pd.Timestamp("2026-10-29 06:10:00+00:00")


@needs_details
def test_zone_table_values_are_the_values_of_the_details_file(table):
    f = DETAILS / "feature_details_combined_2026-10-24_00-00-00_2026-10-24_23-55-00_5min.csv"
    raw = pd.read_csv(f).iloc[150]
    row = table[table["window_start"] == pd.Timestamp(raw["window_start_utc"])].iloc[0]
    for c in ("volume_lane_5", "queue_lane_5", "queue_m_lane_5", "near_miss_cw13_pet_le_1s", "queue_lane_5_lower_bound"):
        assert row[c] == raw[c] or (pd.isna(row[c]) and pd.isna(raw[c])), c


def test_without_the_details_there_are_no_zone_values_and_a_note(tmp_path):
    t, note = dd.zone_table_of_source(tmp_path, NEWSENSE)
    assert t is None and "No per-zone values" in note and "build_final_matrices" in note


@needs_details
def test_a_details_file_of_another_source_is_not_used(tmp_path):
    folder = tmp_path / dd.DETAILS_DIR
    folder.mkdir(parents=True)
    f = DETAILS / "feature_details_combined_2026-10-24_00-00-00_2026-10-24_23-55-00_5min.csv"
    shutil.copy(f, folder / f.name)
    t, _ = dd.zone_table_of_source(tmp_path, NEWSENSE)
    assert len(t) == 288
    t, note = dd.zone_table_of_source(tmp_path, OUSTER)
    assert t is None and note


# ---------------------------------------------------------------- one window
@needs_details
def test_values_of_one_window_by_zone(table):
    w = table["window_start"].iloc[600]
    v = am.zone_values(table, w)
    assert sorted(v) == list(range(1, 24))
    r = table.iloc[600]
    assert v[5]["volume"] == r["volume_lane_5"] and v[5]["queue_m"] == r["queue_m_lane_5"]
    assert v[13]["near_misses"] == r["near_miss_cw13_pet_le_1s"] and "volume" not in v[13]
    assert am.zone_values(table, pd.Timestamp("2030-01-01", tz="UTC")) == {z: {} for z in range(1, 24)}
    assert am.zone_values(None, w) == {z: {} for z in range(1, 24)}


def test_hover_of_a_lane_a_crossing_and_a_window_without_values(zones):
    lane, cross = zones[4], zones[12]
    text = am.zone_hover(lane, {"volume": 12.0, "queue_veh": 3.0, "queue_m": 14.25, "queue_minimum": True})
    for part in (lane["name"], "Detector lane", "Vehicles counted: 12", "Queue: 3 vehicles, 14.2 m", "a minimum", "no detector judged this zone"):
        assert part in text, part
    assert "a minimum" not in am.zone_hover(lane, {"volume": 1.0, "queue_veh": 0.0, "queue_m": 0.0, "queue_minimum": False})
    t2 = am.zone_hover(cross, {"near_misses": 2.0})
    assert "Pedestrian crossing part" in t2 and "Near misses (vehicle–pedestrian, PET ≤ 1 s): 2" in t2
    assert "No per-zone values for this window." in am.zone_hover(lane, {})
    assert "seen " in text and "m" in text.split("seen ")[1]
    nan = am.zone_hover(lane, {"volume": np.nan, "queue_veh": np.nan, "queue_m": np.nan, "queue_minimum": False})
    assert "Vehicles counted: –" in nan


@needs_details
def test_zone_rows_has_one_row_per_zone(zones, table):
    rows = am.zone_rows(zones, am.zone_values(table, table["window_start"].iloc[600]))
    assert len(rows) == 23 and rows["Zone"].is_unique
    assert rows.loc[rows["Type"] == "lane", "Near misses PET ≤ 1 s"].isna().all()
    assert rows.loc[rows["Type"] == "crossing", "Vehicles"].isna().all()


def test_hex_to_rgba():
    assert am.hex_to_rgba("#d62728", 0.5) == "rgba(214, 39, 40, 0.5)"


def test_zone_display_shows_a_dash_not_none_and_marks_the_queue_metres(zones, table):
    shown = am.zone_display(am.zone_rows(zones, am.zone_values(table, table["window_start"].iloc[600])))
    lanes = shown[shown["Type"] == "lane"]
    assert (lanes[am.NEAR_MISS_COLUMN] == "–").all() and "Queue (m), info only" in shown.columns and "Queue (m)" not in shown.columns
    assert not shown.isin([None, "None", "nan"]).any().any()


def test_hover_explains_a_queue_without_counted_vehicles(zones):
    lane = next(z for z in zones if z["type"] == "lane")
    vals = {"volume": 0, "queue_veh": 2, "queue_m": 8.0, "queue_minimum": False}
    assert "earlier window" in am.zone_hover(lane, vals)
    assert "earlier window" not in am.zone_hover(lane, vals | {"volume": 3})
    assert "earlier window" not in am.zone_hover(lane, vals | {"queue_veh": 0})


def test_zone_display_is_all_text_so_streamlit_can_show_it(zones, table):
    shown = am.zone_display(am.zone_rows(zones, am.zone_values(table, table["window_start"].iloc[600])))
    assert all(shown[c].map(type).eq(str).all() for c in shown.columns)
    shown.to_arrow() if hasattr(shown, "to_arrow") else __import__("pyarrow").Table.from_pandas(shown)   # the conversion that failed
