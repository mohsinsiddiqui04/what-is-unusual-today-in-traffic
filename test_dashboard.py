"""Dashboard data and page: sources are never mixed, no window is lost in the repeated hour of 25 Oct, unclassified
windows are shown as such. Uses the feature matrices tracked in reports/feature_matricies."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from traffic_anomaly import config, dashboard_data as dd

NEWSENSE, OUSTER = "json_5min_aggregation", "ouster_log"


@pytest.fixture(scope="module")
def built(tmp_path_factory, comparison_scores):
    out = tmp_path_factory.mktemp("dashboard")
    tables = {}
    for source in dd.SOURCES:
        dd.make_source(config.ROOT, source, out)
        tables[source] = dd.table_of_source(source, out)
    shutil.copytree(comparison_scores, out / NEWSENSE / "comparison")        # what compare_near_miss_mapping.py leaves locally
    return out, tables


def test_each_source_reads_only_its_own_5_minute_files():
    for source in dd.SOURCES:
        files = dd.files_of_source(config.ROOT, source)
        assert all(f.name.endswith("_5min.csv") for f in files)
        assert len(files) == (5 if source == NEWSENSE else 1)


def test_a_file_of_another_source_stops_the_build(tmp_path):
    folder = tmp_path / dd.SOURCES[NEWSENSE]["folder"]
    folder.mkdir(parents=True)
    pd.DataFrame({"source": [NEWSENSE, OUSTER]}).to_csv(folder / "feature_matrix_x_5min.csv", index=False)
    with pytest.raises(ValueError, match="never mixed"):
        dd.files_of_source(tmp_path, NEWSENSE)


def test_tables_hold_one_source_and_the_detectors_get_five_inputs(built):
    out, tables = built
    for source, table in tables.items():
        assert table["source_system"].unique().tolist() == [source]
        assert "near_miss_count" in table.columns                      # delivered default: mapping ON
    drivers = pd.read_csv(out / NEWSENSE / "dashboard_drivers.csv")
    assert set(drivers["feature"]) == {"traffic_volume", "avg_speed_kmh", "stopped_vehicle_count", "max_queue_vehicle_count",
                                       "near_miss_count"}


def test_unclassified_is_not_shown_as_normal(built):
    table = built[1][NEWSENSE]
    unsure = table[table["stat_unclassified"]]
    assert len(unsure) > 0
    assert set(unsure["status"]) <= {"unclassified", "flagged_isolation_forest"}
    assert (unsure.loc[unsure["if_flag"].eq(True), "status"] == "flagged_isolation_forest").all()
    assert (unsure.loc[~unsure["if_flag"].eq(True), "status"] == "unclassified").all()
    assert not table.loc[table["status"] == "normal", "stat_unclassified"].any()


def test_source_with_one_day_gets_no_detector_results(built):
    out, tables = built
    assert "not enough data" in json.loads((out / OUSTER / "info.json").read_text())["detector_note"]
    table = tables[OUSTER]
    assert set(table["status"]) <= {"no_detector", "no_data"}
    assert table["stat_score"].isna().all() and table["if_score"].isna().all()
    assert not (out / OUSTER / "stat_windows.csv").exists()


# ---- the page itself -------------------------------------------------------
@pytest.fixture
def app(built, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("K305_DASHBOARD_DATA", str(built[0]))
    at = testing.AppTest.from_file(str(config.ROOT / "dashboard" / "app.py"), default_timeout=180)
    return at.run()


def pick_source(at, word):
    radio = at.sidebar.radio(key="source")
    return radio.set_value(next(o for o in radio.options if o.startswith(word))).run()


def test_dropdown_lists_every_window_including_both_repeated_hours(app, built):
    at = pick_source(app, "NewSense")
    assert not at.exception
    table = built[1][NEWSENSE]
    listed = table[table["status"].str.startswith("flagged") | (table["status"] == "unclassified")]
    options = at.selectbox(key=f"window-{NEWSENSE}").options
    assert len(options) == len(set(options)) == len(listed)
    both = [o for o in options if o.startswith("Sun 25 Oct 02:00")]
    assert len(both) == 2 and any("UTC+02:00" in o for o in both) and any("UTC+01:00" in o for o in both)


def test_page_texts_and_unclassified_counts(app):
    at = pick_source(app, "NewSense")
    text = " ".join(w.value for w in at.warning)
    for part in ("23 zones", "PET ≤ 1 s", "minimum", "provisional", "near-miss count is a detector input", "not yet video-verified"):
        assert part in text
    metrics = {m.label: m.value for m in at.metric}
    assert int(metrics["Unclassified (statistical)"]) > 0
    window = at.selectbox(key=f"window-{NEWSENSE}")
    at = window.set_value(next(o for o in window.options if o.endswith(")  unclassified"))).run()
    assert not at.exception
    assert any("never varies" in c.value for c in at.caption)


def test_ouster_page_says_that_there_are_no_detector_results(app):
    at = pick_source(app, "Ouster")
    assert not at.exception
    assert any("No detector results: not enough data" in i.value for i in at.info)
    assert len(at.selectbox) == 0
    assert [m.label for m in at.metric] == ["Windows", "No data"]
    assert "F7" in " ".join(w.value for w in at.warning)


# ---- the second view: statistical baseline vs. Isolation Forest -----------
AGREEMENT_VIEW = "Statistical baseline vs. Isolation Forest"


def pick_view(at, name):
    return at.sidebar.radio(key="page").set_value(name).run()


def test_the_overview_stays_the_default_view(app):
    assert app.sidebar.radio(key="page").value == "Overview"
    assert app.sidebar.radio(key="page").options == ["Overview", AGREEMENT_VIEW]


def test_agreement_view_shows_the_agreed_counts_and_the_fixed_notes(app):
    at = pick_view(pick_source(app, "NewSense"), AGREEMENT_VIEW)
    assert not at.exception
    assert at.title[0].value == AGREEMENT_VIEW
    metrics = {m.label: int(m.value) for m in at.metric}
    assert metrics == {"Scored windows": 435, "Flagged (statistical)": 175, "Flagged (Isolation Forest)": 67,
                       "Flagged by both": 51, "Unclassified (statistical)": 68, "No data": 2}   # from 24 Oct; 10 in all
    table = at.dataframe[0].value.set_index("Category")["Windows"]
    assert table.to_dict() == {"Both detectors": 51, "Statistical only": 124, "Isolation Forest only": 16,
                               "Neither (normal)": 186, "Unclassified": 58}
    apart = at.dataframe[1].value.set_index("Category")["Windows"]
    assert apart.to_dict() == {"No data (low coverage)": 2, "No detector result": 151}   # from 24 Oct (all days: 10 and 1,007)
    text = " ".join(w.value for w in at.warning)
    for part in ("All scored windows are weekend windows", "136 Saturday, 299 Sunday", "mostly from weekdays",
                 "per intersection, not per zone", "near-miss count is a detector input", "not the same as normal"):
        assert part in text
    assert any("10 are flagged by the Isolation Forest" in c.value for c in at.caption)


def test_agreement_view_hides_the_overview_controls_and_charts(app):
    at = pick_view(pick_source(app, "NewSense"), AGREEMENT_VIEW)
    assert len(at.sidebar.radio) == 2                  # View and Data source, no "Shade windows flagged by"
    assert [b.key for b in at.selectbox] == ["map-filter", "map-window"]      # only the map's selectors,
    assert not [b for b in at.selectbox if b.key.startswith("window-")]       # not the overview's window drop-down


def test_agreement_view_of_a_range_without_scored_windows_says_so(app):
    at = pick_view(pick_source(app, "NewSense"), AGREEMENT_VIEW)
    day = pd.Timestamp("2026-10-22").date()
    at = at.sidebar.date_input(key=f"dates-{NEWSENSE}-agreement").set_value((day, day)).run()
    assert not at.exception
    assert any("No scored window in this date range" in i.value for i in at.info)
    assert not at.metric


def test_agreement_view_starts_on_saturday_24_oct_but_keeps_the_training_days_selectable(app):
    overview = pick_source(app, "NewSense")
    first_day = overview.sidebar.date_input(key=f"dates-{NEWSENSE}").value[0]
    assert first_day < pd.Timestamp("2026-10-24").date()                   # the overview still starts on the first day
    at = pick_view(overview, AGREEMENT_VIEW)
    box = at.sidebar.date_input(key=f"dates-{NEWSENSE}-agreement")
    assert box.value[0] == pd.Timestamp("2026-10-24").date() and box.min == first_day


def test_agreement_view_over_the_whole_range_has_all_10_windows_without_data(app):
    at = pick_view(pick_source(app, "NewSense"), AGREEMENT_VIEW)
    box = at.sidebar.date_input(key=f"dates-{NEWSENSE}-agreement")
    at = box.set_value((box.min, box.max)).run()
    assert not at.exception
    metrics = {m.label: int(m.value) for m in at.metric}
    assert metrics["No data"] == 10 and metrics["Scored windows"] == 435 and metrics["Flagged by both"] == 51


def test_agreement_view_of_ouster_says_that_there_are_no_detector_results(app):
    at = pick_view(pick_source(app, "Ouster"), AGREEMENT_VIEW)
    assert not at.exception
    assert any("No detector results: not enough data" in i.value for i in at.info)
    assert [m.label for m in at.metric] == ["Windows", "No data"]
    assert not at.dataframe


# ---- the timeline of the second view ---------------------------------------
@pytest.fixture(scope="module")
def timeline(built):
    """The figure of the timeline for the whole NewSense table (the page itself is tested below)."""
    import sys
    from traffic_anomaly import agreement as ag
    sys.path.insert(0, str(config.ROOT / "dashboard"))
    import agreement_view
    table = built[1][NEWSENSE]
    drivers = pd.read_csv(built[0] / NEWSENSE / "dashboard_drivers.csv")
    details = ag.window_details(table, ag.agreement_frame(table), drivers)
    bands, ticks = ag.day_bands(details), ag.time_ticks(details)
    return agreement_view.timeline_figure(details, bands, ticks), details, bands, ag


def test_timeline_has_one_bar_per_window_coloured_by_category(timeline):
    fig, details, bands, ag = timeline
    bars = [t for t in fig.data if t.type == "bar"]
    assert {t.name: len(t.x) for t in bars} == {ag.LABELS[c]: int(n) for c, n in details["category"].value_counts().items()}
    assert all(t.marker.color == ag.COLORS[c] for t, c in zip(bars, ag.SCORED + ag.SEPARATE))
    hover = [t for t in fig.data if t.type == "scatter"][0]
    assert len(hover.x) == len(hover.hovertext) == len(details) == 1452
    assert pd.Series(hover.x).is_unique                 # the repeated hour of 25 Oct is drawn twice, not on top of itself
    assert fig.layout.hovermode == "x"


def test_timeline_marks_saturday_and_sunday(timeline):
    fig, details, bands, ag = timeline
    assert [a.text for a in fig.layout.annotations] == ["Wed 21 Oct", "Thu 22 Oct", "Fri 23 Oct",
                                                        "<b>Sat 24 Oct · weekend</b>", "<b>Sun 25 Oct · weekend</b>"]
    rects = [s for s in fig.layout.shapes if s.type == "rect"]
    assert [r.fillcolor for r in rects] == ["#f4f4f4"] * 3 + ["#cfd8e6", "#a9b9d2"]       # Sunday is the darkest
    assert len([s for s in fig.layout.shapes if s.type == "line"]) == 4                  # a line at each new day
    assert len(fig.layout.xaxis.tickvals) == len(fig.layout.xaxis.ticktext) > 10


def test_the_page_draws_the_timeline_and_explains_it(app):
    at = pick_view(pick_source(app, "NewSense"), AGREEMENT_VIEW)
    assert not at.exception
    assert len(at.get("plotly_chart")) == 2                    # the timeline and the map
    assert [s.value for s in at.subheader] == ["Agreement of the two detectors", "Timeline", "Windows that change with the near-miss input",
                                              "Map: the intersection in one window"]
    assert any("Saturday" in c.value and "Sunday" in c.value and "twice" in c.value for c in at.caption)
    ouster = pick_view(pick_source(app, "Ouster"), AGREEMENT_VIEW)
    assert len(ouster.get("plotly_chart")) == 0


# ---- near-miss input OFF / ON ----------------------------------------------
FLAGS = config.ROOT / "reports" / "detector_comparison" / "window_flags.csv"


def pick_mapping(at, off=True):
    radio = at.radio(key="mapping")
    return radio.set_value(next(o for o in radio.options if o.startswith("OFF" if off else "ON"))).run()


def test_the_switch_is_on_by_default_and_only_for_the_source_with_a_comparison(app):
    at = pick_view(pick_source(app, "NewSense"), AGREEMENT_VIEW)
    assert at.radio(key="mapping").value.startswith("ON")
    assert at.radio(key="mapping").options[1] == "OFF"
    assert not [w for w in at.warning if w.value.startswith(("No saved", "The saved"))]      # saved scores found and matching
    ouster = pick_view(pick_source(app, "Ouster"), AGREEMENT_VIEW)
    assert [r.key for r in ouster.radio if r.key == "mapping"] == []             # Ouster: no detector, no switch


def test_switching_off_gives_the_off_numbers_and_keeps_the_scores(app):
    at = pick_mapping(pick_view(pick_source(app, "NewSense"), AGREEMENT_VIEW))
    assert not at.exception
    metrics = {m.label: int(m.value) for m in at.metric}
    assert metrics == {"Scored windows": 435, "Flagged (statistical)": 175, "Flagged (Isolation Forest)": 58,
                       "Flagged by both": 42, "Unclassified (statistical)": 67, "No data": 2}   # from 24 Oct; 10 in all
    assert any("Near-miss input OFF" in w.value for w in at.warning)
    assert any("scores of the OFF run" in c.value for c in at.caption)
    assert not [w for w in at.warning if w.value.startswith(("No saved", "The saved"))]
    back = pick_mapping(at, off=False)
    assert {m.label: int(m.value) for m in back.metric}["Flagged (Isolation Forest)"] == 67


def test_the_changed_windows_are_listed_with_the_isolation_forest_ones_marked(app):
    at = pick_view(pick_source(app, "NewSense"), AGREEMENT_VIEW)
    listed = at.dataframe[2].value
    assert len(listed) == 14
    assert (listed["Isolation Forest decision changes"] == "yes").sum() == 13
    assert listed["Changed"].value_counts().to_dict() == {"Isolation Forest": 13, "statistical": 1}
    assert listed["Window (Berlin time)"].str.contains(r"\(UTC\+0[12]:00\)").all()
    text = " ".join(c.value for c in at.caption)
    assert "14 windows change between OFF and ON" in text and "13 are Isolation Forest decisions" in text
    assert "11 flags added with ON, 2 removed" in text
    assert len(at.dataframe[2].value) == len(pick_mapping(at).dataframe[2].value) == 14    # the list does not depend on the switch


def test_the_timeline_marks_the_changed_windows(timeline, built):
    import agreement_view
    fig, details, bands, ag = timeline
    flags = pd.read_csv(FLAGS)
    changed = ag.changed_windows(built[1][NEWSENSE], flags)
    fig = agreement_view.timeline_figure(details, bands, ag.time_ticks(details), changed)
    marks = {t.name: len(t.x) for t in fig.data if t.name and t.name.startswith("Changes with the near-miss input")}
    assert marks == {"Changes with the near-miss input: Isolation Forest (13)": 13,
                     "Changes with the near-miss input: statistical (1)": 1}
    hover = [t for t in fig.data if t.name == "windows"][0]
    marked_x = {x for t in fig.data if t.name and t.name.startswith("Changes") for x in t.x}
    assert marked_x <= set(hover.x)                      # every marker sits exactly on a window of the strip


def test_without_saved_scores_the_off_view_says_so(built, monkeypatch, tmp_path):
    copy = tmp_path / "dashboard"
    shutil.copytree(built[0], copy, ignore=shutil.ignore_patterns("comparison"))
    monkeypatch.setenv("K305_DASHBOARD_DATA", str(copy))
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(config.ROOT / "dashboard" / "app.py"), default_timeout=180).run()
    at = pick_mapping(pick_view(pick_source(at, "NewSense"), AGREEMENT_VIEW))
    assert not at.exception
    assert any(w.value.startswith("No saved OFF scores found") for w in at.warning)
    assert {m.label: int(m.value) for m in at.metric}["Flagged (Isolation Forest)"] == 58      # colours / counts still OFF
    assert any("no run (not available)" in c.value for c in at.caption)


def test_stale_saved_scores_are_not_used(built, monkeypatch, tmp_path):
    copy = tmp_path / "dashboard"
    shutil.copytree(built[0], copy)
    f = copy / NEWSENSE / "comparison" / "scores_off.csv"
    scores = pd.read_csv(f)
    scores.loc[500, "if_flag"] = "yes" if scores.loc[500, "if_flag"] != "yes" else "no"
    scores.to_csv(f, index=False)
    monkeypatch.setenv("K305_DASHBOARD_DATA", str(copy))
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(config.ROOT / "dashboard" / "app.py"), default_timeout=180).run()
    at = pick_mapping(pick_view(pick_source(at, "NewSense"), AGREEMENT_VIEW))
    assert not at.exception
    assert any(w.value.startswith("The saved OFF / ON scores do not match") for w in at.warning)
    assert {m.label: int(m.value) for m in at.metric}["Flagged (Isolation Forest)"] == 58


# ---- the map of the second view ---------------------------------------------
def zone_panel(at):
    """The table next to the map (the one with the near-miss column of the crossings)."""
    return next(d.value for d in at.dataframe if "Near misses PET ≤ 1 s" in d.value.columns)


def test_the_map_shows_the_intersection_in_the_colour_of_the_chosen_window(app, built):
    from traffic_anomaly import agreement as ag, agreement_map as am
    at = pick_view(pick_source(app, "NewSense"), AGREEMENT_VIEW)
    assert not at.exception
    assert at.selectbox(key="map-filter").options[:3] == ["All scored windows", "Both detectors (51)", "Statistical only (124)"]
    at = at.selectbox(key="map-filter").set_value("Both detectors (51)").run()
    options = at.selectbox(key="map-window").options
    assert len(options) == 51 and all(o.endswith("·  Both detectors") for o in options)
    at = at.selectbox(key="map-window").set_value(options[0]).run()
    assert not at.exception
    assert any("per intersection, not per zone" in c.value and "provisional" in c.value for c in at.caption)
    assert any("Intersection: Both detectors" in m.value and ag.COLORS["both"] in m.value for m in at.markdown)
    # the numbers of the zones are those of the details file, for exactly this window
    table = built[1][NEWSENSE]
    first_both = table[table["status"] == "flagged_both"].iloc[0]["window_start"]
    zone_table, _ = dd.zone_table_of_source(config.ROOT, NEWSENSE)
    values = am.zone_values(zone_table, first_both)
    panel = zone_panel(at).set_index("Zone")
    assert len(panel) == 23
    lane5 = next(z for z in am.load_zones(config.ROOT / "zones" / "k305_zones.geojson", NEWSENSE) if z["zone_no"] == 5)["name"]
    assert panel.loc[lane5, "Vehicles"] == format(float(values[5]["volume"]), ".0f")
    assert (panel["Near misses PET ≤ 1 s"] != "–").sum() == 12 and (panel["Vehicles"] != "–").sum() == 11
    assert not (panel == "None").any().any() and "Queue (m), info only" in panel.columns


def test_every_zone_of_the_map_has_the_same_colour_and_its_own_hover(timeline, built):
    import agreement_view
    from traffic_anomaly import agreement as ag, agreement_map as am
    zones = am.load_zones(config.ROOT / "zones" / "k305_zones.geojson", NEWSENSE)
    zone_table, _ = dd.zone_table_of_source(config.ROOT, NEWSENSE)
    w = built[1][NEWSENSE].loc[lambda t: t["status"] == "flagged_both", "window_start"].iloc[0]
    fig = agreement_view.map_figure(zones, am.zone_values(zone_table, w), ag.COLORS["both"])
    assert len(fig.data) == 23 and len({t.fillcolor for t in fig.data}) == 1            # one colour: the intersection's
    assert fig.data[0].fillcolor == am.hex_to_rgba(ag.COLORS["both"], 0.55)
    assert len({t.text for t in fig.data}) == 23 and all("no detector judged this zone alone" in t.text for t in fig.data)
    assert fig.layout.yaxis.scaleanchor == "x"                                           # metres are equal in both directions
    assert [a.text for a in fig.layout.annotations] == [z["name"] for z in zones]


def test_without_the_zone_table_the_map_still_draws_and_says_why(built, monkeypatch, tmp_path):
    copy = tmp_path / "dashboard"
    shutil.copytree(built[0], copy)
    (copy / NEWSENSE / "zone_features.csv").unlink()
    info = json.loads((copy / NEWSENSE / "info.json").read_text())
    info["zone_note"] = "No per-zone values: test note"
    (copy / NEWSENSE / "info.json").write_text(json.dumps(info))
    monkeypatch.setenv("K305_DASHBOARD_DATA", str(copy))
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(config.ROOT / "dashboard" / "app.py"), default_timeout=180).run()
    at = pick_view(pick_source(at, "NewSense"), AGREEMENT_VIEW)
    assert not at.exception
    assert any(i.value == "No per-zone values: test note" for i in at.info)
    assert len(at.get("plotly_chart")) == 2
    assert (zone_panel(at)[["Vehicles", "Queue (m), info only", "Near misses PET ≤ 1 s"]] == "–").all().all()


def test_the_dashboard_data_step_writes_the_zone_table_and_its_note(built):
    out = built[0] / NEWSENSE
    zone_table = pd.read_csv(out / "zone_features.csv")
    assert len(zone_table) == len(built[1][NEWSENSE]) == 1452
    assert pd.to_datetime(zone_table["window_start"], utc=True).equals(pd.to_datetime(built[1][NEWSENSE]["window_start"], utc=True))
    assert json.loads((out / "info.json").read_text())["zone_note"] == ""
