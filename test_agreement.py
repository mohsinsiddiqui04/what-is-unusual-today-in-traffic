"""Statistical against Isolation Forest, per window (data layer of the dashboard view).

The delivered numbers come from the two COMMITTED comparison files (reports/detector_comparison/); the test that runs the
detectors again only checks that the categories of a fresh run equal them, so a changed library version shows up there."""
import numpy as np
import pandas as pd
import pytest

from traffic_anomaly import agreement as ag, config, dashboard_data as dd

NEWSENSE = "json_5min_aggregation"
COMPARISON = config.ROOT / "reports" / "detector_comparison"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The NewSense table and drivers of a fresh run of the detectors (default settings: near-miss input ON)."""
    out = tmp_path_factory.mktemp("agreement")
    dd.make_source(config.ROOT, NEWSENSE, out)
    table = dd.table_of_source(NEWSENSE, out)
    drivers = pd.read_csv(out / NEWSENSE / "dashboard_drivers.csv")
    return table, drivers


@pytest.fixture(scope="module")
def flags():
    return pd.read_csv(COMPARISON / "window_flags.csv")


@pytest.fixture(scope="module")
def summary():
    return pd.read_csv(COMPARISON / "summary.csv").set_index("mapping")


# ---------------------------------------------------------------- the rule of one window
@pytest.mark.parametrize("stat, iso, expected", [
    ("yes", "yes", "both"), ("yes", "no", "stat_only"), ("no", "yes", "if_only"), ("no", "no", "neither"),
    ("unclassified", "no", "unclassified"), ("unclassified", "yes", "if_only"),       # the Isolation Forest decides it
    ("not_scored", "not_scored", "no_detector")])
def test_every_combination_has_exactly_one_category(stat, iso, expected):
    assert ag.classify(stat, iso) == expected


def test_a_source_without_detector_results_has_no_detector_and_no_data_only():
    """Ouster (one day): the detectors are not run, so nothing is flagged and nothing is called normal."""
    features = pd.DataFrame({"window_start": pd.date_range("2026-10-29 06:00", periods=4, freq="5min", tz="UTC"),
                             "traffic_volume": [10.0, np.nan, 12.0, 9.0], "is_low_coverage": [False, True, False, False]})
    table = dd.build_table(features, None, None)
    frame = ag.agreement_frame(table)
    assert frame["category"].tolist() == ["no_detector", "no_data", "no_detector", "no_detector"]
    counts, totals = ag.agreement_counts(frame)
    assert totals["scored"] == 0 and totals["no_data"] == 1 and totals["no_detector"] == 3
    assert counts.set_index("category").loc[ag.SCORED, "windows"].sum() == 0


# ---------------------------------------------------------------- the delivered numbers (near-miss input ON)
def test_delivered_run_gives_the_agreed_counts(built, flags):
    table, _ = built
    counts, totals = ag.agreement_counts(ag.agreement_frame(table, flags, "on"))
    n = counts.set_index("category")["windows"]
    assert n[ag.SCORED].to_dict() == {"both": 51, "stat_only": 124, "if_only": 16, "neither": 186, "unclassified": 58}
    assert totals["scored"] == 435 == n[ag.SCORED].sum()
    assert (totals["stat_flagged"], totals["if_flagged"], totals["stat_unclassified"]) == (175, 67, 68)
    assert totals["if_only_stat_unclassified"] == 10            # 58 shown as unclassified + these 10 = the 68
    assert (totals["no_data"], totals["no_detector"]) == (10, 1007)
    assert n.sum() == len(table) == 1452                          # every window is in exactly one row


def test_the_counts_equal_the_committed_comparison_summary(flags, built, summary):
    table, _ = built
    for mapping, row in (("on", "ON"), ("off", "OFF")):
        _, totals = ag.agreement_counts(ag.agreement_frame(table, flags, mapping))
        s = summary.loc[row]
        assert totals["scored"] == s["windows_scored"]
        assert (totals["stat_flagged"], totals["if_flagged"], totals["stat_unclassified"]) == (
            s["stat_flagged"], s["if_flagged"], s["stat_unclassified"])
        frame = ag.agreement_frame(table, flags, mapping)
        assert int(frame["category"].eq("both").sum()) == s["flagged_by_both"]


def test_a_fresh_run_gives_the_same_categories_as_the_committed_flags(built, flags):
    """Same windows, same category: the table of this environment against window_flags.csv (setting ON)."""
    table, _ = built
    fresh = ag.agreement_frame(table)["category"]
    committed = ag.agreement_frame(table, flags, "on")["category"]
    assert (fresh == committed).all(), pd.crosstab(fresh, committed)


def test_the_flags_must_cover_the_windows_of_the_table(built, flags):
    table, _ = built
    with pytest.raises(ValueError, match="does not cover"):
        ag.agreement_frame(table, flags.iloc[:-5], "on")
    with pytest.raises(ValueError, match="mapping"):
        ag.agreement_frame(table, flags, "maybe")


# ---------------------------------------------------------------- near-miss input OFF against ON
def test_fourteen_windows_change_and_thirteen_are_isolation_forest(built, flags):
    table, _ = built
    changed = ag.changed_windows(table, flags)
    assert len(changed) == 14 == int(flags["changed"].eq("yes").sum())
    assert int(changed["if_change"].sum()) == 13
    assert changed["kind"].value_counts().to_dict() == {"Isolation Forest": 13, "statistical": 1}
    added = (changed["iso_off"].eq("no") & changed["iso_on"].eq("yes")).sum()
    removed = (changed["iso_off"].eq("yes") & changed["iso_on"].eq("no")).sum()
    assert (added, removed) == (11, 2)                            # 11 flags added, 2 removed (comparison README)


# ---------------------------------------------------------------- weekend marks
def test_all_scored_windows_are_saturday_or_sunday(built, flags):
    """The scored 435 windows are all weekend windows; the baseline comes mostly from weekdays (the fixed note of the page)."""
    table, _ = built
    frame = ag.agreement_frame(table, flags, "on")
    scored = frame[frame["category"].isin(ag.SCORED)]
    assert scored["weekday"].value_counts().to_dict() == {"Sunday": 299, "Saturday": 136}
    assert scored["is_weekend"].all()
    assert scored["is_sunday"].sum() == 299
    rest = frame[~frame["category"].isin(ag.SCORED)]
    assert rest.loc[rest["category"] == "no_detector", "weekday"].isin(["Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]).all()


def test_days_are_local_berlin_days_and_the_clock_change_day_keeps_all_windows(built, flags):
    table, _ = built
    frame = ag.agreement_frame(table, flags, "on")
    day = frame[frame["local_date"] == pd.Timestamp("2026-10-25").date()]
    assert len(day) == 25 * 12                                    # 25 Oct has 25 hours (clock back at 03:00 local)
    assert frame.loc[frame["local_date"] == pd.Timestamp("2026-10-21").date(), "weekday"].eq("Wednesday").all()


# ---------------------------------------------------------------- which feature drove the statistical score
def test_driver_is_the_feature_with_the_largest_robust_z(built, flags):
    table, drivers = built
    d = ag.drivers_of_windows(drivers)
    assert d["window_start"].is_unique
    frame = ag.agreement_frame(table, flags, "on").set_index("window_start")
    stat_flagged = frame.index[frame["stat"].eq("yes")]
    shown = d.set_index("window_start").reindex(stat_flagged)
    assert shown["driver_feature"].notna().all()
    assert shown["above_limit"].all()                             # a statistically flagged window has a feature above 3.5
    one = drivers[drivers["window_start"] == drivers["window_start"].iloc[0]]
    one = one[one["robust_z"].notna()]
    top = d.iloc[0]
    assert top["driver_feature"] == one.loc[one["robust_z"].abs().idxmax(), "feature"]


def test_a_window_without_any_usable_z_has_no_driver():
    drivers = pd.DataFrame({"window_start": ["2026-10-24 12:00:00+00:00"] * 2, "feature": ["a", "b"],
                            "robust_z": [np.nan, np.nan], "is_anomaly": [np.nan, np.nan]})
    assert ag.drivers_of_windows(drivers).empty


# ---------------------------------------------------------------- timeline: hover text, day bands, ticks
@pytest.fixture(scope="module")
def details(built, flags):
    table, drivers = built
    return ag.window_details(table, ag.agreement_frame(table), drivers)


def test_hover_of_a_flagged_window_has_values_scores_and_the_driving_feature(built, details):
    table, drivers = built
    row = details[details["category"] == "both"].iloc[0]
    src = table.loc[row.name]
    for text in (row["time_label"], f"Volume: {src['traffic_volume']:.0f}", f"average speed: {src['avg_speed_kmh']:.1f} km/h",
                 "Statistical: <b>flagged</b>", f"max |Z| {src['stat_score']:.2f}", "(limit 3.5)", "driven by",
                 "Isolation Forest: <b>flagged</b>", f"score {src['if_score']:+.3f}", "Both detectors"):
        assert text in row["hover"], text
    assert row["driver_feature"] in drivers["feature"].unique()
    assert ag.DRIVER_NAMES[row["driver_feature"]] in row["hover"]


def test_hover_of_the_other_kinds_of_window(details):
    assert "could not decide" in details.loc[details["category"] == "unclassified", "hover"].iloc[0]
    assert "Isolation Forest: not flagged" in details.loc[details["category"] == "stat_only", "hover"].iloc[0]
    assert "Statistical: not flagged" in details.loc[details["category"] == "if_only", "hover"].iloc[0] or \
           "could not decide" in details.loc[details["category"] == "if_only", "hover"].iloc[0]
    assert "Low coverage" in details.loc[details["category"] == "no_data", "hover"].iloc[0]
    assert "No detector result" in details.loc[details["category"] == "no_detector", "hover"].iloc[0]
    assert details["hover"].notna().all() and details["hover"].str.len().min() > 20
    assert details.loc[details["is_sunday"], "hover"].str.contains("Sunday").all()
    assert details.loc[details["weekday"] == "Saturday", "hover"].str.contains("Saturday").all()


def test_the_repeated_hour_has_two_different_labels(details):
    both = details[details["time_label"].str.startswith("Sun 25 Oct 02:00")]
    assert sorted(both["time_label"]) == ["Sun 25 Oct 02:00–02:05 (UTC+01:00)", "Sun 25 Oct 02:00–02:05 (UTC+02:00)"]


def test_day_bands_cover_the_five_days_without_gaps_and_mark_the_weekend(details):
    bands = ag.day_bands(details)
    assert bands["label"].tolist() == ["Wed 21 Oct", "Thu 22 Oct", "Fri 23 Oct", "Sat 24 Oct · weekend", "Sun 25 Oct · weekend"]
    assert bands["kind"].tolist() == ["weekday"] * 3 + ["saturday", "sunday"]
    assert (bands["x1"].iloc[:-1].to_numpy() == bands["x0"].iloc[1:].to_numpy()).all()       # no gap between days
    hours = (bands["x1"] - bands["x0"]).dt.total_seconds() / 3600
    assert hours.tolist() == [24, 24, 24, 24, 25]                                           # 25 Oct has 25 hours


def test_ticks_are_local_hours_and_unique(details):
    ticks = ag.time_ticks(details)
    local = ticks["tickvals"].dt.tz_convert(ag.LOCAL_TZ)
    assert (local.dt.hour % 6 == 0).all() and (local.dt.minute == 0).all()                  # 5 days: every 6 hours
    assert ticks["ticktext"].is_unique and ticks["tickvals"].is_unique
    assert ticks["tickvals"].min() >= details["window_start"].min() and ticks["tickvals"].max() <= details["window_end"].max()
    one_day = details[details["local_date"] == pd.Timestamp("2026-10-24").date()]
    assert (ag.time_ticks(one_day)["tickvals"].dt.tz_convert(ag.LOCAL_TZ).dt.hour % 3 == 0).all()   # one day: every 3 hours


# ---------------------------------------------------------------- near-miss input OFF against ON
@pytest.fixture(scope="module")
def comparison(comparison_scores):
    return ag.load_comparison(comparison_scores)


def test_saved_scores_come_from_the_same_run_as_the_committed_flags(comparison, flags):
    assert ag.comparison_mismatch(comparison, flags) == {"on": 0, "off": 0}


def test_stale_scores_are_detected(comparison, flags):
    broken = {m: {k: v.copy() for k, v in d.items()} for m, d in comparison.items()}
    i = broken["off"]["scores"].index[500]
    broken["off"]["scores"].loc[i, "if_flag"] = "yes" if broken["off"]["scores"].loc[i, "if_flag"] != "yes" else "no"
    assert ag.comparison_mismatch(broken, flags) == {"on": 0, "off": 1}
    short = {m: {k: v.iloc[:-3] for k, v in d.items()} for m, d in comparison.items()}
    assert ag.comparison_mismatch(short, flags)["on"] == len(flags)                         # not the same windows at all


def test_missing_files_give_no_comparison(tmp_path):
    assert ag.load_comparison(tmp_path) is None


def test_off_setting_gives_the_off_counts_and_the_off_scores(built, flags, comparison, summary):
    table, drivers = built
    off = ag.details_for(table, drivers, "off", flags, comparison)
    counts, totals = ag.agreement_counts(off)
    s = summary.loc["OFF"]
    assert (totals["scored"], totals["stat_flagged"], totals["if_flagged"], totals["stat_unclassified"]) == (
        s["windows_scored"], s["stat_flagged"], s["if_flagged"], s["stat_unclassified"]) == (435, 175, 58, 67)
    assert counts.set_index("category").loc["both", "windows"] == 42
    on = ag.details_for(table, drivers, "on", flags, comparison)
    changed = ag.changed_windows(table, flags)
    one = changed[changed["if_change"]].iloc[0]["window_start"]
    a, b = off[off["window_start"] == one].iloc[0], on[on["window_start"] == one].iloc[0]
    assert a["if_score"] != b["if_score"]                          # the OFF hover shows the OFF score, not the ON score
    assert f"score {a['if_score']:+.3f}" in a["hover"] and f"score {b['if_score']:+.3f}" in b["hover"]
    assert a["iso"] != b["iso"] and a["category"] != b["category"]


def test_on_from_the_saved_scores_equals_the_delivered_table(built, flags, comparison):
    table, drivers = built
    saved = ag.details_for(table, drivers, "on", flags, comparison)
    own = ag.details_for(table, drivers, "on", flags, None)
    assert (saved["hover"] == own["hover"]).all() and (saved["category"] == own["category"]).all()


def test_without_saved_scores_off_shows_dashes_and_never_the_on_scores(built, flags):
    table, drivers = built
    off = ag.details_for(table, drivers, "off", flags, None)
    assert off["stat_score"].isna().all() and off["if_score"].isna().all()
    scored = off[off["category"].isin(ag.SCORED)]
    assert scored["hover"].str.contains("score –").all()
    assert not ag.agreement_frame(table, flags, "off")["category"].eq(ag.agreement_frame(table)["category"]).all()   # flags differ
    with pytest.raises(ValueError, match="needs window_flags"):
        ag.details_for(table, drivers, "off")


def test_the_list_of_changed_windows_is_summarised(built, flags):
    table, _ = built
    s = ag.change_summary(ag.changed_windows(table, flags))
    assert s == {"windows": 14, "if_change": 13, "if_added": 11, "if_removed": 2, "stat_only": 1}
