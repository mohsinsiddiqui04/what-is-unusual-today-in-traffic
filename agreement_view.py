"""The view "Statistical baseline vs. Isolation Forest" of the dashboard (``dashboard/app.py`` hands over to ``render``).

Component 2: agreement table, metrics and the fixed notes. The detectors are not touched; the numbers come from the
dashboard table of the selected source through ``traffic_anomaly.agreement``.
"""
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from traffic_anomaly import agreement as ag
from traffic_anomaly import agreement_map as am

TITLE = "Statistical baseline vs. Isolation Forest"
FLAGS_SOURCE = "json_5min_aggregation"      # the OFF / ON comparison exists for NewSense only
ON_LABEL, OFF_LABEL = "ON (delivered default, provisional)", "OFF"
ALL_WINDOWS = "All scored windows"
DEFAULT_START = date(2026, 10, 24)    # Saturday: the first day with scored windows; the training days before stay selectable
LANE_LINE, CROSSWALK_LINE = "#1f2d3d", "#7a0019"      # outline of a detector lane / a pedestrian crossing part on the map
BAND_COLORS = {"weekday": "#f4f4f4", "saturday": "#cfd8e6", "sunday": "#a9b9d2"}   # day band above the strip: Sunday darkest
STRIP_TOP = 1.0           # the strip of the windows is drawn from 0 to this height ...
BAND_Y = (1.04, 1.32)     # ... and the day band above it


def naive_utc(values) -> pd.Series:
    """UTC timestamps without time zone: the axis is one continuous UTC axis (its labels show local time)."""
    return pd.to_datetime(values, utc=True).dt.tz_localize(None) if isinstance(values, pd.Series) else \
        pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_localize(None)


def timeline_figure(details: pd.DataFrame, bands: pd.DataFrame, ticks: pd.DataFrame,
                    changed: pd.DataFrame | None = None) -> go.Figure:
    """One strip, one bar per 5-minute window coloured by category, a day band above it (Saturday / Sunday marked).

    The bars are thinner than a pixel over a long range, so the hover sits on one invisible point per window and the
    hover mode picks the nearest window in time. The axis is continuous UTC time, so the repeated hour of 25 Oct
    is two separate stretches; its tick labels are local (Berlin) time."""
    d = details.reset_index(drop=True)
    width_ms = float((d["window_end"] - d["window_start"]).dt.total_seconds().median() * 1000)
    centre = naive_utc(d["window_start"]) + pd.to_timedelta(width_ms / 2, unit="ms")
    fig = go.Figure()
    for c in ag.SCORED + ag.SEPARATE:                             # one trace per category: the legend is the colour key
        m = d["category"].eq(c)
        if m.any():
            fig.add_trace(go.Bar(x=centre[m], y=[STRIP_TOP] * int(m.sum()), width=width_ms, name=ag.LABELS[c],
                                 marker=dict(color=ag.COLORS[c], line=dict(color=ag.COLORS[c], width=0.6)),
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=centre, y=[STRIP_TOP / 2] * len(d), mode="markers", marker=dict(size=10, opacity=0),
                             hovertext=d["hover"], hoverinfo="text", showlegend=False, name="windows",
                             hoverlabel=dict(align="left")))
    if changed is not None and len(changed):                       # the windows that change with the near-miss input
        at = pd.Series(centre.to_numpy(), index=pd.to_datetime(d["window_start"], utc=True))
        for mask, name, symbol in ((changed["if_change"], "Changes with the near-miss input: Isolation Forest", "diamond-open"),
                                   (~changed["if_change"], "Changes with the near-miss input: statistical", "square-open")):
            sub = changed[mask]
            if len(sub):
                fig.add_trace(go.Scatter(x=at.reindex(pd.to_datetime(sub["window_start"], utc=True)).to_numpy(),
                                         y=[STRIP_TOP / 2] * len(sub), mode="markers", hoverinfo="skip",
                                         name=f"{name} ({len(sub)})",
                                         marker=dict(symbol=symbol, size=11, color="#000000", line=dict(width=2))))
    x_end = naive_utc(d["window_end"]).max()
    for i, b in bands.iterrows():                                 # the day band; a dotted line where a new day starts
        x0, x1 = naive_utc(pd.Series([b["x0"]])).iloc[0], naive_utc(pd.Series([b["x1"]])).iloc[0]
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=BAND_Y[0], y1=BAND_Y[1], fillcolor=BAND_COLORS[b["kind"]],
                      line=dict(width=0), layer="below")
        fig.add_annotation(x=x0 + (x1 - x0) / 2, y=sum(BAND_Y) / 2, text=f"<b>{b['label']}</b>" if b["kind"] != "weekday"
                           else b["label"], showarrow=False, font=dict(size=12, color="#222222"))
        if i:
            fig.add_shape(type="line", x0=x0, x1=x0, y0=0, y1=BAND_Y[1], line=dict(color="#888888", width=1, dash="dot"))
    fig.update_layout(
        height=270, margin=dict(t=10, b=95, l=10, r=10), hovermode="x", barmode="overlay", plot_bgcolor="white",
        xaxis=dict(tickmode="array", tickvals=naive_utc(ticks["tickvals"]), ticktext=list(ticks["ticktext"]),
                   range=[naive_utc(d["window_start"]).min(), x_end], showgrid=False),
        yaxis=dict(visible=False, range=[0, BAND_Y[1] + 0.02], fixedrange=True),
        legend=dict(orientation="h", yanchor="top", y=-0.3, xanchor="left", x=0))
    return fig


def weekend_note(frame: pd.DataFrame) -> str:
    """The fixed weekend note, with the real numbers of the windows shown (so it can never say something untrue)."""
    scored = frame[frame["category"].isin(ag.SCORED)]
    weekend = int(scored["is_weekend"].sum())
    sunday = int(scored["is_sunday"].sum())
    saturday = weekend - sunday
    head = ("**All scored windows are weekend windows**" if weekend == len(scored)
            else f"**{weekend} of {len(scored)} scored windows are weekend windows**")
    return (f"{head} ({saturday} Saturday, {sunday} Sunday). The baseline is learned mostly from weekdays, "
            "so a flag can simply mean weekend traffic against weekday traffic. Sunday is the day least like a weekday.")


def near_miss_note(mapping: str) -> str:
    """What the SHOWN setting means for the detector input."""
    if mapping == "on":
        return ("The **near-miss count is a detector input (provisional:** the events are not yet video-verified). "
                "It changes which windows the Isolation Forest flags, also windows without a near miss.")
    return ("**Near-miss input OFF:** the detectors run on four inputs, without the near-miss count. The delivered "
            "default is ON; this setting is only for comparison.")


@st.cache_data
def read_flags(path: str, stamp: float) -> pd.DataFrame:       # stamp: file time, so a rebuilt file is read again
    return pd.read_csv(path)


@st.cache_data
def read_comparison(folder: str, stamp: float):
    return ag.load_comparison(folder)


def stamp_of(folder: Path) -> float:
    """Newest change time of the four comparison files (0 when there are none)."""
    return max([f.stat().st_mtime for f in Path(folder).glob("*_o[nf]*.csv")] or [0.0])


def changed_table(changed: pd.DataFrame, view: pd.DataFrame) -> pd.DataFrame:
    """The list of the changed windows as shown: local time, which detector changed, OFF -> ON, near misses in the window."""
    c = changed.merge(view[["window_start", "window_end", "near_miss_ped_veh_pet_le_1s"]]
                      .assign(window_start=lambda d: pd.to_datetime(d["window_start"], utc=True),
                              window_end=lambda d: pd.to_datetime(d["window_end"], utc=True)), on="window_start", how="left")
    arrow = lambda a, b: a.map(lambda x: ag.LABELS.get(x, x)) + "  →  " + b.map(lambda x: ag.LABELS.get(x, x))
    return pd.DataFrame({
        "Window (Berlin time)": [ag.time_label(s, e) for s, e in zip(c["window_start"], c["window_end"])],
        "Changed": c["kind"], "Isolation Forest decision changes": c["if_change"].map({True: "yes", False: ""}),
        "Statistical OFF → ON": c["stat_off"] + "  →  " + c["stat_on"], "Isolation Forest OFF → ON": c["iso_off"] + "  →  " + c["iso_on"],
        "Category OFF → ON": arrow(c["category_off"], c["category_on"]),
        "Near misses in the window": c["near_miss_ped_veh_pet_le_1s"]})


@st.cache_data
def read_zones(path: str, source: str, stamp: float) -> list[dict]:
    return am.load_zones(path, source)


@st.cache_data
def read_zone_features(path: str, stamp: float) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["window_start"] = pd.to_datetime(d["window_start"], utc=True)
    return d


def map_figure(zones: list[dict], values: dict[int, dict], color: str) -> go.Figure:
    """The 23 zones in map metres, ALL filled with the colour of the intersection's category (the detectors judge the
    intersection, not a zone); the hover of a zone carries its own numbers."""
    fig = go.Figure()
    for z in zones:
        fig.add_trace(go.Scatter(
            x=z["x"], y=z["y"], mode="lines", fill="toself", fillcolor=am.hex_to_rgba(color, 0.55), name=z["name"],
            line=dict(color=LANE_LINE if z["type"] == "lane" else CROSSWALK_LINE, width=1.5 if z["type"] == "lane" else 2.5),
            hoveron="fills", text=am.zone_hover(z, values.get(z["zone_no"], {})), hoverinfo="text", showlegend=False,
            hoverlabel=dict(align="left")))
        fig.add_annotation(x=sum(z["x"][:-1]) / (len(z["x"]) - 1), y=sum(z["y"][:-1]) / (len(z["y"]) - 1), text=z["name"],
                           showarrow=False, font=dict(size=10, color="#111111"))
    fig.update_layout(height=560, margin=dict(t=10, b=10, l=10, r=10), plot_bgcolor="white", hovermode="closest",
                      xaxis=dict(title="East (m)", showgrid=True, gridcolor="#eeeeee", zeroline=False),
                      yaxis=dict(title="North (m)", showgrid=True, gridcolor="#eeeeee", zeroline=False, scaleanchor="x", scaleratio=1))
    return fig


def render_map(details: pd.DataFrame, info: dict, source: str, source_dir, zones_file) -> None:
    """The map section: pick a window, see the intersection in the colour of its category and the numbers of every zone."""
    st.subheader("Map: the intersection in one window")
    st.caption("The detectors work **per intersection, not per zone**: all 23 zones carry the colour of the whole intersection. "
               "The numbers of each zone (hover, table) show what the sensor counted there in that window; no detector judged "
               "them one by one. Red outlines = pedestrian crossing parts (F), dark outlines = detector lanes (D)."
               + (" The NewSense sensor position is **provisional** (no video check)." if source == FLAGS_SOURCE else ""))
    if zones_file is None or not Path(zones_file).is_file():
        st.info("The zone file zones/k305_zones.geojson was not found: no map.")
        return
    zones = read_zones(str(zones_file), source, Path(zones_file).stat().st_mtime)
    zf = Path(source_dir) / "zone_features.csv" if source_dir else None
    table = read_zone_features(str(zf), zf.stat().st_mtime) if zf is not None and zf.is_file() else None
    if table is None:
        st.info(info.get("zone_note") or "No per-zone values: run scripts/make_dashboard_data.py (it needs the final matrices).")

    scored = details[details["category"].isin(ag.SCORED)]
    n = scored["category"].value_counts()
    filters = {ALL_WINDOWS: scored} | {f"{ag.LABELS[c]} ({int(n[c])})": scored[scored["category"] == c] for c in ag.SCORED if c in n}
    pool = filters[st.selectbox("Windows to choose from", list(filters), key="map-filter")]
    labels = {f"{r.time_label}  ·  {ag.LABELS[r.category]}": r for r in pool.itertuples()}
    if not labels:
        st.info("No window of this kind in the date range.")
        return
    row = labels[st.selectbox(f"Window ({len(labels)})", list(labels), key="map-window")]

    values = am.zone_values(table, row.window_start)
    left, right = st.columns([3, 2])
    left.plotly_chart(map_figure(zones, values, ag.COLORS[row.category]), width="stretch")
    right.markdown(f"<span style='background:{ag.COLORS[row.category]};padding:3px 12px;border-radius:4px;font-weight:600'>"
                   f"Intersection: {ag.LABELS[row.category]}</span>", unsafe_allow_html=True)
    right.markdown(row.hover.replace("<br>", "  \n").replace("<b>", "**").replace("</b>", "**"))
    right.dataframe(am.zone_display(am.zone_rows(zones, values).round(1)), hide_index=True, width="stretch", height=420)
    right.caption(am.NEAR_MISS_NOTE + " The queue in metres is information only: the detectors do not use it (Decision #18).")


def render(view: pd.DataFrame, drivers: pd.DataFrame, info: dict, source: str, source_dir=None, flags_file=None,
           zones_file=None) -> None:
    """Draw the view for the windows of ``view`` (the date range chosen in the sidebar) of ONE source.

    ``flags_file`` = ``reports/detector_comparison/window_flags.csv`` (NewSense only) gives the OFF / ON switch;
    ``source_dir`` = ``data/processed/dashboard/<source>``: its ``comparison/`` folder holds the local OFF / ON scores written by
    ``scripts/compare_near_miss_mapping.py``, its ``zone_features.csv`` the per-zone values; ``zones_file`` = the zone geometry."""
    comparison_dir = Path(source_dir) / "comparison" if source_dir else None
    st.title(TITLE)
    st.caption(f"Intersection K305, source: {info['label']}, 5-minute windows, times in Europe/Berlin. "
               "Each window gets exactly one category.")
    if info["detector_note"]:                                    # a source with too few days: the detectors were not run
        st.info(info["detector_note"])
        no_data = int(view["status"].eq("no_data").sum())
        c = st.columns(2)
        c[0].metric("Windows", len(view))
        c[1].metric("No data", no_data)
        return

    # ---- the near-miss input switch (needs the committed comparison of OFF and ON; NewSense only) ------------------
    flags_path = Path(flags_file) if flags_file and source == FLAGS_SOURCE else None
    flags = read_flags(str(flags_path), flags_path.stat().st_mtime) if flags_path and flags_path.is_file() else None
    comparison, problems = None, []
    if flags is not None and comparison_dir is not None:
        comparison = read_comparison(str(comparison_dir), stamp_of(comparison_dir))
        if comparison is not None:
            bad = ag.comparison_mismatch(comparison, flags)
            if any(bad.values()):
                problems.append(f"The saved OFF / ON scores do not match window_flags.csv ({bad}); they come from another run "
                                "and are not used. Run `PYTHONPATH=src python scripts/compare_near_miss_mapping.py` again.")
                comparison = None
    mapping = "on"
    if flags is not None:
        choice = st.radio("Near-miss count as detector input", [ON_LABEL, OFF_LABEL], horizontal=True, key="mapping")
        mapping = "on" if choice == ON_LABEL else "off"
        if comparison is None and mapping == "off" and not problems:
            problems.append("No saved OFF scores found: the colours are right (from window_flags.csv), but the hover shows no "
                            "scores. Run `PYTHONPATH=src python scripts/compare_near_miss_mapping.py` to save them.")
    for p in problems:
        st.warning(p)

    details = ag.details_for(view, drivers, mapping, flags, comparison)
    counts, totals = ag.agreement_counts(details)
    notes = [
        weekend_note(details),
        "The detectors work **per intersection, not per zone**: a category belongs to the whole intersection K305.",
        near_miss_note(mapping),
        "**Flags are not verified anomalies**, and **unclassified is not the same as normal:** the statistical detector "
        "could not decide (a feature that never varies in the comparison data cannot be scored).",
        "NewSense and Ouster detect differently: **do not compare their numbers.**",
    ]
    st.warning("Read with care:\n\n" + "\n".join(f"- {n}" for n in notes))

    if totals["scored"] == 0:
        st.info("No scored window in this date range: the first part of the data is the training period of the "
                "detectors, which has no detector result.")
        return

    c = st.columns(6)
    c[0].metric("Scored windows", totals["scored"])
    c[1].metric("Flagged (statistical)", totals["stat_flagged"])
    c[2].metric("Flagged (Isolation Forest)", totals["if_flagged"])
    c[3].metric("Flagged by both", int(counts.set_index("category").loc["both", "windows"]))
    c[4].metric("Unclassified (statistical)", totals["stat_unclassified"])
    c[5].metric("No data", totals["no_data"])
    st.caption(f"Of the {totals['stat_unclassified']} statistically unclassified windows, "
               f"{totals['if_only_stat_unclassified']} are flagged by the Isolation Forest (category *Isolation Forest only*); "
               f"{totals['stat_unclassified'] - totals['if_only_stat_unclassified']} are shown as *Unclassified*.")

    st.subheader("Agreement of the two detectors")
    scored = counts[counts["category"].isin(ag.SCORED)].assign(share=lambda d: d["share"] * 100)
    st.dataframe(scored.rename(columns={"label": "Category", "windows": "Windows", "share": "Share of scored windows"})
                 [["Category", "Windows", "Share of scored windows"]],
                 hide_index=True, width="stretch",
                 column_config={"Share of scored windows": st.column_config.NumberColumn(format="%.1f %%")})
    st.caption("**Not scored (kept apart, never counted above):**")
    apart = counts[counts["category"].isin(ag.SEPARATE)]
    st.dataframe(apart.rename(columns={"label": "Category", "windows": "Windows"})[["Category", "Windows"]],
                 hide_index=True, width="stretch")
    st.caption("*No data* = low coverage. *No detector result* = the training period at the start of the data: the "
               "detectors only report the windows after it.")

    st.subheader("Timeline")
    changed = ag.changed_windows(view, flags) if flags is not None else None
    st.plotly_chart(timeline_figure(details, ag.day_bands(details), ag.time_ticks(details), changed), width="stretch")
    scores_from = ("the OFF run" if mapping == "off" else "the delivered ON run") if (mapping == "on" or comparison is not None) \
        else "no run (not available)"
    st.caption(f"One bar per 5-minute window, coloured by category; hover for the feature values, the statistical score with "
               f"the feature that drove it, and the Isolation Forest score (scores of {scores_from}). "
               "The band above marks the days: grey = weekday, light blue = **Saturday**, dark blue = **Sunday**. "
               "The axis is continuous time labelled in Berlin time; on 25 Oct the hour 02:00-03:00 happens twice "
               "(UTC+02:00, then UTC+01:00) and is drawn twice."
               + (" Black markers: windows whose result changes when the near-miss input is switched." if changed is not None else ""))

    if changed is not None:
        s = ag.change_summary(changed)
        st.subheader("Windows that change with the near-miss input")
        if changed.empty:
            st.info("No window of this date range changes.")
        else:
            st.caption(f"**{s['windows']} windows change between OFF and ON:** {s['if_change']} are Isolation Forest decisions "
                       f"({s['if_added']} flags added with ON, {s['if_removed']} removed) and {s['stat_only']} is a statistical "
                       "window (flagged or unclassified changes). Most of them have no near miss: the count is only an "
                       "extra input, it moves the Isolation Forest's cut-off.")
            st.dataframe(changed_table(changed, view), hide_index=True, width="stretch")

    render_map(details, info, source, source_dir, zones_file)
