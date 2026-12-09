"""K305 anomaly dashboard. Run from the project root:  streamlit run dashboard/app.py

Shows ONE source at a time (NewSense or Ouster), from ``data/processed/dashboard/<source>/``, built by
``scripts/make_dashboard_data.py`` and ``scripts/build_dashboard_table.py``.
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# the view modules next to this file, and the package under src/ (so the page also runs without ``pip install -e .``)
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]
import agreement_view  # noqa: E402

# the environment variable is for the tests
DATA = Path(os.environ.get("K305_DASHBOARD_DATA",
                           Path(__file__).resolve().parents[1] / "data" / "processed" / "dashboard"))
TZ = "Europe/Berlin"
ZONES_FILE = Path(__file__).resolve().parents[1] / "zones" / "k305_zones.geojson"          # the 23 zones of the city signal plan
FLAGS_FILE = Path(__file__).resolve().parents[1] / "reports" / "detector_comparison" / "window_flags.csv"   # near-miss input OFF / ON, per window
FEATURES = {
    "traffic_volume": "Traffic volume (vehicles / window)",
    "avg_speed_kmh": "Average speed (km/h)",
    "stopped_vehicle_count": "Stopped vehicles",
    "max_queue_vehicle_count": "Max queue (vehicles, minimum)",
}
FLAGGED = {"flagged_both", "flagged_statistical", "flagged_isolation_forest"}
SHADE_OPTIONS = {
    "Statistical only": {"flagged_statistical", "flagged_both"},
    "Isolation Forest only": {"flagged_isolation_forest", "flagged_both"},
    "Both detectors": {"flagged_both"},
}
STAT_THRESHOLD = 3.5  # robust Z (default of detect_statistical_anomalies)
IF_THRESHOLD = 0.0    # score = -decision_function; > 0 means flagged
UNCLASSIFIED_COLOR = "#ff9f1c"
STATUS_TEXT = {
    "flagged_both": "flagged by both",
    "flagged_statistical": "flagged: statistical",
    "flagged_isolation_forest": "flagged: Isolation Forest",
    "unclassified": "unclassified",
}

st.set_page_config(page_title="K305 anomalies", layout="wide")


@st.cache_data
def load(source, stamp):                       # stamp: file time, so a rebuilt table is read again
    df = pd.read_csv(DATA / source / "dashboard_table.csv")
    drv = pd.read_csv(DATA / source / "dashboard_drivers.csv")
    for d in (df, drv):
        d["window_start"] = pd.to_datetime(d["window_start"], utc=True)
        d["window_end"] = pd.to_datetime(d["window_end"], utc=True)
    df["t"] = df["window_start"].dt.tz_convert(TZ)
    df = df.sort_values("window_start").reset_index(drop=True)
    # the charts use local clock time; the end is start + window length, so it never runs backwards at the clock change
    df["wall"] = df["t"].dt.tz_localize(None)
    df["wall_end"] = df["wall"] + (df["window_end"] - df["window_start"])
    df["utc_offset"] = df["t"].map(lambda t: t.strftime("%z")[:3] + ":" + t.strftime("%z")[3:])
    return df, drv


def runs(df, mask):
    """Consecutive windows where mask is True -> list of (start, end) in clock time.
    A run is also cut where the UTC offset changes (the repeated hour of 25 Oct)."""
    m = mask.reset_index(drop=True)
    d = df.reset_index(drop=True)
    group = ((m != m.shift()) | (d["utc_offset"] != d["utc_offset"].shift())).cumsum()
    out = []
    for _, idx in d[m].groupby(group[m]).groups.items():
        out.append((d.loc[idx[0], "wall"], d.loc[idx[-1], "wall_end"]))
    return out


def with_breaks(df):
    """An empty row where the UTC offset changes, so that no line is drawn backwards through the repeated hour."""
    cut = df.index[(df["utc_offset"] != df["utc_offset"].shift()) & df["utc_offset"].shift().notna()]
    if not len(cut):
        return df
    blank = pd.DataFrame({"wall": df.loc[cut, "wall"].to_numpy()}, index=cut - 0.5)
    return pd.concat([df, blank]).sort_index(kind="stable")


def window_label(row):
    """Text of one window in the drop-down. The UTC offset keeps the two 02:00-03:00 hours of 25 Oct apart."""
    text = STATUS_TEXT[row.status]
    if row.stat_unclassified and row.status != "unclassified":
        text += "; statistical unclassified"
    return f"{row.t:%a %d %b %H:%M} (UTC{row.utc_offset})  {text}"


def shade(fig, spans, color, opacity):
    for x0, x1 in spans:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=opacity,
                      line_width=0, layer="below", row="all", col=1)


def export_buttons(fig, name):
    try:
        c1, c2, _ = st.columns([1, 1, 6])
        c1.download_button("PNG", fig.to_image(format="png", scale=2), f"{name}.png", "image/png", key=f"{name}-png")
        c2.download_button("SVG", fig.to_image(format="svg"), f"{name}.svg", "image/svg+xml", key=f"{name}-svg")
    except Exception as exc:  # kaleido missing
        st.caption(f"Export needs `pip install kaleido` ({type(exc).__name__}).")


available = {}
for f in sorted(DATA.glob("*/info.json")):
    if (f.parent / "dashboard_table.csv").exists():
        info = json.loads(f.read_text())
        available[info["label"]] = info
if not available:
    st.error("No dashboard data found. Run scripts/make_dashboard_data.py, then scripts/build_dashboard_table.py.")
    st.stop()

# ---- sidebar ---------------------------------------------------------------
OVERVIEW, AGREEMENT = "Overview", agreement_view.TITLE
page = st.sidebar.radio("View", [OVERVIEW, AGREEMENT], key="page")
st.sidebar.header("Filters")
info = available[st.sidebar.radio("Data source (never mixed)", sorted(available), key="source")]
source, detectors = info["source"], not info["detector_note"]
df, drivers = load(source, (DATA / source / "dashboard_table.csv").stat().st_mtime)
dmin, dmax = df["t"].dt.date.min(), df["t"].dt.date.max()
first = min(max(dmin, agreement_view.DEFAULT_START), dmax) if page == AGREEMENT else dmin   # second view: starts on the first scored day
picked = st.sidebar.date_input("Date range (Europe/Berlin)", (first, dmax), min_value=dmin, max_value=dmax,
                               key=f"dates-{source}" + ("-agreement" if page == AGREEMENT else ""))
if not isinstance(picked, (tuple, list)) or len(picked) != 2:
    st.info("Pick an end date to complete the range.")
    st.stop()
start, end = picked
shade_by = st.sidebar.radio("Shade windows flagged by", list(SHADE_OPTIONS)) if detectors and page == OVERVIEW else None
view = df[(df["t"].dt.date >= start) & (df["t"].dt.date <= end)]
if view.empty:
    st.info("No windows in this date range.")
    st.stop()

if page == AGREEMENT:                          # the second view: the code is in dashboard/agreement_view.py
    agreement_view.render(view, drivers, info, source, DATA / source, FLAGS_FILE, ZONES_FILE)
    st.stop()

# ---- header ----------------------------------------------------------------
st.title("K305: what is unusual?")
st.caption(f"Intersection K305 (Würzburger Str. / Dr.-Willi-Reiland-Ring), source: {info['label']}, "
           "5-minute windows, times in Europe/Berlin.")

notes = [
    "Zones are the **23 zones of the city signal plan** (11 detector lanes, 12 pedestrian crossing parts).",
    "**Queues are minimum values:** this source does not see all of every detector lane.",
    "**Near misses** are vehicle–pedestrian events with **PET ≤ 1 s** (centre points) on the crossings. None is "
    "confirmed, and a count of 0 does not show that nothing happened. They are not plotted.",
    "Volume and near-miss numbers are **lower bounds** (re-ID merging is off).",
    "NewSense and Ouster detect differently: **do not compare their numbers.**",
]
if source == "json_5min_aggregation":
    notes.append("The NewSense sensor position is **provisional** (no video check).")
if source == "ouster_log":
    notes.append("29 Oct, one morning only. This sensor saw **no pedestrian in crossing zone F7** and sees the lanes "
                 "D5.1, D5.2 and D11.1 only partly. 08:13:28–08:14:16 local: the recording changed its coordinate "
                 "frame, positions there are not reliable.")
if detectors:
    if "near_miss_count" in set(drivers["feature"]):          # what the shown results were really computed with
        notes.append("The **near-miss count is a detector input (provisional:** the events are not yet "
                     "video-verified). It changes which windows the Isolation Forest flags, also windows without a "
                     "near miss. The statistical detector cannot flag it here: its usual value is 0 and never varies.")
    else:
        notes.append("The near-miss count is **not** a detector input in these results.")
    scored = df[df["stat_score"].notna() | df["if_score"].notna()]
    fallback = int(drivers["baseline_source"].eq("fallback").sum())
    share = "Every comparison uses" if fallback == len(drivers) else f"{fallback} of {len(drivers)} comparisons use"
    notes.append(f"Detector results start at **{scored['t'].iloc[0]:%d %b %H:%M}**; earlier windows are the training "
                 f"period. {share} the fallback baseline (hour of day, weekdays and weekends pooled).")
    notes.append("**Unclassified** (amber) is not the same as normal: no detector flagged the window, and the "
                 "statistical detector could not decide.")
st.warning("Read with care:\n\n" + "\n".join(f"- {n}" for n in notes))

n = view["status"].value_counts()
if detectors:
    unclassified = int(view["stat_unclassified"].sum())
    also_flagged = unclassified - int(n.get("unclassified", 0))
    c = st.columns(6)
    c[0].metric("Scored windows", int(n.reindex(list(FLAGGED) + ["unclassified", "normal"]).sum()))
    c[1].metric("Flagged (statistical)", int(n.get("flagged_statistical", 0) + n.get("flagged_both", 0)))
    c[2].metric("Flagged (Isolation Forest)", int(n.get("flagged_isolation_forest", 0) + n.get("flagged_both", 0)))
    c[3].metric("Flagged by both", int(n.get("flagged_both", 0)))
    c[4].metric("Unclassified (statistical)", unclassified)
    c[5].metric("No data", int(n.get("no_data", 0)))
    if unclassified:
        st.caption(f"Of the {unclassified} statistically unclassified windows, {also_flagged} are flagged by the "
                   f"Isolation Forest and counted as flagged; {unclassified - also_flagged} are shown as unclassified.")
else:
    st.info(info["detector_note"])
    c = st.columns(2)
    c[0].metric("Windows", len(view))
    c[1].metric("No data", int(n.get("no_data", 0)))

flag_spans = runs(view, view["status"].isin(SHADE_OPTIONS[shade_by])) if detectors else []
unclassified_spans = runs(view, view["status"].eq("unclassified"))
nodata_spans = runs(view, view["status"].eq("no_data"))
plot = with_breaks(view.reset_index(drop=True))
if view.loc[view.duplicated("wall", keep=False), "wall"].size:
    st.caption("Clock change: on 25 Oct the hour 02:00–03:00 happens twice (UTC+02:00, then UTC+01:00). The charts "
               "draw both on the same positions, so shading there can belong to either hour. The drop-down below "
               "shows the UTC offset.")

# ---- feature panels --------------------------------------------------------
st.subheader("Traffic features")
fig_f = make_subplots(rows=len(FEATURES), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                      subplot_titles=list(FEATURES.values()))
for i, col in enumerate(FEATURES, start=1):
    fig_f.add_trace(go.Scatter(x=plot["wall"], y=plot[col], mode="lines", name=col,
                               line=dict(width=1.5, color="#1f77b4"), showlegend=False), row=i, col=1)
shade(fig_f, flag_spans, "#d62728", 0.25)
shade(fig_f, unclassified_spans, UNCLASSIFIED_COLOR, 0.25)
shade(fig_f, nodata_spans, "#7f7f7f", 0.45)
fig_f.update_layout(height=170 * len(FEATURES) + 80, margin=dict(t=40, b=30), hovermode="x unified")
st.plotly_chart(fig_f, width="stretch")
st.caption("Red shading = flagged window(s), amber = unclassified, grey = no data (low coverage)." if detectors
           else "Grey = no data (low coverage).")
export_buttons(fig_f, "k305_features")

if detectors:
    # ---- score panels ----------------------------------------------------------
    st.subheader("Detector scores")
    fig_s = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                          subplot_titles=("Statistical: max robust |Z| over features (threshold 3.5)",
                                          "Isolation Forest: anomaly score (flagged above 0)"))
    for row, (col, flag, thr, color) in enumerate(
            [("stat_score", "stat_flag", STAT_THRESHOLD, "#2ca02c"),
             ("if_score", "if_flag", IF_THRESHOLD, "#9467bd")], start=1):
        fig_s.add_trace(go.Scatter(x=plot["wall"], y=plot[col], mode="lines", line=dict(width=1.2, color=color),
                                   showlegend=False), row=row, col=1)
        hit = view[view[flag].eq(True)]
        fig_s.add_trace(go.Scatter(x=hit["wall"], y=hit[col], mode="markers",
                                   marker=dict(color="#d62728", size=5), name="flagged", showlegend=(row == 1)),
                        row=row, col=1)
        if row == 1:
            unsure = view[view["stat_unclassified"]]
            fig_s.add_trace(go.Scatter(x=unsure["wall"], y=unsure[col], mode="markers", name="unclassified",
                                       marker=dict(color=UNCLASSIFIED_COLOR, size=7, symbol="circle-open")), row=1, col=1)
        fig_s.add_hline(y=thr, line_dash="dash", line_color="#d62728", row=row, col=1)
    shade(fig_s, nodata_spans, "#7f7f7f", 0.45)
    fig_s.update_layout(height=520, margin=dict(t=50, b=30), hovermode="x unified")
    st.plotly_chart(fig_s, width="stretch")
    export_buttons(fig_s, "k305_scores")

    # ---- why was it flagged ----------------------------------------------------
    st.subheader("Why was a window flagged or unclassified?")
    listed = view[view["status"].isin(FLAGGED | {"unclassified"})]
    if listed.empty:
        st.info("No flagged or unclassified windows in this date range.")
    else:
        # one entry per window: the label holds the UTC offset, so the repeated hour cannot hide a window
        labels = {window_label(r): r.window_start for r in listed.itertuples()}
        choice = st.selectbox(f"Flagged or unclassified window ({len(labels)})", list(labels), key=f"window-{source}")
        d = drivers[drivers["window_start"] == labels[choice]].copy()
        flag = d["is_anomaly"].map(lambda v: "unclassified" if pd.isna(v) else ("flagged" if str(v) == "True" else ""))
        d["result"] = flag
        st.dataframe(d[["feature", "observed_value", "median", "robust_z", "result"]].round(2), hide_index=True,
                     width="stretch")
        for r in d[flag.eq("unclassified")].itertuples():
            why = ("its usual value never varies in the comparison data (MAD = 0), so a different value cannot be scored"
                   if r.baseline_status == "zero_mad" else f"no usable comparison value ({r.baseline_status})")
            st.caption(f"{r.feature}: unclassified because {why}.")
        st.caption("Statistical detector: a feature is flagged when |robust Z| > 3.5. "
                   "Isolation Forest gives one score per window and cannot say which feature caused it; "
                   "compare the observed values with their medians above.")
