import pandas as pd
import streamlit as st

from data_loader import (
    load_activities,
    load_activity_details,
    load_streams,
    get_zone_summary,
    get_all_hr_drift,
)
from metrics import compute_hr_zones, default_max_hr

st.set_page_config(
    layout="wide",
    page_title="Strava Training Dashboard",
    page_icon="🏃",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("Settings")

acts_all = load_activities()
details_all = load_activity_details()

min_date = acts_all["start_date_local"].dt.date.min()
max_date = acts_all["start_date_local"].dt.date.max()
date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    date_start, date_end = date_range
else:
    date_start, date_end = min_date, max_date

all_sports = sorted(acts_all["sport_type"].dropna().unique().tolist())
default_sports = [s for s in ["Run", "TrailRun"] if s in all_sports]
selected_sports = st.sidebar.multiselect("Sport types", all_sports, default=default_sports)

suggested_max_hr = default_max_hr(acts_all)
max_hr = st.sidebar.number_input(
    "Max HR (bpm)",
    min_value=150, max_value=220,
    value=suggested_max_hr,
    help="Used to compute HR zones. Default is 98th percentile of recorded max HR.",
)
resting_hr = st.sidebar.number_input(
    "Resting HR (bpm)",
    min_value=30, max_value=80, value=50,
    help="Used in TRIMP calculation.",
)
zone_model = st.sidebar.selectbox("Zone model", ["5-Zone", "3-Zone"])

st.sidebar.divider()
st.sidebar.caption(f"Data: {len(acts_all):,} activities · {min_date} → {max_date}")

# ── Config & filter ───────────────────────────────────────────────────────────
config = {
    "max_hr": float(max_hr),
    "resting_hr": float(resting_hr),
    "zone_model": zone_model,
    "zones": compute_hr_zones(float(max_hr), "5zone" if zone_model == "5-Zone" else "3zone"),
    "date_start": date_start,
    "date_end": date_end,
}

date_mask = (
    (acts_all["start_date_local"].dt.date >= date_start) &
    (acts_all["start_date_local"].dt.date <= date_end)
)
sport_mask = acts_all["sport_type"].isin(selected_sports) if selected_sports else pd.Series(True, index=acts_all.index)
filtered_acts = acts_all[date_mask & sport_mask].copy()

# ── Stream data (loaded once, cached) ────────────────────────────────────────
# Loaded here (not inside tab blocks) so zone_summary is available to both
# tab2 (HR Zones) and tab5 (Periodization) without double-loading.
with st.spinner("Loading stream data (first load may take ~10 seconds)…"):
    streams = load_streams()
    zones_tuple = tuple(sorted(config["zones"].items()))
    zone_summary = get_zone_summary(streams, zones_tuple)
    hr_drift_df = get_all_hr_drift(streams)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview",
    "HR Zones & Efficiency",
    "Fitness Tracker",
    "Pacing & Splits",
    "Volume & Periodization",
])

with tab1:
    from charts.overview import render as render_overview
    render_overview(filtered_acts, config)

with tab2:
    from charts.hr_zones import render as render_hr
    render_hr(filtered_acts, streams, zone_summary, hr_drift_df, config)

with tab3:
    from charts.fitness_tracker import render as render_fitness
    render_fitness(filtered_acts, config)

with tab4:
    from charts.pacing import render as render_pacing
    render_pacing(filtered_acts, details_all, config)

with tab5:
    from charts.periodization import render as render_period
    render_period(filtered_acts, zone_summary, config)
