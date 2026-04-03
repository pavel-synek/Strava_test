import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from metrics import compute_aerobic_efficiency
from charts.theme import TEMPLATE, ZONE_COLORS


def render(acts: pd.DataFrame, streams_df, zone_summary: pd.DataFrame, hr_drift_df: pd.DataFrame, config: dict):
    zones = config["zones"]

    _zone_definitions(zones, config["max_hr"])
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        _rolling_time_in_zones(acts, zone_summary, zones)
    with col2:
        _aerobic_efficiency(acts, config)
    st.divider()
    _hr_drift(acts, hr_drift_df)


def _zone_definitions(zones: dict, max_hr: float):
    st.subheader(f"HR Zone Definitions (Max HR: {max_hr:.0f} bpm)")
    rows = []
    for name, (lo, hi) in zones.items():
        pct_lo = lo / max_hr * 100
        pct_hi = min(hi / max_hr * 100, 100)
        rows.append({"Zone": name, "Min BPM": f"{lo:.0f}", "Max BPM": f"{hi:.0f}", "% Max HR": f"{pct_lo:.0f}–{pct_hi:.0f}%"})
    zone_df = pd.DataFrame(rows)
    st.dataframe(
        zone_df.style.apply(
            lambda col: [f"background-color: {ZONE_COLORS.get(v, '#555')}33" for v in zone_df["Zone"]],
            subset=["Zone"],
        ),
        hide_index=True,
        use_container_width=True,
    )


def _rolling_time_in_zones(acts: pd.DataFrame, zone_summary: pd.DataFrame, zones: dict):
    st.subheader("Time in zones over time")
    if zone_summary.empty:
        st.info("No heart rate stream data available.")
        return

    window_label = st.selectbox("Rolling window", ["30 days", "90 days", "365 days"], index=1, key="zone_window")
    window_days = {"30 days": 30, "90 days": 90, "365 days": 365}[window_label]

    # Join zone summary with activity dates
    zone_cols = [c for c in zone_summary.columns if c.endswith("_sec")]
    merged = acts[["id", "start_date_local"]].merge(
        zone_summary.rename(columns={"activity_id": "id"}), on="id", how="inner"
    )
    if merged.empty:
        st.info("No zone data to display after joining with activities.")
        return
    merged = merged.sort_values("start_date_local")
    merged = merged.set_index("start_date_local")

    # Daily sum of seconds per zone, then rolling
    daily = merged[zone_cols].resample("D").sum()
    rolled = daily.rolling(f"{window_days}D", min_periods=1).sum()

    # Normalise to percentage
    total = rolled.sum(axis=1).replace(0, np.nan)
    pct = rolled.div(total, axis=0) * 100

    zone_names = [c.replace("_sec", "") for c in zone_cols]
    fig = go.Figure()
    for i, (col, name) in enumerate(zip(zone_cols, zone_names)):
        if col not in pct.columns:
            continue
        fig.add_trace(go.Scatter(
            x=pct.index,
            y=pct[col],
            name=name,
            stackgroup="one",
            fillcolor=ZONE_COLORS.get(name, "#999"),
            line=dict(color=ZONE_COLORS.get(name, "#999"), width=0.5),
            hovertemplate=f"{name}: %{{y:.1f}}%<extra></extra>",
        ))
    fig.update_layout(
        template=TEMPLATE,
        height=350,
        yaxis=dict(title="% of training time", range=[0, 100]),
        xaxis_title="Date",
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=50, r=20, t=30, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)


def _aerobic_efficiency(acts: pd.DataFrame, config: dict):
    st.subheader("Aerobic efficiency trend")
    st.caption("Average speed ÷ average HR — rising line = getting fitter at the same HR")

    weekly = compute_aerobic_efficiency(acts)
    if weekly.empty:
        st.info("Not enough running data with heart rate to compute aerobic efficiency.")
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=weekly["week_start"],
        y=weekly["ae_mean"],
        mode="markers",
        marker=dict(size=6, color="#4A90D9", opacity=0.5),
        name="Weekly AE",
        hovertemplate="Week: %{x|%b %Y}<br>AE: %{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=weekly["week_start"],
        y=weekly["ae_rolling"],
        mode="lines",
        line=dict(color="#1ABC9C", width=2),
        name="4-week avg",
        hovertemplate="4w avg: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        template=TEMPLATE,
        height=350,
        yaxis_title="Speed / HR  (m·s⁻¹ / bpm)",
        xaxis_title="Date",
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=50, r=20, t=30, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)


def _hr_drift(acts: pd.DataFrame, hr_drift_df: pd.DataFrame):
    st.subheader("HR drift per activity")
    st.caption("Points above the diagonal = HR rose during the run (cardiac drift). Colour = pace.")

    if hr_drift_df.empty:
        st.info("No HR stream data available for drift analysis.")
        return

    merged = hr_drift_df.merge(
        acts[["id", "start_date_local", "pace_min_per_km", "distance_km"]].rename(columns={"id": "activity_id"}),
        on="activity_id",
        how="left",
    )

    max_hr_val = max(merged["early_hr"].max(), merged["late_hr"].max())
    min_hr_val = min(merged["early_hr"].min(), merged["late_hr"].min())

    fig = px.scatter(
        merged,
        x="early_hr",
        y="late_hr",
        color="pace_min_per_km",
        size="distance_km",
        size_max=12,
        color_continuous_scale="RdYlGn_r",
        labels={"early_hr": "Early HR (bpm)", "late_hr": "Late HR (bpm)", "pace_min_per_km": "Pace (min/km)"},
        hover_data={"start_date_local": True, "distance_km": ":.1f"},
        template=TEMPLATE,
    )
    # Diagonal reference line
    fig.add_shape(
        type="line",
        x0=min_hr_val, y0=min_hr_val,
        x1=max_hr_val, y1=max_hr_val,
        line=dict(color="white", dash="dash", width=1),
    )
    fig.update_layout(
        height=380,
        margin=dict(l=50, r=20, t=30, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)
