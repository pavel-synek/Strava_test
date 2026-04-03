import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from metrics import compute_streak
from charts.theme import TEMPLATE, SPORT_COLORS


def render(acts: pd.DataFrame, config: dict):
    if acts.empty:
        st.info("No activities match the current filters.")
        return

    _kpis(acts, config)
    st.divider()

    col1, col2 = st.columns([2, 1])
    with col1:
        _weekly_heatmap(acts)
    with col2:
        _sport_distribution(acts)

    st.divider()
    _monthly_bar(acts)
    st.divider()
    _streak_metrics(acts)


def _kpis(acts: pd.DataFrame, config: dict):
    # Current period totals
    total_acts = len(acts)
    total_km = acts["distance_km"].sum()
    total_elev = acts["total_elevation_gain"].sum()
    total_hours = acts["moving_time"].sum() / 3600

    # Year-over-year delta: same date range shifted by 1 year
    now = pd.Timestamp.now(tz="Europe/Prague")
    one_year_ago = now - pd.DateOffset(years=1)
    prev_acts = acts[acts["start_date_local"] < one_year_ago]
    prev_km = prev_acts["distance_km"].sum()
    prev_elev = prev_acts["total_elevation_gain"].sum()
    prev_hours = prev_acts["moving_time"].sum() / 3600

    cols = st.columns(4)
    cols[0].metric("Activities", f"{total_acts:,}")
    cols[1].metric(
        "Distance", f"{total_km:,.0f} km",
        delta=f"{total_km - prev_km:+.0f} km vs prev year" if prev_km > 0 else None,
    )
    cols[2].metric(
        "Elevation", f"{total_elev:,.0f} m",
        delta=f"{total_elev - prev_elev:+.0f} m vs prev year" if prev_elev > 0 else None,
    )
    cols[3].metric(
        "Moving time", f"{total_hours:,.0f} h",
        delta=f"{total_hours - prev_hours:+.0f} h vs prev year" if prev_hours > 0 else None,
    )


def _weekly_heatmap(acts: pd.DataFrame):
    st.subheader("Weekly mileage heatmap")
    df = acts.copy()
    df["iso_week"] = df["start_date_local"].dt.isocalendar().week.astype(int)
    df["year"] = df["start_date_local"].dt.isocalendar().year.astype(int)
    weekly = df.groupby(["year", "iso_week"])["distance_km"].sum().reset_index()
    pivot = weekly.pivot(index="iso_week", columns="year", values="distance_km").fillna(0)

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=[str(y) for y in pivot.columns],
            y=[f"W{w:02d}" for w in pivot.index],
            colorscale="Greens",
            hovertemplate="Year: %{x}<br>Week: %{y}<br>Distance: %{z:.1f} km<extra></extra>",
            showscale=True,
            colorbar=dict(title="km"),
        )
    )
    fig.update_layout(
        template=TEMPLATE,
        height=500,
        xaxis_title="Year",
        yaxis_title="Week",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=50, r=20, t=30, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)


def _monthly_bar(acts: pd.DataFrame):
    st.subheader("Monthly distance & elevation")
    df = acts.copy()
    df["month_str"] = df["start_date_local"].dt.strftime("%Y-%m")
    monthly = df.groupby("month_str").agg(
        distance_km=("distance_km", "sum"),
        elevation=("total_elevation_gain", "sum"),
    ).reset_index().sort_values("month_str")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly["month_str"],
        y=monthly["distance_km"],
        name="Distance (km)",
        marker_color="#1ABC9C",
        yaxis="y1",
    ))
    fig.add_trace(go.Bar(
        x=monthly["month_str"],
        y=monthly["elevation"],
        name="Elevation (m)",
        marker_color="#E67E22",
        yaxis="y2",
        opacity=0.7,
    ))
    fig.update_layout(
        template=TEMPLATE,
        height=350,
        barmode="overlay",
        yaxis=dict(title="Distance (km)"),
        yaxis2=dict(title="Elevation (m)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=50, r=70, t=30, b=80),
        xaxis=dict(tickangle=-45),
    )
    st.plotly_chart(fig, use_container_width=True)


def _sport_distribution(acts: pd.DataFrame):
    st.subheader("Activity types")
    sport_counts = acts.groupby("sport_type").agg(
        count=("id", "count"),
        distance_km=("distance_km", "sum"),
    ).reset_index()
    colors = [SPORT_COLORS.get(s, "#BDC3C7") for s in sport_counts["sport_type"]]
    fig = px.pie(
        sport_counts,
        values="count",
        names="sport_type",
        hole=0.4,
        color="sport_type",
        color_discrete_map=SPORT_COLORS,
        custom_data=["distance_km"],
    )
    fig.update_traces(
        hovertemplate="<b>%{label}</b><br>%{value} activities<br>%{customdata[0]:.0f} km<extra></extra>"
    )
    fig.update_layout(template=TEMPLATE, height=320, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)


def _streak_metrics(acts: pd.DataFrame):
    st.subheader("Running streaks")
    current, longest = compute_streak(acts)
    run_acts = acts[acts["sport_type"].isin(["Run", "TrailRun"])]
    this_year = acts["start_date_local"].dt.year.max() if not acts.empty else 0
    days_active_this_year = run_acts[run_acts["year"] == this_year]["date"].nunique()
    days_in_year = 366 if this_year % 4 == 0 else 365

    cols = st.columns(3)
    cols[0].metric("Current streak", f"{current} days")
    cols[1].metric("Longest streak", f"{longest} days")
    cols[2].metric(
        f"Active days in {this_year}",
        f"{days_active_this_year}",
        delta=f"{days_active_this_year / days_in_year * 100:.0f}% of year",
    )
