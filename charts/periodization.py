import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from metrics import make_daily_trimp, compute_training_monotony
from charts.theme import TEMPLATE, ZONE_COLORS


def render(acts: pd.DataFrame, zone_summary: pd.DataFrame, config: dict):
    col1, col2 = st.columns(2)
    with col1:
        _weekly_volume(acts)
    with col2:
        _year_over_year(acts)
    st.divider()
    _training_monotony(acts, config)
    st.divider()
    _intensity_distribution(acts, zone_summary, config)


def _weekly_volume(acts: pd.DataFrame):
    st.subheader("Weekly volume")
    weekly = acts.groupby("week").agg(
        distance_km=("distance_km", "sum"),
    ).reset_index()
    weekly["week_start"] = weekly["week"].dt.start_time
    weekly = weekly.sort_values("week_start")
    weekly["rolling_4w"] = weekly["distance_km"].rolling(4, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=weekly["week_start"],
        y=weekly["distance_km"],
        name="Weekly km",
        marker_color="#4A90D9",
        opacity=0.7,
        hovertemplate="Week of %{x|%b %d}<br>%{y:.1f} km<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=weekly["week_start"],
        y=weekly["rolling_4w"],
        mode="lines",
        name="4-week avg",
        line=dict(color="#1ABC9C", width=2),
        hovertemplate="4w avg: %{y:.1f} km<extra></extra>",
    ))
    fig.update_layout(
        template=TEMPLATE,
        height=320,
        yaxis_title="Distance (km)",
        xaxis_title="Week",
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=50, r=20, t=30, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)


def _year_over_year(acts: pd.DataFrame):
    st.subheader("Year-over-year monthly comparison")
    df = acts.copy()
    df["month_num"] = df["start_date_local"].dt.month
    yearly = df.groupby(["year", "month_num"])["distance_km"].sum().reset_index()
    yearly["year"] = yearly["year"].astype(str)

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig = px.line(
        yearly,
        x="month_num",
        y="distance_km",
        color="year",
        markers=True,
        template=TEMPLATE,
        labels={"month_num": "Month", "distance_km": "Distance (km)", "year": "Year"},
    )
    fig.update_layout(
        height=320,
        xaxis=dict(tickvals=list(range(1, 13)), ticktext=month_names),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=50, r=20, t=30, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)


def _training_monotony(acts: pd.DataFrame, config: dict):
    st.subheader("Training monotony")
    st.caption("Monotony = rolling mean / rolling std of daily load. >1.5 = caution, >2.0 = injury risk zone.")

    daily_trimp = make_daily_trimp(acts, config["resting_hr"], config["max_hr"])
    if daily_trimp.sum() == 0:
        st.info("No heart rate data available for monotony calculation.")
        return

    monotony = compute_training_monotony(daily_trimp)
    monotony = monotony.dropna()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monotony.index,
        y=monotony.values,
        mode="lines",
        line=dict(color="#4A90D9", width=1.5),
        name="Monotony",
        hovertemplate="Date: %{x|%b %d, %Y}<br>Monotony: %{y:.2f}<extra></extra>",
    ))
    fig.add_hline(y=1.5, line=dict(color="#F1C40F", dash="dash", width=1), annotation_text="Caution (1.5)", annotation_position="top right")
    fig.add_hline(y=2.0, line=dict(color="#E74C3C", dash="dash", width=1), annotation_text="Risk (2.0)", annotation_position="top right")
    fig.update_layout(
        template=TEMPLATE,
        height=280,
        yaxis_title="Monotony",
        xaxis_title="Date",
        margin=dict(l=50, r=80, t=30, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)


def _intensity_distribution(acts: pd.DataFrame, zone_summary: pd.DataFrame, config: dict):
    st.subheader("Easy / Moderate / Hard monthly distribution")
    st.caption("Based on time in HR zones from stream data. Easy = Z1+Z2, Moderate = Z3, Hard = Z4+Z5.")

    if zone_summary.empty:
        st.info("No stream HR data available for intensity distribution.")
        return

    zone_cols = [c for c in zone_summary.columns if c.endswith("_sec")]
    merged = acts[["id", "start_date_local", "month"]].merge(
        zone_summary.rename(columns={"activity_id": "id"}),
        on="id",
        how="inner",
    )
    if merged.empty:
        st.info("Could not match zone data to activities.")
        return

    model = config.get("zone_model", "5-Zone")
    if model == "3-Zone":
        merged["easy_sec"] = merged.get("Easy_sec", pd.Series(0, index=merged.index)).fillna(0)
        merged["moderate_sec"] = merged.get("Moderate_sec", pd.Series(0, index=merged.index)).fillna(0)
        merged["hard_sec"] = merged.get("Hard_sec", pd.Series(0, index=merged.index)).fillna(0)
    else:
        merged["easy_sec"] = (
            merged.get("Z1_sec", pd.Series(0, index=merged.index)).fillna(0) +
            merged.get("Z2_sec", pd.Series(0, index=merged.index)).fillna(0)
        )
        merged["moderate_sec"] = merged.get("Z3_sec", pd.Series(0, index=merged.index)).fillna(0).values
        merged["hard_sec"] = (
            merged.get("Z4_sec", pd.Series(0, index=merged.index)).fillna(0) +
            merged.get("Z5_sec", pd.Series(0, index=merged.index)).fillna(0)
        )

    monthly = merged.groupby("month")[["easy_sec", "moderate_sec", "hard_sec"]].sum().reset_index()
    monthly["total"] = monthly[["easy_sec", "moderate_sec", "hard_sec"]].sum(axis=1)
    monthly["easy_pct"] = monthly["easy_sec"] / monthly["total"].replace(0, np.nan) * 100
    monthly["moderate_pct"] = monthly["moderate_sec"] / monthly["total"].replace(0, np.nan) * 100
    monthly["hard_pct"] = monthly["hard_sec"] / monthly["total"].replace(0, np.nan) * 100
    monthly["month_str"] = monthly["month"].astype(str)
    monthly = monthly.sort_values("month")

    fig = go.Figure()
    for col, name, color in [
        ("easy_pct", "Easy (Z1+Z2)", "#27AE60"),
        ("moderate_pct", "Moderate (Z3)", "#F1C40F"),
        ("hard_pct", "Hard (Z4+Z5)", "#E74C3C"),
    ]:
        fig.add_trace(go.Bar(
            x=monthly["month_str"],
            y=monthly[col],
            name=name,
            marker_color=color,
            hovertemplate=f"{name}: %{{y:.1f}}%<extra></extra>",
        ))
    fig.update_layout(
        template=TEMPLATE,
        height=320,
        barmode="stack",
        yaxis=dict(title="% of training time", range=[0, 100]),
        xaxis=dict(title="Month", tickangle=-45),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=50, r=20, t=30, b=80),
    )
    st.plotly_chart(fig, use_container_width=True)
