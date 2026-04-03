import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from metrics import compute_split_stats
from charts.theme import TEMPLATE


def render(acts: pd.DataFrame, details: pd.DataFrame, config: dict):
    split_stats = compute_split_stats(acts, details)

    col1, col2 = st.columns(2)
    with col1:
        _split_trend(split_stats)
    with col2:
        _consistency_trend(split_stats)
    st.divider()
    _best_efforts(acts)


def _split_trend(split_stats: pd.DataFrame):
    st.subheader("Positive vs negative splits")
    st.caption("Negative values = faster 2nd half (negative split = good pacing).")

    if split_stats.empty:
        st.info("No split data available.")
        return

    df = split_stats.dropna(subset=["split_diff"]).copy()
    df["rolling"] = df["split_diff"].rolling(20, min_periods=5).mean()

    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color="white", dash="dot", width=1))
    fig.add_trace(go.Scatter(
        x=df["start_date_local"],
        y=df["split_diff"],
        mode="markers",
        marker=dict(
            color=np.where(df["split_diff"] < 0, "#27AE60", "#E74C3C"),
            size=6,
            opacity=0.6,
        ),
        name="Split diff",
        hovertemplate="Date: %{x|%b %d, %Y}<br>Split diff: %{y:+.0f} s/km<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["start_date_local"],
        y=df["rolling"],
        mode="lines",
        line=dict(color="#F1C40F", width=2),
        name="20-run avg",
        hovertemplate="20-run avg: %{y:+.0f} s/km<extra></extra>",
    ))
    fig.update_layout(
        template=TEMPLATE,
        height=320,
        yaxis_title="2nd half – 1st half (sec/km)",
        xaxis_title="Date",
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=50, r=20, t=30, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)


def _consistency_trend(split_stats: pd.DataFrame):
    st.subheader("Pacing consistency")
    st.caption("Lower std deviation = more even pacing across km splits.")

    if split_stats.empty:
        st.info("No split data available.")
        return

    df = split_stats.dropna(subset=["pace_std"]).copy()
    df["rolling"] = df["pace_std"].rolling(20, min_periods=5).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["start_date_local"],
        y=df["pace_std"],
        mode="markers",
        marker=dict(color="#4A90D9", size=5, opacity=0.5),
        name="Pace std",
        hovertemplate="Date: %{x|%b %d, %Y}<br>Std: %{y:.1f} s/km<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["start_date_local"],
        y=df["rolling"],
        mode="lines",
        line=dict(color="#1ABC9C", width=2),
        name="20-run avg",
        hovertemplate="20-run avg: %{y:.1f} s/km<extra></extra>",
    ))
    fig.update_layout(
        template=TEMPLATE,
        height=320,
        yaxis_title="Std dev of km paces (sec/km)",
        xaxis_title="Date",
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=50, r=20, t=30, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)


def _best_efforts(acts: pd.DataFrame):
    st.subheader("Best efforts over time (estimated)")
    st.caption("Estimated from average pace of activities ≥ each distance threshold. Not race efforts.")

    thresholds = {"1 km": 1.0, "5 km": 5.0, "10 km": 10.0, "Half marathon": 21.0, "Marathon": 42.0}
    run_acts = acts[acts["sport_type"].isin(["Run", "TrailRun"])].copy()
    run_acts = run_acts[run_acts["average_heartrate"].notna() | run_acts["pace_min_per_km"].notna()]
    run_acts["month"] = run_acts["start_date_local"].dt.to_period("M")

    fig = go.Figure()
    colors = ["#4A90D9", "#27AE60", "#F1C40F", "#E67E22", "#E74C3C"]
    any_data = False

    for (label, min_km), color in zip(thresholds.items(), colors):
        subset = run_acts[run_acts["distance_km"] >= min_km * 0.9].copy()
        if subset.empty:
            continue
        # Best pace per month (lowest pace = fastest)
        monthly_best = subset.groupby("month")["pace_min_per_km"].min().reset_index()
        monthly_best = monthly_best.sort_values("month")
        monthly_best["month_start"] = monthly_best["month"].dt.start_time
        # Running personal best (cumulative minimum)
        monthly_best["pb"] = monthly_best["pace_min_per_km"].cummin()

        any_data = True
        fig.add_trace(go.Scatter(
            x=monthly_best["month_start"],
            y=monthly_best["pace_min_per_km"],
            mode="markers",
            marker=dict(color=color, size=5, opacity=0.4),
            name=f"{label} (monthly)",
            legendgroup=label,
            showlegend=True,
            hovertemplate=f"{label}: %{{y:.2f}} min/km<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=monthly_best["month_start"],
            y=monthly_best["pb"],
            mode="lines",
            line=dict(color=color, width=2),
            name=f"{label} PB",
            legendgroup=label,
            showlegend=False,
            hovertemplate=f"{label} PB: %{{y:.2f}} min/km<extra></extra>",
        ))

    if not any_data:
        st.info("Not enough running data to estimate best efforts.")
        return

    fig.update_layout(
        template=TEMPLATE,
        height=380,
        yaxis_title="Pace (min/km)",
        yaxis=dict(autorange="reversed"),
        xaxis_title="Date",
        legend=dict(orientation="h", y=1.12),
        margin=dict(l=50, r=20, t=40, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)
