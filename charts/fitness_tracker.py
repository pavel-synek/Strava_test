import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from metrics import make_daily_trimp, compute_atl_ctl_tsb
from charts.theme import TEMPLATE


def render(acts: pd.DataFrame, config: dict):
    resting_hr = config["resting_hr"]
    max_hr = config["max_hr"]

    daily_trimp = make_daily_trimp(acts, resting_hr, max_hr)
    if daily_trimp.sum() == 0:
        st.info("No heart rate data available to compute training load.")
        return

    form_df = compute_atl_ctl_tsb(daily_trimp)

    _current_form_kpis(form_df)
    st.divider()
    _atl_ctl_chart(form_df, acts)


def _current_form_kpis(form_df: pd.DataFrame):
    latest = form_df.iloc[-1]
    week_ago = form_df.iloc[-8] if len(form_df) >= 8 else form_df.iloc[0]

    cols = st.columns(3)
    cols[0].metric(
        "Fitness (CTL)",
        f"{latest['CTL']:.1f}",
        delta=f"{latest['CTL'] - week_ago['CTL']:+.1f} vs 7 days ago",
    )
    cols[1].metric(
        "Fatigue (ATL)",
        f"{latest['ATL']:.1f}",
        delta=f"{latest['ATL'] - week_ago['ATL']:+.1f} vs 7 days ago",
        delta_color="inverse",
    )
    tsb_val = latest["TSB"]
    tsb_delta = latest["TSB"] - week_ago["TSB"]
    cols[2].metric(
        "Form (TSB)",
        f"{tsb_val:.1f}",
        delta=f"{tsb_delta:+.1f} vs 7 days ago",
        help="Positive TSB = fresh/rested. Negative TSB = fatigued. Optimal racing zone: +5 to +25.",
    )


def _atl_ctl_chart(form_df: pd.DataFrame, acts: pd.DataFrame):
    st.subheader("Training load: Fitness / Fatigue / Form")
    st.caption("CTL (42-day) = fitness base  ·  ATL (7-day) = current fatigue  ·  TSB = CTL − ATL (form)")

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # CTL line
    fig.add_trace(go.Scatter(
        x=form_df.index,
        y=form_df["CTL"],
        mode="lines",
        name="Fitness (CTL)",
        line=dict(color="#4A90D9", width=2),
        hovertemplate="CTL: %{y:.1f}<extra></extra>",
    ), secondary_y=False)

    # ATL line
    fig.add_trace(go.Scatter(
        x=form_df.index,
        y=form_df["ATL"],
        mode="lines",
        name="Fatigue (ATL)",
        line=dict(color="#E67E22", width=2, dash="dash"),
        hovertemplate="ATL: %{y:.1f}<extra></extra>",
    ), secondary_y=False)

    # TSB bars (green = positive/fresh, red = negative/fatigued)
    tsb = form_df["TSB"]
    fig.add_trace(go.Bar(
        x=form_df.index,
        y=tsb,
        name="Form (TSB)",
        marker_color=np.where(tsb >= 0, "#27AE60", "#E74C3C"),
        opacity=0.5,
        hovertemplate="TSB: %{y:.1f}<extra></extra>",
    ), secondary_y=True)

    # Activity dots sized by distance
    if not acts.empty:
        act_dates = pd.to_datetime(acts["date"])
        act_ctl = form_df["CTL"].reindex(act_dates, method="nearest")
        fig.add_trace(go.Scatter(
            x=act_dates,
            y=act_ctl.values,
            mode="markers",
            name="Activity",
            marker=dict(
                size=np.clip(acts["distance_km"].fillna(5) / 3, 4, 20),
                color="#1ABC9C",
                opacity=0.6,
                symbol="circle",
            ),
            hovertemplate="<b>%{text}</b><br>%{x|%b %d, %Y}<extra></extra>",
            text=acts["name"].fillna("Activity"),
        ), secondary_y=False)

    fig.add_hline(y=0, line=dict(color="white", dash="dot", width=1), secondary_y=True)

    fig.update_layout(
        template=TEMPLATE,
        height=450,
        barmode="overlay",
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=50, r=70, t=50, b=50),
    )
    fig.update_yaxes(title_text="Load (TRIMP units)", secondary_y=False)
    fig.update_yaxes(title_text="Form (TSB)", secondary_y=True)

    st.plotly_chart(fig, use_container_width=True)
