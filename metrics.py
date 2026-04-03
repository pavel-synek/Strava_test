import json
import numpy as np
import pandas as pd


def compute_hr_zones(max_hr: float, model: str = "5zone") -> dict:
    if model == "3zone":
        boundaries = {"Easy": (0.0, 0.70), "Moderate": (0.70, 0.85), "Hard": (0.85, 1.01)}
    else:
        boundaries = {
            "Z1": (0.0, 0.60),
            "Z2": (0.60, 0.70),
            "Z3": (0.70, 0.80),
            "Z4": (0.80, 0.90),
            "Z5": (0.90, 1.01),
        }
    return {name: (lo * max_hr, hi * max_hr) for name, (lo, hi) in boundaries.items()}


def assign_hr_zone(heartrate_series: pd.Series, zones: dict) -> pd.Series:
    zone_names = list(zones.keys())
    boundaries = [zones[z][0] for z in zone_names] + [zones[zone_names[-1]][1]]
    return pd.cut(
        heartrate_series,
        bins=boundaries,
        labels=zone_names,
        right=False,
        include_lowest=True,
    )


def compute_trimp(acts: pd.DataFrame, resting_hr: float, max_hr: float) -> pd.Series:
    hr_range = max_hr - resting_hr
    if hr_range <= 0:
        return pd.Series(np.nan, index=acts.index)
    hr_ratio = (acts["average_heartrate"] - resting_hr) / hr_range
    hr_ratio = hr_ratio.clip(0.01, 1.0)
    trimp = acts["moving_time_min"] * hr_ratio * 0.64 * np.exp(1.92 * hr_ratio)
    trimp = trimp.where(acts["average_heartrate"].notna())
    return trimp


def compute_atl_ctl_tsb(daily_trimp: pd.Series) -> pd.DataFrame:
    ctl = daily_trimp.ewm(span=42, adjust=False).mean()
    atl = daily_trimp.ewm(span=7, adjust=False).mean()
    tsb = ctl - atl
    return pd.DataFrame({"CTL": ctl, "ATL": atl, "TSB": tsb})


def compute_aerobic_efficiency(acts: pd.DataFrame) -> pd.DataFrame:
    run_mask = acts["sport_type"].isin(["Run", "TrailRun"])
    hr_mask = acts["average_heartrate"].notna() & (acts["average_heartrate"] > 0)
    spd_mask = acts["average_speed"].notna() & (acts["average_speed"] > 0)
    df = acts[run_mask & hr_mask & spd_mask].copy()
    df["ae"] = df["average_speed"] / df["average_heartrate"]
    weekly = df.groupby("week").agg(ae_mean=("ae", "mean"), distance_km=("distance_km", "sum")).reset_index()
    weekly["ae_rolling"] = weekly["ae_mean"].rolling(4, min_periods=1).mean()
    weekly["week_start"] = weekly["week"].dt.start_time
    return weekly


def compute_hr_drift(streams_df: pd.DataFrame, activity_id: int):
    grp = streams_df[(streams_df["activity_id"] == activity_id) & (streams_df["heartrate_valid"])]
    moving = grp[grp["moving"] == True]
    n = len(moving)
    if n < 20:
        return None, None
    cutoff = max(1, int(n * 0.2))
    early_hr = moving.iloc[:cutoff]["heartrate"].mean()
    late_hr = moving.iloc[-cutoff:]["heartrate"].mean()
    return float(early_hr), float(late_hr)


def parse_splits_metric(splits_json_str) -> pd.DataFrame | None:
    if pd.isna(splits_json_str) or not splits_json_str:
        return None
    try:
        data = json.loads(splits_json_str)
        if not data:
            return None
        return pd.DataFrame(data)
    except (json.JSONDecodeError, TypeError):
        return None


def compute_split_stats(acts: pd.DataFrame, details: pd.DataFrame) -> pd.DataFrame:
    run_acts = acts[acts["sport_type"].isin(["Run", "TrailRun"])]
    merged = run_acts[["id", "start_date_local", "distance_km", "pace_min_per_km"]].merge(
        details[["id", "splits_metric"]], on="id", how="inner"
    )
    results = []
    for _, row in merged.iterrows():
        splits_df = parse_splits_metric(row.get("splits_metric"))
        if splits_df is None or len(splits_df) < 2:
            continue
        if "average_speed" not in splits_df.columns:
            continue
        speeds = splits_df["average_speed"].dropna()
        if len(speeds) < 2:
            continue
        n = len(speeds)
        half = n // 2
        # Convert speed (m/s) to pace (sec/km): pace = 1000/speed
        first_pace = (1000 / speeds.iloc[:half].mean()) if speeds.iloc[:half].mean() > 0 else np.nan
        second_pace = (1000 / speeds.iloc[half:].mean()) if speeds.iloc[half:].mean() > 0 else np.nan
        split_diff = second_pace - first_pace  # negative = negative split (faster 2nd half)
        # Pace consistency: std dev of per-km paces in sec/km
        paces = 1000 / speeds.replace(0, np.nan)
        pace_std = paces.std()
        results.append({
            "activity_id": row["id"],
            "start_date_local": row["start_date_local"],
            "distance_km": row["distance_km"],
            "split_diff": split_diff,
            "pace_std": pace_std,
        })
    return pd.DataFrame(results)


def compute_training_monotony(daily_trimp: pd.Series, window: int = 7) -> pd.Series:
    roll = daily_trimp.rolling(window, min_periods=3)
    mean = roll.mean()
    std = roll.std()
    monotony = mean / std.replace(0, np.nan)
    return monotony


def compute_streak(acts: pd.DataFrame) -> tuple[int, int]:
    run_acts = acts[acts["sport_type"].isin(["Run", "TrailRun"])].copy()
    if run_acts.empty:
        return 0, 0
    active_dates = sorted(set(pd.to_datetime(run_acts["date"])))
    if not active_dates:
        return 0, 0

    longest = 1
    current = 1
    for i in range(1, len(active_dates)):
        delta = (active_dates[i] - active_dates[i - 1]).days
        if delta == 1:
            current += 1
            longest = max(longest, current)
        elif delta > 1:
            current = 1

    # Current streak: count backwards from today
    today = pd.Timestamp.now(tz="UTC").tz_convert("Europe/Prague").normalize().tz_localize(None)
    current_streak = 0
    check = today
    active_set = set(d.date() if hasattr(d, "date") else d for d in active_dates)
    while True:
        check_date = check.date() if hasattr(check, "date") else check
        if check_date in active_set:
            current_streak += 1
            check -= pd.Timedelta(days=1)
        else:
            break

    return current_streak, longest


def default_max_hr(acts: pd.DataFrame) -> int:
    valid = acts["max_heartrate"].dropna()
    if valid.empty:
        return 185
    return int(valid.quantile(0.98))


def make_daily_trimp(acts: pd.DataFrame, resting_hr: float, max_hr: float) -> pd.Series:
    """Returns a date-indexed daily TRIMP Series, zero-filled for rest days."""
    trimp = compute_trimp(acts, resting_hr, max_hr)
    acts2 = acts.copy()
    acts2["trimp"] = trimp
    acts2["date_only"] = pd.to_datetime(acts2["date"])
    daily = acts2.groupby("date_only")["trimp"].sum()
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range, fill_value=0)
    return daily
