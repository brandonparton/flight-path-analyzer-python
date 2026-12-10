"""Causal features for one flight, in its original sampling order."""

import numpy as np
import pandas as pd

CHANNELS = (
    "altitude",
    "airspeed",
    "ground_speed",
    "vertical_speed",
    "heading",
    "pitch",
    "roll",
    "throttle",
    "fuel_rate",
    "fuel_kg",
    "latitude",
    "longitude",
)
PHASE_FEATURES = (
    "altitude_from_start",
    "airspeed",
    "ground_speed",
    "vertical_speed",
    "pitch",
    "throttle",
    "airspeed_change",
    "vertical_speed_mean",
    "altitude_change",
)
ANOMALY_FEATURES = (
    "airspeed_change",
    "ground_speed_change",
    "vertical_acceleration",
    "vertical_disagreement",
    "speed_difference",
    "heading_change",
    "roll",
    "pitch_change",
    "fuel_rate_change",
    "fuel_disagreement",
    "position_speed_error",
    "missing_after_observation",
    "airspeed_deviation",
    "vertical_speed_deviation",
    "fuel_rate_deviation",
    "roll_deviation",
    "track_heading_difference",
    "wind_change",
    "pitch_deviation",
    "pitch_path_difference",
)
TARGETS = ("altitude", "fuel_rate", "airspeed", "ground_speed", "vertical_speed", "pitch")


def position_segments_nm(latitude: pd.Series, longitude: pd.Series) -> pd.Series:
    """Great-circle nm between adjacent valid fixes. Never bridge absent coordinates."""
    valid = latitude.between(-90, 90) & longitude.between(-180, 180)
    lat = np.deg2rad(latitude.where(valid))
    lon = np.deg2rad(longitude.where(valid))
    a = (
        np.sin(lat.diff() / 2) ** 2
        + np.cos(lat) * np.cos(lat.shift()) * np.sin(lon.diff() / 2) ** 2
    )
    return 2 * 3440.065 * np.arcsin(np.sqrt(a.clip(0, 1)))


def flight_features(frame: pd.DataFrame, window_s: float = 30) -> pd.DataFrame:
    """Compute trailing clock-time features. Rates use actual elapsed seconds."""
    if frame.empty or "time" not in frame:
        raise ValueError("features require a nonempty flight with time in seconds")
    t = frame["time"].to_numpy(dtype=float)
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("flight times must be finite and strictly increasing")
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("window_s must be positive and finite")

    channels = frame.reindex(columns=list(CHANNELS)).astype(float)
    x = channels.copy()
    x.index = pd.to_timedelta(t - t[0], unit="s")
    dt = pd.Series(t, index=x.index).diff()
    x["sample_gap_s"] = dt
    window = pd.Timedelta(seconds=window_s)
    x["altitude_from_start"] = x.altitude - x.altitude.iloc[0]
    x["altitude_change"] = x.altitude.diff() / dt * 60
    x["vertical_disagreement"] = x.vertical_speed - x.altitude_change
    x["observed_vertical_speed"] = x.vertical_speed
    x["vertical_speed"] = x.vertical_speed.fillna(x.altitude_change)
    # Pitch includes angle of attack. Reference its difference from the approximate
    # climb angle empirically, only at meaningful forward speeds (kt to ft/min).
    horizontal_fpm = x.airspeed.where(x.airspeed > 25) * (6076.11549 / 60)
    x["pitch_path_difference"] = x.pitch - np.rad2deg(np.arctan2(x.vertical_speed, horizontal_fpm))
    x["vertical_acceleration"] = x.vertical_speed.diff() / dt
    # Shortest signed circular increment, including transitions across north.
    x["heading_change"] = ((x.heading.diff() + 180) % 360 - 180) / dt
    for col in ("airspeed", "ground_speed", "pitch", "fuel_rate"):
        x[f"{col}_change"] = x[col].diff() / dt
    x["speed_difference"] = x.ground_speed - x.airspeed
    x["wind_change"] = (
        x.speed_difference - x.speed_difference.rolling(window, min_periods=1).median()
    )
    x["fuel_disagreement"] = -3600 * x.fuel_kg.diff() / dt - (x.fuel_rate + x.fuel_rate.shift()) / 2

    coordinates_valid = x.latitude.between(-90, 90) & x.longitude.between(-180, 180)
    lat = np.deg2rad(x.latitude.where(coordinates_valid))
    lon = np.deg2rad(x.longitude.where(coordinates_valid))
    segment_nm = position_segments_nm(x.latitude, x.longitude)
    x["distance_nm"] = segment_nm.cumsum()
    x["position_speed_error"] = (
        segment_nm / dt * 3600 - (x.ground_speed + x.ground_speed.shift()) / 2
    )
    # Geographic track and heading can diverge in crosswind. Compare the two in
    # phase-specific reference distributions, excluding near-stationary fixes.
    east = np.sin(lon.diff()) * np.cos(lat)
    north = np.cos(lat.shift()) * np.sin(lat) - np.sin(lat.shift()) * np.cos(lat) * np.cos(
        lon.diff()
    )
    bearing = np.rad2deg(np.arctan2(east, north))
    valid_course = bearing.where(segment_nm > 0.005)
    reverse_east = -np.sin(lon.diff()) * np.cos(lat.shift())
    reverse_north = np.cos(lat) * np.sin(lat.shift()) - np.sin(lat) * np.cos(lat.shift()) * np.cos(
        lon.diff()
    )
    arrival = (180 + np.rad2deg(np.arctan2(reverse_east, reverse_north))).where(segment_nm > 0.005)
    turn = (valid_course - arrival.shift() + 180) % 360 - 180
    # Signed curvature at the latest fix, radians per nautical mile. Successive
    # segment bearings lie at their midpoints, separated by half of each segment.
    x["path_curvature_rad_nm"] = np.deg2rad(turn) / ((segment_nm + segment_nm.shift()) / 2)
    mid_heading = x.heading.shift() + ((x.heading.diff() + 180) % 360 - 180) / 2
    x["track_heading_difference"] = ((bearing - mid_heading + 180) % 360 - 180).where(
        segment_nm > 0.005
    )
    for col in ("airspeed", "vertical_speed", "roll", "fuel_rate", "pitch"):
        roll = x[col].rolling(window, min_periods=1)
        x[f"{col}_mean"] = roll.mean()
        x[f"{col}_std"] = roll.std(ddof=0)
        x[f"{col}_min"] = roll.min()
        x[f"{col}_max"] = roll.max()
        x[f"{col}_deviation"] = x[col] - roll.median()
    available = channels.notna().astype(float)
    available.index = x.index
    seen = available.rolling(window, closed="left", min_periods=1).max().fillna(0)
    x["missing_after_observation"] = (seen * (1 - available)).sum(axis=1)
    x.index = frame.index
    return x.replace([np.inf, -np.inf], np.nan)


def supported(x: pd.DataFrame) -> pd.Series:
    """Require a source of speed and evidence about vertical motion or attitude."""
    return x[["airspeed", "ground_speed"]].notna().any(axis=1) & x[
        ["vertical_speed", "pitch", "altitude_change"]
    ].notna().any(axis=1)


def rule_phases(x: pd.DataFrame) -> np.ndarray:
    """Causal fixed thresholds for the simulated trainer and commuter profiles."""
    # Ground speed gates ground movement. Airspeed gates approach energy.
    climbing = x.vertical_speed > 180
    descending = x.vertical_speed < -180
    low = x.altitude_from_start < 700
    phases = np.select(
        [
            x.ground_speed < 8,
            low & (x.throttle > 75) & (x.vertical_speed >= -50),
            low & descending & (x.airspeed < 100),
            (x.altitude_from_start < 150) & (x.throttle < 36) & (x.ground_speed < 65),
            climbing,
            descending,
        ],
        ["ground", "takeoff", "approach", "landing", "climb", "descent"],
        default="cruise",
    ).astype(object)
    phases[~supported(x).to_numpy()] = "unknown"
    return phases
