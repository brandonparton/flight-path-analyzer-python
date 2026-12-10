"""Clock-aligned spherical constant-track baseline for offline trajectory comparisons."""

import numpy as np
import pandas as pd

from .models import future_rows

EARTH_RADIUS_NM = 3440.065


def project_track(frame: pd.DataFrame, horizon_s: float) -> pd.DataFrame:
    """Continue the arc through the preceding and current observed fixes at constant speed.

    The lookback is capped at one forecast horizon. Missing target positions affect only
    the horizontal residual. An ambiguous antipodal arc has no unique continuation.
    """
    if not np.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("Trajectory horizon must be finite and positive")
    result = pd.DataFrame(
        np.nan,
        index=frame.index,
        columns=["expected_latitude", "expected_longitude", "horizontal_residual_nm"],
    )
    if not {"latitude", "longitude"} <= set(frame):
        return result
    t = frame.time.to_numpy(dtype=float)
    origin, target = future_rows(t, horizon_s)
    eligible = (origin > 0) & (t[origin] - t[np.maximum(origin - 1, 0)] <= horizon_s + 1e-7)
    origin, target = origin[eligible], target[eligible]
    lat, lon = frame.latitude.to_numpy(dtype=float), frame.longitude.to_numpy(dtype=float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    eligible = valid[origin - 1] & valid[origin]
    origin, target = origin[eligible], target[eligible]
    phi, lam = np.deg2rad(np.where(valid, lat, np.nan)), np.deg2rad(np.where(valid, lon, np.nan))
    fixes = np.column_stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)))
    prev, here = fixes[origin - 1], fixes[origin]
    axis = np.cross(prev, here)
    sine = np.linalg.norm(axis, axis=1)
    dot = np.einsum("ij,ij->i", prev, here)
    angle = np.arctan2(sine, dot)
    along = np.cross(axis, here) / np.maximum(sine[:, None], 1e-15)
    advance = angle * horizon_s / (t[origin] - t[origin - 1])
    predicted = here * np.cos(advance[:, None]) + along * np.sin(advance[:, None])
    predicted[(sine < 1e-12) & (dot < 0)] = np.nan
    result.iloc[target, 0] = np.rad2deg(
        np.arctan2(predicted[:, 2], np.hypot(predicted[:, 0], predicted[:, 1]))
    )
    result.iloc[target, 1] = np.rad2deg(np.arctan2(predicted[:, 1], predicted[:, 0]))
    obs = fixes[target]
    result.iloc[target, 2] = EARTH_RADIUS_NM * np.arctan2(
        np.linalg.norm(np.cross(obs, predicted), axis=1), np.einsum("ij,ij->i", obs, predicted)
    )
    return result
