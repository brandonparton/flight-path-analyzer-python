"""Seeded kinematic research scenarios. All channels and annotations are synthetic."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

PROFILES = {
    # cruise kt, nominal climb ft/min, typical fuel flow kg/h, fuel capacity kg
    "trainer": (115.0, 720.0, 26.0, 165.0),
    "commuter": (245.0, 1650.0, 420.0, 3000.0),
}
ROUTES = {
    # Invented departure point, initial track, common field elevation (ft MSL)
    "valley": (36.2, -86.8, 550.0, 283.0),
    "coastal": (34.8, -76.9, 48.0, 211.0),
    "plateau": (39.5, -105.0, 5200.0, 100.0),
}
PHASES = ("ground", "takeoff", "climb", "cruise", "descent", "approach", "landing")
# Magnitudes are in the units of the named channel. The trajectory offset is in degrees.
DISTURBANCES = {
    "altitude_deviation": ("altitude", 65.0),
    "vertical_speed_bias": ("vertical_speed", 230.0),
    "airspeed_oscillation": ("airspeed", 9.0),
    "heading_deviation": ("heading", 14.0),
    "roll_excursion": ("roll", 8.0),
    "pitch_excursion": ("pitch", 4.0),
    "fuel_flow_bias": ("fuel_rate", 0.4),
    "sensor_spike": ("altitude", 110.0),
    "sensor_drift": ("airspeed", 6.0),
    "missing_telemetry": ("pitch", 1.0),
    "inconsistent_measurement": ("ground_speed", 13.0),
    "trajectory_offset": ("latitude", 0.004),
}


def _inject(frame, kind, rows, severity, magnitude):
    field = DISTURBANCES[kind][0]
    if kind == "fuel_flow_bias":
        magnitude *= float(frame["fuel_rate"].median())
    shape = np.sin(np.linspace(0, np.pi, len(rows) + 2)[1:-1])
    if kind == "sensor_drift":
        shape = np.linspace(1 / len(rows), 1, len(rows))
    elif kind == "airspeed_oscillation":
        shape = np.cos(np.linspace(0, 3 * np.pi, len(rows)))
    elif kind == "sensor_spike":
        rows = rows[:1]
        shape = np.ones(1)
    if kind == "missing_telemetry":
        frame.loc[rows, field] = np.nan
    else:
        frame.loc[rows, field] += magnitude * shape
        if field == "heading":
            frame.loc[rows, field] %= 360
    times = frame.loc[rows, "time"]
    return {
        "category": str(kind),
        "fields": [field],
        "start_s": float(times.iloc[0]),
        "end_s": float(times.iloc[-1]),
        "duration_s": float(times.iloc[-1] - times.iloc[0]),
        "severity": severity,
        "signed_amplitude": None if kind == "missing_telemetry" else float(magnitude),
        "samples": len(rows),
    }


def _configured_events(frame: pd.DataFrame, injections: list[dict]) -> list[dict]:
    if not isinstance(injections, list) or not 1 <= len(injections) <= 100:
        raise ValueError("Explicit injections require an array of 1 to 100 events")
    events = []
    t = frame.time.to_numpy()
    for spec in injections:
        fields = {"category", "start_s", "end_s", "severity", "direction"}
        if (
            not isinstance(spec, dict)
            or set(spec) - fields
            or not {"category", "start_s", "end_s"} <= set(spec)
        ):
            raise ValueError(
                "Each injection needs category, start_s, end_s and optional severity and direction"
            )
        kind, start, end = spec["category"], spec["start_s"], spec["end_s"]
        strength, direction = spec.get("severity", 1), spec.get("direction", 1)
        if not isinstance(kind, str) or kind not in DISTURBANCES:
            raise ValueError("Unknown injection category")
        if not all(
            type(v) in (int, float) and np.isfinite(v) for v in (start, end, strength, direction)
        ):
            raise ValueError("Injection times, severity and direction must be finite numbers")
        if direction not in (-1, 1) or not 0 < strength <= 10:
            raise ValueError("Use direction -1 or 1 and a severity in (0, 10]")
        if start > end or start not in t or end not in t:
            raise ValueError("Injection bounds must be ordered, exact flight sample times")
        rows = np.flatnonzero((t >= start) & (t <= end))
        if kind == "sensor_spike" and len(rows) != 1:
            raise ValueError("A sensor spike occupies one sample")
        events.append(
            _inject(frame, kind, rows, strength, direction * strength * DISTURBANCES[kind][1])
        )
    return events


def _disturb(frame: pd.DataFrame, rng: np.random.Generator, count: int) -> list[dict]:
    events = []
    # Separate placement bands preserve event identity across different sample rates.
    bands = np.array_split(np.arange(2, len(frame) - 2), count)
    kinds = rng.choice(list(DISTURBANCES), size=count, replace=False)
    for band, kind in zip(bands, kinds, strict=True):
        _, unit_scale = DISTURBANCES[kind]
        size = min(len(band), max(1, int(rng.uniform(0.04, 0.27) * len(band))))
        start = int(rng.choice(band[: len(band) - size + 1]))
        rows = np.arange(start, start + size)
        severity = float(rng.uniform(0.55, 2.4))
        magnitude = severity * unit_scale * rng.choice([-1.0, 1.0])
        events.append(_inject(frame, kind, rows, severity, magnitude))
    return events


def generate_flight(
    seed: int,
    *,
    profile: str = "trainer",
    duration_s: int = 1800,
    step_s: int = 5,
    anomalies: bool = True,
    route: str = "valley",
    cruise_height_ft: float | None = None,
    wind_kt: float | None = None,
    fuel_multiplier: float = 1.0,
    event_count: int = 3,
    injections: list[dict] | None = None,
    climb_factor: float = 1.0,
    descent_factor: float = 1.0,
) -> dict[str, Any]:
    """Generate one labeled flight. Cruise height is relative to the route's field elevation."""
    if profile not in PROFILES or route not in ROUTES:
        raise ValueError("Choose a documented aircraft profile and route")
    if not 300 <= duration_s <= 21600 or not 1 <= step_s <= min(30, duration_s // 80):
        raise ValueError("Use 300–21600 seconds and a 1–30 s step with at least 80 observations")
    if not 1 <= event_count <= len(DISTURBANCES) or not 0.5 <= fuel_multiplier <= 1.5:
        raise ValueError("Use 1–12 events and a fuel multiplier between 0.5 and 1.5")
    settings = dict(
        seed=seed,
        profile=profile,
        duration_s=duration_s,
        step_s=step_s,
        anomalies=anomalies,
        route=route,
        cruise_height_ft=cruise_height_ft,
        wind_kt=wind_kt,
        fuel_multiplier=fuel_multiplier,
        event_count=event_count,
    )
    if not all(0.65 <= value <= 1.25 for value in (climb_factor, descent_factor)):
        raise ValueError("Climb and descent duration factors must be within 0.65 to 1.25")
    if climb_factor != 1.0 or descent_factor != 1.0:
        settings.update(climb_factor=climb_factor, descent_factor=descent_factor)
    if injections is not None:
        if not anomalies:
            raise ValueError("Explicit injections conflict with clean flight generation")
        settings["injections"] = injections
        settings["event_count"] = len(injections) if isinstance(injections, list) else 0
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    rng = np.random.default_rng(seed)
    speed, climb, flow, capacity = PROFILES[profile]
    lat0, lon0, elevation, course = ROUTES[route]
    times = np.append(np.arange(0, duration_s, step_s), duration_s)
    dt = np.diff(times, prepend=0)
    ground = min(90, 0.044 * duration_s) * rng.uniform(0.8, 1.2)
    takeoff = min(55, 0.039 * duration_s) * rng.uniform(0.85, 1.15)
    ascent = min(950, 0.23 * duration_s) * rng.uniform(0.83, 1.13) * climb_factor
    descent = min(1050, 0.235 * duration_s) * rng.uniform(0.85, 1.16) * descent_factor
    approach = min(185, 0.096 * duration_s) * rng.uniform(0.85, 1.18)
    landing = min(60, 0.041 * duration_s)
    boundaries = np.array(
        [
            0,
            ground,
            ground + takeoff,
            ground + takeoff + ascent,
            duration_s - descent - approach - landing,
            duration_s - approach - landing,
            duration_s - landing,
            duration_s,
        ]
    )
    if np.any(np.diff(boundaries) <= 0):
        raise ValueError("Climb and descent consume the available cruise duration")
    heights = climb * ascent / 60 * rng.uniform(0.83, 1.12)
    height = heights if cruise_height_ft is None else float(cruise_height_ft)
    if not 100 <= height <= climb * ascent / 60 * 1.75:
        raise ValueError("Cruise height exceeds this profile and climb time, or is below 100 ft")
    phase_num = np.searchsorted(boundaries[1:-1], times, side="right")
    airborne = (phase_num >= 1) & (phase_num <= 6)
    altitude = elevation + np.interp(
        times, boundaries, height * np.array([0, 0, 0.025, 1, 1, 0.20, 0.018, 0])
    )
    noise = np.convolve(rng.normal(size=len(times) + 4), np.ones(5) / np.sqrt(5), "valid")
    altitude += noise * np.where(phase_num == 3, 12, 3)
    vs = 60 * np.diff(altitude, prepend=altitude[0]) / np.maximum(dt, 1)
    speed_knots = speed * rng.uniform(0.92, 1.06)
    air = np.interp(
        times,
        boundaries,
        speed_knots * np.array([0.015, 0.08, 0.69, 1, 1, 0.78, 0.52, 0.018]),
    )
    air = np.maximum(0, air + noise * np.where(airborne, 1.7, 0.35))
    wind = float(rng.uniform(-12, 12) if wind_kt is None else wind_kt)
    if not np.isfinite(wind) or abs(wind) > 35:
        raise ValueError("Synthetic along-track wind must be within +/-35 kt")
    ground_speed = np.maximum(0, air + wind * np.minimum(1, air / (0.7 * speed)) + noise * 0.2)
    track = course + 14 * np.sin(2 * np.pi * times / duration_s) + 3 * noise
    bearing = np.deg2rad((track[1:] + track[:-1]) / 2)
    nm = (ground_speed[:-1] + ground_speed[1:]) * dt[1:] / 7200
    lat = lat0 + np.r_[0, np.cumsum(nm * np.cos(bearing) / 60)]
    lon = (
        lon0
        + np.r_[
            0,
            np.cumsum(nm * np.sin(bearing) / (60 * np.cos(np.deg2rad((lat[1:] + lat[:-1]) / 2)))),
        ]
    )
    throttle = np.clip(np.take([12, 97, 87, 67, 42, 45, 20], phase_num) + 2 * noise, 0, 100)
    fuel_rate = flow * fuel_multiplier * (0.14 + 0.013 * throttle) * (1 + 0.012 * noise)
    burned = np.r_[0, np.cumsum((fuel_rate[:-1] + fuel_rate[1:]) * dt[1:] / 7200)]
    if burned[-1] > 0.96 * capacity:
        raise ValueError("Flight exceeds the configured synthetic fuel capacity")
    remaining = capacity * rng.uniform(max(0.65, burned[-1] / capacity + 0.03), 1) - burned
    frame = pd.DataFrame(
        {
            "time": times,
            "altitude": altitude,
            "airspeed": air,
            "ground_speed": ground_speed,
            "vertical_speed": vs + rng.normal(0, 18, len(times)),
            "heading": track % 360,
            "pitch": np.clip(vs / 155 + noise * 0.45, -14, 19),
            "roll": 2.5 * np.sin(times / 85) + noise * 1.7,
            "throttle": throttle,
            "fuel_kg": remaining,
            "fuel_rate": fuel_rate,
            "fuel": 100 * remaining / capacity,
            "latitude": lat,
            "longitude": (lon + 180) % 360 - 180,
            "wind_along_track_kt": wind,
            "air_temperature_c": 16 - altitude / 500 + noise * 0.2,
            "flight_phase": np.take(PHASES, phase_num),
        }
    )
    events = (
        _configured_events(frame, injections)
        if injections is not None
        else (_disturb(frame, rng, event_count) if anomalies else [])
    )
    return {
        "flight_id": f"sim-{seed}-{digest}",
        "source": "synthetic",
        "metadata": {
            "generator_version": 1,
            "settings": settings,
            "aircraft_type": profile,
            "route": route,
            "altitude_reference": "synthetic MSL",
            "field_elevation_ft": elevation,
            "aircraft_id": f"SIM-{profile}",
            "label_semantics": "Scripted phases and injected observation disturbances",
        },
        "records": frame.astype(object).where(frame.notna(), None).to_dict("records"),
        "events": events,
    }
