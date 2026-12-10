"""Recorded volumetric fuel telemetry and coverage-aware cross-channel comparisons."""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

from .external_sources import PublicFile
from .telemetry import Flight, normalize_flight

CIRRUS_REVISION = "fbc8303d6ce15a0006b87be1928a59f6b1e376a7"
CIRRUS_REPO = "https://github.com/captainkw/captain-dataset"
CIRRUS = PublicFile(
    "cirrus.csv",
    f"https://raw.githubusercontent.com/captainkw/captain-dataset/{CIRRUS_REVISION}"
    "/flight_dataset/SMO-SMX-full-flight-garmin-perspective-raw-3-11-2026.csv",
    "2f226eaf006c31a16ae48fe54fe8a580641cfac0fbaa2e72a7364486d0511354",
)
# Garmin's units line is checked before interpreting a channel. No density is assumed.
GARMIN = {
    "FQtyL": ("fuel_left_gal", "gals"),
    "FQtyR": ("fuel_right_gal", "gals"),
    "E1 FFlow": ("fuel_flow_gph", "gph"),
    "Latitude": ("latitude", "degrees"),
    "Longitude": ("longitude", "degrees"),
    "AltMSL": ("altitude", "ft msl"),
    "GndSpd": ("ground_speed", "kt"),
    "TAS": ("airspeed", "kt"),
    "VSpd": ("vertical_speed", "fpm"),
    "HDG": ("heading", "deg"),
    "Pitch": ("pitch", "deg"),
    "Roll": ("roll", "deg"),
    "E1 RPM": ("engine_rpm", "rpm"),
    "OAT": ("temperature", "deg C"),
}


def read_garmin_log(
    path: Path,
    *,
    flight_id: str,
    source: str = "unknown",
    metadata: dict | None = None,
    expected_sha256: str | None = None,
) -> Flight:
    """Import a Garmin fuel log while retaining partial rows and duplicate accounting."""
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {digest}")
    fuel_channels = {"FQtyL", "FQtyR", "E1 FFlow"}
    with io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        descriptor = next(reader, [])
        units = [v.strip() for v in next(reader, [])]
        names = [v.strip() for v in next(reader, [])]
        clocks = {"Lcl Date", "Lcl Time", "UTCOfst"}
        if (
            not descriptor
            or not descriptor[0].startswith("#airframe_info")
            or len(units) != len(names)
            or len(set(names)) != len(names)
            or not clocks.issubset(names)
            or not fuel_channels.intersection(names)
        ):
            raise ValueError("Expected Garmin airframe metadata, units, clock and fuel columns")
        channels = {k: v for k, v in GARMIN.items() if k in names}
        for name, (_, expected) in channels.items():
            if units[names.index(name)] != expected:
                raise ValueError(f"Unexpected Garmin unit for {name}: expected {expected}")
        records = []
        duplicates, partial = [], []
        previous = None
        for line, row in enumerate(reader, 4):
            if len(row) > len(names):
                raise ValueError(f"Too many fields on Garmin log line {line}")
            if len(row) < len(names):
                partial.append(line)
            values = tuple(v.strip() for v in row) + ("",) * (len(names) - len(row))
            if previous == values:
                duplicates.append(line)
                continue
            previous = values
            records.append(values)
    if not records:
        raise ValueError("Empty Garmin recording")
    raw = pd.DataFrame(records, columns=names)
    frame = (
        raw[list(channels)]
        .replace("", np.nan)
        .rename(columns={k: v[0] for k, v in channels.items()})
    )
    frame["timestamp"] = raw["Lcl Date"] + "T" + raw["Lcl Time"] + raw["UTCOfst"]
    info = dict(metadata or {})
    evidence = {"measured": "measured", "synthetic": "synthetic", "simulated": "synthetic"}.get(
        source, "unknown"
    )
    if "AltMSL" in channels:
        info["altitude_reference"] = "Garmin AltMSL, ft MSL"
    if "TAS" in channels:
        info["airspeed_reference"] = "true"
    info.update(
        raw_sha256=digest,
        source_rows=len(records) + len(duplicates),
        duplicate_source_lines=duplicates,
        partial_source_lines=partial,
        missing_fuel_channels=sorted(fuel_channels.difference(channels)),
        fuel_volume_reference="Recorder gallons (gals, gph), no density or volume conversion",
        provenance={**dict.fromkeys(frame.columns, evidence), "time": "calculated"},
        processing=[
            "Removed adjacent identical full records; padded absent trailing fields with null"
        ],
    )
    return normalize_flight(frame, flight_id=flight_id, source=source, metadata=info)


def read_cirrus_flight(path: Path) -> Flight:
    """Load the verified public Cirrus recording with its released provenance."""
    return read_garmin_log(
        path,
        flight_id="captain-sr22t-smo-smx-20260311",
        source="measured",
        expected_sha256=CIRRUS.sha256,
        metadata={
            "aircraft_type": "Cirrus SR22T",
            "route": "KSMO-KSMX",
            "source_url": CIRRUS.url,
            "attribution": "Captain Flight Dataset, Kuangwei Hwang",
            "source_license": "MIT",
            "source_license_url": f"{CIRRUS_REPO}/blob/{CIRRUS_REVISION}/LICENSE",
            "source_license_notice": files("flight_analyzer")
            .joinpath("assets/captain-flight-license.txt")
            .read_text(encoding="utf-8"),
        },
    )


def _endpoints(frame, name):
    series = frame.get(name, pd.Series(np.nan, index=frame.index))
    values = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    values = np.where(np.isfinite(values) & (values >= 0), values, np.nan)
    return values[:-1], values[1:]


def _summary(dt, flow, tank):
    flow_valid, tank_valid = np.isfinite(flow), np.isfinite(tank)
    paired = flow_valid & tank_valid

    def total(values, valid):
        return float(values[valid].sum()) if valid.any() else None

    flow_sum = total(flow, flow_valid)
    flow_s = float(dt[flow_valid].sum())
    return {
        "duration_s": float(dt.sum()),
        "interval_count": len(dt),
        "flow_coverage_s": flow_s,
        "flow_burn_gal": flow_sum,
        "mean_flow_gph": 3600 * flow_sum / flow_s if flow_sum is not None else None,
        "tank_coverage_s": float(dt[tank_valid].sum()),
        "signed_tank_decrease_gal": total(tank, tank_valid),
        "paired_coverage_s": float(dt[paired].sum()),
        "paired_flow_burn_gal": total(flow, paired),
        "paired_tank_decrease_gal": total(tank, paired),
        "flow_minus_tank_gal": total(flow - tank, paired),
    }


def analyze_volumetric_fuel(
    flight: Flight,
    phases: Sequence[str] | None = None,
    *,
    max_gap_s: float = 3.0,
    window_s: float = 300.0,
) -> dict:
    """Integrate native gallons and compare to signed changes in two indicated tanks.

    Windows and phases are labeled by the starting sample of each interval.
    Paired comparisons use precisely the same supported intervals for both channels.
    """
    if not all(np.isfinite(v) and v > 0 for v in (max_gap_s, window_s)):
        raise ValueError("Fuel time windows and maximum gaps must be positive finite seconds")
    frame = flight.frame
    time = frame.time.to_numpy(dtype=float)
    dt = np.diff(time)
    if not np.isfinite(time).all() or (dt <= 0).any():
        raise ValueError("Fuel analysis requires a finite, increasing observation clock")
    f0, f1 = _endpoints(frame, "fuel_flow_gph")
    l0, l1 = _endpoints(frame, "fuel_left_gal")
    r0, r1 = _endpoints(frame, "fuel_right_gal")
    flow = np.where(dt <= max_gap_s, (f0 + f1) * dt / 7200, np.nan)
    tank = np.where(dt <= max_gap_s, (l0 + r0) - (l1 + r1), np.nan)
    phases_summary = {}
    if phases is not None:
        labels = np.asarray(phases, dtype=object)
        if labels.shape != time.shape or pd.isna(labels).any():
            raise ValueError("Fuel analysis requires one phase label per observation")
        interval_labels = np.where(dt <= max_gap_s, labels[:-1], "unobserved")
        for label in pd.unique(interval_labels):
            keep = interval_labels == label
            phases_summary[str(label)] = _summary(dt[keep], flow[keep], tank[keep])
    windows = []
    if len(dt):
        bins = np.floor((time[:-1] - time[0]) / window_s)
        starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
        for lo, hi in zip(starts, np.r_[starts[1:], len(dt)], strict=True):
            windows.append(
                {
                    "start_s": float(time[lo]),
                    "end_s": float(time[hi]),
                    **_summary(dt[lo:hi], flow[lo:hi], tank[lo:hi]),
                }
            )
    return {
        "volume_unit": "gal",
        "rate_unit": "gal/h",
        "max_gap_s": max_gap_s,
        "window_s": window_s,
        "totals": _summary(dt, flow, tank),
        "by_phase": phases_summary,
        "windows": windows,
    }
