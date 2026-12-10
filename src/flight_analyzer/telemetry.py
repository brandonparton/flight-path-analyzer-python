"""Single-flight telemetry import and loss-aware, optional processing views."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Unqualified column names use these units, including the original JSON fields.
UNITS = {
    "time": "s",
    "altitude": "ft",
    "airspeed": "kt",
    "ground_speed": "kt",
    "vertical_speed": "ft/min",
    "latitude": "deg",
    "longitude": "deg",
    "heading": "deg",
    "pitch": "deg",
    "roll": "deg",
    "yaw": "deg",
    "throttle": "%",
    "fuel": "%",
    "fuel_kg": "kg",
    "fuel_rate": "kg/h",
    "fuel_flow_gph": "gal/h",
    "fuel_left_gal": "gal",
    "fuel_right_gal": "gal",
    "acceleration": "m/s²",
    "engine_rpm": "rpm",
    "temperature": "°C",
    "pressure": "hPa",
    "wind_speed": "kt",
    "wind_direction": "deg",
}

# (input unit, output unit) -> (scale, offset).
CONVERSIONS = {
    ("ms", "s"): (0.001, 0.0),
    ("min", "s"): (60.0, 0.0),
    ("m", "ft"): (1 / 0.3048, 0.0),
    ("m/s", "kt"): (3600 / 1852, 0.0),
    ("km/h", "kt"): (1000 / 1852, 0.0),
    ("m/s", "ft/min"): (60 / 0.3048, 0.0),
    ("rad", "deg"): (180 / np.pi, 0.0),
    ("fraction", "%"): (100.0, 0.0),
    ("lb", "kg"): (0.45359237, 0.0),
    ("lb/h", "kg/h"): (0.45359237, 0.0),
    ("K", "°C"): (1.0, -273.15),
    ("Pa", "hPa"): (0.01, 0.0),
}

# Advisory limits only. The measured values remain available to the caller.
BOUNDS = {
    "latitude": (-90.0, 90.0),
    "longitude": (-180.0, 180.0),
    "heading": (0.0, 360.0),
    "throttle": (0.0, 100.0),
    "fuel": (0.0, 100.0),
    "ground_speed": (0.0, np.inf),
    "airspeed": (0.0, np.inf),
    "fuel_rate": (0.0, np.inf),
    "fuel_flow_gph": (0.0, np.inf),
    "fuel_left_gal": (0.0, np.inf),
    "fuel_right_gal": (0.0, np.inf),
    "fuel_kg": (0.0, np.inf),
}
PROVENANCE = {"measured", "calculated", "estimated", "synthetic", "unknown"}
CIRCULAR = {"heading", "wind_direction", "yaw", "roll", "longitude"}
ARCHIVE_KEY = b"flight_analyzer.v1"


@dataclass
class Flight:
    flight_id: str
    source: str
    frame: pd.DataFrame
    metadata: dict[str, Any]
    quality: dict[str, Any]
    events: list[dict[str, Any]]


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")  # noqa: TRY004 -- input validation contract
    return deepcopy(value)


def _numeric(series: pd.Series) -> pd.Series:
    # CSV has textual cells, while JSON/Parquet can contain actual booleans.
    if (
        pd.api.types.is_datetime64_any_dtype(series)
        or pd.api.types.is_timedelta64_dtype(series)
        or pd.api.types.is_complex_dtype(series)
    ):
        raise ValueError(f"Field '{series.name}' requires real numeric measurements")
    if pd.api.types.is_bool_dtype(series) or (
        series.dtype == object and series.map(lambda x: isinstance(x, (bool, np.bool_))).any()
    ):
        raise ValueError(f"Field '{series.name}' contains a boolean, expected a number")
    try:
        numeric = pd.to_numeric(series, errors="raise")
        if pd.api.types.is_complex_dtype(numeric):
            raise ValueError("Complex measurement")
        values = numeric.astype(float)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(f"Field '{series.name}' must contain finite numbers or nulls") from exc
    if np.isinf(values).any() or (values.isna() & series.notna()).any():
        raise ValueError(f"Field '{series.name}' must contain finite numbers or nulls")
    return values


def _check_time(times: pd.Series) -> None:
    if times.isna().any():
        raise ValueError("Every record requires a timestamp")
    delta = times.diff()
    invalid = np.flatnonzero((delta <= 0).to_numpy())
    if invalid.size:
        raise ValueError(f"Duplicate or out-of-order timestamp at record {invalid[0] + 1}")
    if np.isinf(delta).any() or not np.isfinite(times.iloc[-1] - times.iloc[0]):
        raise ValueError("Time span exceeds supported seconds")


def _timestamps(frame: pd.DataFrame) -> None:
    if "timestamp" in frame:
        raw = frame["timestamp"].astype("string")
        if not raw.str.contains(r"(?:[zZ]|[+-]\d{2}:?\d{2})$", na=False).all():
            raise ValueError("Each absolute timestamp requires an explicit UTC offset")
        try:
            utc = pd.to_datetime(raw, format="ISO8601", utc=True, errors="raise")
            elapsed = (utc - utc.iloc[0]).dt.total_seconds()
        except (ValueError, OverflowError) as exc:
            raise ValueError("Invalid ISO-8601 timestamp or unsupported time span") from exc
        _check_time(elapsed)
        if "time" in frame and not np.allclose(
            frame["time"] - frame["time"].iloc[0], elapsed, atol=1e-6, rtol=0
        ):
            raise ValueError("Relative time and absolute timestamp intervals disagree")
        frame["timestamp"] = utc
        if "time" not in frame:
            frame["time"] = elapsed
    if "time" not in frame:
        raise ValueError("Supply relative 'time' or timezone-aware 'timestamp'")
    _check_time(frame["time"])


def _quality(frame: pd.DataFrame) -> dict[str, Any]:
    violations: dict[str, Any] = {}
    for column, (low, high) in BOUNDS.items():
        if column in frame:
            values = frame[column]
            indices = np.flatnonzero(((values < low) | (values > high)).to_numpy())
            if indices.size:
                violations[column] = {
                    "count": int(indices.size),
                    "first_records": (indices[:10] + 1).tolist(),
                }
    delta = frame["time"].diff().dropna()
    return {
        "record_count": len(frame),
        "duration_s": float(frame["time"].iloc[-1] - frame["time"].iloc[0]),
        "median_interval_s": None if delta.empty else float(delta.median()),
        "max_interval_s": None if delta.empty else float(delta.max()),
        "missing": {str(k): int(v) for k, v in frame.isna().sum().items() if v},
        "range_violations": violations,
        "unavailable": sorted(set(UNITS) - set(frame)),
    }


def _identity(name: str, *candidates: Any, fallback: str) -> str:
    known = [value for value in candidates if value is not None]
    if any(not isinstance(item, str) or not item.strip() for item in known):
        raise ValueError(f"{name} must be a non-empty string")
    if name == "source":
        known = [value for value in known if value != "unknown"]
    if len(set(known)) > 1:
        raise ValueError(f"Conflicting {name} values; import one flight at a time")
    return known[0] if known else fallback


def _column_label(frame: pd.DataFrame, name: str) -> str | None:
    if name not in frame:
        return None
    values = frame[name].dropna()
    if any(not isinstance(item, str) or not item.strip() for item in values):
        raise ValueError(f"{name} must be a non-empty string")
    if name == "source":
        values = values[values != "unknown"]
    labels = values.drop_duplicates().tolist()
    if len(labels) > 1:
        raise ValueError(f"Multiple {name} values; import one flight at a time")
    return labels[0] if labels else None


def normalize_flight(
    frame: pd.DataFrame,
    *,
    flight_id: str,
    source: str = "unknown",
    metadata: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
) -> Flight:
    """Validate one flight, convert declared units, and preserve source row order."""
    if frame.empty:
        raise ValueError("A flight requires at least one telemetry record")
    if not frame.columns.is_unique or any(not isinstance(col, str) for col in frame):
        raise ValueError("Telemetry columns must have unique string names")
    if not (set(frame) & (set(UNITS) - {"time"})):
        raise ValueError("Supply at least one recognized measurement column")
    frame = frame.copy().reset_index(drop=True)
    flight_id = _identity("flight_id", flight_id, _column_label(frame, "flight_id"), fallback="")
    source = _identity(
        "source",
        None if source == "unknown" else source,
        _column_label(frame, "source"),
        fallback="unknown",
    )
    if not flight_id:
        raise ValueError("Supply a flight_id")
    meta = _mapping(metadata if metadata is not None else {}, "metadata")
    if "processing" in meta and not isinstance(meta["processing"], list):
        raise ValueError("metadata.processing must be an array")
    for field in ("aircraft_id", "aircraft_type", "route", "altitude_reference"):
        value = _column_label(frame, field)
        if value is not None or meta.get(field) is not None:
            meta[field] = _identity(field, meta.get(field), value, fallback="")
    units = _mapping(meta.get("units", {}), "metadata.units")
    provenance = _mapping(meta.get("provenance", {}), "metadata.provenance")
    if any(not isinstance(v, str) or v not in PROVENANCE for v in provenance.values()):
        raise ValueError("Unrecognized measurement provenance")
    converted: dict[str, str] = {}
    for col in frame.columns.intersection(list(UNITS)):
        target = UNITS[col]
        unit = units.get(col, target)
        values = _numeric(frame[col])
        if unit != target:
            if not isinstance(unit, str) or (unit, target) not in CONVERSIONS:
                raise ValueError(f"Unsupported unit {unit!r} for '{col}', expected {target}")
            scale, offset = CONVERSIONS[unit, target]
            values = values * scale + offset
            if np.isinf(values).any():
                raise ValueError(f"Unit conversion overflow in '{col}'")
            converted[col] = unit
        frame[col] = values
        units[col] = target
        provenance.setdefault(
            col, "synthetic" if source in {"synthetic", "simulated"} else "unknown"
        )
    _timestamps(frame)
    units["time"] = "s"
    provenance.setdefault("time", "calculated")
    if converted:
        meta.setdefault("processing", []).append({"operation": "convert_units", "from": converted})
    meta["units"] = units
    meta["provenance"] = provenance
    if events is not None and (
        not isinstance(events, list) or any(not isinstance(event, dict) for event in events)
    ):
        raise ValueError("events must be a list of objects")
    return Flight(flight_id, source, frame, meta, _quality(frame), deepcopy(events or []))


def _json_frame(payload: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    descriptor = dict(payload) if isinstance(payload, dict) else {}
    records = descriptor.pop("records", None) if isinstance(payload, dict) else payload
    if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
        raise ValueError("Expected an array of records or a flight envelope containing 'records'")
    # Keep overlarge inputs intact for a controlled diagnostic in numeric validation.
    return pd.DataFrame(records, dtype=object), descriptor


def _json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number {value}; use null for unavailable telemetry")


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object field")
    return result


def _read_csv(stream: BinaryIO) -> pd.DataFrame:
    with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as reader:
        rows = csv.reader(reader, strict=True)
        try:
            header = next(rows, [])
            if not header or any(not col for col in header) or len(set(header)) != len(header):
                raise ValueError("CSV headers require unique, non-empty column names")
            records = []
            for row in rows:
                if len(row) != len(header):
                    raise ValueError(
                        f"CSV line {rows.line_num} has {len(row)} fields, expected {len(header)}"
                    )
                records.append([cell if cell != "" else None for cell in row])
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV at line {rows.line_num}: {exc}") from exc
        return pd.DataFrame(records, columns=header)


def load_flight(
    path: str | Path,
    *,
    flight_id: str | None = None,
    source: str | None = None,
    sheet: str | None = None,
    expected_sha256: str | None = None,
) -> Flight:
    """Import a JSON/CSV/Parquet/XLSX file from the supplied path, retaining a source digest."""
    path = Path(path)
    extension = path.suffix.lower()
    descriptor: dict[str, Any] = {}
    archived = False
    if sheet is not None and extension != ".xlsx":
        raise ValueError("--sheet applies only to an Excel workbook")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected_sha256 is not None and expected_sha256 != digest:
            raise ValueError(f"Input file checksum differs from the manifest for {path.name}")
        stream.seek(0)
        if extension == ".json":
            frame, descriptor = _json_frame(
                json.load(stream, parse_constant=_json_constant, object_pairs_hook=_json_object)
            )
        elif extension == ".csv":
            frame = _read_csv(stream)
        elif extension == ".xlsx":
            from .workbook import read_workbook

            frame, selected = read_workbook(stream, sheet)
            descriptor["metadata"] = {"worksheet": selected}
        elif extension == ".parquet":
            table = pq.ParquetFile(stream).read()
            archive = (table.schema.metadata or {}).get(ARCHIVE_KEY)
            if archive is not None:
                descriptor = _mapping(json.loads(archive), "Parquet flight metadata")
                archived = True
            frame = table.to_pandas()
        else:
            raise ValueError(
                f"Unsupported telemetry format '{extension}', use JSON, CSV, Parquet or XLSX"
            )
    identifier = _identity(
        "flight_id",
        flight_id,
        descriptor.pop("flight_id", None),
        _column_label(frame, "flight_id"),
        fallback=path.stem,
    )
    source_label = _identity(
        "source",
        source,
        descriptor.pop("source", None),
        _column_label(frame, "source"),
        fallback="unknown",
    )
    meta = _mapping(descriptor.pop("metadata", {}), "metadata")
    events = descriptor.pop("events", None)
    if descriptor:
        extra = _mapping(meta.get("envelope_fields", {}), "metadata.envelope_fields")
        if extra.keys() & descriptor.keys():
            raise ValueError("Conflicting envelope metadata fields")
        meta["envelope_fields"] = {**extra, **descriptor}
    if not archived or "raw_sha256" not in meta:
        if "raw_sha256" in meta and meta["raw_sha256"] != digest:
            meta["declared_raw_sha256"] = meta["raw_sha256"]
        meta["raw_sha256"] = digest
    return normalize_flight(
        frame, flight_id=identifier, source=source_label, metadata=meta, events=events
    )


def save_parquet(flight: Flight, path: str | Path) -> None:
    """Publish a new Parquet archive atomically; existing destinations are protected."""
    path = Path(path)
    if path.suffix.lower() != ".parquet":
        raise ValueError("A telemetry archive requires a .parquet extension")
    descriptor = {
        "flight_id": flight.flight_id,
        "source": flight.source,
        "metadata": flight.metadata,
        "events": flight.events,
    }
    table = pa.Table.from_pandas(flight.frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[ARCHIVE_KEY] = json.dumps(descriptor, allow_nan=False).encode()
    table = table.replace_schema_metadata(metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
    try:
        pq.write_table(table, staging, compression="zstd")
        os.link(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def synchronize(
    flight: Flight, times: Sequence[float] | np.ndarray, *, max_age_s: float
) -> pd.DataFrame:
    """Align to requested seconds using the last observation within the explicit age limit."""
    grid = pd.Series(times, dtype=float)
    if grid.empty or not np.isfinite(grid).all() or not np.isfinite(max_age_s) or max_age_s < 0:
        raise ValueError("Supply finite sample times and a finite nonnegative max_age_s")
    _check_time(grid)
    reserved = {"observation_time", "sample_age_s"}
    if reserved.intersection(flight.frame):
        raise ValueError("Input already contains alignment diagnostic columns")
    source = flight.frame.rename(columns={"time": "observation_time"})
    result = pd.merge_asof(
        grid.to_frame("time"),
        source,
        left_on="time",
        right_on="observation_time",
        tolerance=max_age_s,
        direction="backward",
    )
    result["sample_age_s"] = result["time"] - result["observation_time"]
    return result


def resample(flight: Flight, *, interval_s: float, max_age_s: float) -> pd.DataFrame:
    """Build a regular grid from the original start through the last complete interval."""
    if not np.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("interval_s must be finite and positive")
    time = flight.frame["time"]
    intervals = (time.iloc[-1] - time.iloc[0]) / interval_s
    if intervals >= 10_000_000:
        raise ValueError("Requested grid exceeds ten million observations")
    nearest = np.rint(intervals)
    on_endpoint = abs(intervals - nearest) <= 4 * np.spacing(max(1.0, intervals))
    count = int(nearest if on_endpoint else np.floor(intervals)) + 1
    grid = time.iloc[0] + np.arange(count) * interval_s
    if on_endpoint and count > 1:
        grid[-1] = time.iloc[-1]
    return synchronize(flight, grid, max_age_s=max_age_s)


def smooth(flight: Flight, columns: Sequence[str], *, window_s: float) -> pd.DataFrame:
    """Return trailing time-window means alongside original observations and gaps."""
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("window_s must be finite and positive")
    frame = flight.frame.copy()
    index = pd.to_timedelta(frame["time"] - frame["time"].iloc[0], unit="s")
    window = pd.Timedelta(seconds=window_s)
    for col in columns:
        if col == "time" or col not in UNITS or col not in frame:
            raise ValueError(f"Unavailable measurement '{col}'")
        output = f"{col}_mean"
        if output in frame:
            raise ValueError(f"Column '{output}' already exists")
        values = pd.Series(frame[col].to_numpy(), index=index)
        if col in CIRCULAR:
            radians = np.deg2rad(values)
            sine = np.sin(radians).rolling(window).mean()
            cosine = np.cos(radians).rolling(window).mean()
            mean = np.rad2deg(np.arctan2(sine, cosine)).where(np.hypot(sine, cosine) > 1e-10)
            if col in {"heading", "wind_direction"}:
                mean = mean % 360
        else:
            mean = values.rolling(window).mean()
        frame[output] = mean.where(values.notna()).to_numpy()
    return frame
