"""Read a single historical NOAA/NHC HDOB reconnaissance bulletin."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .telemetry import Flight, normalize_flight

HEADER = re.compile(r"(?P<mission>.+?)\s+HDOB\s+(?P<number>\d{2})\s+(?P<date>\d{8})")
FORMAT_URL = "https://www.nhc.noaa.gov/pdf/HDOB-specification.pdf"
TERMS_URL = "https://www.weather.gov/disclaimer"


def _position(token: str, degree_digits: int, directions: str) -> float | None:
    if token.strip("/") == "":
        return None
    if not re.fullmatch(rf"\d{{{degree_digits + 2}}}[{directions}]", token):
        raise ValueError(f"Invalid HDOB position {token!r}")
    minutes = int(token[-3:-1])
    if minutes >= 60:
        raise ValueError("Invalid HDOB coordinate minutes")
    value = int(token[:degree_digits]) + minutes / 60
    return -value if token[-1] in "SW" else value


def _number(token: str, pattern: str, *, missing: str = "") -> int | None:
    if token == missing or not token.strip("/"):
        return None
    if not re.fullmatch(pattern, token):
        raise ValueError(f"Invalid HDOB numeric field {token!r}")
    return int(token)


def load_hdob(path: str | Path) -> Flight:
    """Decode position and flight-level weather, preserving per-observation quality flags."""
    path = Path(path)
    data = path.read_bytes()
    lines = [line.strip() for line in data.decode("ascii").splitlines() if line.strip()]
    headers = [(i, match) for i, line in enumerate(lines) if (match := HEADER.fullmatch(line))]
    if len(headers) != 1:
        raise ValueError("Expected a single HDOB message with a mission/date header")
    i, header = headers[0]
    mission, number = header["mission"].split(), header["number"]
    day = datetime.strptime(header["date"], "%Y%m%d").replace(tzinfo=timezone.utc)
    records = []
    previous = None
    for line in lines[i + 1 :]:
        if line in {"$$", "NNNN"}:
            continue
        fields = line.split()
        if len(fields) != 13 or not re.fullmatch(r"\d{6}", fields[0]):
            raise ValueError("Expected a 13-field HDOB observation beginning with UTC hhmmss")
        clock = datetime.strptime(fields[0], "%H%M%S").time()
        timestamp = datetime.combine(day.date(), clock, tzinfo=timezone.utc)
        if previous is not None and previous.hour == 23 and timestamp.hour == 0:
            day += timedelta(days=1)
            timestamp += timedelta(days=1)
        previous = timestamp
        pressure = _number(fields[3], r"\d{4}")
        temperature = _number(fields[6], r"[+-]\d{3}")
        if not re.fullmatch(r"[\d/]{6}", fields[8]) or not re.fullmatch(r"[0-3][0-69]", fields[12]):
            raise ValueError("Invalid HDOB wind encoding or quality flags")
        records.append(
            {
                "timestamp": timestamp.isoformat(),
                "latitude": _position(fields[1], 2, "NS"),
                "longitude": _position(fields[2], 3, "EW"),
                "altitude": _number(fields[4], r"\d{5}"),
                # Static pressure >= 1000 mb omits its leading 1. Decode in the
                # atmospheric range relevant to hurricane reconnaissance aircraft.
                "pressure": None
                if pressure is None
                else pressure / 10 + (1000 if pressure < 1000 else 0),
                "temperature": None if temperature is None else temperature / 10,
                "wind_direction": _number(fields[8][:3], r"\d{3}", missing="999"),
                "wind_speed": _number(fields[8][3:], r"\d{3}", missing="999"),
                "hdob_qc": fields[12],
            }
        )
    if not 1 <= len(records) <= 20:
        raise ValueError("Expected 1 to 20 observations in one HDOB message")
    frame = pd.DataFrame(records)
    metadata = {
        "provider": "NOAA / National Hurricane Center",
        "source_filename": path.name,
        "raw_sha256": hashlib.sha256(data).hexdigest(),
        "source_format": FORMAT_URL,
        "terms": TERMS_URL,
        "mission": " ".join(mission),
        "hdob_number": number,
        "aircraft_id": mission[0],
        "altitude_reference": "aircraft geopotential height",
        "time_reference": "UTC midpoint of 30-second meteorological averaging interval",
        "hdob_quality_flag_counts": dict(Counter(frame.hdob_qc)),
        "units": {"altitude": "m"},
        "provenance": {
            "timestamp": "measured",
            "latitude": "measured",
            "longitude": "measured",
            "pressure": "measured",
            "altitude": "unknown",
            "temperature": "calculated",
            "wind_direction": "calculated",
            "wind_speed": "calculated",
        },
    }
    flight_id = "-".join([header["date"], *mission, "HDOB", number])
    return normalize_flight(frame, flight_id=flight_id, source="measured", metadata=metadata)
