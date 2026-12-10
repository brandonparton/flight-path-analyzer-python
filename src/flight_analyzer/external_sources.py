"""Readers for two pinned published flight research datasets."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from .telemetry import Flight, normalize_flight, save_parquet

CMU_DOI = "https://doi.org/10.1184/R1/12707963.v1"
RIT_REVISION = "b8bf3ebb52c9ecc4273fe77804f4c91831702f4a"
RIT_REPO = "https://github.com/zimenglyu/Minimally-Supervised-SOM"


@dataclass(frozen=True)
class PublicFile:
    filename: str
    url: str
    sha256: str

    def fetch(self, cache: Path) -> Path:
        """Cache only verified bytes. An existing damaged download is reported."""
        target = cache / self.filename
        if target.exists():
            self.verify(target)
            return target
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as handle:
            staging = Path(handle.name)
        try:
            with urlopen(self.url, timeout=120) as source, staging.open("wb") as output:
                shutil.copyfileobj(source, output)
            self.verify(staging)
            os.replace(staging, target)
        finally:
            staging.unlink(missing_ok=True)
        return target

    def verify(self, path: Path) -> None:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != self.sha256:
            raise ValueError(f"SHA-256 mismatch for {self.filename}: {digest}")


ALFA = PublicFile(
    "processed.zip",
    "https://ndownloader.figshare.com/files/24095870",
    "02562756b9428aa24fbd27105f91687b38541ced8d5432766c14176573d0b4c9",
)
NGAFID = PublicFile(
    "flight_53438_labelled.csv",
    f"https://raw.githubusercontent.com/zimenglyu/Minimally-Supervised-SOM/{RIT_REVISION}"
    "/Datasets/flight_53438_labelled.csv",
    "91824a8d910b53f201644b416fcfa65c6ba9ad56e9fb28c36ec12165cf421c17",
)

# Lyu et al. Table II, flight 53438. The CSV codes follow Table II's order.
RIT_PHASES = {
    0: "taxi",
    1: "takeoff",
    2: "initial_climb",
    3: "approach",
    4: "landing",
    5: "en_route",
}
PHASE_CROSSWALK = {
    "taxi": "ground",
    "takeoff": "takeoff",
    "initial_climb": "climb",
    "approach": "approach",
    "landing": "landing",
}


def read_ngafid(path: Path) -> tuple[Flight, pd.Series]:
    """Return canonical telemetry and a separate series of original human labels."""
    raw = pd.read_csv(path)
    mapping = {
        "DateTime": "time",
        "AltAGL": "altitude",
        "TAS": "airspeed",
        "GndSpd": "ground_speed",
        "VSpd": "vertical_speed",
        "Pitch": "pitch",
        "Roll": "roll",
        "HDG": "heading",
        "OAT": "temperature",
        "E1 RPM": "engine_rpm",
    }
    phases = raw["FlPhase"].map(RIT_PHASES)
    if phases.isna().any():
        raise ValueError("Unrecognized NGAFID phase code")
    data = raw[list(mapping)].rename(columns=mapping)
    provenance = dict.fromkeys(mapping.values(), "measured")
    provenance.update(altitude="calculated", time="calculated")
    flight = normalize_flight(
        data,
        flight_id="NGAFID-53438",
        source="measured",
        metadata={
            "aircraft_type": "Cessna 172S",
            "altitude_reference": "AGL",
            "airspeed_reference": "true",
            "provenance": provenance,
            "source_url": NGAFID.url,
            "release_file_sha256": NGAFID.sha256,
        },
    )
    return flight, phases


def read_alfa(archive: ZipFile, identifier: str) -> Flight:
    """Read an ALFA sequence on HUD receive timestamps, with prior-only GNSS positions."""
    prefix = f"processed/{identifier}/{identifier}"

    def table(topic: str, cols: list[str]) -> pd.DataFrame:
        with archive.open(f"{prefix}-{topic}.csv") as stream:
            return pd.read_csv(stream, usecols=["%time", *cols])

    mapping = {
        "field.groundspeed": "ground_speed",
        "field.airspeed": "airspeed",
        "field.altitude": "altitude",
        "field.climb": "vertical_speed",
        "field.heading": "heading",
        "field.throttle": "throttle",
    }
    hud = table("mavros-vfr_hud", list(mapping)).rename(columns=mapping)
    gps = table("mavros-global_position-global", ["field.latitude", "field.longitude"]).rename(
        columns={"field.latitude": "latitude", "field.longitude": "longitude"}
    )
    frame = pd.merge_asof(hud, gps, on="%time", tolerance=500_000_000, direction="backward")
    stamps = frame.pop("%time")
    frame["time"] = (stamps - stamps.iloc[0]) / 1e9
    frame["timestamp"] = pd.to_datetime(stamps, unit="ns", utc=True).map(lambda t: t.isoformat())
    # These are autonomous airborne clips. Preserve zeros in the original field
    # and exclude them from model airspeed inputs, without substituting ground speed.
    frame["airspeed_raw_mps"] = frame.airspeed
    frame["airspeed"] = frame.airspeed.mask(frame.airspeed.eq(0))
    topics = [
        n
        for n in archive.namelist()
        if n.startswith(prefix + "-failure_status-") and n.endswith(".csv")
    ]
    events = []
    if topics:
        starts = []
        for name in topics:
            with archive.open(name) as stream:
                status = pd.read_csv(stream, usecols=["%time", "field.data"])
            active = status.loc[status["field.data"].ne(0), "%time"]
            if active.empty:
                raise ValueError(f"Missing active status in {name}")
            starts.append(int(active.min()))
        start = (min(starts) - int(stamps.iloc[0])) / 1e9
        if not 0 <= start <= frame.time.iloc[-1]:
            raise ValueError(f"Fault onset falls outside HUD coverage for {identifier}")
        events.append(
            {
                "start_s": start,
                "end_s": float(frame.time.iloc[-1]),
                "category": "+".join(
                    sorted(Path(n).stem.split("-failure_status-")[-1] for n in topics)
                ),
                "reference": "first active provider status through last HUD sample",
            }
        )
    elif not identifier.endswith(("_no_failure", "_no_ground_truth")):
        raise ValueError(f"No provider fault status or control designation for {identifier}")
    units = {
        "ground_speed": "m/s",
        "airspeed": "m/s",
        "altitude": "m",
        "vertical_speed": "m/s",
        "throttle": "fraction",
    }
    provenance = dict.fromkeys([*mapping.values(), "latitude", "longitude"], "measured")
    provenance.update(
        ground_speed="estimated",
        heading="estimated",
        vertical_speed="estimated",
        throttle="calculated",
        altitude="estimated",
    )
    return normalize_flight(
        frame,
        flight_id=identifier,
        source="measured",
        events=events,
        metadata={
            "aircraft_type": "Carbon-Z T-28 fixed-wing UAV",
            "altitude_reference": "MSL",
            "units": units,
            "provenance": provenance,
            "source_url": CMU_DOI,
            "release_file_sha256": ALFA.sha256,
            "label_status": "unknown" if identifier.endswith("_no_ground_truth") else "provider",
            "processing": [
                {"operation": "prior GNSS join", "max_age_s": 0.5},
                {
                    "operation": "mask zero airborne HUD airspeed",
                    "rows": int(frame.airspeed_raw_mps.eq(0).sum()),
                },
            ],
        },
    )


def alfa_sequences(archive: ZipFile) -> list[str]:
    return sorted(
        name.split("/")[1] for name in archive.namelist() if name.endswith("-mavros-vfr_hud.csv")
    )


def export_public_flight(cache: Path, output: Path, *, alfa_sequence: str | None = None) -> Flight:
    """Make a Parquet archive compatible with the CLI and hand reviewers the original labels."""
    if alfa_sequence is None:
        flight, reference = read_ngafid(NGAFID.fetch(cache))
        flight.frame["reference_phase"] = reference
        flight.metadata["phase_reference"] = "NGAFID researcher-reviewed source taxonomy"
        flight.metadata["source_sha256"] = NGAFID.sha256
        flight.metadata["anomaly_reference"] = "unreviewed"
    else:
        with ZipFile(ALFA.fetch(cache)) as archive:
            if alfa_sequence not in alfa_sequences(archive):
                raise ValueError(
                    "Unknown ALFA sequence; use list-alfa to see the published identifiers"
                )
            flight = read_alfa(archive, alfa_sequence)
        flight.metadata["source_sha256"] = ALFA.sha256
        flight.metadata["anomaly_reference"] = flight.metadata["label_status"]
    save_parquet(flight, output)
    return flight
