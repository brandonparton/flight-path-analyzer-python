"""Reserve whole-flight partitions before annotation and verify the resulting local archives."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .annotations import _digest, _parent, _recording, reference_labels, review_recording_identity
from .curated_experiment import (
    SPLITS,
    _check_aircraft_intervals,
    _identity,
    check_provenance,
    claim_recording,
    prepare_manifest_spec,
)
from .output import write_text
from .telemetry import load_flight

DATASETS = ("measured", "simulated", "synthetic")


def _load(path: Path) -> dict:
    def distinct(pairs):
        result = dict(pairs)
        if len(pairs) != len(result):
            raise ValueError("Duplicate JSON field in cohort specification")
        return result

    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=distinct)
    if not isinstance(data, dict) or data.get("dataset") not in DATASETS:
        raise ValueError("Declare the dataset as measured, simulated or synthetic")
    return data


def _publish(output: Path, value: dict) -> None:
    if output.suffix.lower() != ".json":
        raise ValueError("Cohort and manifest outputs require a .json filename")
    write_text(
        output,
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        exclusive=True,
    )


def _partition(members: list[dict], seed: int, validation_parents: int, test_parents: int) -> dict:
    if type(seed) is not int or seed < 0:
        raise ValueError("Reservation seed must be a nonnegative integer")
    if any(type(n) is not int or n < 1 for n in (validation_parents, test_parents)):
        raise ValueError("Validation and test each require a positive integer parent count")
    parents = sorted(
        {m["parent_flight_id"] for m in members}, key=lambda p: (_digest([seed, p]), p)
    )
    boundary = validation_parents + test_parents
    if boundary >= len(parents):
        raise ValueError("Reserve at least one entire parent flight for training")
    groups = dict.fromkeys(parents, "train")
    groups.update(dict.fromkeys(parents[:validation_parents], "validation"))
    groups.update(dict.fromkeys(parents[validation_parents:boundary], "test"))
    splits: dict[str, list] = {split: [] for split in SPLITS}
    for member in sorted(members, key=lambda m: (m["parent_flight_id"], m["flight_id"])):
        splits[groups[member["parent_flight_id"]]].append(member)
    return splits


def _named(obj: dict, field: str) -> str:
    value = obj.get(field)
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError(f"Supply a trimmed, nonempty {field} for each cohort recording")
    return value


def reserve_cohort(
    candidates: Path, output: Path, *, seed: int, validation_parents: int, test_parents: int
) -> dict:
    """Bind candidates' telemetry and sort parent groups using a seeded, label-independent hash."""
    candidates = Path(candidates)
    spec = _load(candidates)
    entries = spec.get("recordings")
    if set(spec) != {"dataset", "recordings"} or not isinstance(entries, list) or not entries:
        raise ValueError("Supply dataset and a nonempty recordings array")
    ids: set[str] = set()
    raw_sources: dict[str, set[str | None]] = {}
    normalized: set[str] = set()
    aircraft_spans: dict[str, list] = defaultdict(list)
    members = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {
            "flight_id",
            "parent_flight_id",
            "path",
            "sheet",
        }:
            raise ValueError(
                "Candidate fields are flight_id, parent_flight_id, path and optional sheet"
            )
        identifier = _named(entry, "flight_id")
        if identifier in ids:
            raise ValueError(f"Duplicate candidate flight_id {identifier}")
        parent = _named(entry, "parent_flight_id")
        path = candidates.parent / _named(entry, "path")
        sheet = _named(entry, "sheet") if "sheet" in entry else None
        flight = load_flight(path, flight_id=identifier, sheet=sheet)
        if len(flight.frame) < 2:
            raise ValueError(f"{identifier} requires at least two observations")
        history = flight.metadata.get("processing", [])
        if any(
            isinstance(op, dict) and op.get("operation") == "apply_adjudicated_review"
            for op in history
        ):
            raise ValueError(f"{identifier} is already adjudicated; reserve its original source")
        check_provenance(flight, spec["dataset"])
        _parent(flight, parent)
        claim_recording(flight, raw_sources, normalized)
        aircraft = _identity(entry, flight, "aircraft_id")
        if aircraft and "timestamp" in flight.frame:
            utc = flight.frame.timestamp
            aircraft_spans[aircraft.casefold()].append((utc.iloc[0], utc.iloc[-1], parent))
        ids.add(identifier)
        members.append(
            {"flight_id": identifier, "parent_flight_id": parent, "recording": _recording(flight)}
        )
    _check_aircraft_intervals(aircraft_spans, grouping="parent flights")
    result = {
        "version": 1,
        "dataset": spec["dataset"],
        "seed": seed,
        "validation_parents": validation_parents,
        "test_parents": test_parents,
        "splits": _partition(members, seed, validation_parents, test_parents),
    }
    result["assignment_sha256"] = _digest(result)
    _publish(Path(output), result)
    return result


def _reservation(path: Path) -> dict:
    spec = _load(path)
    required = {
        "version",
        "dataset",
        "seed",
        "validation_parents",
        "test_parents",
        "splits",
        "assignment_sha256",
    }
    if set(spec) != required or type(spec["version"]) is not int or spec["version"] != 1:
        raise ValueError("Invalid or unsupported cohort reservation")
    if spec["assignment_sha256"] != _digest(
        {k: v for k, v in spec.items() if k != "assignment_sha256"}
    ):
        raise ValueError("Cohort assignment checksum mismatch")
    splits = spec["splits"]
    if (
        not isinstance(splits, dict)
        or set(splits) != set(SPLITS)
        or any(not isinstance(x, list) for x in splits.values())
    ):
        raise ValueError("Invalid reserved split arrays")
    members = [member for group in splits.values() for member in group]
    ids = set()
    for member in members:
        if not isinstance(member, dict) or set(member) != {
            "flight_id",
            "parent_flight_id",
            "recording",
        }:
            raise ValueError("Invalid reserved member")
        identifier = _named(member, "flight_id")
        _named(member, "parent_flight_id")
        if (
            identifier in ids
            or not isinstance(member["recording"], dict)
            or member["recording"].get("flight_id") != identifier
        ):
            raise ValueError("Invalid or repeated reserved recording identity")
        ids.add(identifier)
    if (
        _partition(members, spec["seed"], spec["validation_parents"], spec["test_parents"])
        != splits
    ):
        raise ValueError("Reserved splits differ from the seeded parent assignment")
    return spec


def _relative(path: Path, directory: Path) -> str:
    try:
        return os.path.relpath(path, directory)
    except ValueError:  # Different Windows drives.
        return str(path)


def materialize_manifest(reservation: Path, exports: Iterable[Path], output: Path) -> dict:
    """Verify complete adjudications and build a curated manifest with the frozen assignments."""
    spec = _reservation(Path(reservation))
    output = Path(output)
    expected = {m["flight_id"]: (split, m) for split in SPLITS for m in spec["splits"][split]}
    verified: dict[str, dict] = {}
    for item in exports:
        path = Path(item).resolve()
        if path.suffix.lower() != ".parquet":
            raise ValueError("Supply locally adjudicated Parquet archives")
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        flight = load_flight(path, expected_sha256=checksum)
        identifier = flight.flight_id
        if identifier not in expected or identifier in verified:
            raise ValueError(f"Unexpected or duplicate archive for {identifier}")
        split, member = expected[identifier]
        binding = _recording(flight)
        if binding != review_recording_identity(member["recording"]):
            raise ValueError(f"Source recording differs from the reservation for {identifier}")
        history = flight.metadata.get("processing", [])
        audit = history[-1] if isinstance(history, list) and history else None
        if not isinstance(audit, dict) or audit.get("operation") != "apply_adjudicated_review":
            raise ValueError(f"No final adjudication on {identifier}")
        review = audit.get("review")
        if not isinstance(review, dict) or audit.get("review_sha256") != _digest(review):
            raise ValueError(f"Invalid adjudication digest for {identifier}")
        phases, events = reference_labels(flight, review, binding)
        parent = member["parent_flight_id"]
        if (
            review["parent_flight_id"] != parent
            or flight.metadata.get("parent_flight_id") != parent
        ):
            raise ValueError(f"Parent differs from reservation for {identifier}")
        if (
            "flight_phase" not in flight.frame
            or flight.frame.flight_phase.tolist() != phases
            or flight.events != events
        ):
            raise ValueError(
                f"Stored phase or event labels differ from the adjudication for {identifier}"
            )
        if split == "train" and events:
            raise ValueError(
                f"Reserved training member {identifier} contains adjudicated events; this cohort is ineligible"
            )
        verified[identifier] = {
            "flight_id": identifier,
            "parent_flight_id": parent,
            "path": _relative(path, output.resolve().parent),
            "archive_sha256": checksum,
            "events": events,
        }
    missing = sorted(expected.keys() - verified.keys())
    if missing:
        raise ValueError("Missing adjudicated archives for reserved flights: " + ", ".join(missing))
    manifest = {
        "dataset": spec["dataset"],
        "assignment_sha256": spec["assignment_sha256"],
        "splits": {
            split: [verified[m["flight_id"]] for m in members]
            for split, members in spec["splits"].items()
        },
    }
    prepare_manifest_spec(manifest, output.resolve().parent)
    _publish(output, manifest)
    return manifest
