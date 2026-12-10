"""Source-bound human reference annotations for offline telemetry research."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

from .output import write_text
from .simulation import PHASES
from .telemetry import UNITS, Flight, normalize_flight, save_parquet


def _json(value) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _digest(value) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _is_digest(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def review_recording_identity(identity: dict) -> dict:
    """Hide a provider's free-text source while retaining exact source equality in a review."""
    source = identity.get("source")
    if (
        isinstance(source, str)
        and source not in ("measured", "simulated", "synthetic", "unknown")
        and "source_sha256" not in identity
    ):
        return {
            **identity,
            "source": "unknown",
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        }
    return identity


def _recording(flight: Flight) -> dict:
    """Bind original bytes, worksheet, clock and normalized canonical measurements."""
    raw = flight.metadata.get("raw_sha256")
    if raw is not None and not _is_digest(raw):
        raise ValueError("Invalid raw source SHA-256")
    fields = sorted(set(UNITS).intersection(flight.frame))
    h = hashlib.sha256()
    header = {
        "fields": fields,
        "units": {k: flight.metadata.get("units", {}).get(k) for k in fields},
        "provenance": {k: flight.metadata.get("provenance", {}).get(k) for k in fields},
        "altitude_reference": flight.metadata.get("altitude_reference"),
        "aircraft_id": flight.metadata.get("aircraft_id"),
        "aircraft_type": flight.metadata.get("aircraft_type"),
    }
    for convention in ("gallon_standard", "airspeed_reference"):
        if convention in flight.metadata:
            header[convention] = flight.metadata[convention]
    h.update(_json(header).encode("utf-8"))
    for field in fields:
        values = flight.frame[field].to_numpy(dtype="<f8", copy=True)
        values[np.isnan(values)] = np.nan
        values[values == 0] = 0
        h.update(values.tobytes())
    if "timestamp" in flight.frame:
        for instant in flight.frame.timestamp:
            h.update(instant.isoformat().encode("ascii") + b"\n")
    return review_recording_identity(
        {
            "flight_id": flight.flight_id,
            "source": flight.source,
            "worksheet": flight.metadata.get("worksheet"),
            "raw_sha256": raw,
            "telemetry_sha256": h.hexdigest(),
            "rows": len(flight.frame),
            "first_s": float(flight.frame.time.iloc[0]),
            "last_s": float(flight.frame.time.iloc[-1]),
        }
    )


def _text(value, name) -> str:
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError(f"{name} requires trimmed, nonempty text")
    return value


def _parent(flight, value):
    _text(value, "parent_flight_id")
    for key in ("parent_flight_id", "sortie_id"):
        known = [
            meta[key]
            for meta in (flight.metadata, flight.metadata.get("envelope_fields", {}))
            if key in meta
        ]
        if key in flight.frame:
            known.extend(flight.frame[key].dropna().unique())
        if any(k != value for k in known):
            raise ValueError("Conflicting parent flight identity")


def new_review(flight: Flight, parent_id: str, reviewer: str) -> dict:
    """Start an empty independent review. Unreviewed observations have no reference label."""
    _parent(flight, parent_id)
    return {
        "version": 1,
        "recording": _recording(flight),
        "parent_flight_id": parent_id,
        "reviewer": _text(reviewer, "reviewer"),
        "phases": [],
        "event_coverage": [],
        "events": [],
        "adjudication": None,
    }


def _sample_bounds(time, item):
    bounds = [item.get(k) for k in ("start_s", "end_s")]
    for value in bounds:
        if type(value) not in (int, float) or not time[0] <= value <= time[-1]:
            raise ValueError("Interval bounds must be finite observed sample times")
    left, right = np.searchsorted(time, bounds)
    if left > right or time[left] != bounds[0] or time[right] != bounds[1]:
        raise ValueError("Interval bounds must be ordered observed sample times")
    return int(left), int(right)


def _intervals(flight, items, kind):
    if not isinstance(items, list):
        raise ValueError(f"{kind} must be an array")
    time = flight.frame.time.to_numpy()
    valid_fields = set(UNITS).intersection(flight.frame)
    ordered = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"Expected a {kind} interval object")
        permitted = {"start_s", "end_s"}
        group = ""
        if kind != "event_coverage":
            key = "phase" if kind == "phases" else "category"
            permitted.update((key, "uncertain", "evidence", "note"))
            label = _text(item.get(key), key)
            if kind == "phases" and label not in PHASES:
                raise ValueError(f"Unsupported reference phase {label}")
            group = label if kind == "events" else ""
            if type(item.get("uncertain", False)) is not bool or not isinstance(
                item.get("note", ""), str
            ):
                raise ValueError("uncertain must be boolean and note must be text")
            evidence = item.get("evidence", [])
            if (
                not isinstance(evidence, list)
                or any(not isinstance(k, str) or k not in valid_fields for k in evidence)
                or len(evidence) != len(set(evidence))
            ):
                raise ValueError("Use unique evidence channels present in this recording")
        if set(item) - permitted:
            raise ValueError(f"Unknown field in {kind} interval")
        start, end = _sample_bounds(time, item)
        ordered.append((start, end, group, item))
    ordered.sort(key=lambda row: row[:3])
    endings: dict[str, int] = {}
    for start, end, group, _ in ordered:
        if start <= endings.get(group, -1):
            raise ValueError(f"Overlapping {kind} intervals on the same observations")
        endings[group] = end
    return ordered


def _decision_digest(review):
    return _digest({k: v for k, v in review.items() if k != "adjudication"})


def _check_adjudication(review):
    record = review["adjudication"]
    if record is None:
        return
    if (
        not isinstance(record, dict)
        or set(record) != {"inputs", "decision_sha256"}
        or record["decision_sha256"] != _decision_digest(review)
    ):
        raise ValueError("Adjudicated decision has changed or is malformed")
    inputs = record["inputs"]
    if not isinstance(inputs, list) or len(inputs) != 2:
        raise ValueError("Adjudication requires two independent source reviews")
    for item in inputs:
        if (
            not isinstance(item, dict)
            or set(item) != {"reviewer", "sha256"}
            or not _is_digest(item["sha256"])
        ):
            raise ValueError("Invalid adjudication source digest")
        _text(item["reviewer"], "source reviewer")
    if (
        inputs[0]["reviewer"].casefold() == inputs[1]["reviewer"].casefold()
        or inputs[0]["sha256"] == inputs[1]["sha256"]
    ):
        raise ValueError("Adjudication requires two independent source reviews")


def _labels(flight, review, recording):
    if not isinstance(review, dict) or set(review) != {
        "version",
        "recording",
        "parent_flight_id",
        "reviewer",
        "phases",
        "event_coverage",
        "events",
        "adjudication",
    }:
        raise ValueError("Invalid review structure")
    if type(review["version"]) is not int or review["version"] != 1:
        raise ValueError("Unsupported review version")
    identity = review["recording"]
    if (
        not isinstance(identity, dict)
        or review_recording_identity(identity) != recording
        or type(identity["rows"]) is not int
        or any(type(identity[k]) not in (float, int) for k in ("first_s", "last_s"))
    ):
        raise ValueError("Review recording differs from supplied telemetry or source")
    _parent(flight, review["parent_flight_id"])
    _text(review["reviewer"], "reviewer")
    _check_adjudication(review)
    phases = np.full(len(flight.frame), -1, dtype=int)
    coverage = np.zeros(len(phases), dtype=bool)
    for start, end, _, item in _intervals(flight, review["phases"], "phases"):
        phases[start : end + 1] = -2 if item.get("uncertain") else PHASES.index(item["phase"])
    for start, end, _, _ in _intervals(flight, review["event_coverage"], "event_coverage"):
        coverage[start : end + 1] = True
    events = _intervals(flight, review["events"], "events")
    for start, end, _, _ in events:
        if not coverage[start : end + 1].all():
            raise ValueError("Every event requires explicit event coverage throughout its interval")
    scorable = coverage.copy()
    for start, end, _, item in events:
        if item.get("uncertain"):
            scorable[start : end + 1] = False
    return phases, coverage, scorable, events


def validate_review(flight: Flight, review: dict) -> None:
    """Validate attribution, source identity and interval semantics without changing the input."""
    _labels(flight, review, _recording(flight))


def save_review(flight: Flight, review: dict, path: str | Path) -> None:
    validate_review(flight, review)
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise ValueError("Review output requires a .json filename")
    write_text(
        path,
        json.dumps(review, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n",
        exclusive=True,
    )


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field in review JSON")
    return obj


def load_review(flight: Flight, path: str | Path) -> dict:
    review = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_object)
    validate_review(flight, review)
    return review


def _independent(left, right):
    if left["parent_flight_id"] != right["parent_flight_id"]:
        raise ValueError("Reviews name different parent flights")
    if left["reviewer"].casefold() == right["reviewer"].casefold() or any(
        r["adjudication"] is not None for r in (left, right)
    ):
        raise ValueError("Supply independent source reviews from two different reviewers")


def _transition_comparison(time, left, right, joint, tolerance):
    """Match a phase change once within the same stretch of jointly labeled samples."""
    left_n = right_n = 0
    deltas = []
    common_rows = np.flatnonzero(joint)
    for indices in np.split(common_rows, np.flatnonzero(np.diff(common_rows) > 1) + 1):
        if len(indices) < 2:
            continue
        sides = []
        for labels in (left, right):
            by_pair: dict[tuple, list] = defaultdict(list)
            for i in indices[1:][labels[indices[1:]] != labels[indices[:-1]]]:
                by_pair[(labels[i - 1], labels[i])].append(float(time[i]))
            sides.append(by_pair)
        left_n += sum(map(len, sides[0].values()))
        right_n += sum(map(len, sides[1].values()))
        for key, times in sides[0].items():
            others = iter(sides[1][key])
            current = next(others, None)
            for instant in times:
                while current is not None and current < instant - tolerance:
                    current = next(others, None)
                if current is not None and current <= instant + tolerance:
                    deltas.append(current - instant)
                    current = next(others, None)
    return {
        "tolerance_s": tolerance,
        "left": left_n,
        "right": right_n,
        "matched": len(deltas),
        "right_minus_left_s": deltas,
    }


def _censored_spans(rows, joint):
    """Exclude an overlapping category group if either reviewer only saw part of it."""
    spans: dict[str, list] = defaultdict(list)
    for start, end, category, item in sorted(rows, key=lambda row: row[:3]):
        censored = item.get("uncertain", False) or not joint[start : end + 1].all()
        group = spans[category]
        if group and group[-1][1] >= start:
            first, last, partial = group[-1]
            group[-1] = first, max(last, end), partial or censored
        else:
            group.append((start, end, censored))
    return {
        category: [(start, end) for start, end, partial in intervals if partial]
        for category, intervals in spans.items()
    }


def _event_comparison(left, right, joint):
    groups = []
    skipped = []
    censored = _censored_spans(left + right, joint)
    for rows in (left, right):
        eligible: dict[str, list] = defaultdict(list)
        excluded = []
        positions: dict[str, int] = defaultdict(int)
        for start, end, category, item in rows:
            spans = censored[category]
            while positions[category] < len(spans) and spans[positions[category]][1] < start:
                positions[category] += 1
            hit = positions[category] < len(spans) and spans[positions[category]][0] <= end
            if not hit:
                eligible[category].append((start, end, item))
            else:
                reason = "outside_joint_coverage"
                if item.get("uncertain"):
                    reason = "uncertain"
                elif joint[start : end + 1].all():
                    reason = "overlaps_censored_event"
                excluded.append(
                    {
                        "reason": reason,
                        "interval": deepcopy(item),
                    }
                )
        groups.append(eligible)
        skipped.append(excluded)
    counts = [sum(map(len, group.values())) for group in groups]
    matches = []
    used: list[set[tuple[str, int]]] = [set(), set()]
    for category in sorted(groups[0].keys() & groups[1].keys()):
        a, b = groups[0][category], groups[1][category]
        i = j = 0
        while i < len(a) and j < len(b):
            start1, end1, first = a[i]
            start2, end2, second = b[j]
            if end1 < start2:
                i += 1
            elif end2 < start1:
                j += 1
            else:
                overlap = min(end1, end2) - max(start1, start2) + 1
                union = max(end1, end2) - min(start1, start2) + 1
                matches.append(
                    {
                        "category": category,
                        "left_start_s": first["start_s"],
                        "left_end_s": first["end_s"],
                        "right_start_s": second["start_s"],
                        "right_end_s": second["end_s"],
                        "sample_iou": overlap / union,
                        "start_difference_s": second["start_s"] - first["start_s"],
                    }
                )
                used[0].add((category, start1))
                used[1].add((category, start2))
                i += 1
                j += 1
    unmatched = [
        [
            deepcopy(item)
            for category, items in group.items()
            for start, _, item in items
            if (category, start) not in seen
        ]
        for group, seen in zip(groups, used, strict=True)
    ]
    return {
        "jointly_reviewed_rows": int(joint.sum()),
        "left_eligible": counts[0],
        "right_eligible": counts[1],
        "left_excluded": len(left) - counts[0],
        "right_excluded": len(right) - counts[1],
        "left_excluded_intervals": skipped[0],
        "right_excluded_intervals": skipped[1],
        "left_unmatched": unmatched[0],
        "right_unmatched": unmatched[1],
        "matched": len(matches),
        "positive_agreement": 2 * len(matches) / sum(counts) if sum(counts) else None,
        "matches": matches,
    }


def _disagreements(time, left, right, joint):
    differing = np.flatnonzero(joint & (left != right))
    if not differing.size:
        return []
    changes = (
        (np.diff(differing) != 1)
        | (np.diff(left[differing]) != 0)
        | (np.diff(right[differing]) != 0)
    )
    return [
        {
            "start_s": float(time[run[0]]),
            "end_s": float(time[run[-1]]),
            "rows": len(run),
            "left": PHASES[left[run[0]]],
            "right": PHASES[right[run[0]]],
        }
        for run in np.split(differing, np.flatnonzero(changes) + 1)
    ]


def compare_reviews(
    flight: Flight, left: dict, right: dict, *, transition_tolerance_s: float = 15.0
) -> dict:
    """Compare independent evidence only on overlap. Rows carry equal weight."""
    recording = _recording(flight)
    a, ac, aa, events_a = _labels(flight, left, recording)
    b, bc, ba, events_b = _labels(flight, right, recording)
    _independent(left, right)
    if (
        type(transition_tolerance_s) not in (int, float)
        or not np.isfinite(transition_tolerance_s)
        or transition_tolerance_s < 0
    ):
        raise ValueError("Transition tolerance must be nonnegative finite seconds")
    joint = (a >= 0) & (b >= 0)
    matrix = np.zeros((len(PHASES), len(PHASES)), dtype=int)
    np.add.at(matrix, (a[joint], b[joint]), 1)
    total = int(joint.sum())
    correct = int(matrix.trace())
    marginal = sum(
        int(x) * int(y) for x, y in zip(matrix.sum(axis=1), matrix.sum(axis=0), strict=True)
    )
    denom = total**2 - marginal
    return {
        "recording": recording,
        "parent_flight_id": left["parent_flight_id"],
        "reviewers": [left["reviewer"], right["reviewer"]],
        "phases": {
            "labels": list(PHASES),
            "confusion_matrix": matrix.tolist(),
            "joint_rows": total,
            "left_certain": int((a >= 0).sum()),
            "right_certain": int((b >= 0).sum()),
            "left_uncertain": int((a == -2).sum()),
            "right_uncertain": int((b == -2).sum()),
            "agreement": correct / total if total else None,
            "cohen_kappa": (correct * total - marginal) / denom if denom else None,
            "disagreements": _disagreements(flight.frame.time.to_numpy(), a, b, joint),
            "transitions": _transition_comparison(
                flight.frame.time.to_numpy(), a, b, joint, transition_tolerance_s
            ),
        },
        "events": {
            **_event_comparison(events_a, events_b, aa & ba),
            "left_reviewed_rows": int(ac.sum()),
            "right_reviewed_rows": int(bc.sum()),
        },
    }


def adjudicate_review(flight: Flight, decision: dict, left: dict, right: dict) -> dict:
    """Attach independent source-review identities to the human-supplied decision."""
    recording = _recording(flight)
    phases, coverage, _, _ = _labels(flight, decision, recording)
    for review in (left, right):
        reviewed_phases, reviewed_events, _, _ = _labels(flight, review, recording)
        if np.any((phases != -1) & (reviewed_phases == -1)) or np.any(coverage & ~reviewed_events):
            raise ValueError("The decision exceeds the coverage of an independent source review")
    _independent(left, right)
    if (
        decision["parent_flight_id"] != left["parent_flight_id"]
        or decision["adjudication"] is not None
    ):
        raise ValueError("Supply an unadjudicated decision for the same parent flight")
    result = deepcopy(decision)
    result["adjudication"] = {
        "decision_sha256": _decision_digest(decision),
        "inputs": [{"reviewer": r["reviewer"], "sha256": _digest(r)} for r in (left, right)],
    }
    return result


def reference_labels(flight: Flight, adjudicated: dict, recording: dict) -> tuple[list, list]:
    """Validate a complete adjudication and materialize its ordered phase and event labels."""
    phases, _, scorable, events = _labels(flight, adjudicated, recording)
    if adjudicated["adjudication"] is None or not np.all(phases >= 0) or not scorable.all():
        raise ValueError(
            "Export requires adjudication and certain phase and event coverage on every observation"
        )
    if recording["raw_sha256"] is None:
        raise ValueError(
            "Import the original source before exporting a reviewed archive with source provenance"
        )
    return [PHASES[i] for i in phases], [
        {"start_s": item["start_s"], "end_s": item["end_s"], "category": category}
        for _, _, category, item in events
    ]


def export_review(flight: Flight, adjudicated: dict, output: str | Path) -> dict:
    """Write a new reference Parquet and return a manifest entry for its parent split."""
    phase_labels, labels = reference_labels(flight, adjudicated, _recording(flight))
    frame = flight.frame.copy()
    if "flight_phase" in frame:
        name = "source_flight_phase"
        while name in frame:
            name = "source_" + name
        frame = frame.rename(columns={"flight_phase": name})
    frame["flight_phase"] = phase_labels
    meta = deepcopy(flight.metadata)
    audit = {
        "review": deepcopy(adjudicated),
        "review_sha256": _digest(adjudicated),
        "prior_events": deepcopy(flight.events),
    }
    meta.setdefault("processing", []).append({"operation": "apply_adjudicated_review", **audit})
    meta["parent_flight_id"] = adjudicated["parent_flight_id"]
    batch = normalize_flight(
        frame, flight_id=flight.flight_id, source=flight.source, metadata=meta, events=labels
    )
    save_parquet(batch, output)
    return {
        "flight_id": flight.flight_id,
        "parent_flight_id": adjudicated["parent_flight_id"],
        "path": str(Path(output).resolve()),
        "events": labels,
    }
