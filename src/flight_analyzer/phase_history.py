"""Phase-restricted historical metrics with interval coverage and assignment identity."""

from collections import defaultdict

import numpy as np

from .fleet_statistics import context, known, volume_inputs

PHASE_METRICS = {
    "duration_s": ("Phase duration", "s"),
    "mean_altitude_ft": ("Mean altitude", "ft"),
    "mean_ground_speed_kt": ("Mean ground speed", "kt"),
    "mean_airspeed_kt": ("Mean airspeed", "kt"),
    "flow_burn_gal": ("Integrated engine flow", "gal"),
    "efficiency_nm_per_gal": ("Fuel efficiency by volume", "NM/gal"),
    "fuel_used_kg": ("Fuel used", "kg"),
    "mean_fuel_rate_kg_h": ("Mean fuel flow", "kg/h"),
    "fuel_used_pct_points": ("Fuel used", "percentage points"),
}


def _assignment(row):
    model = row.get("analysis_model", {})
    name = model.get("phase") or "unknown"
    rule_version = row.get("phase_rules_version") or model.get("phase_rules_version")
    if name == "rules" and rule_version:
        return name, "rules-v" + str(rule_version)
    identifier = model.get("artifact_sha256") or model.get("phase_reference_id")
    return name, str(identifier) if identifier and known(name) else None


def _fields(row, phase):
    summary = row.get("phase_summary", {}).get(phase, {})
    duration = summary.get("duration_s")
    metrics = {"duration_s": {"value": duration, "coverage_s": duration, "inputs": ["elapsed"]}}
    channels = row.get("phase_channels")
    provenance = row.get("channel_provenance", {})
    for metric, channel in (
        ("mean_altitude_ft", "altitude"),
        ("mean_ground_speed_kt", "ground_speed"),
        ("mean_airspeed_kt", "airspeed"),
    ):
        measurement = (channels or {}).get(phase, {}).get(channel, {})
        metrics[metric] = {
            "value": measurement.get("mean"),
            "coverage_s": measurement.get("coverage_s", 0.0)
            if channels is not None and duration is not None
            else None,
            "inputs": [channel, provenance.get(channel, "unknown")],
        }
    method = row.get("fuel_method")
    fuel_channel = {"remaining_mass": "fuel_kg", "integrated_flow": "fuel_rate"}.get(method)
    inputs = [method, provenance.get(fuel_channel, "unknown")] if fuel_channel else []
    covered, mass = summary.get("fuel_coverage_s"), summary.get("fuel_used_kg")
    rate = 3600 * mass / covered if mass is not None and covered else None
    metrics["fuel_used_kg"] = {"value": mass, "coverage_s": covered, "inputs": inputs}
    metrics["mean_fuel_rate_kg_h"] = {"value": rate, "coverage_s": covered, "inputs": inputs}
    metrics["fuel_used_pct_points"] = {
        "value": summary.get("fuel_used_pct_points"),
        "coverage_s": summary.get("fuel_pct_coverage_s"),
        "inputs": ["fuel", provenance.get("fuel", "unknown")],
    }
    for metric, covered_key in (
        ("flow_burn_gal", "flow_coverage_s"),
        ("efficiency_nm_per_gal", "efficiency_volume_coverage_s"),
    ):
        metrics[metric] = {
            "value": summary.get(metric),
            "coverage_s": summary.get(covered_key),
            "inputs": list(volume_inputs(row, with_distance=metric == "efficiency_nm_per_gal")),
        }
    return metrics


def compare_phase(rows, phase):
    if not isinstance(phase, str) or not phase.strip():
        raise ValueError("Choose a nonempty phase label")
    rows_out = []
    samples = defaultdict(list)
    for row in rows:
        metrics = _fields(row, phase)
        duration = metrics["duration_s"]["value"]
        name, identifier = _assignment(row)
        ctx = context(row)
        status = (
            "phase absent"
            if duration is None
            else "recorded"
            if "phase_channels" in row
            else "legacy duration and fuel only"
        )
        rows_out.append(
            {
                "flight_id": row["flight_id"],
                "context": list(ctx),
                "phase_method": name,
                "phase_method_id": identifier,
                "status": status,
                "metrics": metrics,
            }
        )
        if (
            not duration
            or not identifier
            or not all(known(v) for v in ctx[:3])
            or phase in {"unknown", "unobserved"}
        ):
            continue
        for field, measure in metrics.items():
            inputs = measure["inputs"]
            if measure["value"] is None or not inputs or not all(known(v) for v in inputs):
                continue
            if field == "mean_altitude_ft" and not known(ctx[-1]):
                continue
            if np.isclose(measure["coverage_s"], duration, rtol=0, atol=1e-6):
                samples[(ctx, name, identifier, field, tuple(inputs))].append(
                    (row["flight_id"], measure["value"], measure["coverage_s"])
                )
    cohorts = []
    for (ctx, name, identifier, metric, inputs), items in sorted(samples.items()):
        if len(items) < 2:
            continue
        cohorts.append(
            {
                "context": list(ctx),
                "phase_method": name,
                "phase_method_id": identifier,
                "metric": metric,
                "inputs": list(inputs),
                "flight_ids": [r[0] for r in items],
                "median": float(np.median([r[1] for r in items])),
                "coverage_s": sum(r[2] for r in items),
            }
        )
    return {"phase": phase, "flights": rows_out, "cohorts": cohorts}
