"""Per-flight exposure distributions and comparable collection statistics."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

CONTEXT = ("source", "aircraft_type", "route", "altitude_reference")
# Fixed physical bands keep imported and subsequently recorded flights comparable.
BANDS = {
    "altitude": [0, 1000, 3000, 6000, 10000, 18000, 29000, 41000, 60000],
    "ground_speed": [0, 40, 80, 120, 180, 250, 350, 450, 550],
    "airspeed": [0, 40, 80, 120, 180, 250, 350, 450, 550],
}
METRICS = {
    "duration_s": ("Duration", "s"),
    "mean_altitude_ft": ("Mean altitude", "ft"),
    "mean_ground_speed_kt": ("Mean ground speed", "kt"),
    "mean_airspeed_kt": ("Mean airspeed", "kt"),
    "distance_nm": ("Distance", "NM"),
    "fuel_used_kg": ("Fuel used", "kg"),
    "efficiency_nm_per_kg": ("Fuel efficiency", "NM/kg"),
    "flow_burn_gal": ("Integrated engine flow", "gal"),
    "efficiency_nm_per_gal": ("Fuel efficiency by volume", "NM/gal"),
    "anomaly_events_per_scored_hour": ("Event rate", "events/scored h"),
}


def archive_statistics(flight, dt, usable, *, interval_phases=None):
    """Encode exposure once; no interpolation across nulls or cadence breaks."""
    frame = flight.frame
    histograms = {}
    means = {}
    phase_channels: dict[str, dict] = {}
    phase_codes = None
    if interval_phases is not None:
        phase_codes, names = pd.factorize(interval_phases, sort=False)
        phase_channels = {phase: {} for phase in names}
    for channel, edges in BANDS.items():
        if channel not in frame:
            continue
        values = frame[channel].to_numpy(float)
        valid = np.isfinite(values)
        if channel != "altitude":
            valid &= values >= 0
        eligible = usable & valid[:-1] & valid[1:]
        exposure = dt[eligible]
        if not len(exposure):
            continue
        midpoint = values[:-1][eligible] * 0.5 + values[1:][eligible] * 0.5
        counts = np.bincount(
            np.searchsorted(edges, midpoint, side="right"),
            weights=exposure,
            minlength=len(edges) + 1,
        )
        histograms[channel] = counts.tolist()
        means[channel] = float(np.average(midpoint, weights=exposure))
        if phase_codes is not None:
            codes = phase_codes[eligible]
            covered = np.bincount(codes, weights=exposure, minlength=len(phase_channels))
            integral = np.bincount(
                codes, weights=midpoint * exposure, minlength=len(phase_channels)
            )
            for i, phase in enumerate(phase_channels):
                if covered[i] > 0:
                    phase_channels[phase][channel] = {
                        "mean": float(integral[i] / covered[i]),
                        "coverage_s": float(covered[i]),
                    }
    return {
        "start_utc": frame.timestamp.iloc[0].isoformat() if "timestamp" in frame else None,
        "band_exposure_s": histograms,
        **({"phase_channels": phase_channels} if interval_phases is not None else {}),
        "mean_altitude_ft": means.get("altitude"),
        "mean_airspeed_kt": means.get("airspeed"),
        "channel_provenance": dict(flight.metadata.get("provenance", {})),
    }


def context(row):
    return tuple(str(row.get(key) or "unknown") for key in CONTEXT)


def known(value):
    return bool(value and str(value).strip().lower() != "unknown")


def volume_inputs(row, *, with_distance=False):
    standard = row.get("gallon_standard")
    provenance = row.get("channel_provenance", {})
    evidence = provenance.get("fuel_flow_gph")
    if standard not in ("us_liquid", "imperial") or not known(evidence):
        return ()
    inputs: tuple[str, ...] = ("fuel_flow_gph", standard, evidence)
    if with_distance:
        method = row.get("distance_method")
        channels = {
            "position": ("latitude", "longitude"),
            "ground_speed_integral": ("ground_speed",),
        }.get(method)
        if not channels or any(not known(provenance.get(c)) for c in channels):
            return ()
        inputs += (method, *(provenance[c] for c in channels))
    return inputs


def metric_signature(row, metric):
    """Comparable metric with sufficient temporal coverage and common input provenance."""
    value = row.get(metric)
    duration = row["duration_s"]
    if value is None or not np.isfinite(value) or duration <= 0:
        return None
    if metric == "duration_s":
        return ("elapsed",)
    provenance = row.get("channel_provenance", {})
    if metric == "anomaly_events_per_scored_hour":
        info = row.get("analysis_model", {})
        artifact = info.get("detector_signature") or info.get("artifact_sha256")
        return ("detector", artifact) if artifact and row.get("scored_duration_s", 0) else None
    channel = {
        "mean_altitude_ft": "altitude",
        "mean_ground_speed_kt": "ground_speed",
        "mean_airspeed_kt": "airspeed",
    }.get(metric)
    if channel:
        if channel == "altitude" and not known(row.get("altitude_reference")):
            return None
        exposure = sum(row.get("band_exposure_s", {}).get(channel, []))
        return (
            (channel, provenance.get(channel, "unknown"))
            if np.isclose(exposure, duration)
            else None
        )
    if metric in ("flow_burn_gal", "efficiency_nm_per_gal"):
        coverage = metric_coverage(row, metric)
        if coverage is None or not np.isclose(coverage, duration, atol=1e-6, rtol=0):
            return None
        return volume_inputs(row, with_distance=metric == "efficiency_nm_per_gal") or None
    requirements = []
    signature = []
    if metric in ("distance_nm", "efficiency_nm_per_kg"):
        requirements.append(("distance_method", "distance_coverage_s"))
    if metric in ("fuel_used_kg", "efficiency_nm_per_kg"):
        requirements.append(("fuel_method", "fuel_coverage_s"))
    inputs = {
        "position": ("latitude", "longitude"),
        "ground_speed_integral": ("ground_speed",),
        "remaining_mass": ("fuel_kg",),
        "integrated_flow": ("fuel_rate",),
    }
    for method_key, coverage in requirements:
        method = row.get(method_key)
        if method not in inputs or not np.isclose(row.get(coverage, 0), duration):
            return None
        signature.extend([method, *(provenance.get(c, "unknown") for c in inputs[method])])
    return tuple(signature) or None


def metric_coverage(row, metric):
    channel = {
        "mean_altitude_ft": "altitude",
        "mean_ground_speed_kt": "ground_speed",
        "mean_airspeed_kt": "airspeed",
    }.get(metric)
    if channel:
        return sum(row.get("band_exposure_s", {}).get(channel, []))
    key = {
        "duration_s": "duration_s",
        "distance_nm": "distance_coverage_s",
        "fuel_used_kg": "fuel_coverage_s",
        "efficiency_nm_per_kg": "efficiency_coverage_s",
        "flow_burn_gal": "flow_coverage_s",
        "efficiency_nm_per_gal": "efficiency_volume_coverage_s",
        "anomaly_events_per_scored_hour": "scored_duration_s",
    }[metric]
    return row.get(key)


def peer_metrics(selected, peers):
    results = []
    for metric, (label, unit) in METRICS.items():
        if metric not in selected and metric in ("flow_burn_gal", "efficiency_nm_per_gal"):
            continue
        signature = metric_signature(selected, metric)
        matches = [r for r in peers if signature and metric_signature(r, metric) == signature]
        values = [r[metric] for r in matches]
        q1, median, q3 = (
            np.quantile(values, [0.25, 0.5, 0.75]).tolist() if len(values) >= 2 else (None,) * 3
        )
        results.append(
            {
                "metric": metric,
                "label": label,
                "unit": unit,
                "observed": selected.get(metric),
                "selected_coverage_s": metric_coverage(selected, metric),
                "peer_coverage_s": [metric_coverage(r, metric) for r in matches],
                "q1": q1,
                "median": median,
                "q3": q3,
                "difference": selected[metric] - median if median is not None else None,
                "signature": list(signature or ()),
                "peer_ids": [r["flight_id"] for r in matches],
            }
        )
    return results


def _correlations(group):
    pairs = []
    measures = list(METRICS)
    for i, x in enumerate(measures):
        for y in measures[i + 1 :]:
            by_inputs = defaultdict(list)
            for row in group:
                a, b = metric_signature(row, x), metric_signature(row, y)
                if a and b:
                    by_inputs[(a, b)].append((row[x], row[y]))
            for signature, values in sorted(by_inputs.items()):
                data = np.asarray(values)
                if len(data) >= 3 and (data.max(axis=0) > data.min(axis=0)).all():
                    pairs.append(
                        {
                            "x": x,
                            "y": y,
                            "n": len(data),
                            "r": float(np.corrcoef(data.T)[0, 1]),
                            "inputs": [list(s) for s in signature],
                        }
                    )
    return pairs


def _trends(group):
    monthly = defaultdict(list)
    for row in group:
        if row.get("start_utc"):
            month = pd.Timestamp(row["start_utc"]).tz_convert("UTC").strftime("%Y-%m")
            for metric in METRICS:
                signature = metric_signature(row, metric)
                if signature:
                    monthly[(month, metric, signature)].append(row[metric])
    return [
        {
            "month": m,
            "metric": k,
            "inputs": list(s),
            "flights": len(v),
            "median": float(np.median(v)),
        }
        for (m, k, s), v in sorted(monthly.items())
    ]


def _bands(group):
    histograms = defaultdict(list)
    for row in group:
        for channel, seconds in row.get("band_exposure_s", {}).items():
            if channel == "altitude" and not known(row.get("altitude_reference")):
                continue
            key = (channel, row["channel_provenance"].get(channel, "unknown"))
            histograms[key].append(np.asarray(seconds))
    return [
        {
            "channel": c,
            "provenance": p,
            "edges": BANDS[c],
            "flights": len(v),
            "covered_s": float(np.sum(v)),
            "mean_percent": (100 * np.mean([h / h.sum() for h in v], axis=0)).tolist(),
        }
        for (c, p), v in sorted(histograms.items())
        if len(v) >= 2
    ]


def _strata_comparisons(rows):
    comparisons = []
    for dimension in ("route", "aircraft_type"):
        strata: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for row in rows:
            key = context(row)
            if not all(known(v) for v in key[:3]):
                continue
            fixed = tuple(row.get(c) or "unknown" for c in CONTEXT if c != dimension)
            strata[fixed][row[dimension]].append(row)
        for fixed, categories in sorted(strata.items()):
            if len(categories) < 2:
                continue
            for metric in METRICS:
                values: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
                for category, group in categories.items():
                    for row in group:
                        signature = metric_signature(row, metric)
                        if signature:
                            values[signature][category].append(row[metric])
                for signature, groups in sorted(values.items()):
                    if len(groups) >= 2:
                        comparisons.append(
                            {
                                "dimension": dimension,
                                "matched": dict(zip((c for c in CONTEXT if c != dimension), fixed)),
                                "metric": metric,
                                "inputs": list(signature),
                                "groups": {
                                    k: {"n": len(v), "median": float(np.median(v))}
                                    for k, v in groups.items()
                                },
                            }
                        )
    return comparisons


def collection_statistics(rows):
    quality = []
    cohorts = defaultdict(list)
    for row in rows:
        key = context(row)
        if all(known(v) for v in key[:3]):
            cohorts[key].append(row)
        q = row["quality"]
        quality.append(
            {
                "flight_id": row["flight_id"],
                "source": row["source"],
                "duration_s": row["duration_s"],
                "gap_count": q.get("gap_count"),
                "unobserved_s": q.get("unobserved_s"),
                "missing_by_channel": q.get("missing", {}),
                "range_violations": sum(v["count"] for v in q.get("range_violations", {}).values()),
                "available_coverage_s": {
                    k: sum(v) for k, v in row.get("band_exposure_s", {}).items()
                },
                "unavailable": q.get("unavailable", []),
            }
        )
    return {
        "quality": quality,
        "comparisons": _strata_comparisons(rows),
        "cohorts": [
            {
                "context": list(key),
                "flights": len(group),
                "dated_flights": sum(bool(r.get("start_utc")) for r in group),
                "distributions": _bands(group),
                "monthly": _trends(group),
                "correlations": _correlations(group),
            }
            for key, group in sorted(cohorts.items())
            if len(group) >= 2
        ],
    }
