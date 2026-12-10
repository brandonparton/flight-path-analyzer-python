"""Offline collection of individual flight archives and comparable flight summaries."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from collections.abc import Sequence
from contextlib import closing
from copy import deepcopy
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .features import flight_features, position_segments_nm, rule_phases
from .fleet_statistics import (
    BANDS,
    archive_statistics,
    collection_statistics,
    context,
    known,
    peer_metrics,
)
from .fuel import interval_summary
from .partitions import evaluate_partitions
from .telemetry import Flight, load_flight, save_parquet

OVERLAY_FLIGHTS = 12
OVERLAY_POINTS = 1500


def _values(frame, column, low=-np.inf, high=np.inf):
    if column not in frame:
        return np.full(len(frame), np.nan)
    values = frame[column].to_numpy(dtype=float)
    return np.where((values >= low) & (values <= high), values, np.nan)


def _gap_limit(time):
    return float(3 * np.median(np.diff(time))) if len(time) > 1 else 0.0


def _progress_curve(frame, channel, progress):
    t = frame.time.to_numpy(float)
    target = t[0] + progress * (t[-1] - t[0])
    values = _values(frame, channel, low=-np.inf if channel == "altitude" else 0)
    curve = np.interp(target, t, values)
    right = np.clip(np.searchsorted(t, target), 0, len(t) - 1)
    left = np.maximum(right - 1, 0)
    curve[(t[right] != target) & (t[right] - t[left] > _gap_limit(t))] = np.nan
    return curve


def _integral(values, dt):
    return (values[1:] + values[:-1]) * (dt / 7200)


def _depletion(values):
    drop = -np.diff(values)
    return np.where(drop >= 0, drop, np.nan)


def _choose(candidates, dt, usable):
    """Pick one channel for the flight, preferring the longest observed duration."""
    method, values = max(candidates, key=lambda item: dt[usable & np.isfinite(item[1])].sum())
    valid = usable & np.isfinite(values)
    return (method if valid.any() else None), np.where(valid, values, np.nan)


def _event_exposure(time, usable, events, scored):
    exposure = count = rate = None
    if scored is not None:
        mask = np.asarray(scored)
        if mask.shape != time.shape or mask.dtype.kind != "b":
            raise ValueError("Supply one boolean detector score-availability flag per observation")
        valid = usable & mask[:-1] & mask[1:]
        exposure = float(np.diff(time)[valid].sum())
        if events is not None:
            count = 0
            for event in events:
                start = event.get("start_s")
                if not isinstance(start, (int, float, np.number)) or not np.isfinite(start):
                    count = None
                    break
                i = int(np.searchsorted(time, start))
                left = 0 < i < len(time) and valid[i - 1]
                right = i < len(valid) and time[i] == start and valid[i]
                count += int(left or right)
            if count is not None and exposure > 0:
                rate = 3600 * count / exposure
    return {
        "scored_duration_s": exposure,
        "rate_event_count": count,
        "anomaly_events_per_scored_hour": rate,
    }


def summarize_flight(
    flight: Flight,
    *,
    phases: Sequence[str] | None = None,
    events: Sequence[dict] | None = None,
    scored: Sequence[bool] | None = None,
    analysis_model: dict | None = None,
) -> dict:
    """Summarize supported adjacent intervals, retaining units, method and coverage."""
    frame = flight.frame
    t = frame.time.to_numpy(dtype=float)
    dt = np.diff(t)
    gap_limit = _gap_limit(t)
    usable = dt <= gap_limit
    positions = frame.reindex(columns=["latitude", "longitude"])
    segment_nm = position_segments_nm(positions.latitude, positions.longitude).to_numpy()[1:]
    speed = _values(frame, "ground_speed", low=0)
    integral_nm = _integral(speed, dt)
    distance_method, distance = _choose(
        [("position", segment_nm), ("ground_speed_integral", integral_nm)], dt, usable
    )
    fuel_method, mass = _choose(
        [
            ("remaining_mass", _depletion(_values(frame, "fuel_kg", low=0))),
            ("integrated_flow", _integral(_values(frame, "fuel_rate", low=0), dt)),
        ],
        dt,
        usable,
    )
    volume = None
    if "fuel_flow_gph" in frame:
        volume = np.where(usable, _integral(_values(frame, "fuel_flow_gph", low=0), dt), np.nan)
    percent = np.where(usable, _depletion(_values(frame, "fuel", 0, 100)), np.nan)
    labels = np.asarray(
        rule_phases(flight_features(frame)) if phases is None else phases, dtype=object
    )
    if labels.shape != (len(frame),):
        raise ValueError("Supply one phase label per flight observation")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("Phase labels must be non-empty strings")
    interval_phase = np.where(usable, labels[:-1], "unobserved")
    phase_summary = {}
    for phase in dict.fromkeys(interval_phase):
        mask = interval_phase == phase
        phase_summary[phase] = interval_summary(
            dt[mask],
            distance[mask],
            mass[mask],
            percent[mask],
            volume[mask] if volume is not None else None,
        )

    speed_ok = usable & np.isfinite(integral_nm)
    altitude = _values(frame, "altitude")
    meta = flight.metadata
    summary = interval_summary(dt, distance, mass, percent, volume)
    if analysis_model is not None and not isinstance(analysis_model, dict):
        raise ValueError("analysis_model must describe the analysis as a JSON object")
    return {
        "flight_id": flight.flight_id,
        "source": flight.source,
        **summary,
        **archive_statistics(flight, dt, usable, interval_phases=interval_phase),
        **({"phase_rules_version": 1} if phases is None else {}),
        "aircraft_id": meta.get("aircraft_id"),
        "aircraft_type": meta.get("aircraft_type"),
        "route": meta.get("route"),
        "altitude_reference": meta.get("altitude_reference"),
        "sample_count": len(frame),
        "distance_method": distance_method,
        "fuel_method": fuel_method,
        **({"gallon_standard": meta.get("gallon_standard")} if volume is not None else {}),
        "max_altitude_ft": float(np.nanmax(altitude)) if np.isfinite(altitude).any() else None,
        "ground_speed_coverage_s": float(dt[speed_ok].sum()),
        "mean_ground_speed_kt": (
            float(3600 * integral_nm[speed_ok].sum() / dt[speed_ok].sum())
            if speed_ok.any()
            else None
        ),
        "phase_summary": phase_summary,
        "phase_durations_s": {phase: item["duration_s"] for phase, item in phase_summary.items()},
        "anomaly_events": None if events is None else len(events),
        "analysis_model": deepcopy(analysis_model)
        if analysis_model is not None
        else {
            "phase": "rules" if phases is None else "supplied",
            "detector": None if events is None else "supplied",
        },
        **_event_exposure(t, usable, events, scored),
        "quality": {
            **flight.quality,
            "gap_limit_s": gap_limit,
            "gap_count": int((~usable).sum()),
            "unobserved_s": float(dt[~usable].sum()),
        },
    }


def _cohorts(rows):
    """Avoid pooling unlike routes, aircraft or sources and records with unknown context."""
    keys = ("source", "aircraft_type", "route", "altitude_reference")

    def key(row):
        return tuple(str(row.get(k) or "unknown") for k in keys)

    unique = {row["flight_id"]: row for row in rows}
    for cohort, group in groupby(sorted(unique.values(), key=key), key):
        flights = list(group)
        if len(flights) >= 2 and all(v.strip().lower() != "unknown" for v in cohort[:3]):
            yield cohort, flights


def _display_segments(values, indices, discontinuity):
    """Insert visual breaks even if an invalid point or long gap was skipped by thinning."""
    good = np.isfinite(values).all(axis=1)
    breaks = discontinuity | ~good[:-1] | ~good[1:]
    cumulative = np.r_[0, np.cumsum(breaks)]
    insert_at = np.flatnonzero(np.diff(cumulative[indices]) > 0) + 1
    selected = values[indices].copy()
    selected[~good[indices]] = np.nan
    return np.insert(selected, insert_at, np.nan, axis=0)


def _stored_summary(payload):
    summary = json.loads(payload)
    summary.setdefault(
        "analysis_model",
        {
            "phase": "unknown",
            "detector": "unknown" if summary.get("anomaly_events") is not None else None,
        },
    )
    return summary


class FlightLibrary:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.archives = self.directory / "archives"
        self.archives.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "flights.sqlite3"
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS flights (
                    flight_id TEXT PRIMARY KEY, source TEXT NOT NULL, aircraft_type TEXT, route TEXT,
                    duration_s REAL NOT NULL, archive_sha256 TEXT NOT NULL, summary_json TEXT NOT NULL
                )"""
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS flights_context ON flights (source, aircraft_type, route)"
            )

    def add(
        self,
        flight: Flight,
        *,
        phases=None,
        events=None,
        scored=None,
        analysis_model: dict | None = None,
    ) -> dict:
        """Publish the archive before its catalog row. Reanalysis can refresh the summary."""
        summary = summarize_flight(
            flight, phases=phases, events=events, scored=scored, analysis_model=analysis_model
        )
        with tempfile.TemporaryDirectory(dir=self.archives) as workspace:
            staging = Path(workspace) / "flight.parquet"
            save_parquet(flight, staging)
            with staging.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            archive = self.archives / f"{digest}.parquet"
            with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                old = db.execute(
                    "SELECT archive_sha256, summary_json FROM flights WHERE flight_id = ?",
                    (flight.flight_id,),
                ).fetchone()
                if old and old[0] != digest:
                    # Parquet encoders can change across versions. Verify the normalized
                    # data before treating different bytes as a conflicting recording.
                    previous_path = self.archives / f"{old[0]}.parquet"
                    stored = load_flight(previous_path)
                    if (
                        stored.source != flight.source
                        or stored.metadata != flight.metadata
                        or stored.events != flight.events
                        or not stored.frame.equals(flight.frame)
                    ):
                        raise ValueError(
                            f"Flight ID '{flight.flight_id}' already belongs to a different archive"
                        )
                    archive = previous_path
                    digest = old[0]
                if old and all(part is None for part in (phases, events, scored, analysis_model)):
                    summary = _stored_summary(old[1])
                summary["archive"] = archive.relative_to(self.directory).as_posix()
                payload = json.dumps(summary, allow_nan=False)
                if not archive.exists():
                    archive.hardlink_to(staging)
                db.execute(
                    """INSERT INTO flights VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(flight_id) DO UPDATE SET summary_json = excluded.summary_json""",
                    (
                        flight.flight_id,
                        flight.source,
                        summary["aircraft_type"],
                        summary["route"],
                        summary["duration_s"],
                        digest,
                        payload,
                    ),
                )
        return summary

    def search(
        self,
        *,
        aircraft_type=None,
        route=None,
        source=None,
        phase=None,
        min_duration_s=None,
        max_duration_s=None,
    ) -> list[dict]:
        """List matching flights, in repeatable ID order, using inclusive duration bounds."""
        conditions, parameters = [], []
        for expression, value in (
            ("aircraft_type = ?", aircraft_type),
            ("route = ?", route),
            ("source = ?", source),
            ("duration_s >= ?", min_duration_s),
            ("duration_s <= ?", max_duration_s),
        ):
            if value is not None:
                conditions.append(expression)
                parameters.append(value)
        for bound in (min_duration_s, max_duration_s):
            if bound is not None and (not np.isfinite(bound) or bound < 0):
                raise ValueError("Duration bounds must be finite nonnegative seconds")
        if phase is not None:
            conditions.append(
                "EXISTS (SELECT 1 FROM json_each(summary_json, '$.phase_durations_s') "
                "WHERE key = ? AND value > 0)"
            )
            parameters.append(phase)
        if (
            min_duration_s is not None
            and max_duration_s is not None
            and min_duration_s > max_duration_s
        ):
            raise ValueError("Minimum duration exceeds maximum duration")
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with closing(sqlite3.connect(self.database)) as db:
            return [
                _stored_summary(row[0])
                for row in db.execute(
                    "SELECT summary_json FROM flights" + where + " ORDER BY flight_id", parameters
                )
            ]

    def compare(self, flight_ids: Sequence[str]) -> list[dict]:
        """Return the named summaries in the requested order."""
        with closing(sqlite3.connect(self.database)) as db:
            rows = []
            for identifier in dict.fromkeys(flight_ids):
                row = db.execute(
                    "SELECT summary_json FROM flights WHERE flight_id = ?", (identifier,)
                ).fetchone()
                if row is None:
                    raise ValueError(f"Unknown flight ID '{identifier}'")
                rows.append(_stored_summary(row[0]))
        return rows

    def profiles(self, rows, *, channel="altitude", points=51) -> list[dict]:
        """Average comparable normalized-time curves with a per-point contributor count."""
        if channel not in ("altitude", "ground_speed", "fuel_rate") or not 2 <= points <= 1001:
            raise ValueError("Use altitude, ground_speed or fuel_rate and 2–1001 profile points")
        result = []
        progress = np.linspace(0, 1, points)
        for cohort, group in _cohorts(rows):
            if channel == "altitude" and cohort[-1].strip().lower() == "unknown":
                continue
            by_provenance: dict[str, list] = {}
            for row in self.compare([r["flight_id"] for r in group]):
                flight = load_flight(self.directory / row["archive"])
                if channel not in flight.frame or row["duration_s"] <= 0:
                    continue
                provenance = flight.metadata["provenance"].get(channel, "unknown")
                by_provenance.setdefault(provenance, []).append(
                    _progress_curve(flight.frame, channel, progress)
                )
            for provenance, curves in sorted(by_provenance.items()):
                if len(curves) < 2:
                    continue
                data = np.asarray(curves)
                count = np.isfinite(data).sum(axis=0)
                mean = np.divide(
                    np.nansum(data, axis=0), count, where=count > 0, out=np.full(points, np.nan)
                )
                if (count >= 2).any():
                    result.append(
                        {
                            "cohort": list(cohort),
                            "channel": channel,
                            "provenance": provenance,
                            "progress_pct": (100 * progress).tolist(),
                            "mean": [float(v) if n >= 2 else None for v, n in zip(mean, count)],
                            "contributors": count.tolist(),
                        }
                    )
        return result

    def similarity(self, rows) -> list[dict]:
        """Explore standardized summary features inside a cohort with complete observations."""
        results = []
        rows = list(rows)
        if any("channel_provenance" not in row for row in rows):
            rows = self._analytic_rows(rows)
        for cohort, group in _cohorts(rows):
            if len(group) < 4:
                continue
            group = sorted(group, key=lambda r: r["flight_id"])
            table = pd.DataFrame(group).set_index("flight_id")

            def common_inputs(channels):
                return (
                    len(
                        {
                            tuple(
                                row.get("channel_provenance", {}).get(c, "unknown")
                                for c in channels
                            )
                            for row in group
                        }
                    )
                    == 1
                )

            features = ["duration_s"]
            if common_inputs(["ground_speed"]) and np.allclose(
                table.ground_speed_coverage_s, table.duration_s
            ):
                features.append("mean_ground_speed_kt")
            if known(cohort[-1]) and common_inputs(["altitude"]):
                features.append("max_altitude_ft")
            # Partial tracks or fuel can make short coverage look like a short flight.
            for metric, coverage, method in (
                ("distance_nm", "distance_coverage_s", "distance_method"),
                ("fuel_used_kg", "fuel_coverage_s", "fuel_method"),
            ):
                inputs = {
                    "position": ("latitude", "longitude"),
                    "ground_speed_integral": ("ground_speed",),
                    "remaining_mass": ("fuel_kg",),
                    "integrated_flow": ("fuel_rate",),
                }.get(table[method].iloc[0])
                if (
                    inputs
                    and common_inputs(inputs)
                    and table[method].nunique(dropna=False) == 1
                    and np.allclose(table[coverage], table.duration_s)
                ):
                    features.append(metric)
            columns = [f for f in features if table[f].count() >= 4 and table[f].nunique() > 1]
            complete = table[columns].dropna()
            if len(columns) < 2 or len(complete) < 4:
                continue
            x = StandardScaler().fit_transform(complete)
            distinct = len(np.unique(x, axis=0))
            if distinct < 2:
                continue
            with threadpool_limits(limits=1):
                pca = PCA(n_components=2)
                coords = pca.fit_transform(x)
                comparisons = evaluate_partitions(x)
                kmeans = comparisons["kmeans"]
                labels = kmeans["assignments"]
                best = kmeans["selected"]["silhouette"] if kmeans["selected"] else None
                distances, neighbors = NearestNeighbors(n_neighbors=1).fit(x).kneighbors()
            ids = complete.index.tolist()
            results.append(
                {
                    "cohort": list(cohort),
                    "features": columns,
                    "silhouette": best,
                    "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                    "algorithms": comparisons,
                    "points": [
                        {
                            "flight_id": identifier,
                            "pc1": float(coords[i, 0]),
                            "pc2": float(coords[i, 1]),
                            "cluster": labels[i],
                            "nearest_flight": ids[neighbors[i, 0]],
                            "distance_z": float(distances[i, 0]),
                        }
                        for i, identifier in enumerate(ids)
                    ],
                }
            )
        return results

    def _analytic_rows(self, rows=None):
        # Resolve externally selected IDs against the catalog before accessing an archive.
        catalog = self.search() if rows is None else self.compare([r["flight_id"] for r in rows])
        for row in catalog:
            if "band_exposure_s" not in row:
                flight = load_flight(self.directory / row["archive"])
                time = flight.frame.time.to_numpy(float)
                dt = np.diff(time)
                row.update(archive_statistics(flight, dt, dt <= _gap_limit(time)))
        return catalog

    def fleet(self, rows=None):
        """Comparable telemetry exposure, calendar trends, flight-level correlations and quality."""
        return collection_statistics(self._analytic_rows(rows))

    def phase_comparison(self, rows, phase):
        """Compare intervals already classified as this phase, retaining archival provenance."""
        from .phase_history import compare_phase

        return compare_phase(self._analytic_rows(rows), phase)

    def fleet_figure(self, rows=None):
        from .fleet_plots import collection_figure

        catalog = self._analytic_rows(rows)
        return collection_figure(collection_statistics(catalog), self.similarity(catalog))

    def baseline(self, flight_id, rows=None, *, points=51):
        """Compare one archive with other context-matched flights in the supplied selection."""
        if not 2 <= points <= 1001:
            raise ValueError("Use 2-1001 progress points")
        selected = self._analytic_rows([{"flight_id": flight_id}])[0]
        cohort = context(selected)
        candidates = self._analytic_rows(rows)
        peers = [
            r
            for r in candidates
            if r["flight_id"] != flight_id
            and context(r) == cohort
            and all(known(v) for v in cohort[:3])
        ]
        progress = np.linspace(0, 1, points)
        target_provenance = selected["channel_provenance"]
        observed = {}
        curves: dict[str, list] = {c: [] for c in BANDS}
        for row in [selected, *peers]:
            flight = load_flight(self.directory / row["archive"])
            frame = flight.frame
            for channel in BANDS:
                if channel not in frame or len(frame) < 2:
                    continue
                if row["channel_provenance"].get(channel) != target_provenance.get(channel):
                    continue
                if channel == "altitude" and not known(cohort[-1]):
                    continue
                curve = _progress_curve(frame, channel, progress)
                if row["flight_id"] == flight_id:
                    observed[channel] = curve
                else:
                    curves[channel].append(curve)
        profiles = {}
        for c, obs in observed.items():
            counts = np.zeros(points, dtype=int)
            quantiles = np.full((3, points), np.nan)
            if curves[c]:
                array = np.asarray(curves[c])
                counts = np.isfinite(array).sum(axis=0)
                covered = counts >= 2
                if covered.any():
                    quantiles[:, covered] = np.nanquantile(
                        array[:, covered], [0.25, 0.5, 0.75], axis=0
                    )

            def available(items):
                return [float(v) if np.isfinite(v) else None for v in items]

            profiles[c] = {
                "observed": available(obs),
                "contributors": counts.tolist(),
                "q1": available(quantiles[0]),
                "median": available(quantiles[1]),
                "q3": available(quantiles[2]),
                "provenance": target_provenance.get(c),
            }
        return {
            "flight_id": flight_id,
            "context": list(cohort),
            "selection_count": len(candidates),
            "peer_ids": [r["flight_id"] for r in peers],
            "progress_pct": (100 * progress).tolist(),
            "metrics": peer_metrics(selected, peers),
            "profiles": profiles,
        }

    def baseline_figure(self, flight_id, rows=None):
        from .fleet_plots import baseline_figure

        return baseline_figure(self.baseline(flight_id, rows))

    def comparison_figure(self, rows=None) -> go.Figure:
        """Compare measured flight traces and time at risk, limiting only the display."""
        rows = self.search() if rows is None else list(rows)
        identifiers = list(dict.fromkeys(row["flight_id"] for row in rows))
        selected = self.compare(identifiers[:OVERLAY_FLIGHTS])
        fig = make_subplots(
            rows=2,
            cols=2,
            specs=[[{"type": "xy"}, {"type": "scene"}], [{}, {}]],
            subplot_titles=(
                "Individual altitude observations",
                "Recorded trajectories",
                "Time in each phase",
                "Event starts per scored hour",
            ),
        )
        alt_indices, elapsed, normalized = [], [], []
        has_track = has_rate = False
        max_samples = 0
        for index, row in enumerate(selected):
            flight = load_flight(self.directory / row["archive"])
            frame = flight.frame
            max_samples = max(max_samples, len(frame))
            label = flight.flight_id
            datum = str(row.get("altitude_reference") or "unknown reference")
            color = qualitative.Dark24[index % len(qualitative.Dark24)]
            common = dict(name=label, legendgroup=label)
            time = frame.time.to_numpy(dtype=float)
            minutes = (time - time[0]) / 60
            progress = 100 * minutes / minutes[-1] if minutes[-1] > 0 else np.zeros_like(minutes)
            choose = np.linspace(0, len(time) - 1, min(len(time), OVERLAY_POINTS), dtype=int)
            gap = np.diff(time) > _gap_limit(time)
            altitude = _values(frame, "altitude")
            lat = _values(frame, "latitude", -90, 90)
            lon = _values(frame, "longitude", -180, 180)
            alt = _display_segments(np.column_stack((minutes, progress, altitude)), choose, gap)
            legend_shown = False
            if np.isfinite(alt[:, 2]).any():
                alt_indices.append(len(fig.data))
                elapsed.append(alt[:, 0].tolist())
                normalized.append(alt[:, 1].tolist())
                fig.add_trace(
                    go.Scatter(
                        **common,
                        x=elapsed[-1],
                        y=alt[:, 2],
                        mode="lines+markers",
                        connectgaps=False,
                        marker=dict(size=3),
                        line=dict(color=color),
                        meta=datum,
                        hovertemplate="%{y:.1f} ft · %{meta}<extra>%{fullData.name}</extra>",
                    ),
                    row=1,
                    col=1,
                )
                legend_shown = True
            track = _display_segments(
                np.column_stack((lon, lat, altitude)), choose, gap | (np.abs(np.diff(lon)) > 180)
            )
            if np.isfinite(track[:, 2]).any():
                fig.add_trace(
                    go.Scatter3d(
                        **common,
                        x=track[:, 0],
                        y=track[:, 1],
                        z=track[:, 2],
                        mode="lines+markers",
                        marker=dict(size=2, color=color),
                        line=dict(color=color),
                        showlegend=not legend_shown,
                        connectgaps=False,
                        meta=datum,
                        hovertemplate="%{y:.4f}°, %{x:.4f}° · %{z:.1f} ft · %{meta}<extra>%{fullData.name}</extra>",
                    ),
                    row=1,
                    col=2,
                )
                legend_shown = has_track = True
            phases = row["phase_durations_s"]
            fig.add_trace(
                go.Bar(
                    **common,
                    x=list(phases),
                    y=[s / 60 for s in phases.values()],
                    marker_color=color,
                    showlegend=not legend_shown,
                ),
                row=2,
                col=1,
            )
            rate = row.get("anomaly_events_per_scored_hour")
            if rate is not None:
                has_rate = True
                fig.add_trace(
                    go.Bar(
                        **common,
                        x=[label],
                        y=[rate],
                        marker_color=color,
                        showlegend=False,
                        customdata=[[row["rate_event_count"], row["scored_duration_s"]]],
                        hovertemplate="%{y:.2f} per hour · %{customdata[0]} event starts in %{customdata[1]:.1f} scored s<extra>%{fullData.name}</extra>",
                    ),
                    row=2,
                    col=2,
                )

        if alt_indices:
            buttons = [
                dict(
                    label=label,
                    method="update",
                    args=[{"x": values}, {"xaxis.title.text": title}, alt_indices],
                )
                for label, values, title in (
                    ("Elapsed time", elapsed, "Elapsed time (min)"),
                    ("Flight progress", normalized, "Elapsed flight time (%)"),
                )
            ]
            fig.update_layout(updatemenus=[dict(buttons=buttons, x=0, xanchor="left", y=1.17)])
        else:
            fig.add_annotation(
                text="No observed altitude",
                x=0.5,
                y=0.5,
                xref="x domain",
                yref="y domain",
                showarrow=False,
            )
        if not has_track:
            fig.add_annotation(
                text="No coincident position and altitude",
                x=0.81,
                y=0.80,
                xref="paper",
                yref="paper",
                showarrow=False,
            )
        if not has_rate:
            fig.add_annotation(
                text="No recorded detector exposure",
                x=0.5,
                y=0.5,
                xref="x3 domain",
                yref="y3 domain",
                showarrow=False,
            )
        title = f"Individual flight comparison · {len(selected)} of {len(identifiers)} selected"
        if len(identifiers) > len(selected):
            title += " (first 12 in selection order)"
        subtitle = (
            f"Up to {OVERLAY_POINTS:,} observations per trace"
            if max_samples > OVERLAY_POINTS
            else "All observations shown"
        )
        fig.update_layout(
            title=dict(text=title, subtitle=dict(text=subtitle)),
            height=840,
            margin=dict(t=155),
            barmode="group",
            legend=dict(groupclick="togglegroup"),
            scene=dict(
                xaxis_title="Longitude (°)", yaxis_title="Latitude (°)", zaxis_title="Altitude (ft)"
            ),
        )
        fig.update_xaxes(title_text="Elapsed time (min)", row=1, col=1)
        fig.update_yaxes(title_text="Altitude (ft)", row=1, col=1)
        fig.update_yaxes(title_text="Minutes", row=2, col=1)
        fig.update_yaxes(title_text="Event starts / scored hour", row=2, col=2)
        return fig

    def figure(self, rows=None) -> go.Figure:
        rows = self.search() if rows is None else list(rows)
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                "Flight duration distribution",
                "Efficiency on observed intervals",
                "Mean altitude by flight progress",
                "Within-cohort similarity",
            ),
        )

        def context(row):
            metadata = tuple(
                str(row.get(k) or "unknown") for k in ("source", "aircraft_type", "route")
            )
            if any(v.strip().lower() == "unknown" for v in metadata):
                return (*metadata, row["flight_id"])
            return metadata

        for cohort, matching in groupby(sorted(rows, key=context), context):
            group = list(matching)
            name = " / ".join(cohort)
            fig.add_trace(
                go.Histogram(
                    x=[r["duration_s"] / 60 for r in group],
                    name=name,
                    opacity=0.65,
                    legendgroup=name,
                ),
                row=1,
                col=1,
            )
            efficient = [r for r in group if r["efficiency_nm_per_kg"] is not None]
            if efficient:
                fig.add_trace(
                    go.Scatter(
                        x=[r["distance_nm"] for r in efficient],
                        y=[r["efficiency_nm_per_kg"] for r in efficient],
                        text=[r["flight_id"] for r in efficient],
                        mode="markers",
                        name=name,
                        legendgroup=name,
                        showlegend=False,
                    ),
                    row=1,
                    col=2,
                )
        for profile in self.profiles(rows):
            fig.add_trace(
                go.Scatter(
                    x=profile["progress_pct"],
                    y=profile["mean"],
                    customdata=profile["contributors"],
                    hovertemplate="%{x:.0f}% · %{y:.0f} ft · %{customdata} flights<extra></extra>",
                    mode="lines",
                    name=" / ".join(profile["cohort"]) + " · " + profile["provenance"],
                    connectgaps=False,
                ),
                row=2,
                col=1,
            )
        similarity = self.similarity(rows)
        scatter_start = len(fig.data)
        scatter_cohorts = []
        for model_index, model in enumerate(similarity):
            for label, clustered in groupby(
                sorted(model["points"], key=lambda p: p["cluster"] or 0), lambda p: p["cluster"]
            ):
                points = list(clustered)
                suffix = f" · group {label + 1}" if label is not None else ""
                fig.add_trace(
                    go.Scatter(
                        x=[p["pc1"] for p in points],
                        y=[p["pc2"] for p in points],
                        text=[p["flight_id"] for p in points],
                        mode="markers",
                        visible=model_index == 0,
                        name=" / ".join(model["cohort"]) + suffix,
                    ),
                    row=2,
                    col=2,
                )
                scatter_cohorts.append(model_index)
        if len(similarity) > 1:
            # Each PCA fit has its own axes. Show only one coordinate space at a time.
            indices = list(range(scatter_start, len(fig.data)))
            buttons = [
                dict(
                    label=" / ".join(model["cohort"]),
                    method="restyle",
                    args=[{"visible": [index == i for index in scatter_cohorts]}, indices],
                )
                for i, model in enumerate(similarity)
            ]
            fig.update_layout(
                updatemenus=[dict(buttons=buttons, direction="up", x=1, y=-0.14, xanchor="right")],
                margin=dict(b=125),
            )
        for row, col, xlabel, ylabel in (
            (1, 1, "Duration (min)", "Flights"),
            (1, 2, "Observed distance (NM)", "NM / kg"),
            (2, 1, "Elapsed flight time (%)", "Altitude (ft)"),
            (2, 2, "PC 1", "PC 2"),
        ):
            fig.update_xaxes(title_text=xlabel, row=row, col=col)
            fig.update_yaxes(title_text=ylabel, row=row, col=col)
        for index, message in enumerate(
            (
                "No flights selected",
                "No overlapping distance and fuel measurements",
                "Need comparable altitude observations from two flights",
                "Need four comparable flights with varying measurements",
            ),
            1,
        ):
            axis = "x" + (str(index) if index > 1 else "")
            if not any(trace.xaxis == axis for trace in fig.data):
                fig.add_annotation(
                    text=message,
                    x=0.5,
                    y=0.5,
                    xref=axis + " domain",
                    yref=axis.replace("x", "y") + " domain",
                    showarrow=False,
                )
        fig.update_layout(
            title=f"Historical flight comparison · {len(rows)} flights",
            height=760,
            barmode="overlay",
        )
        return fig
