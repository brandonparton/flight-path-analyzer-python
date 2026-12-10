"""Standalone offline analysis reports. Raw observations and inferred fields stay separate."""

from __future__ import annotations

import hashlib
import html
import json
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from .fuel import forecast_remaining as _forecast_remaining
from .history import summarize_flight
from .models import ModelBundle, analyze, threshold_for
from .output import write_text
from .rolling_detector import RollingCalibration, analyze_rolling
from .telemetry import CIRCULAR, UNITS, Flight
from .trajectory import project_track


def parameter_correlations(frame: pd.DataFrame) -> dict:
    """Pairwise complete Pearson coefficients and pair counts for linear measurements."""
    excluded = {"time", "latitude"} | CIRCULAR
    fields = [k for k in UNITS if k in frame and k not in excluded and frame[k].nunique() > 1]
    values = frame[fields]
    available = values.notna().astype(int)
    return {
        "fields": fields,
        "pearson": json.loads(values.corr(min_periods=3).to_json(orient="values")),
        "paired_rows": (available.T @ available).to_numpy().tolist(),
    }


def model_metadata(
    model: ModelBundle | None,
    artifact_sha256: str | None = None,
    *,
    aircraft_type: str | None = None,
) -> dict:
    info: dict[str, Any] = {
        "phase": "random_forest" if model else "rules",
        "detector": model.detector if model else None,
    }
    if model:
        info.update(
            version=model.version,
            horizon_s=model.horizon_s,
            seed=model.random_seed,
            window_s=model.window_s,
            forecast=model.forecast_method,
            threshold=threshold_for(model, model.detector, aircraft_type),
            pooled_threshold=model.thresholds[model.detector],
            calibration_profile=aircraft_type
            if model.detector in getattr(model, "profile_thresholds", {}).get(aircraft_type, {})
            else "pooled",
            sklearn_version=model.sklearn_version,
            training_source=getattr(model, "training_source", "synthetic"),
        )
    if model is None:
        info["phase_rules_version"] = 1
    if artifact_sha256 is not None:
        info["artifact_sha256"] = artifact_sha256
    return info


def telemetry_statistics(frame: pd.DataFrame) -> dict:
    stats = {}
    for field in sorted((UNITS.keys() & set(frame)) - {"time"}):
        values = frame[field].dropna()
        if not values.empty:
            stats[field] = dict(
                unit=UNITS[field],
                count=len(values),
                minimum=float(values.min()),
                maximum=float(values.max()),
                mean=float(values.mean()),
            )
            if field in CIRCULAR:
                del stats[field]["mean"]
                radians = np.deg2rad(values)
                sine, cosine = np.sin(radians).mean(), np.cos(radians).mean()
                if np.hypot(sine, cosine) > 1e-10:
                    angle = float(np.rad2deg(np.arctan2(sine, cosine)))
                    stats[field]["circular_mean"] = (
                        angle % 360 if field in {"heading", "wind_direction"} else angle
                    )
    return stats


def infer_recording(
    flight: Flight,
    model: ModelBundle | None,
    artifact_sha256: str | None,
    rolling: RollingCalibration | None,
):
    info = model_metadata(
        model, artifact_sha256, aircraft_type=flight.metadata.get("aircraft_type")
    )
    inference, events = analyze(
        flight.frame, flight.flight_id, model, aircraft_type=flight.metadata.get("aircraft_type")
    )
    if rolling is not None:
        if rolling.phase_model_sha256 != artifact_sha256 or (
            model is not None and artifact_sha256 is None
        ):
            raise ValueError("Rolling calibration requires matching phase model identity")
        scored, events = analyze_rolling(flight.frame, flight.flight_id, inference.phase, rolling)
        inference = inference.drop(columns=inference.columns.intersection(scored.columns)).join(
            scored
        )
        spec = rolling.as_dict()
        signature = hashlib.sha256(
            json.dumps(spec, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        for field in ("calibration_profile", "pooled_threshold"):
            info.pop(field, None)
        info.update(
            detector="rolling_iqr",
            threshold=rolling.threshold,
            rolling_calibration=spec,
            detector_signature=signature,
            threshold_source=getattr(rolling, "source", "unknown"),
        )
    return info, inference, events


def analyze_flight(
    flight: Flight,
    model: ModelBundle | None = None,
    *,
    artifact_sha256: str | None = None,
    rolling: RollingCalibration | None = None,
) -> tuple[dict, pd.DataFrame]:
    info, inference, events = infer_recording(flight, model, artifact_sha256, rolling)
    if "timestamp" in flight.frame:
        timestamps = flight.frame.set_index("time").timestamp
        for event in events:
            event["start_utc"] = timestamps.loc[event["start_s"]].isoformat()
            event["end_utc"] = timestamps.loc[event["end_s"]].isoformat()
    if model:
        _forecast_remaining(flight, inference, model.horizon_s)
        inference = inference.join(project_track(flight.frame, model.horizon_s))
        info["horizontal_forecast"] = (
            "Spherical constant ground track and speed from the last two fixes"
        )
    scored = bool(inference.anomaly_score.notna().any())
    summary = summarize_flight(
        flight,
        phases=inference.phase,
        events=events if scored else None,
        scored=inference.anomaly_score.notna(),
        analysis_model=info,
    )
    report = {
        "application_version": version("flight-path-analyzer"),
        "flight_id": flight.flight_id,
        "source": flight.source,
        "metadata": flight.metadata,
        "quality": flight.quality,
        "summary": summary,
        "telemetry_statistics": telemetry_statistics(flight.frame),
        "phase_statistics": {
            str(phase): telemetry_statistics(flight.frame.loc[indices])
            for phase, indices in inference.groupby("phase").groups.items()
        },
        "correlations": parameter_correlations(flight.frame),
        "model": info,
        "events": events,
        "source_annotations": flight.events,
        "scored_rows": int(inference.anomaly_score.count()),
        "limitations": [
            "Retrospective research use. Phase estimates and anomaly scores require source-specific validation.",
            "A score measures deviation from the training distribution. It has no probability or diagnostic interpretation.",
            "Training provenance and evaluation coverage determine where a model can be interpreted.",
        ],
    }
    if {"fuel_flow_gph", "fuel_left_gal", "fuel_right_gal"}.intersection(flight.frame):
        from .measured_fuel import analyze_volumetric_fuel

        report["volumetric_fuel"] = analyze_volumetric_fuel(
            flight, inference.phase, max_gap_s=summary["quality"]["gap_limit_s"] or 3.0
        )
    if model and info["training_source"] != flight.source:
        report["transfer_note"] = (
            f"This flight is marked {flight.source}. The model was trained on {info['training_source']} data. "
            "Phase accuracy, alert thresholds and forecast intervals can change across aircraft and instruments."
        )
        report["limitations"].append(report["transfer_note"])
    if rolling is not None and info["threshold_source"] != flight.source:
        note = f"Rolling threshold calibration used {info['threshold_source']} data. Phase continuity and cadence determine score availability."
        report["limits_for_rolling"] = note
        report["limitations"].append(note)
    return report, inference


def _asset(name: str) -> str:
    return files("flight_analyzer").joinpath("assets", name).read_text(encoding="utf-8")


def _script_json(value: object) -> str:
    return (
        json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def report_html(flight: Flight, report: dict, inference: pd.DataFrame) -> str:
    fields = [key for key in UNITS if key in flight.frame and flight.frame[key].notna().any()]
    data = json.loads(flight.frame[fields].to_json(orient="columns", double_precision=12))
    model = json.loads(
        inference.reset_index(drop=True).to_json(orient="columns", double_precision=12)
    )
    payload = {
        "report": report,
        "units": UNITS,
        "data": {k: list(v.values()) for k, v in data.items()},
        "analysis": {k: list(v.values()) for k, v in model.items()},
    }
    return (
        _asset("flight.html")
        .replace("<!--STYLE-->", _asset("report.css"))
        .replace("<!--PLOTLY-->", get_plotlyjs())
        .replace("<!--SCRIPT-->", _asset("report.js"))
        .replace("<!--PAYLOAD-->", _script_json(payload))
    )


def figure_html(title: str, figures: list[go.Figure], detail: str) -> str:
    parts = []
    for number, fig in enumerate(figures):
        fig.update_layout(
            template="plotly_white",
            font_family="Arial",
            autosize=True,
            paper_bgcolor="white",
            colorway=["#087b74", "#da7549", "#455eae"],
        )
        parts.append(
            fig.to_html(
                full_html=False,
                include_plotlyjs=number == 0,
                config={"displaylogo": False, "responsive": True},
            )
        )
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
        f"<style>{_asset('report.css')}</style><header>Flight Path Analyzer / 3.0</header>"
        f"<main><h1>{html.escape(title)}</h1><p>{html.escape(detail)}</p>"
        + "".join(f'<section class="panel">{part}</section>' for part in parts)
        + "</main></html>"
    )


def export_report(flight: Flight, report: dict, inference: pd.DataFrame, output: Path) -> None:
    suffix = output.suffix.lower()
    if suffix == ".pdf":
        from .pdf_export import export_pdf

        export_pdf(report_html(flight, report, inference), output)
        return
    if suffix == ".html":
        content = report_html(flight, report, inference)
    elif suffix == ".json":
        content = json.dumps(
            {
                **report,
                "inference": json.loads(
                    pd.concat([flight.frame.time, inference], axis=1).to_json(orient="records")
                ),
            },
            indent=2,
            allow_nan=False,
        )
    elif suffix == ".csv":
        prefix = "analysis_"
        while any(prefix + field in flight.frame for field in inference):
            prefix += "analysis_"
        content = pd.concat([flight.frame, inference.add_prefix(prefix)], axis=1).to_csv(
            index=False, lineterminator="\n"
        )
    else:
        raise ValueError("Report output must end in .html, .csv, .json or .pdf")
    write_text(output, content)
