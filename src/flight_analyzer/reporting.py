"""Standalone offline analysis reports. Raw observations and inferred fields stay separate."""

from __future__ import annotations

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

from .history import summarize_flight
from .models import ModelBundle, analyze, future_rows
from .output import write_text
from .telemetry import CIRCULAR, UNITS, Flight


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


def _forecast_remaining(flight: Flight, result: pd.DataFrame, horizon_s: float) -> None:
    if flight.source != "synthetic" or not {"fuel_kg", "fuel_rate"} <= set(flight.frame):
        return
    origin, target = future_rows(flight.frame.time.to_numpy(), horizon_s)
    mass = flight.frame.fuel_kg.to_numpy()
    flow = flight.frame.fuel_rate.to_numpy()[origin]
    predicted_flow = result.expected_fuel_rate.to_numpy()[target]
    predicted_mass = mass[origin] - (flow + predicted_flow) * horizon_s / 7200
    predicted_mass[(flow < 0) | (predicted_flow < 0) | (predicted_mass < 0)] = np.nan
    expected = np.full(len(result), np.nan)
    expected[target] = predicted_mass
    result["expected_fuel_kg"] = expected
    result["fuel_kg_residual"] = mass - expected


def model_metadata(model: ModelBundle | None, artifact_sha256: str | None = None) -> dict:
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
            threshold=model.thresholds[model.detector],
            sklearn_version=model.sklearn_version,
            training_source=getattr(model, "training_source", "synthetic"),
        )
    if artifact_sha256 is not None:
        info["artifact_sha256"] = artifact_sha256
    return info


def analyze_flight(
    flight: Flight, model: ModelBundle | None = None, *, artifact_sha256: str | None = None
) -> tuple[dict, pd.DataFrame]:
    info = model_metadata(model, artifact_sha256)
    inference, events = analyze(flight.frame, flight.flight_id, model)
    if "timestamp" in flight.frame:
        timestamps = flight.frame.set_index("time").timestamp
        for event in events:
            event["start_utc"] = timestamps.loc[event["start_s"]].isoformat()
            event["end_utc"] = timestamps.loc[event["end_s"]].isoformat()
    if model:
        _forecast_remaining(flight, inference, model.horizon_s)
    scored = bool(inference.anomaly_score.notna().any())
    summary = summarize_flight(
        flight,
        phases=inference.phase,
        events=events if scored else None,
        scored=inference.anomaly_score.notna(),
        analysis_model=info,
    )
    stats = {}
    for field in sorted((UNITS.keys() & set(flight.frame)) - {"time"}):
        values = flight.frame[field].dropna()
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
    report = {
        "application_version": version("flight-path-analyzer"),
        "flight_id": flight.flight_id,
        "source": flight.source,
        "metadata": flight.metadata,
        "quality": flight.quality,
        "summary": summary,
        "telemetry_statistics": stats,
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
        raise ValueError("Report output must end in .html, .csv or .json")
    write_text(output, content)
