"""Compare fixed forecast horizons on the verified, previously examined reference split."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sklearn
from plotly.subplots import make_subplots

from flight_analyzer.evaluation import _forecast_metrics, prepare_splits
from flight_analyzer.features import TARGETS
from flight_analyzer.models import (
    FORECAST_METHODS,
    ForecastModel,
    Sample,
    fit_forecast_model,
    forecast_arrays,
    future_rows,
    observed_target,
)

HORIZONS = (5, 15, 30, 60)
METHODS = FORECAST_METHODS
REFERENCE = Path(__file__).resolve().parents[1] / "experiments" / "benchmark.json"


def valid_training_pairs(samples: list[Sample], target: str, horizon_s: int) -> int:
    count = 0
    for sample in samples:
        ix, iy = future_rows(sample.frame.time.to_numpy(), horizon_s)
        finite = observed_target(sample.x, target).notna().to_numpy()
        count += int((finite[ix] & finite[iy]).sum())
    return count


def paired_predictions(
    model: ForecastModel,
    samples: list[Sample],
    target: str,
    normal_only: bool,
):
    actual: list[float] = []
    predictions: dict[str, list[float]] = {name: [] for name in METHODS}
    for sample in samples:
        y = observed_target(sample.x, target).to_numpy()
        forecasts = forecast_arrays(model, sample.x, sample.frame.time.to_numpy(), target)
        common = (
            np.isfinite(y) & np.isfinite(forecasts["persistence"]) & np.isfinite(forecasts["ridge"])
        )
        if normal_only:
            common &= ~sample.labels
        actual.extend(y[common])
        for method, series in forecasts.items():
            predictions[method].extend(series[common])
    if not actual:
        raise ValueError(f"No valid {target} pairs at {model.horizon_s} seconds")
    return np.asarray(actual), {k: np.asarray(v) for k, v in predictions.items()}


def study(reference: Path = REFERENCE) -> dict:
    benchmark = json.loads(reference.read_text(encoding="utf-8"))
    splits, manifest = prepare_splits(benchmark["config"])
    if manifest != benchmark["manifest"]:
        raise ValueError(
            "Generated content or flight membership differs from the reference experiment"
        )
    result = {
        "dataset": "synthetic",
        "study": "Forecast horizon sensitivity on the previously examined reference test flights",
        "reference_manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "splits": benchmark["splits"],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
        "window_s": benchmark["config"]["window_s"],
        "interval_nominal_coverage": 0.9,
        "horizons": [],
    }
    for horizon in HORIZONS:
        model = fit_forecast_model(splits["train"], horizon, seed=benchmark["config"]["seed"])
        targets = {}
        for target in TARGETS:
            validation, validation_forecasts = paired_predictions(
                model, splits["validation"], target, True
            )
            observed, forecasts = paired_predictions(model, splits["test"], target, False)
            methods = {}
            for method in METHODS:
                validation_errors = np.abs(validation - validation_forecasts[method])
                width = float(np.quantile(validation_errors, 0.9))
                metrics = _forecast_metrics(observed, forecasts[method], width)
                methods[method] = {
                    "validation_mae": float(np.mean(validation_errors)),
                    "interval_half_width": width,
                    **{k: metrics[k] for k in ("mae", "rmse", "r2", "interval_coverage")},
                }
            targets[target] = {
                "train_pairs": valid_training_pairs(splits["train"], target, horizon),
                "normal_validation_pairs": len(validation),
                "test_pairs": len(observed),
                "methods": methods,
            }
        result["horizons"].append({"seconds": horizon, "targets": targets})
    return result


def horizon_figure(result: dict) -> go.Figure:
    targets = list(result["horizons"][0]["targets"])
    units = {
        "altitude": "ft",
        "fuel_rate": "kg/h",
        "pitch": "deg",
        "vertical_speed": "ft/min",
        "airspeed": "kt",
        "ground_speed": "kt",
    }
    titles = [
        title
        for t in targets
        for title in (f"{t.replace('_', ' ').title()} MAE ({units[t]})", "Interval coverage")
    ]
    fig = make_subplots(rows=len(targets), cols=2, subplot_titles=titles, vertical_spacing=0.055)
    horizons = [record["seconds"] for record in result["horizons"]]
    colors = {
        "ridge": "#475da7",
        "persistence": "#087b74",
        "training_mean": "#bc5b30",
        "decision_tree": "#89528c",
        "gradient_boosting": "#6a783d",
    }
    for row, target in enumerate(targets, start=1):
        for method in result["horizons"][0]["targets"][target]["methods"]:
            values = [record["targets"][target]["methods"][method] for record in result["horizons"]]
            for column, metric in enumerate(("mae", "interval_coverage"), start=1):
                fig.add_trace(
                    go.Scatter(
                        x=horizons,
                        y=[v[metric] for v in values],
                        mode="lines+markers",
                        name=method.replace("_", " ").capitalize(),
                        legendgroup=method,
                        showlegend=column == 1 and row == 1,
                        line=dict(color=colors[method]),
                    ),
                    row=row,
                    col=column,
                )
        fig.update_yaxes(type="log", row=row, col=1)
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%", row=row, col=2)
        fig.add_hline(y=result["interval_nominal_coverage"], line_dash="dot", row=row, col=2)
    fig.update_xaxes(title_text="Forecast horizon (s)", tickvals=horizons)
    fig.update_layout(
        title="Forecast horizon sensitivity · held-out synthetic flights",
        template="plotly_white",
        height=310 * len(targets) + 80,
        legend=dict(orientation="h", y=-0.055),
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, help="Save the JSON results (default: stdout)")
    parser.add_argument(
        "--html", type=Path, help="Write self-contained interactive comparison charts"
    )
    args = parser.parse_args()
    requested = [p.resolve() for p in (args.reference, args.output, args.html) if p is not None]
    if len(set(requested)) != len(requested):
        parser.error("Reference, JSON output and HTML output must be separate files")
    result = study(args.reference)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.html:
        args.html.parent.mkdir(exist_ok=True, parents=True)
        horizon_figure(result).write_html(args.html, auto_open=False, include_plotlyjs=True)


if __name__ == "__main__":
    main()
