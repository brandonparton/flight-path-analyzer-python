"""Measure the false-alert and detection-delay costs of fixed elapsed-time confirmation policies."""

import argparse
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from flight_analyzer.alfa_confirmation import study
from flight_analyzer.output import write_text
from flight_analyzer.reporting import figure_html


def confirmation_chart(result: dict) -> str:
    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "False alert starts on complete controls",
            "Fault sequences with a new post-onset alert",
        ),
    )
    for name, detector in result["detectors"].items():
        points = detector["policies"]
        x = [row["confirmation_s"] for row in points]
        for panel, key in [(1, "control_alert_starts"), (2, "fault_clips_detected")]:
            figure.add_trace(
                go.Scatter(
                    name=name.replace("_", " "),
                    x=x,
                    y=[row["all"][key] for row in points],
                    mode="markers+lines",
                    legendgroup=name,
                    showlegend=panel == 1,
                    line_color={
                        "phase_z": "#16756e",
                        "isolation_forest": "#58639e",
                        "phase_mad": "#af693b",
                    }.get(name),
                    hovertemplate="%{x} s confirmation · %{y} counted<extra>%{fullData.name}</extra>",
                ),
                row=1,
                col=panel,
            )
    figure.update_yaxes(rangemode="tozero", title_text="Count")
    figure.update_xaxes(title_text="Required elapsed seconds", tickvals=result["confirmation_s"])
    figure.update_layout(
        title="Confirmation and measured event counts",
        height=440,
        margin={"b": 100},
        legend={"orientation": "h", "y": -0.32},
    )
    baseline = result["detectors"][result["primary_detector"]]["policies"][0]["all"]
    return figure_html(
        "Retrospective ALFA confirmation study",
        [figure],
        f"Each marker reports a fixed policy. {baseline['control_clips']} complete control clips supplied "
        f"{baseline['control_exposure_hours']:.3f} hours of exposure. {baseline['fault_clips']} sequences contained labeled faults.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Trusted synthetic reference model"
    )
    parser.add_argument(
        "--cache", type=Path, required=True, help="Local checksum-verified ALFA cache"
    )
    parser.add_argument(
        "--prior",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "experiments" / "external-calibration.json",
        help="Registered calibration for this model",
    )
    parser.add_argument("--output", type=Path, required=True, help="New aggregate JSON path")
    parser.add_argument(
        "--html", type=Path, help="New offline chart of control alerts and detected faults"
    )
    args = parser.parse_args()
    outputs = [p.resolve() for p in (args.output, args.html) if p is not None]
    if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("Use distinct new output paths")
    result = study(args.model, args.cache, args.prior)
    write_text(args.output, json.dumps(result, indent=2, allow_nan=False) + "\n", exclusive=True)
    if args.html:
        write_text(args.html, confirmation_chart(result), exclusive=True)
    print(f"Scored {len(result['field_days'])} held-out field dates in {args.output}")


if __name__ == "__main__":
    main()
