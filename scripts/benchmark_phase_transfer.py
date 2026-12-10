"""Compare phase models with missing recorder channels on independent synthetic and measured flights."""

import argparse
import json
from pathlib import Path

import plotly.graph_objects as go

from flight_analyzer.output import write_text
from flight_analyzer.phase_transfer_study import study
from flight_analyzer.reporting import figure_html

ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "reference_rules": "#66788a",
    "reference_forest": "#35568b",
    "motion_rules": "#a66e2c",
    "no_throttle_forest": "#8e589f",
    "motion_forest": "#00786e",
}


def phase_charts(result: dict):
    charts = []
    for split, scores in result["synthetic"].items():
        fig = go.Figure()
        for name in next(iter(scores.values())):
            fig.add_bar(
                name=name.replace("_", " "),
                marker_color=COLORS[name],
                x=list(scores),
                y=[s[name]["macro_f1"] for s in scores.values()],
            )
        fig.update_layout(
            title=f"Synthetic {split} · macro F1 across seven classes",
            yaxis_range=[0, 1],
            xaxis_title="Available input channels",
        )
        charts.append(fig)
    measured = go.Figure()
    for name, record in result["measured"]["candidates"].items():
        measured.add_bar(
            name=name.replace("_", " "),
            marker_color=COLORS[name],
            x=record["matrix_truth"],
            y=[s["recall"] for s in record["per_class"].values()],
            customdata=[int(s["support"]) for s in record["per_class"].values()],
            hovertemplate="%{x} recall %{y:.1%}<br>%{customdata} labeled observations<extra>%{fullData.name}</extra>",
        )
    measured.update_layout(
        title="Recorded Cessna · recall on five comparable phases",
        yaxis_range=[0, 1],
        yaxis_tickformat=".0%",
    )
    charts.append(measured)
    return figure_html(
        "Phase classification across recorder channels",
        charts,
        "Synthetic validation and fresh test flights use seven classes. The retrospective Cessna comparison uses five mapped researcher labels.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, type=Path, help="Trusted synthetic reference model"
    )
    parser.add_argument("--reference", type=Path, default=ROOT / "experiments" / "benchmark.json")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--html", type=Path, help="Optional offline charts")
    args = parser.parse_args()
    outputs = [p.resolve() for p in (args.output, args.html) if p is not None]
    if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("Choose distinct new output paths")
    result = study(args.model, args.reference, args.cache)
    write_text(args.output, json.dumps(result, indent=2, allow_nan=False) + "\n", exclusive=True)
    if args.html:
        write_text(args.html, phase_charts(result), exclusive=True)


if __name__ == "__main__":
    main()
