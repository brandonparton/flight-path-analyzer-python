"""Evaluate forecast point errors and interval calibration on independently recorded telemetry."""

import argparse
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from flight_analyzer.measured_forecasts import study
from flight_analyzer.output import write_text
from flight_analyzer.reporting import figure_html

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def source_figure(source: dict, name: str, target: str) -> go.Figure:
    runs = [r for r in source["runs"] if r["targets"][target]["available"]]
    unit = runs[0]["targets"][target]["unit"]
    figure = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            f"Mean absolute error ({unit})",
            "Interval coverage",
            f"Full interval width ({unit})",
        ),
    )
    labels = [f"{r['horizon_s']} s / {r['cadence_s']} s" for r in runs]
    records = [r["targets"][target]["all"] for r in runs]
    methods = [
        ("selected", "frozen", "Selected · frozen", "#14796e"),
        ("persistence", "frozen", "Persistence · frozen", "#5e6ba5"),
    ]
    if "field_day_recalibrated" in records[0]["selected"]:
        methods.extend(
            [
                ("selected", "field_day_recalibrated", "Selected · recalibrated", "#ca7145"),
                ("persistence", "field_day_recalibrated", "Persistence · recalibrated", "#a1793b"),
            ]
        )
    for method, interval, label, color in methods:
        coverage = [row[method][interval] for row in records]
        for panel, values in enumerate(
            (
                [r[method]["mae"] for r in records],
                [c["coverage"] for c in coverage],
                [c["mean_interval_width"] for c in coverage],
            ),
            1,
        ):
            if panel == 1 and interval != "frozen":
                continue
            figure.add_trace(
                go.Bar(
                    x=labels,
                    y=values,
                    name=label,
                    legendgroup=label,
                    showlegend=panel == 2,
                    marker_color=color,
                    customdata=[
                        r["common_pairs"] if panel == 1 else c["rows"]
                        for r, c in zip(records, coverage, strict=True)
                    ],
                    hovertemplate="%{x}<br>%{y:.3g}<br>%{customdata} scored pairs<extra>%{fullData.name}</extra>",
                ),
                row=1,
                col=panel,
            )
    figure.add_hline(y=0.90, line_dash="dot", row=1, col=2)
    figure.update_yaxes(range=[0, 1.03], tickformat=".0%", row=1, col=2)
    figure.update_xaxes(title_text="Horizon / input cadence")
    figure.update_layout(
        title=f"{name} · {target.replace('_', ' ')}",
        height=420,
        barmode="group",
        legend={"orientation": "h", "y": -0.35},
        margin={"b": 100},
    )
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Trusted synthetic-trained model matching the reference benchmark",
    )
    parser.add_argument(
        "--cache",
        required=True,
        type=Path,
        help="Local download directory for pinned measured source data",
    )
    parser.add_argument("--reference", type=Path, default=EXPERIMENTS / "benchmark.json")
    parser.add_argument("--horizons", type=Path, default=EXPERIMENTS / "horizons.json")
    parser.add_argument("--output", required=True, type=Path, help="New JSON result file")
    parser.add_argument("--html", type=Path, help="New standalone interactive comparison report")
    parser.add_argument("--png", type=Path, help="Capture the ALFA altitude chart from --html")
    parser.add_argument("--channel", help="Installed Playwright browser channel for --png")
    args = parser.parse_args()
    if args.png and not args.html:
        parser.error("--png requires --html")
    outputs = [p.resolve() for p in (args.output, args.html, args.png) if p is not None]
    if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("Choose distinct new output paths")
    result = study(args.model, args.cache, args.reference, args.horizons)
    write_text(args.output, json.dumps(result, indent=2, allow_nan=False) + "\n", exclusive=True)
    if args.html:
        figures = [
            source_figure(result[source], title, target)
            for source, title in (
                ("alfa", "ALFA UAV"),
                ("ngafid", "Cessna 172S"),
                ("cirrus", "Cirrus SR22T"),
            )
            for target, entry in result[source]["runs"][0]["targets"].items()
            if entry["available"]
        ]
        write_text(
            args.html,
            figure_html(
                "Measured forecast intervals",
                figures,
                "Frozen forecasts on recorded observations. UAV recalibration holds out complete field dates. The individual Cessna and Cirrus flights support separate frozen evaluations.",
            ),
            exclusive=True,
        )
        if args.png:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as playwright:
                with playwright.chromium.launch(channel=args.channel) as browser:
                    page = browser.new_page(viewport={"width": 1300, "height": 720})
                    page.goto(args.html.resolve().as_uri())
                    chart = page.locator(".plotly-graph-div").first
                    chart.locator(".main-svg .trace").first.wait_for()
                    args.png.parent.mkdir(parents=True, exist_ok=True)
                    chart.screenshot(path=args.png)


if __name__ == "__main__":
    main()
