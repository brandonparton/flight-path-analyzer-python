"""Render the independent transfer experiment as a local, interactive Plotly figure."""

import argparse
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from flight_analyzer.output import write_text


def transfer_figure(result: dict) -> go.Figure:
    if result.get("protocol") != "independent-transfer-v1":
        raise ValueError("Supply results from benchmark_external.py")
    figure = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.12,
        subplot_titles=(
            "Phase recall on one Cessna 172S flight",
            "Fault ranking on Carbon-Z UAV sequences",
        ),
    )
    for key, name, color in [
        ("rules", "Rules", "#3078a1"),
        ("trained", "Synthetic-trained classifier", "#cc6828"),
    ]:
        classes = result["ngafid"]["phase"][key]["per_class"]
        figure.add_bar(
            row=1,
            col=1,
            name=name,
            x=list(classes),
            y=[v["recall"] for v in classes.values()],
            marker_color=color,
            legend="legend",
            hovertemplate="%{x}<br>Recall %{y:.3f}<extra>%{fullData.name}</extra>",
        )
    for (name, metrics), color, dash in zip(
        result["alfa"]["detectors"].items(),
        ["#166f65", "#b25520", "#445986"],
        ["solid", "dash", "dot"],
    ):
        curve = metrics["precision_recall_curve"]
        figure.add_scatter(
            row=1,
            col=2,
            name=name.replace("_", " "),
            legend="legend2",
            x=curve["x"],
            y=curve["y"],
            mode="lines",
            line={"color": color, "dash": dash},
            hovertemplate="Recall %{x:.3f}<br>Precision %{y:.3f}<extra>%{fullData.name}</extra>",
        )
    figure.update_yaxes(range=[-0.02, 1.02], tickformat=".0%", gridcolor="#dce3e8")
    figure.update_yaxes(title_text="Recall", row=1, col=1)
    figure.update_yaxes(title_text="Precision", row=1, col=2)
    figure.update_xaxes(range=[-0.02, 1.02], tickformat=".0%", title_text="Recall", row=1, col=2)
    figure.update_layout(
        title="Independent measured-flight evaluation",
        height=495,
        template="plotly_white",
        margin={"l": 68, "r": 28, "t": 100, "b": 126},
        bargap=0.21,
        font={"family": "Arial, sans-serif", "color": "#1d3341", "size": 13},
        legend={"orientation": "h", "x": 0, "y": -0.33},
        legend2={"orientation": "h", "x": 0.52, "y": -0.33},
    )
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("html", type=Path)
    parser.add_argument("--png", type=Path, help="Optional screenshot using the browser extra")
    parser.add_argument("--channel", help="Installed Playwright browser channel for PNG capture")
    args = parser.parse_args()
    fig = transfer_figure(json.loads(args.benchmark.read_text(encoding="utf-8")))
    write_text(args.html, fig.to_html(include_plotlyjs=True), exclusive=True)
    if args.png:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=args.channel)
            page = browser.new_page(viewport={"width": 1180, "height": 530}, device_scale_factor=1)
            page.goto(args.html.resolve().as_uri())
            page.locator(".main-svg .trace").first.wait_for()
            args.png.parent.mkdir(parents=True, exist_ok=True)
            page.locator(".plotly-graph-div").screenshot(path=args.png)
            browser.close()


if __name__ == "__main__":
    main()
