"""Compare two recorded Cirrus fuel channels and evaluate historical transport interval fuel models."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from flight_analyzer.features import flight_features, rule_phases
from flight_analyzer.interval_fuel import PUBLIC_FILES, benchmark_public_intervals
from flight_analyzer.measured_fuel import CIRRUS, analyze_volumetric_fuel, read_cirrus_flight
from flight_analyzer.output import write_text
from flight_analyzer.reporting import figure_html
from flight_analyzer.telemetry import save_parquet


def figures(result: dict) -> list[go.Figure]:
    cirrus = result["cirrus"]
    windows = cirrus["analysis"]["windows"]
    balance = go.Figure()
    for key, title in (
        ("paired_flow_burn_gal", "Integrated engine flow"),
        ("paired_tank_decrease_gal", "Signed tank decrease"),
    ):
        balance.add_bar(
            name=title, x=[w["start_s"] / 60 for w in windows], y=[w[key] for w in windows]
        )
    balance.update_layout(
        title="Cirrus SR22T · 5-minute recorder windows",
        xaxis_title="Window start (minutes from first sample)",
        yaxis_title="Fuel volume (recorder gal)",
        barmode="group",
    )
    transport = result["public_intervals"]
    error = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Held-out interval error", "Held-out interval error by aircraft"],
    )
    model_labels = {
        "global_rate": "Fleet rate",
        "aircraft_rate": "Type rate",
        "aircraft_elapsed_rate": "Type + elapsed",
        "gradient_boosting": "Boosting",
    }
    for metric, title in (("mae_kg", "MAE"), ("rmse_kg", "RMSE")):
        error.add_bar(
            name=title,
            x=[model_labels[name] for name in transport["final"]],
            y=[r[metric] for r in transport["final"].values()],
            row=1,
            col=1,
        )
    types = transport["final_by_aircraft_type"]
    error.add_bar(
        name="Selected model · MAE",
        x=list(types),
        y=[r["mae_kg"] for r in types.values()],
        customdata=[[r["intervals"], r["flights"]] for r in types.values()],
        hovertemplate="%{x} · MAE %{y:.1f} kg<br>%{customdata[0]} intervals from %{customdata[1]} flights<extra></extra>",
        row=1,
        col=2,
    )
    error.update_yaxes(title_text="kg per eligible interval")
    error.update_layout(title="ACARS fuel-on-board differences · October holdout", barmode="group")
    return [balance, error]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, required=True, help="Verified raw downloads retained here"
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON study artifact")
    parser.add_argument("--html", type=Path, help="New offline chart report")
    parser.add_argument(
        "--export-cirrus", type=Path, help="New normalized .parquet for the desktop or CLI"
    )
    args = parser.parse_args()
    outputs = [p.resolve() for p in (args.output, args.html, args.export_cirrus) if p is not None]
    inputs = {(args.cache / f.filename).resolve() for f in (CIRRUS, *PUBLIC_FILES.values())}
    if len(set(outputs)) != len(outputs) or any(p.exists() or p in inputs for p in outputs):
        parser.error("Choose distinct new outputs outside the raw input filenames")
    if args.export_cirrus and args.export_cirrus.suffix.lower() != ".parquet":
        parser.error("--export-cirrus requires a .parquet filename")
    flight = read_cirrus_flight(CIRRUS.fetch(args.cache))
    phases = rule_phases(flight_features(flight.frame))
    result = {
        "protocol_version": 1,
        "environment": {
            "python": platform.python_version(),
            **{
                package: version(package)
                for package in ("numpy", "pandas", "pyarrow", "scikit-learn")
            },
        },
        "cirrus": {
            "flight_id": flight.flight_id,
            "metadata": flight.metadata,
            "normalized_rows": len(flight.frame),
            "phase_source": "rule_phases, estimated from telemetry",
            "instrumentation": "Recorded flow and tank indications; transducer provenance, calibration, fuel grade, density and gallon convention undocumented",
            "analysis": analyze_volumetric_fuel(flight, phases),
        },
        "public_intervals": benchmark_public_intervals(args.cache),
    }
    write_text(args.output, json.dumps(result, indent=2, allow_nan=False) + "\n", exclusive=True)
    if args.export_cirrus:
        save_parquet(flight, args.export_cirrus)
    if args.html:
        report = figure_html(
            "Measured fuel studies",
            figures(result),
            "The Cirrus panels compare recorded volume indications. Transport-aircraft errors compare conditional expected interval mass against published ACARS-derived kilogram labels.",
        )
        write_text(args.html, report, exclusive=True)


if __name__ == "__main__":
    main()
