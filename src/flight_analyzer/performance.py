"""Interactive figures built from the recorded held-out experiment."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .telemetry import UNITS

PALETTE = ("#087b74", "#bc5b30", "#475da7", "#89528c", "#6a783d", "#8e6223", "#237499")
NAMES = {
    "rules": "Phase rules",
    "random_forest": "Random forest · raw",
    "random_forest_confirmed_5s": "Random forest · 5 s confirmation",
    "random_forest_deployed": "Random forest · selected configuration",
    "gradient_boosting": "Gradient boosting",
    "decision_tree": "Decision tree",
    "logistic": "Logistic regression",
    "isolation_forest": "Isolation Forest",
    "ridge": "Ridge",
    "training_mean": "Training mean",
    "phase_mad": "Phase MAD",
    "phase_z": "Phase z-score",
    "global_z": "Global z-score",
    "lof": "Local Outlier Factor",
    "pca": "PCA reconstruction",
    "one_class_svm": "One-Class SVM",
}


def _label(name: str) -> str:
    return NAMES.get(name, name.replace("_", " ").capitalize())


def _metrics_table(title: str, models: dict[str, dict], metrics: dict[str, str]) -> go.Figure:
    cells: list[list[Any]] = [[_label(name) for name in models]]
    for metric in metrics:
        cells.append(
            [
                "—" if values.get(metric) is None else f"{values[metric]:.3f}"
                for values in models.values()
            ]
        )
    fig = go.Figure(
        go.Table(
            header={
                "values": ["Model", *metrics.values()],
                "fill_color": "#deeceb",
                "align": "left",
                "height": 34,
            },
            cells={"values": cells, "align": "left", "height": 31},
        )
    )
    # Reserve the title and bottom margins as well as every table row.
    fig.update_layout(title=title, height=198 + len(models) * 31)
    return fig


def _confusion(phase: dict) -> go.Figure:
    figure = go.Figure()
    initial = list(phase).index("random_forest") if "random_forest" in phase else 0
    if "random_forest_deployed" in phase:
        initial = list(phase).index("random_forest_deployed")
    buttons = []
    for i, (model, metrics) in enumerate(phase.items()):
        labels = metrics["labels"]
        figure.add_trace(
            go.Heatmap(
                x=labels,
                y=labels,
                z=metrics["confusion_matrix"],
                colorscale="Teal",
                name=_label(model),
                visible=i == initial,
                colorbar={"title": "Samples"},
                texttemplate="%{z:d}",
                hovertemplate="Recorded %{y}<br>Predicted %{x}<br>%{z} samples<extra></extra>",
            )
        )
        buttons.append(
            {
                "label": _label(model),
                "method": "update",
                "args": [{"visible": [i == j for j in range(len(phase))]}],
            }
        )
    figure.update_layout(
        title="Phase confusion matrix",
        xaxis_title="Predicted phase",
        yaxis_title="Recorded phase",
        height=480,
        margin={"t": 98},
        updatemenus=[
            {
                "buttons": buttons,
                "active": initial,
                "x": 1,
                "xanchor": "right",
                "y": 1.18,
                "yanchor": "top",
            }
        ],
    )
    figure.update_yaxes(autorange="reversed")
    return figure


def _detector_curves(anomaly: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Precision and recall", "ROC"])
    for i, (name, metrics) in enumerate(anomaly.items()):
        for col, field in enumerate(("precision_recall_curve", "roc_curve"), start=1):
            curve = metrics[field]
            fig.add_trace(
                go.Scatter(
                    x=curve["x"],
                    y=curve["y"],
                    mode="lines",
                    name=_label(name),
                    legendgroup=name,
                    showlegend=col == 1,
                    line={"color": PALETTE[i % len(PALETTE)]},
                ),
                row=1,
                col=col,
            )
    for col, (x, y) in enumerate(
        (("Recall", "Precision"), ("False positive rate", "True positive rate")), start=1
    ):
        fig.update_xaxes(title=x, range=[0, 1], row=1, col=col)
        fig.update_yaxes(title=y, range=[0, 1.02], row=1, col=col)
    fig.update_layout(
        title="Anomaly discrimination across thresholds",
        height=440,
        legend={"orientation": "h", "y": -0.22},
    )
    return fig


def benchmark_figures(benchmark: dict) -> list[go.Figure]:
    """Build comparisons, residual distributions and importance from an experiment JSON."""
    if (
        not isinstance(benchmark, dict)
        or not benchmark.get("classification")
        or not benchmark.get("anomaly")
    ):
        raise ValueError("Model performance requires classification and anomaly benchmark results")
    phase = benchmark["classification"]
    anomaly = benchmark["anomaly"]
    try:
        figures = [
            _metrics_table(
                "Flight phase classification",
                phase,
                {
                    "accuracy": "Accuracy",
                    "macro_precision": "Macro precision",
                    "macro_recall": "Macro recall",
                    "macro_f1": "Macro F1",
                    "transition_precision_15s": "Transition precision (±15 s)",
                    "transition_recall_15s": "Transition recall (±15 s)",
                },
            ),
            _confusion(phase),
            _metrics_table(
                "Anomaly detection on held-out flights",
                anomaly,
                {
                    "precision": "Precision",
                    "recall": "Recall",
                    "average_precision": "Average precision",
                    "f1": "F1",
                    "event_detection_rate": "Event recall",
                    "false_alarms_per_flight_hour": "False alarms / h",
                },
            ),
            _detector_curves(anomaly),
        ]
        for target, results in benchmark.get("forecast", {}).items():
            methods = {key: value for key, value in results.items() if isinstance(value, dict)}
            if not methods:
                continue
            label = _label(target)
            unit = UNITS[target]
            figures.append(
                _metrics_table(
                    f"{label} forecast errors",
                    methods,
                    {
                        "mae": f"MAE ({unit})",
                        "rmse": f"RMSE ({unit})",
                        "r2": "R²",
                        "interval_coverage": "Interval coverage",
                    },
                )
            )
            selected = benchmark["forecast_method"][target]
            hist = methods[selected].get("residual_histogram")
            if hist:
                edges = np.asarray(hist["edges"])
                fig = go.Figure(
                    go.Bar(
                        x=(edges[1:] + edges[:-1]) / 2,
                        y=hist["counts"],
                        width=np.diff(edges),
                        marker_color=PALETTE[0],
                    )
                )
                fig.update_layout(
                    title=f"{label} residuals · {_label(selected)}",
                    xaxis_title=f"Observed minus forecast ({unit})",
                    yaxis_title="Samples",
                )
                figures.append(fig)
        trials = benchmark.get("phase_validation_trials", [])
        if trials:
            figures.append(
                _metrics_table(
                    "Phase model selection on validation flights",
                    {
                        f"Leaf {t['min_samples_leaf']} · {t['confirmation_s']} s confirmation": t
                        for t in trials
                    },
                    {
                        "macro_f1": "Macro F1",
                        "transition_f1_15s": "Transition F1",
                        "objective": "Selection score",
                    },
                )
            )
        if "pooled_threshold_comparison" in benchmark:
            figures.append(
                _metrics_table(
                    "Aircraft-type calibration on the same test flights",
                    {
                        "Aircraft-type cutoffs": anomaly[benchmark["selected_detector"]],
                        "Pooled cutoff": benchmark["pooled_threshold_comparison"],
                    },
                    {
                        "event_detection_rate": "Event recall",
                        "false_alarms_per_flight_hour": "False alarms / h",
                        "precision": "Point precision",
                        "recall": "Point recall",
                    },
                )
            )
        importance = benchmark.get("phase_importance", {})
        if importance:
            order = sorted(importance, key=importance.get)
            fig = go.Figure(
                go.Bar(
                    x=[importance[key] for key in order],
                    y=[_label(key) for key in order],
                    orientation="h",
                    marker_color=PALETTE[0],
                )
            )
            fig.update_layout(
                title="Random forest phase classifier", xaxis_title="Impurity-based importance"
            )
            figures.append(fig)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Incomplete model benchmark: {exc}") from exc
    for figure in figures:
        figure.update_layout(
            template="plotly_white",
            font_family="Arial",
            font_color="#16313a",
            margin={"l": 76, "r": 28, "b": 58},
        )
    return figures
