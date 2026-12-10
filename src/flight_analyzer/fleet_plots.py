"""Offline collection views for elapsed-time exposure, matched peers and model selection."""

from __future__ import annotations

from itertools import groupby

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .fleet_statistics import METRICS

UNITS = {"altitude": "ft", "ground_speed": "kt", "airspeed": "kt"}
LABELS = {"altitude": "Altitude", "ground_speed": "Ground speed", "airspeed": "Airspeed"}


def _table(headers, rows):
    values = [list(column) for column in zip(*rows)] if rows else [[] for _ in headers]
    return go.Table(
        header={
            "values": headers,
            "fill_color": "#1d4250",
            "font": {"color": "white"},
            "align": "left",
            "height": 28,
        },
        cells={"values": values, "fill_color": "#f2f7f6", "align": "left", "height": 25},
    )


def _formatted(value):
    if value is None:
        return "—"
    if value == 0 or abs(value) >= 100:
        return f"{value:,.0f}"
    return f"{value:,.3g}"


def _band_labels(edges):
    return [f"<{edges[0]}"] + [f"{a}–{b}" for a, b in zip(edges, edges[1:])] + [f"≥{edges[-1]}"]


def collection_figure(statistics, partitions):
    fig = go.Figure()
    views: list[tuple[str, int, int, str, str]] = []

    def register(title, traces, xlabel="", ylabel=""):
        if not traces:
            return
        start = len(fig.data)
        for trace in traces:
            trace.visible = not views
            fig.add_trace(trace)
        views.append((title, start, len(fig.data), xlabel, ylabel))

    cohorts = statistics["cohorts"]
    for channel, unit in UNITS.items():
        traces = []
        for cohort in cohorts:
            for item in cohort["distributions"]:
                if item["channel"] != channel:
                    continue
                name = " / ".join(cohort["context"]) + " · " + item["provenance"]
                traces.append(
                    go.Bar(
                        x=_band_labels(item["edges"]),
                        y=item["mean_percent"],
                        name=name,
                        customdata=[[item["flights"], item["covered_s"]]]
                        * len(item["mean_percent"]),
                        hovertemplate="%{x} · %{y:.1f}%<br>%{customdata[0]} flights · %{customdata[1]:.0f} covered seconds<extra>%{fullData.name}</extra>",
                    )
                )
        register(
            f"{LABELS[channel]} distribution",
            traces,
            f"{LABELS[channel]} band ({unit})",
            "Mean share of covered time (%)",
        )
    for metric, (label, unit) in METRICS.items():
        traces = []
        for c in cohorts:
            rows = sorted(
                (r for r in c["monthly"] if r["metric"] == metric), key=lambda r: r["inputs"]
            )
            for sig, values in groupby(rows, key=lambda r: r["inputs"]):
                v = list(values)
                traces.append(
                    go.Scatter(
                        x=[r["month"] + "-01" for r in v],
                        y=[r["median"] for r in v],
                        mode="markers",
                        name=" / ".join(c["context"]) + " · " + ", ".join(sig),
                        customdata=[r["flights"] for r in v],
                        hovertemplate="%{x|%b %Y} · %{y:.2f} · %{customdata} flights<extra>%{fullData.name}</extra>",
                    )
                )
        register(
            f"Monthly median · {label}", traces, "Recording start month (UTC)", f"{label} ({unit})"
        )
    for c in cohorts:
        rows = c["correlations"]
        if not rows:
            continue
        # Separate pairs by provenance and method; several independent estimates can coexist.
        keys = list(
            dict.fromkeys(
                (r[k], tuple(r["inputs"][i])) for r in rows for i, k in enumerate(("x", "y"))
            )
        )
        keys.sort()
        indexes = {k: i for i, k in enumerate(keys)}
        size = len(keys)
        matrix = np.full((size, size), np.nan)
        count = np.zeros((size, size), dtype=int)
        for r in rows:
            a = indexes[(r["x"], tuple(r["inputs"][0]))]
            b = indexes[(r["y"], tuple(r["inputs"][1]))]
            matrix[a, b] = matrix[b, a] = r["r"]
            count[a, b] = count[b, a] = r["n"]
        # Long provenance signatures (including fitted model hashes) belong in hover
        # detail. Short unique axis labels leave room for the actual correlation matrix.
        names = [METRICS[m][0] for m, _ in keys]
        labels = [
            f"{name} [{i + 1}]" if names.count(name) > 1 else name for i, name in enumerate(names)
        ]
        signatures = [", ".join(signature) for _, signature in keys]
        descriptions = [
            [f"{signatures[column]} / {signatures[row]}" for column in range(size)]
            for row in range(size)
        ]
        register(
            "Flight correlations · " + " / ".join(c["context"]),
            [
                go.Heatmap(
                    z=matrix,
                    x=labels,
                    y=labels,
                    customdata=count,
                    text=descriptions,
                    zmin=-1,
                    zmax=1,
                    colorscale="RdBu",
                    colorbar={"title": "Pearson r"},
                    hoverongaps=False,
                    hovertemplate="%{x} / %{y}<br>%{text}<br>r = %{z:.3f} · %{customdata} flights<extra></extra>",
                )
            ],
        )
    quality = []
    for r in statistics["quality"]:

        def coverage(c):
            v = r["available_coverage_s"].get(c)
            return (
                f"{100 * v / r['duration_s']:.1f}%"
                if v is not None and r["duration_s"] > 0
                else "—"
            )

        quality.append(
            [
                r["flight_id"],
                r["source"],
                r["gap_count"],
                _formatted(r["unobserved_s"]),
                coverage("altitude"),
                coverage("ground_speed"),
                coverage("airspeed"),
                sum(r["missing_by_channel"].values()),
                r["range_violations"],
            ]
        )
    register(
        "Recording quality",
        [
            _table(
                [
                    "Flight",
                    "Source",
                    "Gaps",
                    "Gap time (s)",
                    "Altitude coverage",
                    "Ground speed coverage",
                    "Airspeed coverage",
                    "Missing cells",
                    "Range flags",
                ],
                quality,
            )
        ],
    )
    for dim in ("route", "aircraft_type"):
        comp = [
            [
                " / ".join(map(str, c["matched"].values())),
                category,
                METRICS[c["metric"]][0],
                METRICS[c["metric"]][1],
                ", ".join(c["inputs"]),
                g["n"],
                _formatted(g["median"]),
            ]
            for c in statistics["comparisons"]
            if c["dimension"] == dim
            for category, g in sorted(c["groups"].items())
        ]
        if comp:
            register(
                "Matched " + ("routes" if dim == "route" else "aircraft types"),
                [
                    _table(
                        [
                            "Matched context",
                            dim.replace("_", " ").title(),
                            "Metric",
                            "Unit",
                            "Inputs",
                            "Flights",
                            "Median",
                        ],
                        comp,
                    )
                ],
            )
    scores = []
    for c in partitions:
        for method, model in c["algorithms"].items():
            for trial in model["trials"]:
                parameters = ", ".join(
                    f"{k}={_formatted(v)}" for k, v in trial["parameters"].items()
                )
                scores.append(
                    [
                        " / ".join(c["cohort"]),
                        method,
                        parameters,
                        trial["evaluated_flights"],
                        trial["clusters"],
                        trial["noise_flights"],
                        _formatted(trial["silhouette"]),
                        "yes" if trial == model["selected"] else "",
                    ]
                )
            if not model["selected"]:
                continue
            labels = model["assignments"]
            traces = []
            for label in sorted({v for v in labels if v is not None}):
                members = [p for p, v in zip(c["points"], labels) if v == label]
                traces.append(
                    go.Scatter(
                        x=[p["pc1"] for p in members],
                        y=[p["pc2"] for p in members],
                        text=[p["flight_id"] for p in members],
                        mode="markers",
                        name="Noise" if label == -1 else f"Group {label + 1}",
                        hovertemplate="%{text}<extra>%{fullData.name}</extra>",
                    )
                )
            var = c["pca_explained_variance_ratio"]
            register(
                f"{method} · " + " / ".join(c["cohort"]),
                traces,
                f"PC 1 ({var[0]:.1%} variance)",
                f"PC 2 ({var[1]:.1%} variance)",
            )
    if scores:
        register(
            "Clustering evaluation",
            [
                _table(
                    [
                        "Context",
                        "Model",
                        "Parameters",
                        "Evaluated",
                        "Groups",
                        "Noise",
                        "Silhouette",
                        "Selected",
                    ],
                    scores,
                )
            ],
        )
    buttons = []
    for title, start, stop, xlabel, ylabel in views:
        buttons.append(
            dict(
                label=title,
                method="update",
                args=[
                    {"visible": [start <= i < stop for i in range(len(fig.data))]},
                    {
                        "xaxis.title.text": xlabel,
                        "yaxis.title.text": ylabel,
                        "xaxis.autorange": True,
                        "yaxis.autorange": True,
                        "xaxis.type": "-",
                        "yaxis.type": "-",
                    },
                ],
            )
        )
    fig.update_layout(
        title="Collection analytics",
        height=630,
        template="plotly_white",
        barmode="group",
        xaxis={"title": views[0][3], "automargin": True},
        yaxis={"title": views[0][4], "automargin": True},
        updatemenus=[dict(buttons=buttons, x=0, y=1.14, xanchor="left", yanchor="top")],
        legend=dict(orientation="h", y=-0.17),
        margin=dict(t=125, b=95),
    )
    return fig


def baseline_figure(baseline):
    fig = make_subplots(
        rows=4,
        cols=1,
        vertical_spacing=0.07,
        row_heights=[0.38, 0.22, 0.2, 0.2],
        specs=[[{"type": "table"}], [{}], [{}], [{}]],
        subplot_titles=("Flight-level observations", "Altitude", "Ground speed", "Airspeed"),
    )
    metrics = [
        [
            m["label"],
            m["unit"],
            _formatted(m["observed"]),
            _formatted(m["selected_coverage_s"]),
            _formatted(m["median"]),
            _formatted(m["q1"]) + " – " + _formatted(m["q3"]),
            _formatted(m["difference"]),
            len(m["peer_ids"]),
        ]
        for m in baseline["metrics"]
    ]
    fig.add_trace(
        _table(
            [
                "Metric",
                "Unit",
                "Selected",
                "Covered (s)",
                "Peer median",
                "Peer IQR",
                "Difference",
                "Peer count",
            ],
            metrics,
        ),
        row=1,
        col=1,
    )
    legend_entries = set()
    for row, channel in enumerate(UNITS, start=2):
        profile = baseline["profiles"].get(channel)
        fig.update_yaxes(title_text=UNITS[channel], row=row, col=1)
        if not profile:
            continue
        progress = np.asarray(baseline["progress_pct"])
        supported = np.asarray(profile["contributors"]) >= 2
        indices = np.flatnonzero(supported)
        for segment in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if not len(segment):
                continue
            x = progress[segment]
            low, high = np.asarray(profile["q1"])[segment], np.asarray(profile["q3"])[segment]
            fig.add_trace(
                go.Scatter(
                    x=np.r_[x, x[::-1]],
                    y=np.r_[low, high[::-1]],
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(125,158,162,.27)",
                    line={"color": "#bbcdd0", "width": 1},
                    name="Peer IQR",
                    legendgroup="iqr",
                    showlegend="iqr" not in legend_entries,
                    hoverinfo="skip",
                ),
                row=row,
                col=1,
            )
            legend_entries.add("iqr")
        for key, label, color in (
            ("median", "Peer median", "#28536b"),
            ("observed", "Selected flight", "#a44726"),
        ):
            if not any(v is not None for v in profile[key]):
                continue
            fig.add_trace(
                go.Scatter(
                    x=progress,
                    y=profile[key],
                    name=label,
                    legendgroup=key,
                    showlegend=key not in legend_entries,
                    mode="lines+markers",
                    marker={"size": 3},
                    line={"color": color},
                    connectgaps=False,
                    customdata=profile["contributors"],
                    hovertemplate="%{x:.0f}% · %{y:.2f} "
                    + UNITS[channel]
                    + " · %{customdata} peers<extra>"
                    + label
                    + "</extra>",
                ),
                row=row,
                col=1,
            )
            legend_entries.add(key)
    fig.update_xaxes(title_text="Elapsed flight progress (%)", row=4, col=1)
    fig.update_layout(
        height=1100,
        template="plotly_white",
        legend=dict(orientation="h"),
        title={
            "text": "Historical baseline · "
            + baseline["flight_id"]
            + "<br><sup>"
            + " / ".join(baseline["context"])
            + f" · {len(baseline['peer_ids'])} matched peers</sup>"
        },
        margin=dict(t=95),
    )
    return fig


def phase_comparison_figure(comparison):
    """Plot cohort medians and individual measurement evidence for the selected metric."""
    from html import escape
    from textwrap import wrap

    from .phase_history import PHASE_METRICS

    fig = make_subplots(
        rows=2,
        cols=1,
        specs=[[{}], [{"type": "table"}]],
        row_heights=[0.40, 0.60],
        vertical_spacing=0.13,
        subplot_titles=("Matched cohort medians", "Individual phase measurements"),
    )
    views: list[tuple[str, list[str]]] = []
    for metric, (name, unit) in PHASE_METRICS.items():
        if metric in ("flow_burn_gal", "efficiency_nm_per_gal") and all(
            row["metrics"][metric]["value"] is None for row in comparison["flights"]
        ):
            continue
        label = f"{name} ({unit})"
        groups = [r for r in comparison["cohorts"] if r["metric"] == metric]
        ticks = [f"{r['context'][1]} / {r['context'][2]}" for r in groups]
        evidence = [
            [
                len(r["flight_ids"]),
                r["coverage_s"],
                ", ".join(r["inputs"]),
                r["phase_method_id"],
                " / ".join(r["context"]) + " · " + r["phase_method"],
            ]
            for r in groups
        ]
        fig.add_trace(
            go.Scatter(
                x=[r["median"] for r in groups],
                y=list(range(len(groups))),
                mode="markers",
                marker={"size": 11, "color": "#087b74"},
                showlegend=False,
                visible=not views,
                customdata=evidence,
                hovertemplate="%{customdata[4]}<br>Median %{x:.3f} "
                + unit
                + "<br>%{customdata[0]} flights · %{customdata[1]:.1f} covered seconds<br>%{customdata[2]}<br>%{customdata[3]}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        detail = []
        for row in comparison["flights"]:
            value = row["metrics"][metric]
            wrapped_id = "<br>".join(escape(part) for part in wrap(row["flight_id"], 19))
            detail.append(
                [
                    wrapped_id,
                    "<br>".join(escape(v) for v in row["context"]),
                    escape(row["phase_method"])
                    + "<br>"
                    + escape((row["phase_method_id"] or "unidentified")[:12]),
                    row["status"],
                    _formatted(row["metrics"]["duration_s"]["value"]),
                    _formatted(value["value"]),
                    _formatted(value["coverage_s"]),
                    ", ".join(value["inputs"]),
                ]
            )
        table = _table(
            [
                "Flight",
                "Recording context",
                "Phase method",
                "Phase evidence",
                "Duration (s)",
                label,
                "Covered (s)",
                "Inputs",
            ],
            detail,
        )
        table.visible = not views
        table.columnwidth = [1.55, 1.4, 1.15, 1.1, 0.95, 1.1, 0.95, 1.15]
        fig.add_trace(table, row=2, col=1)
        views.append((label, ticks))

    def axis_update(label, ticks):
        return {
            "xaxis.title.text": label,
            "yaxis.tickvals": list(range(len(ticks))),
            "yaxis.ticktext": ticks,
            "yaxis.autorange": True,
            "xaxis.autorange": True,
            "annotations[0].text": (
                "Matched cohort medians"
                if ticks
                else "No matched cohort with two fully covered flights for this metric"
            ),
        }

    buttons = [
        dict(
            label=label,
            method="update",
            args=[
                {"visible": [j // 2 == i for j in range(len(fig.data))]},
                axis_update(label, ticks),
            ],
        )
        for i, (label, ticks) in enumerate(views)
    ]
    fig.update_xaxes(title_text=views[0][0], row=1, col=1)
    fig.update_yaxes(
        tickmode="array",
        tickvals=list(range(len(views[0][1]))),
        ticktext=views[0][1],
        automargin=True,
        row=1,
        col=1,
    )
    if not views[0][1]:
        fig.layout.annotations[
            0
        ].text = "No matched cohort with two fully covered flights for this metric"
    fig.update_layout(
        title="Phase comparison · " + escape(comparison["phase"]),
        height=820,
        margin=dict(t=135, b=35),
        template="plotly_white",
        updatemenus=[dict(buttons=buttons, x=1, y=1.16, xanchor="right", yanchor="top")],
    )
    return fig
