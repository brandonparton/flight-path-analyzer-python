"""Offline, sample-aligned display of phase candidates and physical recorder channels."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .annotations import review_recording_identity
from .history import _gap_limit
from .reporting import _asset
from .telemetry import UNITS, Flight

METHODS = {
    "reference_rules": "Reference rules",
    "reference_forest": "Reference forest",
    "motion_rules": "Motion rules",
    "no_throttle_forest": "No-throttle forest",
    "motion_forest": "Motion forest",
}
COLORS = {
    "ground": "#647784",
    "takeoff": "#cc713a",
    "climb": "#258aa3",
    "cruise": "#087a6a",
    "descent": "#5772b1",
    "approach": "#8559a5",
    "landing": "#b95c70",
    "unknown": "#87949b",
    "unsupported": "#3e4d54",
}
GROUPS = (
    ("altitude",),
    ("ground_speed", "airspeed"),
    ("vertical_speed",),
    ("pitch",),
    ("throttle",),
)
SIGNALS = {
    "altitude": ("Altitude", "#196957"),
    "ground_speed": ("Ground speed", "#226b9f"),
    "airspeed": ("Airspeed", "#a3582b"),
    "vertical_speed": ("Vertical speed", "#286e79"),
    "pitch": ("Pitch", "#8759a0"),
    "throttle": ("Throttle", "#8c5f34"),
}


def _labels(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    labels = {}
    for method in METHODS:
        support = (
            rows.reference_inputs_supported
            if method.startswith("reference")
            else rows.motion_inputs_supported
        )
        values = rows[method].where(rows[method].isin(COLORS), "unknown")
        labels[method] = np.where(support, values, "unsupported")
    return labels


def _phase_traces(figure, t, gap, labels):
    # Only endpoints of a constant contiguous run need rendering. Its interior samples
    # remain separately available to the shared hover trace at their exact clocks.
    segments: dict[str, tuple[list[float | None], list[int | None]]] = defaultdict(lambda: ([], []))
    for lane, values in enumerate(labels.values()):
        boundaries = np.flatnonzero((values[1:] != values[:-1]) | gap[1:]) + 1
        for start, stop in zip(np.r_[0, boundaries], np.r_[boundaries, len(t)], strict=True):
            x, y = segments[values[start]]
            x.append(t[start])
            y.append(lane)
            if stop - start > 1:
                x.append(t[stop - 1])
                y.append(lane)
            x.append(None)
            y.append(None)
    for phase, (x, y) in segments.items():
        unsupported = phase == "unsupported"
        figure.add_trace(
            go.Scatter(
                name=phase.capitalize(),
                x=x,
                y=y,
                mode="lines+markers",
                showlegend=False,
                line={
                    "color": COLORS[phase],
                    "width": 3 if unsupported else 9,
                    "dash": "dot" if unsupported else "solid",
                },
                marker={
                    "color": COLORS[phase],
                    "size": 7,
                    "symbol": "x" if unsupported else "circle",
                },
                hoverinfo="skip",
                connectgaps=False,
            )
        )


def _signal_trace(t, values, gap, name, axis):
    # Break lines at absent values and on both sides of an unobserved time span.
    valid = np.isfinite(values)
    connected = valid[1:] & valid[:-1] & ~gap[1:]
    isolated = valid & ~(np.r_[False, connected] | np.r_[connected, False])
    x: list[float | None] = []
    y: list[float | None] = []
    sizes: list[int] = []
    for i, time in enumerate(t):
        if gap[i]:
            x.append(None)
            y.append(None)
            sizes.append(0)
        x.append(time)
        y.append(float(values[i]) if valid[i] else None)
        sizes.append(6 if isolated[i] else 0)
    title, color = SIGNALS[name]
    return go.Scatter(
        x=x,
        y=y,
        yaxis=axis,
        name=title,
        mode="lines+markers" if isolated.any() else "lines",
        connectgaps=False,
        marker={"size": sizes, "color": color},
        line={"color": color, "width": 1.6},
        hoverinfo="skip",
        showlegend=False,
    )


def comparison_figure(frame: pd.DataFrame, rows: pd.DataFrame) -> go.Figure:
    """Every panel uses the same Plotly x axis, including zoom and hover events."""
    t = rows.elapsed_s.to_numpy(float)
    gap = np.r_[False, np.diff(t) > _gap_limit(t)]
    labels = _labels(rows)
    groups = [
        [name for name in group if name in frame and frame[name].notna().any()] for group in GROUPS
    ]
    groups = [g for g in groups if g]
    figure = go.Figure()
    _phase_traces(figure, t, gap, labels)
    stamps = [pd.Timestamp(v).isoformat() if pd.notna(v) else "" for v in rows.timestamp_utc]
    fields = list(labels.values())
    template = "<br>".join(
        f"{name} · %{{customdata[{i}]}}" for i, name in enumerate(METHODS.values())
    )
    if any(stamps):
        template += f"<br>%{{customdata[{len(fields)}]}}"
        fields.append(np.asarray(stamps))
    for channel in (name for group in groups for name in group):
        template += f"<br>{SIGNALS[channel][0]} · %{{customdata[{len(fields)}]}}"
        fields.append(
            np.asarray(
                [
                    f"{v:.4g} {UNITS[channel]}" if pd.notna(v) else "Unavailable"
                    for v in frame[channel]
                ]
            )
        )
    figure.add_trace(
        go.Scatter(
            x=t,
            y=np.zeros(len(t)),
            name="Phase estimates",
            mode="markers",
            marker={"size": 2, "color": "rgba(0,0,0,0)"},
            customdata=np.column_stack(fields),
            hovertemplate=template + "<extra></extra>",
            showlegend=False,
        )
    )
    # A single x axis anchored to the bottom panel keeps all y domains aligned.
    height = 200 + 106 * len(groups)
    low = (height - 200) / height
    figure.update_layout(
        template="plotly_white",
        height=height + 68,
        hovermode="x unified",
        hoversubplots="axis",
        hoverdistance=12,
        hoverlabel={"align": "left"},
        dragmode="zoom",
        showlegend=False,
        margin={"l": 135, "r": 26, "t": 22, "b": 52},
        font={"family": "Inter, Segoe UI, Arial", "size": 12},
        xaxis={
            "title": "Seconds since first observation",
            "anchor": f"y{len(groups) + 1}" if groups else "y",
            "showspikes": True,
            "spikemode": "across",
            "spikesnap": "data",
            "spikecolor": "#537779",
            "range": [-0.5, 0.5] if len(t) == 1 else [float(t[0]), float(t[-1])],
        },
        yaxis={
            "domain": [low, 1],
            "range": [4.6, -0.6],
            "tickmode": "array",
            "tickvals": list(range(5)),
            "ticktext": list(METHODS.values()),
            "fixedrange": True,
            "zeroline": False,
            "showgrid": False,
        },
    )
    for i, group in enumerate(groups):
        top = (height - 200 - 106 * i) / height
        axis_title = "Speed" if len(group) == 2 else SIGNALS[group[0]][0]
        figure.update_layout(
            **{
                f"yaxis{i + 2}": {
                    "domain": [max(0.0, top - 95 / height), top - 12 / height],
                    "anchor": "x",
                    "title": {"text": f"{axis_title}<br>({UNITS[group[0]]})", "font": {"size": 11}},
                    "nticks": 3,
                    "fixedrange": True,
                    "zeroline": False,
                }
            }
        )
        for channel in group:
            figure.add_trace(
                _signal_trace(t, frame[channel].to_numpy(float), gap, channel, f"y{i + 2}")
            )
    for right in np.flatnonzero(gap):
        figure.add_shape(
            type="rect",
            x0=t[right - 1],
            x1=t[right],
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line_width=0,
            fillcolor="#d9e2e4",
            opacity=0.5,
            layer="below",
        )
    return figure


def comparison_html(flight: Flight, rows: pd.DataFrame) -> str:
    figure = comparison_figure(flight.frame, rows)
    graph = figure.to_html(
        full_html=False,
        include_plotlyjs=True,
        div_id="phase-comparison",
        config={
            "displaylogo": False,
            "responsive": True,
            "scrollZoom": False,
            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
        },
    )
    swatches = "".join(
        f'<span><i style="background:{color}"></i>{phase.capitalize()}</span>'
        for phase, color in COLORS.items()
        if phase != "unknown" or any(t.name == "Unknown" for t in figure.data)
    )
    seen = [k for k in SIGNALS if k in flight.frame and flight.frame[k].notna().any()]
    signal_keys = "".join(
        f'<span><i style="background:{SIGNALS[k][1]}"></i>{SIGNALS[k][0]}</span>' for k in seen
    )
    if not signal_keys:
        signal_keys = "No physical phase channels contain observations."
    comparable = rows.motion_forest_disagrees_with_reference_forest
    count = int(comparable.notna().sum())
    comparison = (
        f"Motion and reference forests disagree on {int(comparable.sum()):,} of {count:,} comparable samples."
        if count
        else "No observations have comparable input support for both forests."
    )
    observation_label = "observation" if len(rows) == 1 else "observations"
    digest_labels = {
        "input_file_sha256": "Input file",
        "raw_source_sha256": "Raw recording",
        "model_sha256": "Reference model",
        "benchmark_sha256": "Training benchmark",
    }
    lineage = []
    recording = "Unspecified recording"
    for key, heading in digest_labels.items():
        value = str(rows[key].iloc[0])
        digest = value if re.fullmatch(r"[a-fA-F0-9]{64}", value) else "Unavailable"
        if key == "input_file_sha256" and digest != "Unavailable":
            recording = f"Recording {digest[:16]}"
        lineage.append(f"<dt>{heading}</dt><dd><code>{digest}</code></dd>")
    limit = _gap_limit(rows.elapsed_s.to_numpy(float))
    gap_note = (
        f"Shading marks sample intervals longer than {limit:.4g} s (three times the median interval)."
        if len(rows) > 1
        else "The recording contains one observation."
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Phase comparison</title>
<style>{_asset("report.css")}
.key {{display:flex; flex-wrap:wrap; gap:7px 17px; font-size:13px; margin:8px 0}}
.key span {{display:inline-flex; align-items:center; gap:6px}}
.key i {{width:12px; height:5px; border-radius:2px}}
dl {{display:grid; grid-template-columns:max-content minmax(0,1fr); gap:8px 18px}} dd {{margin:0;overflow-wrap:anywhere}}
</style><header>Flight Path Analyzer / 3.0</header><main>
<div class="top"><div><h1>Flight phase comparison</h1><div class="sub">{recording}</div></div>
<span class="source">{review_recording_identity({"source": flight.source})["source"]}</span></div>
<p>{len(rows):,} {observation_label} · {comparison}</p>
<section class="panel"><h2>Phase assignments and recorded signals</h2><div class="key">{swatches}</div>
<div class="key">{signal_keys}</div>{graph}
<p>Hover to inspect the five estimates and available signals at a sample. Drag to zoom across panels. Double-click to reset.</p>
<p>Bands join adjacent equal estimates. Dots include single observations. Crosses mark unsupported inputs. {gap_note}</p></section>
<section class="panel"><h2>Interpretation and provenance</h2>
<p>The two reference methods match the application. The other three are exploratory. The forests were trained on synthetic flights.
Independent phase labels are needed to assess accuracy. The signal panels show source observations in the canonical units printed on each axis.
An absent channel or a missing reading leaves a blank. The motion candidates can derive vertical rate from altitude and exclude negative speeds.</p>
<details><summary>Recording and model SHA-256 digests</summary><dl>{"".join(lineage)}</dl></details></section>
</main></html>"""
