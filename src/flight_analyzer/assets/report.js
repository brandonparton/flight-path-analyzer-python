"use strict";
const {
  data: d,
  analysis: a,
  report: r,
  units,
} = JSON.parse(document.getElementById("payload").textContent);
const byId = (id) => document.getElementById(id);
const pretty = (name) =>
  name.replaceAll("_", " ").replace(/^./, (ch) => ch.toUpperCase());
const num = (v, digits = 1) =>
  typeof v === "number" && Number.isFinite(v)
    ? v.toLocaleString("en-US", { maximumFractionDigits: digits })
    : "Unavailable";
const phaseColors = {
  ground: "#647784",
  takeoff: "#cc713a",
  climb: "#258aa3",
  cruise: "#087a6a",
  descent: "#5772b1",
  approach: "#8559a5",
  landing: "#b95c70",
  unknown: "#87949b",
  unobserved: "#c3cbd1",
};
const colors = (p) => phaseColors[p] || "#647784";
const chartConfig = { responsive: true, displaylogo: false };
const base = {
  font: { family: "Segoe UI, Arial", color: "#314c57" },
  paper_bgcolor: "white",
  plot_bgcolor: "#f8fafa",
  margin: { t: 20, b: 45, l: 65, r: 25 },
  hovermode: "x unified",
  legend: { orientation: "h" },
};
const time = d.time,
  n = time.length,
  phases = [...new Set(a.phase)],
  summaries = r.summary;
const opt = (el, value, label) => el.add(new Option(label, value));
const text = (parent, tag, value) => {
  const el = document.createElement(tag);
  el.textContent = value;
  parent.append(el);
  return el;
};
function table(parent, columns, rows) {
  const el = document.createElement("table"),
    head = el.createTHead().insertRow(),
    body = el.createTBody();
  columns.forEach((v) => text(head, "th", v));
  rows.forEach((row) => {
    const tr = body.insertRow();
    row.forEach((v) => {
      const td = tr.insertCell();
      if (v instanceof Node) td.append(v);
      else td.textContent = String(v);
    });
  });
  parent.append(el);
}
function message(id, msg) {
  byId(id).textContent = msg;
}
message(
  "identity",
  [r.flight_id, summaries.aircraft_type, summaries.route]
    .filter(Boolean)
    .join("  /  "),
);
message("source", r.source + " data");
const metrics = [
  ["Duration", num(summaries.duration_s / 60) + " min"],
  [
    "Observed distance",
    summaries.distance_nm == null
      ? "Unavailable"
      : num(summaries.distance_nm) + " NM",
  ],
  [
    "Peak altitude",
    summaries.max_altitude_ft == null
      ? "Unavailable"
      : num(summaries.max_altitude_ft, 0) + " ft",
  ],
  [
    "Fuel used",
    summaries.fuel_used_kg != null
      ? num(summaries.fuel_used_kg, 2) + " kg"
      : summaries.fuel_used_pct_points != null
        ? num(summaries.fuel_used_pct_points) + " pp"
        : "Unavailable",
  ],
  [
    "Anomaly events",
    summaries.anomaly_events == null
      ? "Unscored"
      : num(summaries.anomaly_events, 0),
  ],
];
metrics.forEach(([key, value]) => {
  const tile = document.createElement("div");
  tile.className = "metric";
  text(tile, "span", key);
  text(tile, "strong", value);
  byId("metrics").append(tile);
});
table(
  byId("stats"),
  ["Measurement", "Unit", "Count", "Minimum", "Mean", "Maximum"],
  Object.entries(r.telemetry_statistics)
    .sort()
    .map(([k, v]) => [
      pretty(k),
      v.unit,
      num(v.count, 0),
      num(v.minimum),
      v.circular_mean === undefined ? (v.mean === undefined ? "—" : num(v.mean)) : num(v.circular_mean) + " (circular)",
      num(v.maximum),
    ]),
);
opt(byId("phase"), "all", "All phases");
phases.forEach((p) => opt(byId("phase"), p, pretty(p)));
const channels = Object.keys(d).filter(
  (k) => !["time", "latitude", "longitude"].includes(k),
);
channels.forEach((k) =>
  opt(byId("channel"), k, pretty(k) + " (" + units[k] + ")"),
);
opt(byId("companion"), "", "None");
channels.forEach((k) => opt(byId("companion"), k, pretty(k)));
if (channels.includes("airspeed")) byId("companion").value = "airspeed";
opt(byId("signal-phase"), "all", "All phases");
phases.forEach((p) => opt(byId("signal-phase"), p, pretty(p)));
let timer = null,
  currentView = "overview";
function view(name) {
  currentView = name;
  document
    .querySelectorAll("main>section")
    .forEach((s) => (s.hidden = s.id !== name));
  document
    .querySelectorAll("[data-view]")
    .forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  if (name === "telemetry") signals();
  if (name === "events") scores();
  if (name === "quality") correlations();
  if (name === "overview" && byId("path").data)
    Plotly.Plots.resize(byId("path"));
}
document
  .querySelectorAll("[data-view]")
  .forEach((b) => (b.onclick = () => view(b.dataset.view)));
// gapBefore[i] describes the interval ending at i, exactly as in the summary.
const gapBefore = time.map((t, i) => i > 0 && t - time[i - 1] > summaries.quality.gap_limit_s);
const intervals = [];
for (let i = 0; i < n - 1; i++) {
  const p = gapBefore[i + 1] ? "unobserved" : a.phase[i];
  const previous = intervals[intervals.length - 1];
  if (previous?.p === p) previous.end = i + 1;
  else intervals.push({ p, start: i, end: i + 1 });
}
const signalIndices = [];
for (let i = 0; i < n; i++) {
  if (gapBefore[i]) signalIndices.push(null);
  signalIndices.push(i);
}
const seriesAt = (values, indices) => indices.map(i => i === null ? null : values[i]);
const signalTimes = seriesAt(time, signalIndices);
const validPosition = time.map((_, i) =>
  Number.isFinite(d.latitude?.[i]) && Math.abs(d.latitude[i]) <= 90 &&
  Number.isFinite(d.longitude?.[i]) && Math.abs(d.longitude[i]) <= 180
);
const hasPath = validPosition.some((valid, i) => valid && Number.isFinite(d.altitude?.[i]));
const coords = (i) => {
  const valid = validPosition[i] && Number.isFinite(d.altitude?.[i]);
  return {x: [valid ? d.longitude[i] : null], y: [valid ? d.latitude[i] : null], z: [valid ? d.altitude[i] : null]};
};
function trajectory(altitude, phase) {
  const indices = [];
  const matches = (i) => phase === "all" || a.phase[i] === phase;
  for (let i = 0; i < n; i++) {
    if (!validPosition[i] || !Number.isFinite(altitude[i])) continue;
    const previous = indices[indices.length - 1];
    const connected = i > 0 && previous === i - 1 && matches(i - 1) &&
      !gapBefore[i] && Math.abs(d.longitude[i] - d.longitude[i - 1]) <= 180;
    if (!connected && !matches(i)) continue;
    if (!connected && indices.length) indices.push(null);
    indices.push(i);
  }
  return {x: seriesAt(d.longitude, indices), y: seriesAt(d.latitude, indices),
          z: seriesAt(altitude, indices), customdata: seriesAt(time, indices), connectgaps: false};
}
let pointTrace = -1,
  active = 0;
function path() {
  if (!hasPath) {
    message(
      "path",
      "Trajectory requires overlapping latitude, longitude and altitude observations.",
    );
    return;
  }
  const selected = byId("phase").value,
    traces = [];
  for (const phase of phases) {
    if (selected !== "all" && phase !== selected) continue;
    traces.push({
      type: "scatter3d",
      mode: "lines+markers",
      name: pretty(phase),
      ...trajectory(d.altitude, phase),
      line: { width: 6, color: colors(phase) },
      marker: { size: 2, color: colors(phase) },
      hovertemplate:
        "%{customdata:g} s · %{z:.0f} ft<extra>%{fullData.name}</extra>",
    });
  }
  const eventRows = r.events
    .map((e) => time.indexOf(e.peak_s ?? e.start_s))
    .filter((i) => i >= 0 && validPosition[i] && Number.isFinite(d.altitude[i]) && (selected === "all" || a.phase[i] === selected));
  if (eventRows.length)
    traces.push({
      type: "scatter3d",
      name: "Anomaly",
      mode: "markers",
      x: eventRows.map((i) => d.longitude[i]),
      y: eventRows.map((i) => d.latitude[i]),
      z: eventRows.map((i) => d.altitude[i]),
      marker: { size: 5, color: "#dc532e", symbol: "diamond" },
      customdata: eventRows.map((i) => time[i]),
    });
  if (a.expected_altitude?.some(Number.isFinite)) {
    byId("expected-path-control").hidden = false;
    if (byId("expected-path").checked)
      traces.push({
        type: "scatter3d",
        name: "Expected altitude at observed position",
        mode: "lines+markers",
        ...trajectory(a.expected_altitude, selected),
        marker: { size: 2, color: "#7b61ac" },
        line: { color: "#7b61ac", dash: "dot", width: 5 },
      });
  }
  pointTrace = traces.length;
  traces.push({
    type: "scatter3d",
    name: "Selected time",
    mode: "markers",
    ...coords(active),
    marker: { size: 6, color: "#172d38" },
    customdata: [time[active]],
  });
  const axis = (title) => ({
    title: { text: title },
    backgroundcolor: "#f3f7f7",
    gridcolor: "#d0dcde",
    showbackground: true,
    nticks: 5,
  });
  Plotly.react(
    "path",
    traces,
    {
      ...base,
      margin: { l: 0, r: 0, t: 0, b: 0 },
      uirevision: "route",
      showlegend: true,
      legend: { x: 0, y: 1, orientation: "v" },
      scene: {
        xaxis: axis("Longitude (°)"),
        yaxis: axis("Latitude (°)"),
        zaxis: axis("Altitude (ft)"),
        aspectratio: { x: 1.4, y: 1, z: 0.55 },
        camera: { eye: { x: 1.45, y: 1.45, z: 0.82 } },
      },
    },
    chartConfig,
  );
}
function seek(i) {
  active = i;
  byId("clock").value = String(i);
  message("clocktime", num(time[i]) + " s");
  if (pointTrace >= 0 && byId("path").data) {
    const point = coords(i);
    Plotly.restyle(
      "path",
      {
        x: [point.x],
        y: [point.y],
        z: [point.z],
        customdata: [[time[i]]],
      },
      [pointTrace],
    );
  }
}
byId("clock").max = String(n - 1);
byId("clock").oninput = (e) => seek(Number(e.target.value));
byId("play").onclick = () => {
  if (timer) {
    clearInterval(timer);
    timer = null;
    message("play", "Play");
    return;
  }
  if (active === n - 1) seek(0);
  message("play", "Pause");
  timer = setInterval(() => {
    seek(Math.min(n - 1, active + 1));
    if (active === n - 1) byId("play").click();
  }, 120);
};
byId("phase").onchange = () => {
  const idx = a.phase.indexOf(byId("phase").value);
  if (idx >= 0) seek(idx);
  path();
};
byId("expected-path").onchange = path;
path();
seek(0);
if (hasPath)
  byId("path").on("plotly_click", (e) => {
    const pt = e.points[0],
      t = pt?.customdata,
      i = time.indexOf(t);
    if (i >= 0) seek(i);
    if (pt?.data?.name === "Anomaly") {
      const event = r.events.find((v) => (v.peak_s ?? v.start_s) === t);
      if (event) {
        view("events");
        inspectEvent(event);
      }
    }
  });
const timeline = intervals.map((g) => ({
  type: "bar",
  orientation: "h",
  y: ["Phase"],
  base: [time[g.start]],
  x: [time[g.end] - time[g.start]],
  marker: { color: colors(g.p) },
  name: pretty(g.p),
  customdata: [g.start],
  hovertemplate: pretty(g.p) + " · %{x:g} s from %{base:g} s<extra></extra>",
  showlegend: false,
}));
Plotly.newPlot(
  "timeline",
  timeline,
  {
    ...base,
    height: 115,
    barmode: "overlay",
    margin: { l: 8, r: 14, b: 36, t: 5 },
    xaxis: { title: { text: "Recording time (s)" } },
    yaxis: { visible: false },
  },
  chartConfig,
);
byId("timeline").on("plotly_click", (e) => {
  const i = e.points[0].customdata;
  byId("phase").value = e.points[0].data.name === "Unobserved" ? "all" : a.phase[i];
  seek(i);
  path();
});
const markerShapes = (xaxis = "x") =>
  r.events.map((e) => ({
    type: e.start_s === e.end_s ? "line" : "rect",
    xref: xaxis,
    yref: "paper",
    x0: e.start_s,
    x1: e.end_s,
    y0: 0,
    y1: 1,
    line: { color: "#dd9175", width: e.start_s === e.end_s ? 1 : 0 },
    fillcolor: "rgba(216,104,66,.13)",
    layer: "below",
  }));
function trailingMean(values, channel) {
  const circular = ["heading", "yaw", "roll", "wind_direction"].includes(channel);
  let left = 0,
    total = 0,
    x = 0,
    y = 0,
    count = 0;
  function update(v, sign) {
    if (!Number.isFinite(v)) return;
    total += sign * v;
    count += sign;
    if (circular) {
      x += sign * Math.cos((v * Math.PI) / 180);
      y += sign * Math.sin((v * Math.PI) / 180);
    }
  }
  return values.map((v, i) => {
    if (gapBefore[i]) {
      left = i;
      total = x = y = count = 0;
    }
    while (time[left] <= time[i] - 30) {
      update(values[left++], -1);
    }
    update(v, 1);
    if (v == null || !count) return null;
    if (!circular) return total / count;
    if (Math.hypot(x, y) <= 1e-8) return null;
    const angle = Math.atan2(y, x) * 180 / Math.PI;
    return ["heading", "wind_direction"].includes(channel) ? (angle + 360) % 360 : angle;
  });
}
function signals() {
  const k = byId("channel").value;
  if (!k) {
    message("signals", "No telemetry channel available.");
    return;
  }
  const second = byId("companion").value,
    selected = byId("signal-phase").value;
  const mask = (values) =>
    values.map((v, i) =>
      selected === "all" || a.phase[i] === selected ? v : null,
    );
  const expected = a["expected_" + k],
    forecast = expected?.some(Number.isFinite);
  const traces = [],
    panels = [];
  function panel(label) {
    panels.push(label);
    const number = panels.length === 1 ? "" : String(panels.length);
    return { xaxis: "x" + number, yaxis: "y" + number };
  }
  const primary = panel(pretty(k) + " (" + units[k] + ")");
  function line(name, values, color, axes, extra = {}) {
    traces.push({
      ...axes,
      type: "scatter",
      mode: "lines+markers",
      marker: { size: 2.5, color },
      name,
      x: signalTimes,
      y: seriesAt(mask(values), signalIndices),
      line: { color, width: 1.8 },
      connectgaps: false,
      ...extra,
    });
  }
  if (forecast) {
    if (a[k + "_lower"]?.some(Number.isFinite)) {
      line("Lower bound", a[k + "_lower"], "transparent", primary, {
        showlegend: false,
        hoverinfo: "skip",
      });
      line("90% validation interval", a[k + "_upper"], "transparent", primary, {
        fill: "tonexty",
        fillcolor: "rgba(76,113,178,.19)",
        hoverinfo: "skip",
      });
    }
    line("Expected", expected, "#6876bb", primary, {
      line: { dash: "dot", color: "#5a65af" },
    });
  }
  line("Observed", d[k], "#087b74", primary);
  if (byId("smooth").checked)
    line(
      "Trailing mean",
      trailingMean(
        mask(d[k]),
        k,
      ),
      "#c08b25",
      primary,
    );
  if (forecast)
    line(
      "Residual",
      a[k + "_residual"],
      "#ae623e",
      panel("Residual (" + units[k] + ")"),
    );
  if (second && second !== k)
    line(
      pretty(second),
      d[second],
      "#52759c",
      panel(pretty(second) + " (" + units[second] + ")"),
    );
  const layout = {
    ...base,
    height: 230 + panels.length * 122,
    shapes: markerShapes(),
    legend: { orientation: "h", y: 1.13 },
    margin: { ...base.margin, l: 76, t: 42, b: 50 },
    hoversubplots: "axis",
  };
  const weights =
    panels.length === 1
      ? [1]
      : panels.length === 2
        ? [0.6, 0.32]
        : [0.45, 0.2, 0.19];
  const gap =
    panels.length > 1
      ? (1 - weights.reduce((a, b) => a + b, 0)) / (panels.length - 1)
      : 0;
  let top = 1;
  panels.forEach((label, i) => {
    const num = i ? String(i + 1) : "",
      bottom = i === panels.length - 1;
    layout["xaxis" + num] = {
      anchor: "y" + num,
      showticklabels: bottom,
      matches: i ? "x" : undefined,
      title: { text: bottom ? "Recording time (s)" : "" },
      gridcolor: "#dfe8e9",
    };
    layout["yaxis" + num] = {
      anchor: "x" + num,
      domain: [Math.max(0, top - weights[i]), Math.min(1, top)],
      title: { text: label },
      gridcolor: "#dfe8e9",
    };
    top -= weights[i] + gap;
  });
  Plotly.react("signals", traces, layout, chartConfig);
}
for (const id of ["channel", "companion", "signal-phase", "smooth"])
  byId(id).onchange = signals;
function correlations() {
  const c = r.correlations;
  if (c.fields.length < 2) {
    message("correlations", "At least two varying linear channels are needed.");
    return;
  }
  Plotly.react(
    "correlations",
    [
      {
        type: "heatmap",
        z: c.pearson,
        customdata: c.paired_rows,
        x: c.fields.map(pretty),
        y: c.fields.map(pretty),
        zmin: -1,
        zmax: 1,
        colorscale: [
          [0, "#a65a40"],
          [0.5, "#f5f6f2"],
          [1, "#14776f"],
        ],
        hovertemplate:
          "%{x} / %{y}<br>Pearson r = %{z:.3f}<br>%{customdata} paired rows<extra></extra>",
        colorbar: { title: { text: "Pearson r" } },
      },
    ],
    {
      ...base,
      height: 490,
      hovermode: "closest",
      margin: { l: 110, r: 45, t: 10, b: 100 },
    },
    chartConfig,
  );
}
function scores() {
  if (!r.scored_rows) {
    message(
      "scores",
      "No anomaly scores are available for this flight and model configuration.",
    );
    return;
  }
  Plotly.react(
    "scores",
    [
      {
        name: "Anomaly score",
        x: signalTimes,
        y: seriesAt(a.anomaly_score, signalIndices),
        type: "scatter",
        mode: "lines+markers",
        marker: { size: 2.5 },
        connectgaps: false,
        line: { color: "#087b74" },
      },
      {
        name: "Validation threshold",
        type: "scatter",
        mode: "lines",
        x: [time[0], time[n - 1]],
        y: [r.model.threshold, r.model.threshold],
        line: { color: "#bc6946", dash: "dash" },
      },
    ],
    {
      ...base,
      height: 275,
      xaxis: { title: { text: "Recording time (s)" } },
      yaxis: { title: { text: "Detector score" } },
      shapes: markerShapes(),
    },
    chartConfig,
  );
}
function inspectEvent(e) {
  const detail = byId("event-detail");
  detail.hidden = false;
  detail.replaceChildren();
  text(detail, "h2", "Event at " + num(e.start_s) + " s");
  text(
    detail,
    "p",
    "Peak score " +
      num(e.score, 3) +
      " in " +
      e.phase +
      " · " +
      num(e.duration_s) +
      " s duration",
  );
  text(detail, "h3", "Observed at peak");
  table(
    detail,
    ["Channel", "Value", "Unit"],
    Object.entries(e.observed ?? {}).map(([k, v]) => [
      pretty(k),
      num(v, 2),
      units[k] ?? "",
    ]),
  );
  text(detail, "h3", "Contributing features");
  table(
    detail,
    ["Feature", "Standardized deviation", "Reference value"],
    Object.entries(e.feature_deviations ?? {}).map(([k, v]) => [
      pretty(k),
      num(v, 2),
      num(e.expected?.[k], 2),
    ]),
  );
  const b = text(detail, "button", "Locate on trajectory");
  b.onclick = () => {
    view("overview");
    byId("phase").value = "all";
    path();
    seek(Math.max(0, time.indexOf(e.peak_s ?? e.start_s)));
  };
  detail.scrollIntoView({ block: "nearest" });
}
if (r.events.length)
  table(
    byId("events-list"),
    ["Start (s)", "End (s)", "Phase", "Channels", "Peak score", ""],
    r.events.map((e) => {
      const b = document.createElement("button");
      b.textContent = "Inspect";
      b.onclick = () => inspectEvent(e);
      return [
        num(e.start_s),
        num(e.end_s),
        pretty(e.phase),
        e.fields.join(", "),
        num(e.score, 3),
        b,
      ];
    }),
  );
else
  message(
    "events-list",
    r.scored_rows
      ? "No detected events at the selected threshold."
      : "Event detection unavailable.",
  );
for (const [name, value] of Object.entries({
  Dataset: r.flight_id,
  Source: r.source,
  Observations: n,
  "Scored observations": r.scored_rows,
  Model: r.model,
  Quality: r.quality,
  Metadata: r.metadata,
  "Phase and fuel summaries": summaries.phase_summary,
})) {
  text(byId("method"), "h3", name);
  text(
    byId("method"),
    "pre",
    typeof value === "object" ? JSON.stringify(value, null, 2) : String(value),
  );
}
r.limitations.forEach((v) => text(byId("limits"), "li", v));
