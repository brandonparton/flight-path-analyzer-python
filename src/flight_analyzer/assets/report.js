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
if (r.transfer_note) { byId("transfer").hidden = false; message("transfer",r.transfer_note); }
const quality = summaries.quality;
message("quality-overview", [
  num(n,0) + " observations",
  num(Object.values(quality.missing).reduce((a,b)=>a+b,0),0) + " missing field values",
  num(Object.values(quality.range_violations).reduce((a,b)=>a+b.count,0),0) + " range flags",
  num(quality.unobserved_s) + " s in recording gaps"
].join("  ·  "));
function scoredInPhase(selected) {
  return a.anomaly_score.some((v,i)=>Number.isFinite(v) && (selected==="all" || a.phase[i]===selected));
}
function volumetricFuel(selected) {
  const analysis = r.volumetric_fuel;
  if(!analysis) return;
  byId("fuel-volume").hidden=false;
  const scope=selected==="all" ? analysis.totals : analysis.by_phase[selected];
  const container=byId("fuel-volume-table");
  container.replaceChildren();
  message("fuel-volume-info", "Recorder gallons. Differences use adjacent observations with both flow and tank readings. The maximum supported gap is "+num(analysis.max_gap_s)+" s.");
  if(!scope) { container.textContent="No supported intervals in this phase."; return; }
  table(container,["Measurement","Gallons","Covered seconds"],[
    ["Integrated engine flow",num(scope.flow_burn_gal,3),num(scope.flow_coverage_s)],
    ["Net tank-level decrease",num(scope.signed_tank_decrease_gal,3),num(scope.tank_coverage_s)],
    ["Flow minus tank decrease on shared intervals",num(scope.flow_minus_tank_gal,3),num(scope.paired_coverage_s)]
  ]);
  const summary=selected==="all" ? summaries : summaries.phase_summary[selected];
  if(summary?.efficiency_nm_per_gal!=null) {
    text(container,"p", "Observed efficiency was "+num(summary.efficiency_nm_per_gal,2)+" NM/gal over "+num(summary.efficiency_volume_coverage_s)+" shared seconds.");
  }
}
function overviewStats(selected) {
  volumetricFuel(selected);
  byId("metrics").replaceChildren();
  byId("stats").replaceChildren();
  const scoped = selected === "all" ? summaries : (summaries.phase_summary[selected] || {});
  const stats = selected === "all" ? r.telemetry_statistics : r.phase_statistics[selected] || {};
  const count = scoredInPhase(selected) ? visibleEvents().length : null;
  const measure = (v, unit) => Number.isFinite(v) ? num(v) + " " + unit : "Unavailable";
  const metrics = [
  ["Duration", num((scoped.duration_s ?? 0) / 60) + " min"],
  [
    "Observed distance",
    scoped.distance_nm == null
      ? "Unavailable"
      : num(scoped.distance_nm) + " NM",
  ],
  [
    "Peak altitude",
    stats.altitude?.maximum == null
      ? "Unavailable"
      : num(stats.altitude?.maximum, 0) + " ft",
  ],
  [
    "Fuel used",
    scoped.fuel_used_kg != null
      ? num(scoped.fuel_used_kg, 2) + " kg"
      : scoped.flow_burn_gal != null ? measure(scoped.flow_burn_gal, "gal")
      : scoped.fuel_used_pct_points != null
        ? num(scoped.fuel_used_pct_points) + " pp"
        : "Unavailable",
  ],
  ["Mean altitude", measure(stats.altitude?.mean, "ft")],
  ["Mean ground speed", measure(stats.ground_speed?.mean, "kt")],
  ["Peak ground speed", measure(stats.ground_speed?.maximum, "kt")],
  ["Mean airspeed", measure(stats.airspeed?.mean, "kt")],
  ["Peak airspeed", measure(stats.airspeed?.maximum, "kt")],
  ["Mean fuel flow", scoped.mean_fuel_rate_kg_h != null ? measure(scoped.mean_fuel_rate_kg_h, "kg/h") : measure(scoped.flow_coverage_s > 0 ? 3600*scoped.flow_burn_gal/scoped.flow_coverage_s : null, "gal/h")],
  [
    "Anomaly events",
    count == null
      ? "Unscored"
      : num(count, 0),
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
  Object.entries(stats)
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
message("scope", selected === "all" ? n + " observations" : a.phase.filter(p => p === selected).length + " observations");
}
function visibleEvents() {
  const selected = byId("phase").value;
  return r.events.filter(e => selected === "all" || e.phase === selected);
}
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
overviewStats("all");
let timer = null,
  currentView = "overview";
let chartWindow;
function setWindow(bounds) {
  chartWindow = bounds;
  byId("range-start").value = bounds?.[0] ?? time[0];
  byId("range-end").value = bounds?.[1] ?? time[n-1];
  message("range-message","");
}
setWindow(null);
function applyWindow(bounds) {
  setWindow(bounds);
  if(currentView==="telemetry") signals();
  if(currentView==="events") scores();
}
byId("range-apply").onclick=()=>{
  const start=byId("range-start").valueAsNumber, end=byId("range-end").valueAsNumber;
  if(!(start>=time[0] && end<=time[n-1] && start<end)) {
    message("range-message","Enter an increasing interval within the recording.");
    return;
  }
  applyWindow([start,end]);
};
byId("range-reset").onclick=()=>applyWindow(null);
function linkPlot(id) {
  const plot=byId(id);
  if(plot.dataset.linked || !plot.on) return;
  plot.dataset.linked="true";
  plot.on("plotly_relayout",event=>{
    const axis=Object.keys(event).find(k=>/^xaxis[0-9]*\.(range\[0\]|autorange)$/.test(k))?.split(".")[0];
    if(axis) setWindow(event[axis+".autorange"] ? null : [event[axis+".range[0]"],event[axis+".range[1]"]]);
  });
  plot.on("plotly_click",event=>{
    const index=time.indexOf(event.points[0]?.x);
    if(index>=0) seek(index);
  });
}
byId("locate-time").onclick=()=>view("overview");
function view(name) {
  byId("view-range").hidden=!(name==="telemetry" || name==="events");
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
function trajectory(altitude, phase, longitude = d.longitude, latitude = d.latitude) {
  const indices = [];
  const matches = (i) => phase === "all" || a.phase[i] === phase;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(longitude[i]) || Math.abs(longitude[i]) > 180 || !Number.isFinite(latitude[i]) || Math.abs(latitude[i]) > 90 || !Number.isFinite(altitude[i])) continue;
    const previous = indices[indices.length - 1];
    const connected = i > 0 && previous === i - 1 && matches(i - 1) &&
      !gapBefore[i] && Math.abs(longitude[i] - longitude[i - 1]) <= 180;
    if (!connected && !matches(i)) continue;
    if (!connected && indices.length) indices.push(null);
    indices.push(i);
  }
  return {x: seriesAt(longitude, indices), y: seriesAt(latitude, indices),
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
    const forecastPosition = a.expected_longitude?.some((v,i) => Number.isFinite(v) && Number.isFinite(a.expected_latitude?.[i]) && Number.isFinite(a.expected_altitude[i]));
    byId("expected-path-control").hidden = false;
    byId("expected-path-label").textContent = forecastPosition ? " Expected trajectory" : " Expected altitude at observed position";
    if (byId("expected-path").checked)
      traces.push({
        type: "scatter3d",
        name: forecastPosition ? "Expected trajectory" : "Expected altitude at observed position",
        mode: "lines+markers",
        ...trajectory(a.expected_altitude, selected, forecastPosition ? a.expected_longitude : d.longitude, forecastPosition ? a.expected_latitude : d.latitude),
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
  const selected = byId("phase").value;
  const playable = time.map((_,i)=>i).filter(i=>selected==="all" || a.phase[i]===selected);
  if(!playable.length) return;
  if (!playable.includes(active) || active === playable[playable.length-1]) seek(playable[0]);
  message("play", "Pause");
  timer = setInterval(() => {
    const next = playable.find(i => i>active);
    if(next !== undefined) seek(next);
    if (next === undefined || active === playable[playable.length-1]) byId("play").click();
  }, 120);
};
function refreshPhase() {
  overviewStats(byId("phase").value);
  showEvents();
  byId("event-detail").hidden = true;
  if (currentView === "telemetry") signals();
  if (currentView === "events") scores();
  path();
}
byId("phase").onchange = () => {
  const idx = a.phase.indexOf(byId("phase").value);
  if (idx >= 0) seek(idx);
  refreshPhase();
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
  refreshPhase();
});
const markerShapes = (xaxis = "x") =>
  visibleEvents().map((e) => ({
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
    selected = byId("phase").value;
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
      const low=mask(a[k + "_lower"]), high=mask(a[k + "_upper"]);
      let run=[], legend=true;
      function band() {
        if(run.length>=2) {
          const back=run.slice().reverse();
          traces.push({...primary,type:"scatter",mode:"lines",name:"90% validation interval",
            x:[...run,...back].map(i=>time[i]), y:[...run.map(i=>high[i]),...back.map(i=>low[i])],
            line:{width:0}, fill:"toself",fillcolor:"rgba(76,113,178,.19)",hoverinfo:"skip",
            legendgroup:"interval",showlegend:legend});
          legend=false;
        }
        run=[];
      }
      for(const i of signalIndices) {
        if(i===null || !Number.isFinite(low[i]) || !Number.isFinite(high[i])) band();
        else run.push(i);
      }
      band();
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
      range: chartWindow || undefined,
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
  if (byId("phase-bands").checked) {
    intervals.filter(g => selected === "all" || g.p === selected).forEach(g => layout.shapes.unshift({
      type: "rect", xref: "x", yref: "paper", x0: time[g.start], x1: time[g.end], y0: 0, y1: 1,
      line: {width: 0}, fillcolor: colors(g.p), opacity: 0.10, layer: "below"
    }));
  }
  if (byId("reference").checked) {
    const ordered = mask(d[k]).filter(Number.isFinite).sort((a,b) => a-b);
    if (ordered.length && !["heading","roll","yaw","wind_direction","longitude"].includes(k)) {
      const value = p => ordered[Math.floor(p*(ordered.length-1))];
      layout.shapes.unshift({type:"rect",xref:"paper",yref:"y",x0:0,x1:1,y0:value(0.1),y1:value(0.9),
        fillcolor:"#aebd75",opacity:0.17,line:{width:0},layer:"below"});
    }
  }
  Plotly.react("signals", traces, layout, chartConfig).then(()=>linkPlot("signals"));
}
for (const id of ["channel", "companion", "smooth","phase-bands","reference"])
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
  if (!scoredInPhase(byId("phase").value)) {
    if(byId("scores").data) { Plotly.purge("scores"); delete byId("scores").dataset.linked; }
    message(
      "scores",
      "No anomaly scores are available for the selected phase and model configuration.",
    );
    return;
  }
  Plotly.react(
    "scores",
    [
      {
        name: "Anomaly score",
        x: signalTimes,
        y: seriesAt(a.anomaly_score.map((v,i) => byId("phase").value === "all" || a.phase[i] === byId("phase").value ? v : null), signalIndices),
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
        x: signalTimes,
        y: seriesAt(time.map((_,i) => byId("phase").value === "all" || a.phase[i] === byId("phase").value ? (a.anomaly_threshold?.[i] ?? r.model.threshold) : null), signalIndices),
        line: { color: "#bc6946", dash: "dash" },
      },
    ],
    {
      ...base,
      height: 275,
      xaxis: { range:chartWindow || undefined, title: { text: "Recording time (s)" } },
      yaxis: { title: { text: "Detector score" } },
      shapes: markerShapes(),
    },
    chartConfig,
  ).then(()=>linkPlot("scores"));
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
    refreshPhase();
    seek(Math.max(0, time.indexOf(e.peak_s ?? e.start_s)));
  };
  detail.scrollIntoView({ block: "nearest" });
}
function showEvents() {
byId("events-list").replaceChildren();
if (visibleEvents().length)
  table(
    byId("events-list"),
    ["Start (s)", "End (s)", "Phase", "Channels", "Peak score", ""],
    visibleEvents().map((e) => {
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
    scoredInPhase(byId("phase").value)
      ? "No detected events at the selected threshold."
      : "Event detection unavailable.",
  );
}
showEvents();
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
