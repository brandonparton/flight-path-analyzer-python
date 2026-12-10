"use strict";
const {
  flight_id,
  source,
  time,
  channels,
  units,
  phases,
  review,
  median_interval_s,
  evidence_channels,
  references,
  agreement,
} = JSON.parse(document.getElementById("review-data").textContent);
const el = (id) => document.getElementById(id);
const names = Object.keys(channels);
const kinds = {
  phases: "Flight phase",
  event_coverage: "Event review coverage",
  events: "Observed event",
};
const sampleAt = new Map(time.map((t, i) => [t, i]));
const selectedEvidence = () =>
  [...document.querySelectorAll("#evidence-fields input:checked")].map(
    (box) => box.value,
  );
const pretty = (s) => s.replaceAll("_", " ");
const clock = (a, b) => (a === b ? a + " s" : a + "–" + b + " s");
let editing = null;
let dirty = false;
let chartReady = false;

function message(value, error = false) {
  el("notice").textContent = value;
  el("notice").dataset.error = String(error);
}
function node(tag, text) {
  const n = document.createElement(tag);
  n.textContent = text;
  return n;
}
function bounds(a, b) {
  el("start").value = a;
  el("end").value = b;
}
function gapBefore(index) {
  return (
    index > 0 &&
    median_interval_s > 0 &&
    time[index] - time[index - 1] > 3 * median_interval_s
  );
}
function findUnreviewed() {
  const kind = el("kind").value;
  const covered = new Uint8Array(time.length);
  for (const row of review[kind]) {
    covered.fill(1, sampleAt.get(row.start_s), sampleAt.get(row.end_s) + 1);
  }
  const first = covered.indexOf(0);
  if (first < 0) {
    message(
      kind === "phases"
        ? "Every observation has a phase entry. Check uncertain entries in the ledger."
        : "Event review coverage includes every observation.",
    );
    return;
  }
  let last = first;
  while (last + 1 < time.length && !covered[last + 1] && !gapBefore(last + 1))
    last++;
  bounds(time[first], time[last]);
  if (chartReady) {
    const padding = Math.max(
      (time[last] - time[first]) * 0.08,
      median_interval_s || 1,
    );
    Plotly.relayout(el("plot"), {
      "xaxis.range": [time[first] - padding, time[last] + padding],
    });
  }
  message(
    "Selected the first unreviewed interval. Inspect the observations before adding an entry.",
  );
}
function controls() {
  const kind = el("kind").value;
  el("unreviewed").hidden = kind === "events" || editing !== null;
  el("phase-label").hidden = kind !== "phases";
  el("category-label").hidden = kind !== "events";
  for (const id of ["evidence", "uncertain-label", "note-label"])
    el(id).hidden = kind === "event_coverage";
  el("guidance").textContent = {
    phases:
      "Include only observations you can assign to this phase. Mark uncertain boundaries explicitly.",
    event_coverage:
      "Confirm that you inspected these observations for events, including intervals where you saw none.",
    events:
      "Record an observed deviation within an interval you have marked as reviewed for events.",
  }[kind];
}
function resetEdit() {
  editing = null;
  el("kind").disabled = false;
  el("form-heading").textContent = "Annotate interval";
  el("save").textContent = "Add interval";
  el("cancel").hidden = true;
  el("category").value = "";
  el("note").value = "";
  el("uncertain").checked = false;
  document
    .querySelectorAll("#evidence-fields input")
    .forEach((box) => (box.checked = false));
  controls();
}
function enterEdit(kind, i) {
  const row = review[kind][i];
  editing = { kind, i };
  el("kind").value = kind;
  el("kind").disabled = true;
  bounds(row.start_s, row.end_s);
  if (kind === "phases") el("phase").value = row.phase;
  el("category").value = row.category || "";
  el("uncertain").checked = !!row.uncertain;
  el("note").value = row.note || "";
  document
    .querySelectorAll("#evidence-fields input")
    .forEach((box) => (box.checked = (row.evidence || []).includes(box.value)));
  el("form-heading").textContent = "Edit interval";
  el("save").textContent = "Apply edit";
  el("cancel").hidden = false;
  controls();
}
function compareBounds(a, b) {
  return a.start_s - b.start_s || a.end_s - b.end_s;
}
function validateIntervals(data) {
  const coverage = new Uint8Array(time.length);
  for (const kind of ["phases", "event_coverage", "events"]) {
    const previous = new Map();
    for (const row of [...data[kind]].sort(compareBounds)) {
      const first = sampleAt.get(row.start_s),
        last = sampleAt.get(row.end_s);
      if (first === undefined || last === undefined || last < first)
        throw Error(
          "Use ordered start and end times from the recorded observations.",
        );
      const key = kind === "events" ? row.category : kind;
      if (!key) throw Error("Enter an event category.");
      if (previous.has(key) && previous.get(key) >= first)
        throw Error(
          "Overlapping intervals in this category share observations. Edit the existing interval or choose separate samples.",
        );
      previous.set(key, last);
      if (kind === "event_coverage") coverage.fill(1, first, last + 1);
      if (kind === "events" && coverage.subarray(first, last + 1).includes(0))
        throw Error(
          "Mark event review coverage for this entire interval first.",
        );
    }
  }
  return coverage.reduce((sum, n) => sum + n, 0);
}
function change(kind, rows) {
  const candidate = { ...review, [kind]: rows.sort(compareBounds) };
  try {
    validateIntervals(candidate);
  } catch (e) {
    message(e.message, true);
    return;
  }
  review[kind] = candidate[kind];
  dirty = true;
  resetEdit();
  renderLedger();
  plot();
  message("Draft changed. Download the review JSON to keep this revision.");
}
function renderLedger() {
  const allRows = Object.keys(kinds).flatMap((kind) =>
    review[kind].map((row, i) => ({ kind, row, i })),
  );
  allRows.sort((a, b) => compareBounds(a.row, b.row));
  const ledger = el("ledger");
  ledger.replaceChildren();
  const phaseCount = review.phases.reduce(
    (sum, row) => sum + sampleAt.get(row.end_s) - sampleAt.get(row.start_s) + 1,
    0,
  );
  el("coverage").textContent =
    phaseCount +
    " / " +
    time.length +
    " observations phase-labeled · " +
    validateIntervals(review) +
    " / " +
    time.length +
    " reviewed for events · " +
    review.events.length +
    " event intervals";
  const uncertain = [...review.phases, ...review.events].filter(
    (row) => row.uncertain,
  ).length;
  if (uncertain)
    el("coverage").textContent += " · " + uncertain + (uncertain === 1 ? " uncertain interval" : " uncertain intervals");
  if (!allRows.length) {
    ledger.textContent = "No intervals recorded.";
    return;
  }
  const t = node("table", ""),
    head = t.createTHead().insertRow();
  for (const title of [
    "Time",
    "Annotation",
    "Label",
    "Evidence",
    "Reviewer note",
    "Actions",
  ])
    head.append(node("th", title));
  const body = t.createTBody();
  for (const { kind, row, i } of allRows) {
    const tr = body.insertRow();
    for (const text of [
      clock(row.start_s, row.end_s),
      kinds[kind],
      (row.phase || row.category || "Reviewed") +
        (row.uncertain ? " (uncertain)" : ""),
      (row.evidence || []).map(pretty).join(", "),
      row.note || "",
    ])
      tr.insertCell().textContent = text;
    tr.cells[4].className = "review-note";
    const actions = tr.insertCell();
    const edit = node("button", "Edit"),
      del = node("button", "Remove");
    edit.onclick = () => {
      enterEdit(kind, i);
      message("");
    };
    del.onclick = () =>
      change(
        kind,
        review[kind].filter((_, j) => i !== j),
      );
    actions.append(edit, del);
  }
  ledger.append(t);
}
function plot() {
  const chart = el("plot"),
    primary = el("primary").value,
    second = el("companion").value;
  if (!primary) {
    chart.textContent =
      "No numeric telemetry channel is available for plotting.";
    return;
  }
  const rendered = [primary, ...(second && second !== primary ? [second] : [])];
  const traces = rendered.map((key, index) => {
    const xs = [],
      ys = [];
    for (let i = 0; i < time.length; i++) {
      if (gapBefore(i)) {
        xs.push(null);
        ys.push(null);
      }
      xs.push(time[i]);
      ys.push(channels[key][i]);
    }
    return {
      x: xs,
      y: ys,
      name: pretty(key),
      type: "scatter",
      mode: "lines+markers",
      marker: { size: 3 },
      line: { color: index ? "#ac6438" : "#087b74", width: 1.5 },
      yaxis: index ? "y2" : "y",
      connectgaps: false,
      hovertemplate:
        "%{x} s · %{y} " + units[key] + "<extra>%{fullData.name}</extra>",
    };
  });
  const shapes = review.phases.concat(review.events).map((row) => {
    const bounds = {
      xref: "x",
      yref: "paper",
      x0: row.start_s,
      x1: row.end_s,
      y0: 0,
      y1: 1,
      layer: "below",
    };
    const color = row.phase ? "#358e81" : "#ce793e";
    if (row.start_s === row.end_s) {
      return {
        ...bounds,
        type: "line",
        line: { width: 2, color, dash: row.phase ? "solid" : "dot" },
        opacity: 0.85,
      };
    }
    return {
      ...bounds,
      type: "rect",
      line: { width: 0 },
      fillcolor: color,
      opacity: row.phase ? 0.07 : 0.16,
    };
  });
  const axis = (key) => ({
    title: { text: pretty(key) + " (" + units[key] + ")" },
    automargin: true,
    gridcolor: "#dfe8e9",
  });
  const layout = {
    height: 460,
    margin: { l: 62, r: 14, t: 8, b: 52 },
    dragmode: "select",
    selectdirection: "h",
    plot_bgcolor: "#f5f9f8",
    paper_bgcolor: "white",
    showlegend: false,
    hovermode: "x unified",
    shapes,
    uirevision: primary + "/" + second,
    xaxis: {
      title: { text: "Recording time (s)" },
      gridcolor: "#dfe8e9",
      anchor: rendered.length > 1 ? "y2" : "y",
    },
    yaxis: {
      ...axis(primary),
      domain: rendered.length > 1 ? [0.54, 1] : [0, 1],
    },
  };
  if (rendered.length > 1)
    layout.yaxis2 = { ...axis(second), domain: [0, 0.43] };
  Plotly.react(chart, traces, layout, {
    displaylogo: false,
    responsive: true,
  }).then(() => {
    if (chartReady) return;
    chartReady = true;
    chart.on("plotly_selected", (e) => {
      if (!e?.range?.x) return;
      const [low, high] = e.range.x;
      const first = time.findIndex((t) => t >= low),
        last = time.findLastIndex((t) => t <= high);
      if (first < 0 || last < first) {
        message("Selection contains no recorded samples.", true);
        return;
      }
      bounds(time[first], time[last]);
      message("Selected " + clock(time[first], time[last]) + ".");
    });
  });
}
el("identity").textContent = [
  flight_id,
  ["synthetic", "simulated", "measured"].includes(source)
    ? source + " data"
    : null,
  review.reviewer,
  "parent " + review.parent_flight_id,
]
  .filter(Boolean)
  .join("  /  ");
for (const key of names) {
  el("primary").add(new Option(pretty(key) + " (" + units[key] + ")", key));
}
for (const key of evidence_channels) {
  const label = node("label", ""),
    box = document.createElement("input");
  box.type = "checkbox";
  box.value = key;
  label.append(box, document.createTextNode(pretty(key)));
  el("evidence-fields").append(label);
}
el("companion").add(new Option("None", ""));
for (const key of names)
  el("companion").add(new Option(pretty(key) + " (" + units[key] + ")", key));
if (names.includes("altitude")) el("primary").value = "altitude";
if (names.includes("airspeed")) el("companion").value = "airspeed";
phases.forEach((p) => el("phase").add(new Option(pretty(p), p)));
bounds(time[0], time[0]);
el("kind").onchange = () => {
  controls();
  message("");
};
el("unreviewed").onclick = findUnreviewed;
el("full").onclick = () => bounds(time[0], time[time.length - 1]);
el("primary").onchange = plot;
el("companion").onchange = plot;
el("cancel").onclick = () => {
  resetEdit();
  message("");
};
el("editor").onsubmit = (e) => {
  e.preventDefault();
  const kind = el("kind").value;
  const row = {
    start_s: el("start").valueAsNumber,
    end_s: el("end").valueAsNumber,
  };
  if (kind !== "event_coverage") {
    if (kind === "phases") row.phase = el("phase").value;
    else row.category = el("category").value.trim();
    row.uncertain = el("uncertain").checked;
    row.evidence = selectedEvidence();
    row.note = el("note").value;
  }
  const rows = [...review[kind]];
  if (editing) rows[editing.i] = row;
  else rows.push(row);
  change(kind, rows);
};
el("download").onclick = () => {
  const blob = new Blob([JSON.stringify(review, null, 2) + "\n"], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob),
    link = document.createElement("a");
  link.href = url;
  link.download =
    (flight_id + "-" + review.reviewer).replace(/[^a-zA-Z0-9_.-]/g, "_") +
    ".review.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  dirty = false;
  message(
    "Review JSON prepared for download. Resume from the downloaded file.",
  );
};
window.addEventListener("beforeunload", (e) => {
  if (dirty) {
    e.preventDefault();
    e.returnValue = "";
  }
});
if (references) {
  el("reference-panel").hidden = false;
  el("title").textContent = "Adjudication decision";
  document.querySelector(".release").textContent = "3.0  /  Adjudication";
  el("agreement").textContent =
    references.map((r) => r.reviewer).join(" and ") +
    " · " +
    agreement.phases.joint_rows +
    " observations with two confident phase labels. Inspect both reviews before adding a decision.";
  for (const ref of references) {
    const group = node("details", "");
    group.open = true;
    group.append(node("summary", ref.reviewer));
    const t = node("table", ""),
      head = t.createTHead().insertRow();
    for (const k of ["Time", "Annotation", "Label", "Evidence", "Note", ""])
      head.append(node("th", k));
    const body = t.createTBody();
    for (const kind of Object.keys(kinds)) {
      for (const row of ref[kind]) {
        const tr = body.insertRow();
        for (const v of [
          clock(row.start_s, row.end_s),
          kinds[kind],
          (row.phase || row.category || "Reviewed") +
            (row.uncertain ? " (uncertain)" : ""),
          (row.evidence || []).map(pretty).join(", "),
          row.note || "",
        ])
          tr.insertCell().textContent = v;
        const button = node("button", "Use in form");
        button.onclick = () => {
          resetEdit();
          el("kind").value = kind;
          controls();
          bounds(row.start_s, row.end_s);
          if (kind === "phases") el("phase").value = row.phase;
          el("category").value = row.category || "";
          el("note").value = row.note || "";
          el("uncertain").checked = !!row.uncertain;
          document
            .querySelectorAll("#evidence-fields input")
            .forEach(
              (box) => (box.checked = (row.evidence || []).includes(box.value)),
            );
          el("form-heading").scrollIntoView({ block: "nearest" });
          message(
            "Interval copied into form. Review it and select Add interval to include it.",
          );
        };
        tr.insertCell().append(button);
      }
    }
    group.append(t);
    el("reference-intervals").append(group);
  }
}
controls();
renderLedger();
plot();
