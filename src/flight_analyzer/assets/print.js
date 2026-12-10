async () => {
  const doc = document.implementation.createHTMLDocument(document.title);
  const style = doc.createElement("style");
  style.textContent = `
    @page {size:A4;margin:16mm 14mm}
    body {font:10pt Arial,sans-serif;color:#17343e;margin:0}
    h1 {font-size:22pt;color:#17343e;margin:0 0 5mm}
    h2 {font-size:16pt;margin:0 0 4mm;color:#116558}
    h3 {font-size:12pt;break-after:avoid}
    h1,h2,h3 {overflow-wrap:anywhere}
    .page + .page {break-before:page}
    .brand {font-size:9pt;color:#456572;margin:0 0 6mm}
    table {width:100%;border-collapse:collapse;font-size:9pt;margin:3mm 0 6mm}
    th,td {padding:1.8mm;text-align:left;border-bottom:1px solid #d3dfe1;overflow-wrap:anywhere}
    th {color:#30525d;background:#edf4f2} tr {break-inside:avoid}
    img {width:100%;max-height:185mm;object-fit:contain} p,li {line-height:1.45;overflow-wrap:anywhere}
    .event {break-inside:avoid}
    pre {font:8.5pt monospace;white-space:pre-wrap;overflow-wrap:anywhere}
  `;
  doc.head.append(style);
  const el = (parent, tag, text) => {
    const node = doc.createElement(tag);
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  };
  function section(title) {
    const s = el(doc.body,"section");
    s.className="page";
    el(s,"p","Flight Path Analyzer  /  3.0").className="brand";
    el(s,"h2",title);
    return s;
  }
  function table(s, columns, rows) {
    const t=el(s,"table"), h=el(el(t,"thead"),"tr"), body=el(t,"tbody");
    for (const k of columns) el(h,"th",k);
    for (const row of rows) {
      const r=el(body,"tr");
      for (const v of row) el(r,"td",v ?? "Unavailable");
    }
  }
  async function chart(s, plot) {
    if (!plot?.data?.length) { el(s,"p",plot?.textContent || "Chart unavailable."); return; }
    const active = plot.data.filter(t=>t.visible !== false && t.visible !== "legendonly");
    if (active.length && active.every(t=>t.type==="table")) {
      for(const t of active) {
        const cells=t.cells.values;
        const rows=Array.from({length:Math.max(0,...cells.map(c=>c.length))},(_,i)=>cells.map(c=>c[i]));
        table(s,t.header.values,rows);
      }
      return;
    }
    const image = el(s,"img");
    image.src = await Plotly.toImage(plot, {format:"png",scale:1.35});
    image.alt = plot.layout?.title?.text || "Recorded flight analysis chart";
  }
  const payload = document.querySelector("#payload");
  if (payload) {
    const {report:r, analysis:a, data:d, units} = JSON.parse(payload.textContent);
    const top = section("Flight analysis");
    el(top,"h1",r.flight_id);
    el(top,"p",[r.source,r.summary.aircraft_type,r.summary.route].filter(Boolean).join("  /  "));
    table(top,["Statistic","Value"], Array.from(document.querySelectorAll("#metrics .metric"),m=>[m.firstChild.textContent,m.lastChild.textContent]));
    if (!document.querySelector("#expected-path-control").hidden) {
      document.querySelector("#expected-path").click();
      await new Promise(requestAnimationFrame);
    }
    const pathSection = section("Flight trajectory and phase timeline");
    await chart(pathSection,document.querySelector("#path"));
    await chart(pathSection,document.querySelector("#timeline"));
    const stats=section("Telemetry and fuel by phase");
    stats.append(doc.importNode(document.querySelector("#stats table"),true));
    table(stats,["Phase","Duration (s)","Fuel used (kg)","Flow (kg/h)","Fuel coverage (s)"],
      Object.entries(r.summary.phase_summary).map(([p,v])=>[p,v.duration_s,v.fuel_used_kg?.toFixed(2),v.mean_fuel_rate_kg_h?.toFixed(2),v.fuel_coverage_s]));
    if(r.volumetric_fuel) {
      const volume=section("Recorded fuel volume");
      el(volume,"p",document.querySelector("#fuel-volume-info").textContent);
      if (r.summary.efficiency_nm_per_gal != null) el(volume,"p", "Observed efficiency was "+r.summary.efficiency_nm_per_gal.toFixed(2)+" NM/gal over "+r.summary.efficiency_volume_coverage_s+" shared seconds.");
      const rows=[["Whole flight",r.volumetric_fuel.totals],...Object.entries(r.volumetric_fuel.by_phase)];
      table(volume,["Scope","Integrated flow (gal)","Net tank decrease (gal)","Paired difference (gal)","Paired seconds"],
        rows.map(([label,v])=>[label,v.flow_burn_gal?.toFixed(3),v.signed_tank_decrease_gal?.toFixed(3),v.flow_minus_tank_gal?.toFixed(3),v.paired_coverage_s]));
    }
    document.querySelector('[data-view="telemetry"]').click();
    const selector = document.querySelector("#channel");
    const channels = Array.from(selector.options,option=>option.value);
    const targets = channels.filter(k=>a["expected_"+k]?.some(Number.isFinite));
    for (const field of (targets.length ? targets : channels.slice(0,1))) {
      const s = section("Telemetry comparison");
      el(s,"h3",field+" ("+units[field]+")");
      selector.value=field; selector.dispatchEvent(new Event("change"));
      await new Promise(requestAnimationFrame);
      await chart(s, document.querySelector("#signals"));
    }
    document.querySelector('[data-view="events"]').click();
    const events=section("Anomaly detection");
    await chart(events, document.querySelector("#scores"));
    table(events,["Start (s)","End (s)","Phase","Affected channels","Score"],
      r.events.map(e=>[e.start_s,e.end_s,e.phase,e.fields.join(", "),e.score.toFixed(3)]));
    el(events,"p",r.scored_rows+" scored observations. "+r.events.length+" grouped events.");
    if (r.events.length) {
      const details = section("Event evidence");
      for (const e of r.events) {
        const event=el(details,"div"); event.className="event";
        el(event,"h3",e.start_s+"–"+e.end_s+" s  /  "+e.phase);
        table(event, ["Observed at peak","Value","Unit"], Object.entries(e.observed ?? {}).map(([k,v])=>[k,v,units[k]]));
        table(event, ["Contributing feature","Deviation","Reference"], Object.entries(e.feature_deviations ?? {}).map(([k,v])=>[k,v,e.expected?.[k]]));
      }
    }
    const methods=section("Data quality and reproducibility");
    el(methods,"p","Application "+r.application_version+"  /  "+r.source+" data");
    for (const [k,v] of Object.entries({Model:r.model,Quality:r.quality,Metadata:r.metadata})) {
      el(methods,"h3",k); el(methods,"pre",JSON.stringify(v,null,2));
    }
    r.limitations.forEach(v=>el(methods,"p",v));
  } else {
    const plots = [...document.querySelectorAll(".js-plotly-plot")];
    if (!plots.length) throw new Error("No analytical figures to print");
    for (const [index,plot] of plots.entries()) {
      const choices = (plot.layout.updatemenus || []).flatMap(menu => menu.buttons || [])
        .filter(button=>["restyle","update","relayout"].includes(button.method));
      if (choices.length) await Plotly.relayout(plot,{updatemenus:[]});
      for (const choice of choices.length ? choices : [null]) {
        const s=section(document.title);
        if(index===0) el(s,"p",document.querySelector("main > p")?.textContent);
        if(choice) {
          el(s,"h3",choice.label);
          await Plotly[choice.method](plot,...choice.args);
        }
        await chart(s,plot);
      }
    }
  }
  return "<!doctype html>"+doc.documentElement.outerHTML;
}
