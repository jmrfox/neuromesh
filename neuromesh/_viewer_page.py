"""HTML and JavaScript of the viewer page (filled in by ``neuromesh.viz.build_viewer``).

Placeholders: __PLOTLYJS__ (plotly.js), __FIG__ (figure JSON: part meshes first, then the optional
layers), __META__ (one record per part), __CONFIG__ (title, colours, SDF bins and cutoffs, layer
counts), __TITLE__ (escaped title).
"""

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>__TITLE__ · neuromesh viewer</title>
<style>
 body{margin:0;font:14px system-ui,-apple-system,"Segoe UI",sans-serif;color:#1f2328;display:flex;height:100vh}
 #left{flex:1;min-width:0;display:flex;flex-direction:column}
 #plot{flex:64;min-height:0} #charts{flex:36;min-height:0;display:flex;border-top:1px solid #d1d9e0}
 #hist,#scatter{flex:1;min-width:0}
 #side{width:340px;border-left:1px solid #d1d9e0;padding:12px;overflow:auto;box-sizing:border-box;background:#fafbfc}
 h1{font-size:15px;margin:0 0 4px} .sub{color:#59636e;font-size:12px;margin:0 0 10px}
 .brush{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:6px 0 10px}
 .brush button{padding:8px 6px;border:2px solid transparent;border-radius:6px;cursor:pointer;font-weight:600;color:#fff}
 .brush button:not(.on){opacity:.75} .brush button.on{border-color:#1f2328;box-shadow:0 0 0 2px #fff inset}
 .row{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0} .row button,.row label{font-size:12px}
 button.plain{padding:5px 8px;border:1px solid #d1d9e0;background:#fff;border-radius:6px;cursor:pointer}
 #info{background:#fff;border:1px solid #d1d9e0;border-radius:6px;padding:8px;font-size:12px;min-height:72px;margin:8px 0}
 table{width:100%;border-collapse:collapse;font-size:12px} td,th{border-bottom:1px solid #e5e8eb;padding:3px 4px;text-align:left}
 tr.pick{cursor:pointer} tr.pick:hover{background:#eef4ff}
 .tag{display:inline-block;padding:0 5px;border-radius:8px;color:#fff;font-size:11px}
 .counts{font-size:12px;margin:6px 0} kbd{border:1px solid #c8ccd0;border-radius:3px;padding:0 3px;font-size:11px;background:#fff}
 .hidden{display:none!important}
</style></head><body>
<div id="left"><div id="plot"></div><div id="charts"><div id="hist"></div><div id="scatter"></div></div></div>
<div id="side">
 <h1>neuromesh viewer</h1>
 <p class="sub">__TITLE__</p>
 <div>Drag to turn the cell, scroll to zoom: clicking a part only shows its details. To relabel, <b>1. pick a label</b>
  (or press <kbd>1</kbd>–<kbd>4</kbd>), <b>2. click parts</b> to give them that label.</div>
 <div class="brush" id="brush"></div>
 <div class="sub" id="brushState"></div>
 <div class="row">
  <label><input type="checkbox" id="hilite" checked> Highlight changed parts</label>
  <label id="holeLabelsRow" class="hidden"><input type="checkbox" id="holeLabels" checked> Hole names (T1, T2, …)</label>
  <label id="sectionRow" class="hidden"><input type="checkbox" id="sectionLabels"> Section names (e.g. TS28)</label>
  <label id="npRow" class="hidden"><input type="checkbox" id="npMark"> Mark spines with no points (NP, pink)</label>
 </div>
 <div class="row"><b style="width:100%">Show:</b>
  <label><input type="checkbox" class="show" value="soma" checked> soma</label>
  <label><input type="checkbox" class="show" value="dendrite" checked> dendrite</label>
  <label><input type="checkbox" class="show" value="spine" checked> spine</label>
  <label><input type="checkbox" class="show" value="unsure" checked> unsure</label>
 </div>
 <div class="row">
  <button class="plain" id="seeThrough">See-through</button>
  <button class="plain" id="sdfMode">Colour by thickness (SDF)</button>
  <button class="plain" id="undo">Undo <kbd>Z</kbd></button>
  <button class="plain" id="reset">Reset all</button>
 </div>
 <div class="counts" id="counts"></div>
 <div class="sub" id="layers"></div>
 <div class="sub" id="rule"></div>
 <div id="info">Hover over a part to see its details.</div>
 <div class="row">
  <button class="plain" id="download"><b>Download labels (JSON)</b></button>
  <label class="plain" style="padding:5px 8px;border:1px solid #d1d9e0;border-radius:6px;background:#fff;cursor:pointer">Load labels…<input type="file" id="load" accept=".json" hidden></label>
 </div>
 <div class="sub" id="loadMsg" style="color:#cf222e"></div>
 <p class="sub">Your labels are kept in this browser, so closing the tab keeps your work. Download the JSON to hand them back.</p>
 <b>Small "dendrite" parts</b> <span class="sub">(&lt; 1% of the surface; click a row to flash the part)</span>
 <table id="suspects"><thead><tr><th>part</th><th>now</th><th>faces</th><th>area %</th><th>med SDF</th><th>parent</th></tr></thead><tbody></tbody></table>
 <br><b>Changed</b>
 <table id="changed"><thead><tr><th>part</th><th>was</th><th>now</th></tr></thead><tbody></tbody></table>
</div>
<script>__PLOTLYJS__</script>
<script>
const FIG = __FIG__;
const META = __META__;
const CFG = __CONFIG__;
const N = CFG.nMesh, SDF = CFG.sdf, COLORS = CFG.colors;
const NP_COLOR = "#f783ac";  // D-28: spines with no points, when marked
const KEY = "neuromesh-labels:" + CFG.key;
const LABELS = ["soma","dendrite","spine","unsure"];
let labels = META.map(m => m.orig);
try { const s = JSON.parse(localStorage.getItem(KEY)||"null"); if (s && s.length===N) labels = s; } catch(e) {}
let brush = null, history = [], opacity = 1.0, sdfMode = false, focus = null;

// log10 SDF per face, sent as one byte per face over [cmin, cmax]
const FACELOG = META.map(m => {
  if (!m.faceLog) return null;
  const b = Uint8Array.from(atob(m.faceLog), c => c.charCodeAt(0)), out = new Float32Array(b.length);
  for (let k=0; k<b.length; k++) out[k] = SDF.cmin + b[k]/255*(SDF.cmax-SDF.cmin);
  return out;
});
function esc(s){ return String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function shade(hex, i){ // small per-part lightness variation, so neighbours of one label stay apart
  const n=parseInt(hex.slice(1),16); let r=n>>16,g=(n>>8)&255,b=n&255;
  const k=1+(((i*37)%11)-5)*0.035; r=Math.min(255,r*k|0); g=Math.min(255,g*k|0); b=Math.min(255,b*k|0);
  return `rgb(${r},${g},${b})`;
}
function colorOf(i){
  if (META[i].noPoints && labels[i]==="spine" && document.getElementById("npMark").checked) return NP_COLOR;
  const changed = labels[i]!==META[i].orig && document.getElementById("hilite").checked;
  return changed ? COLORS[labels[i]] : shade(COLORS[labels[i]], i);
}
const plotDiv = document.getElementById("plot");
Plotly.newPlot(plotDiv, FIG.data, FIG.layout, {displaylogo:false, scrollZoom:true, responsive:true});
function traceIndex(name){ return plotDiv.data.findIndex(t => t.name===name); }

function visibleOf(i){
  const on = new Set([...document.querySelectorAll(".show:checked")].map(c=>c.value));
  return on.has(labels[i]);
}
const _flat = {};
function flatIntensity(i){ return _flat[i] || (_flat[i] = new Float32Array(META[i].nFaces)); }
function solidScale(c){ return [[0,c],[1,c]]; }
// Plotly's 3D mesh keeps its intensity colours once set (restyling intensity to null does not repaint),
// so label mode also colours through intensity: 0 on every face and a one-colour scale in the label colour.
function restyleAll(){
  const idx=[...Array(N).keys()];
  const col = idx.map(colorOf);
  const upd = {color: col, visible: idx.map(visibleOf), opacity: idx.map(()=>opacity), intensitymode: idx.map(()=>"cell")};
  if (sdfMode) Object.assign(upd, {intensity: idx.map(i=>FACELOG[i]), colorscale: idx.map(()=>"Viridis"),
      cmin: idx.map(()=>SDF.cmin), cmax: idx.map(()=>SDF.cmax), showscale: idx.map(i=>i===barPart()),
      colorbar: idx.map(()=>({title:{text:"log10 SDF"}, len:0.6, x:0.98}))});
  else Object.assign(upd, {intensity: idx.map(flatIntensity), colorscale: col.map(solidScale),
      cmin: idx.map(()=>0), cmax: idx.map(()=>1), showscale: idx.map(()=>false)});
  Plotly.restyle(plotDiv, upd, idx);
  barOn = sdfMode ? barPart() : -1;
  renderSide(); renderCharts();
}
// the thickness colour bar sits on the first visible part, so hiding the soma does not hide it
let barOn = -1;
function barPart(){ for (let i=0; i<N; i++) if (visibleOf(i)) return i; return -1; }
function moveBar(){
  if (!sdfMode) return;
  const b = barPart(); if (b===barOn) return;
  const ids = [barOn, b].filter(i=>i>=0);
  Plotly.restyle(plotDiv, {showscale: ids.map(i=>i===b)}, ids); barOn = b;
}
function paint(i, c){ return {color:[c], colorscale:[sdfMode ? "Viridis" : solidScale(c)]}; }
function restyleOne(i){
  Plotly.restyle(plotDiv, {...paint(i, colorOf(i)), visible:[visibleOf(i)]}, [i]);
  moveBar(); renderSide(); renderCharts();
}

const histDiv=document.getElementById("hist"), scatDiv=document.getElementById("scatter");
function vline(x, dash){ return {type:"line", xref:"x", yref:"paper", x0:x, x1:x, y0:0, y1:1, line:{color:"#1f2328", width:1.5, dash}}; }
function vlabel(x, text, y){ return {x:Math.log10(x), y, xref:"x", yref:"paper", text, showarrow:false, xanchor:"left", font:{size:10}, bgcolor:"rgba(255,255,255,0.8)"}; }
function cutLines(withMerge){
  const shapes=[], ann=[];
  if (SDF && SDF.spineCut) { shapes.push(vline(SDF.spineCut,"solid")); ann.push(vlabel(SDF.spineCut, withMerge ? "spine cutoff (part median)" : "spine cutoff", 0.95)); }
  if (withMerge && SDF && SDF.mergeCut) { shapes.push(vline(SDF.mergeCut,"dot")); ann.push(vlabel(SDF.mergeCut,"merge cutoff",0.8)); }
  return [shapes, ann];
}
function renderCharts(){
  if (SDF) {
    const centers = SDF.bins.slice(0,-1).map((b,k)=>Math.sqrt(b*SDF.bins[k+1]));
    const widths = SDF.bins.slice(0,-1).map((b,k)=>SDF.bins[k+1]-b);
    const traces = LABELS.map(l => {
      const y = centers.map(()=>0);
      META.forEach((m,i)=>{ if(labels[i]===l && m.hist) m.hist.forEach((c,k)=>y[k]+=c); });
      return {type:"bar", x:centers, y, width:widths, name:l, marker:{color:COLORS[l]}, hovertemplate:`${l}: %{y} faces<br>SDF ≈ %{x:.3g}<extra></extra>`};
    }).filter(t=>t.y.some(v=>v>0));
    const [shapes, annotations] = cutLines(true);
    Plotly.react(histDiv, traces, {barmode:"stack", bargap:0, margin:{l:50,r:10,t:30,b:40},
      title:{text:"Thickness (SDF) of every face, stacked by current label", font:{size:12}, x:0.02},
      xaxis:{type:"log", title:{text:"SDF (thickness, normalised)", font:{size:11}}}, yaxis:{title:{text:"faces", font:{size:11}}},
      legend:{x:0.01, y:0.98, xanchor:"left", bgcolor:"rgba(255,255,255,0.8)", font:{size:10}}, shapes, annotations},
      {displaylogo:false, responsive:true});
  }
  const sc = LABELS.map(l => {
    const ms = META.filter((m,i)=>labels[i]===l);
    return {type:"scatter", mode:"markers", name:l, x:ms.map(m=>m.median), y:ms.map(m=>m.areaPct),
      customdata:ms.map(m=>m.id), text:ms.map(m=>`part ${m.id}: ${l}${l!==m.orig?" (was "+m.orig+")":""}${m.section?"<br>section "+esc(m.section):""}<br>${SDF?"median":"mean"} SDF ${m.median}<br>${m.areaPct}% of surface · ${m.faces} faces`),
      hoverinfo:"text", marker:{color:COLORS[l], size:ms.map(m=>m.id===focus?16:8), line:{width:ms.map(m=>m.id===focus?2:0.5), color:"#1f2328"}}};
  }).filter(t=>t.x.length);
  const [shapes, annotations] = cutLines(false);
  shapes.push({type:"line", xref:"paper", yref:"y", x0:0, x1:1, y0:2.5, y1:2.5, line:{color:"#1f2328", width:1, dash:"dot"}});
  annotations.push({xref:"paper", yref:"y", x:0.01, y:Math.log10(2.5), text:"2.5% size limit", showarrow:false, yanchor:"bottom", font:{size:10}});
  Plotly.react(scatDiv, sc, {margin:{l:55,r:10,t:30,b:40}, showlegend:false,
    title:{text:`Parts: ${SDF?"median":"mean"} thickness vs size (click a dot to find the part)`, font:{size:12}, x:0.02},
    xaxis:{type:"log", title:{text:`part ${SDF?"median":"mean"} SDF`, font:{size:11}}}, yaxis:{type:"log", title:{text:"% of surface", font:{size:11}}},
    shapes, annotations}, {displaylogo:false, responsive:true});
}
function save(){ try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch(e) {} }
function setLabel(i, lab){
  if (labels[i]===lab) return;
  history.push([i, labels[i]]); labels[i]=lab; save(); restyleOne(i);
}
function tag(l){ return `<span class="tag" style="background:${COLORS[l]||"#888"}">${esc(l)}</span>`; }
function parentText(m){ return m.parent===null||m.parent===undefined ? "none (root)" : m.parent+" ("+labels[m.parent]+")"; }
function renderSide(){
  const c={soma:0,dendrite:0,spine:0,unsure:0}; labels.forEach(l=>c[l]++);
  const nChanged = labels.filter((l,i)=>l!==META[i].orig).length;
  document.getElementById("counts").innerHTML =
    LABELS.map(l=>`${tag(l)} ${c[l]}`).join(" &nbsp;") + ` &nbsp;·&nbsp; <b>${nChanged}</b> changed`;
  const sus = META.filter(m=>m.orig==="dendrite" && m.areaPct<1).sort((a,b)=>a.areaPct-b.areaPct);
  document.querySelector("#suspects tbody").innerHTML = sus.map(m =>
    `<tr class="pick" data-i="${m.id}"><td>${m.id}</td><td>${tag(labels[m.id])}</td><td>${m.faces}</td><td>${m.areaPct}</td><td>${m.median}</td><td>${parentText(m)}</td></tr>`).join("");
  document.querySelector("#changed tbody").innerHTML = META.filter(m=>labels[m.id]!==m.orig).map(m =>
    `<tr class="pick" data-i="${m.id}"><td>${m.id}</td><td>${tag(m.orig)}</td><td>${tag(labels[m.id])}</td></tr>`).join("");
  document.querySelectorAll("tr.pick").forEach(tr => tr.onclick = () => flash(+tr.dataset.i));
}
function flash(i){
  focus = i; renderCharts();
  let k=0; const orig=colorOf(i);
  const t=setInterval(()=>{ const c=k%2?orig:"#ffd400"; Plotly.restyle(plotDiv,{color:[c], colorscale:[solidScale(c)], visible:[true]},[i]); if(++k>7){clearInterval(t); restyleOne(i);} },220);
  showInfo(i);
}
function showInfo(i){
  const m=META[i];
  let h = `<b>part ${m.id}</b> ${tag(labels[i])}${labels[i]!==m.orig?` (was ${tag(m.orig)})`:""}`;
  if (m.section) h += ` · section <b>${esc(m.section)}</b>${m.noPoints?" (no points on it)":""}`;
  h += `<br>${m.faces.toLocaleString()} faces · ${m.areaPct}% of surface · ${SDF?`median SDF ${m.median} (mean ${m.sdf})`:`mean SDF ${m.sdf}`}<br>`;
  h += `parent: ${parentText(m)}<br>children: ${m.children.length? m.children.map(c=>c+" ("+labels[c]+")").join(", "):"none"}`;
  if (m.points) h += `<br>annotated points on it: ${m.points.agree} of its own section, ${m.points.other} of another`;
  document.getElementById("info").innerHTML = h;
}

// brush buttons and keys
const bdiv=document.getElementById("brush");
// D-35: no label is selected at first, so clicks on the cell never relabel; a button toggles its label on and off
function setBrush(l){
  brush = l;
  [...bdiv.children].forEach((x,k)=>{ x.classList.toggle("on", LABELS[k]===brush); x.setAttribute("aria-pressed", LABELS[k]===brush); });
  document.getElementById("brushState").innerHTML = brush
    ? `Labelling: ${tag(brush)} (click a part to give it this label). Click the button again or press <kbd>Esc</kbd> to stop.`
    : "Not labelling: clicking a part only shows its details. Click a label to start labelling; click it again to stop.";
}
LABELS.forEach((l,k)=>{ const b=document.createElement("button"); b.textContent=`${k+1} ${l}`; b.style.background=COLORS[l];
  b.onclick=()=>setBrush(brush===l ? null : l); bdiv.appendChild(b); });
setBrush(null);
document.addEventListener("keydown", e=>{
  if (e.target.tagName==="INPUT") return;
  const k="1234".indexOf(e.key); if(k>=0) bdiv.children[k].click();
  if (e.key==="Escape") setBrush(null);
  if (e.key==="z"||e.key==="Z") document.getElementById("undo").click();
});
plotDiv.on("plotly_click", ev=>{ const p=ev.points&&ev.points[0]; if(!p||p.curveNumber>=N) return; if(brush) setLabel(p.curveNumber, brush); showInfo(p.curveNumber); });
plotDiv.on("plotly_hover", ev=>{ const p=ev.points&&ev.points[0]; if(p&&p.curveNumber<N) showInfo(p.curveNumber); });
if (SDF) {
  document.getElementById("sdfMode").onclick=e=>{ sdfMode=!sdfMode; e.target.textContent = sdfMode?"Colour by label":"Colour by thickness (SDF)"; restyleAll(); };
  if (SDF.rule) document.getElementById("rule").textContent = "Spine rule: " + SDF.rule;
} else {
  document.getElementById("sdfMode").classList.add("hidden");
  histDiv.classList.add("hidden");
}
document.getElementById("undo").onclick=()=>{ const h=history.pop(); if(!h) return; labels[h[0]]=h[1]; save(); restyleOne(h[0]); showInfo(h[0]); };
document.getElementById("reset").onclick=()=>{ if(!confirm("Reset every part to its original label?")) return; labels=META.map(m=>m.orig); history=[]; save(); restyleAll(); };
document.getElementById("seeThrough").onclick=e=>{ opacity = opacity===1?0.35:1; e.target.textContent = opacity===1?"See-through":"Solid"; restyleAll(); };
document.getElementById("hilite").onchange=restyleAll;
document.getElementById("npMark").onchange=restyleAll;
document.querySelectorAll(".show").forEach(c=>c.onchange=restyleAll);

// optional layers: hole markers, annotated points, section names
const layerNotes = [];
{ const hi = traceIndex("Holes (tunnels) in soma/dendrites");
  if (hi >= 0) {
    document.getElementById("holeLabelsRow").classList.remove("hidden");
    document.getElementById("holeLabels").onchange = e => Plotly.restyle(plotDiv, {mode: e.target.checked ? "markers+text" : "markers"}, [hi]);
  }
  if (CFG.holes !== null) layerNotes.push(CFG.holes ? `${CFG.holes} hole(s) found inside soma/dendrite parts (red rings).` : "No holes found inside soma/dendrite parts.");
}
{ const si = traceIndex("Section names");  // one name per part that carries an annotated section
  if (si >= 0) {
    document.getElementById("sectionRow").classList.remove("hidden");
    Plotly.restyle(plotDiv, {visible:false}, [si]);
    document.getElementById("sectionLabels").onchange = e => Plotly.restyle(plotDiv, {visible: e.target.checked}, [si]);
  }
  if (CFG.pointsUnplaced && !CFG.points) layerNotes.push(`This run's points.json was written before point positions were saved, so its ${CFG.pointsUnplaced} points cannot be drawn: rerun the partition to see them.`);
  if (CFG.points) layerNotes.push(`${CFG.points} annotated points: green on their own section, red on another, amber unresolved, grey not used. Click a legend entry to hide a group.`);
}
{ const np = META.filter(m=>m.noPoints).length;  // D-28: spines with no used point ("spine NP<n>")
  if (np) {
    document.getElementById("npRow").classList.remove("hidden");
    layerNotes.push(`${np} spine(s) hold no annotated point: named NP1, NP2, … (grey section names; tick "Mark spines with no points" to colour them pink).`);
  }
}
document.getElementById("layers").textContent = layerNotes.join(" ");

document.getElementById("download").onclick=()=>{
  const out={mesh:CFG.title, run:CFG.run, source_parts_json:CFG.source, created:new Date().toISOString(),
    counts:LABELS.reduce((o,l)=>(o[l]=labels.filter(x=>x===l).length,o),{}),
    parts:META.map(m=>({id:m.id, original:m.orig, label:labels[m.id], changed:labels[m.id]!==m.orig, section:m.section||null,
      faces:m.faces, area_pct:m.areaPct, mean_sdf:m.sdf, parent:m.parent}))};
  const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
  a.download="part_labels.json"; a.click();
};
document.getElementById("load").onchange=e=>{ const f=e.target.files[0]; if(!f) return; e.target.value="";
  const msg=document.getElementById("loadMsg"); msg.textContent="";
  f.text().then(t=>{
    let d; try { d=JSON.parse(t); } catch(err) { msg.textContent="That file is not a labels file (it is not JSON)."; return; }
    if (!d || !Array.isArray(d.parts)) { msg.textContent="That file is not a labels file (it has no list of parts)."; return; }
    if (d.run !== CFG.run && !confirm("These labels were made on a different run of the partition (its parts may not be the same ones). Load them anyway?")) return;
    const byId=new Map(), bad=[];
    d.parts.forEach(p=>{ if (p && LABELS.includes(p.label)) byId.set(p.id, p.label); else bad.push(p && p.id); });
    labels=META.map(m=>byId.get(m.id)||m.orig); history=[]; save(); restyleAll();
    if (bad.length) msg.textContent=`Skipped ${bad.length} part(s) with an unknown label; they keep the program's label.`;
  }); };
restyleAll();
// the scatter chart exists (and has .on) only once renderCharts has drawn it
scatDiv.on("plotly_click", ev=>{ const p=ev.points&&ev.points[0]; if(p) flash(p.customdata); });
</script></body></html>"""
