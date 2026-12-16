const variants = {slope: "Slope", focus: "Focus", direct: "Direct Focus"};
const keys = Object.keys(variants);
const byId = id => document.getElementById(id);
const plot = byId("plot");
const profile = byId("profile");
const ranges = {
  shadows: [60, 40], standard: [160, 120], hdr: [500, 360], full: [1600, 1200]
};
const state = {C: 105, J: 78, hue: 270, field: "off", ...Model.preset("reset")};
let axis, frame;

function select(group, value) {
  for (const button of document.querySelectorAll("[data-" + group + "]")) {
    button.setAttribute("aria-pressed", button.dataset[group] === value);
  }
}

function setView(view, preset = null) {
  state.view = {...view, c: Math.max(0, view.c)};
  select("view", preset);
  redraw();
}
function chooseView(name) {
  const [w, h] = ranges[name];
  setView({w, h, c: 0, j: state.J < 0 ? -h : 0}, name);
}
function fit() {
  const results = measurements();
  const xs = [state.C], ys = [state.J];
  for (const key of keys) {
    const r = results[key];
    xs.push(r.c);
    ys.push(r.j);
  }
  const w = Math.max(20, ...xs) * 1.2;
  const h = Math.max(20, ...ys.map(Math.abs)) * 1.2;
  setView({w, h, c: 0, j: state.J < 0 ? -h : 0});
}
function zoom(factor, anchor) {
  const v = state.view;
  const inView = axis && axis.inside(axis.x0, axis.y0);
  const center = anchor || (inView ? state : {C: v.c + v.w / 2, J: v.j + v.h / 2});
  const scale = clamp(factor, 1 / Math.min(v.w, v.h), 24000 / Math.max(v.w, v.h));
  setView({c: center.C + (v.c - center.C) * scale, j: center.J + (v.j - center.J) * scale,
    w: v.w * scale, h: v.h * scale});
}
function reveal() {
  const {view: v, C, J} = state;
  if (C < v.c || C > v.c + v.w || J < v.j || J > v.j + v.h) fit();
}

function kneeLimit(scope) {
  const group = state.linked ? keys : [scope];
  const largest = Math.max(...group.map(k => k === "slope" ?
    Math.abs(state[k].compressionSlope) : state[k].maximumSlope));
  return Model.limit(largest, spec.sliders.saturationKnee.max);
}

function limits(scope, name, ui) {
  const s = state[scope];
  if (name === "highlightSlopeTransition") return [s.shadowSlopeTransition + 1, ui.max];
  if (name === "shadowSlopeTransition") return [ui.min, s.highlightSlopeTransition - 1];
  if (name === "saturationKnee") return [ui.min, kneeLimit(scope)];
  if (name === "compressionSlope" || name === "maximumSlope") {
    const bound = Model.limit(s.saturationKnee, ui.max);
    return [Math.max(ui.min, -bound), bound];
  }
  return [ui.min, ui.max];
}

function linkControls() {
  state.slope.saturationKnee = Math.min(state.slope.saturationKnee, kneeLimit("slope"));
  for (const key of keys) {
    for (const name of shared) state[key][name] = state.slope[name];
  }
}

const controls = [];
function control(container, scope, name, shortName) {
  const ui = spec.sliders[name] || {label: "Hue", min: 0, max: 360, step: .1};
  const id = scope ? scope + "-" + name : name;
  const row = document.createElement("div");
  row.className = "control";
  const label = document.createElement("label");
  label.textContent = shortName || ui.label;
  label.htmlFor = id;
  row.title = ui.label;
  const range = document.createElement("input");
  const value = document.createElement("input");
  range.type = "range";
  range.id = id;
  value.type = "number";
  value.id = id + "-value";
  for (const field of [range, value]) {
    field.min = ui.min;
    field.max = ui.max;
    field.step = ui.step;
    field.setAttribute("aria-label", (scope || "") + " " + ui.label + (field === value ? " value" : ""));
  }
  row.append(label, range, value);
  container.append(row);
  function sync(force = false) {
    const val = scope ? state[scope][name] : state.hue;
    const [min, max] = limits(scope, name, ui);
    range.min = value.min = min;
    range.max = value.max = max;
    range.value = val;
    if (force || document.activeElement !== value) value.value = val.toFixed(Math.round(-Math.log10(ui.step)));
    const pct = v => (max === min ? 0 : (v - min) * 100 / (max - min));
    const origin = Math.max(0, min);
    range.style.setProperty("--lo", pct(Math.min(val, origin)) + "%");
    range.style.setProperty("--hi", pct(Math.max(val, origin)) + "%");
  }
  function update(raw) {
    range.value = raw;
    const val = range.valueAsNumber;
    if (scope) {
      state[scope][name] = val;
      if (state.linked && shared.includes(name)) linkControls();
      select("preset", null);
    } else state.hue = val;
    refresh();
  }
  range.oninput = () => update(range.value);
  value.oninput = () => {
    if (value.validity.valid && Number.isFinite(value.valueAsNumber)) update(value.value);
  };
  value.onchange = () => { if (Number.isFinite(value.valueAsNumber)) update(value.value); };
  value.onblur = () => sync(true);
  value.onkeydown = e => { if (e.key === "Enter") value.blur(); };
  controls.push(sync);
  return row;
}

const shared = ["saturationKnee", "chromaCompressionStrength"];
for (const [index, gamut] of spec.gamuts.entries()) byId("gamut").add(new Option(gamut.name, index));
byId("gamut").onchange = e => {
  state.gamut = Number(e.target.value);
  select("preset", null);
  refresh();
};
control(byId("hue-control"), "", "hue", "Hue (°)");
const shoulderGroups = {};
for (const scope of keys) {
  const group = document.createElement("div");
  const title = document.createElement("div");
  title.className = "mini-title";
  title.textContent = variants[scope];
  group.className = scope;
  group.append(title);
  shared.forEach(name => control(group, scope, name));
  byId("shoulders").append(group);
  shoulderGroups[scope] = group;
}
for (const name of ["compressionSlope", "shadowSlopeTransition", "highlightSlopeTransition"]) {
  control(byId("fixed"), "slope", name);
}
for (const scope of ["focus", "direct"]) {
  for (const name of ["maximumSlope", "focusDistance", "shadowSlopeTransition", "highlightSlopeTransition"]) {
    control(byId(scope + "-steering"), scope, name);
  }
  const prefix = scope === "direct" ? "directJ" : "focusJ";
  for (const angle of spec.anchors) {
    const row = control(byId(scope + "-anchors"), scope, prefix + angle, angle + "°");
    row.style.setProperty("--hue", "hsl(" + angle + " 73% 67%)");
  }
}

byId("link").onclick = () => {
  state.linked = !state.linked;
  if (state.linked) linkControls();
  select("preset", null);
  refresh();
};
function refresh() {
  for (const sync of controls) sync();
  byId("gamut").value = state.gamut;
  byId("link").setAttribute("aria-pressed", state.linked);
  byId("link").querySelector("span").textContent = state.linked ? "Linked" : "Independent";
  byId("link").title = state.linked ? "Adjust knee and strength independently" : "Use Slope strength and the closest safe Slope knee for all three";
  shoulderGroups.slope.className = state.linked ? "" : "slope";
  shoulderGroups.slope.firstChild.hidden = state.linked;
  shoulderGroups.focus.hidden = shoulderGroups.direct.hidden = state.linked;
  byId("constraint").textContent = state.linked ?
    "Linked knee ≤ " + num(kneeLimit("slope")) + " · |slope| × knee ≤ 0.90" :
    "Each variant keeps |slope| × knee ≤ 0.90";
  redraw();
}
for (const button of document.querySelectorAll("[data-preset]")) {
  button.onclick = () => {
    Object.assign(state, Model.preset(button.dataset.preset));
    select("preset", button.dataset.preset);
    refresh();
  };
}
for (const button of document.querySelectorAll("[data-view]")) {
  button.onclick = () => chooseView(button.dataset.view);
}
for (const button of document.querySelectorAll("[data-field]")) {
  button.onclick = () => {
    state.field = button.dataset.field;
    select("field", state.field);
    redraw();
  };
}
byId("zoom-in").onclick = () => zoom(.75);
byId("zoom-out").onclick = () => zoom(4 / 3);
byId("fit").onclick = fit;
byId("help").onclick = () => byId("guide").showModal();
byId("close").onclick = () => byId("guide").close();

function setProbe(C, J) {
  state.C = +clamp(C, 0, 10000).toFixed(5);
  state.J = +clamp(J, -10000, 10000).toFixed(5);
  redraw();
}
for (const [id, key] of [["chroma", "C"], ["lightness", "J"]]) {
  const input = byId(id);
  input.oninput = () => {
    if (!input.validity.valid || !Number.isFinite(input.valueAsNumber)) return;
    state[key] = input.valueAsNumber;
    reveal();
    redraw();
  };
  input.onblur = () => { input.value = state[key]; };
  input.onkeydown = e => { if (e.key === "Enter") input.blur(); };
}

function localPoint(event, canvas) {
  const rect = canvas.getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top];
}
let drag;
plot.onpointerdown = e => {
  if (!e.isPrimary || e.button !== 0) return;
  const [x, y] = localPoint(e, plot);
  const point = Math.hypot(x - axis.x0, y - axis.y0) <= 23;
  if (!point && !axis.inside(x, y)) return;
  plot.setPointerCapture(e.pointerId);
  drag = {point, x, y, axis, view: state.view, moved: false};
};
plot.onpointermove = e => {
  const [x, y] = localPoint(e, plot);
  if (!drag || !plot.hasPointerCapture(e.pointerId)) {
    plot.style.cursor = Math.hypot(x - axis.x0, y - axis.y0) <= 23 ? "grab" : "crosshair";
    return;
  }
  if (Math.hypot(x - drag.x, y - drag.y) > 3) drag.moved = true;
  if (!drag.moved) return;
  plot.style.cursor = "grabbing";
  const {view, axis: a} = drag;
  if (drag.point) {
    const p = a.coords(x, y);
    setProbe(clamp(p.C, view.c, view.c + view.w), clamp(p.J, view.j, view.j + view.h));
  } else {
    setView({...view, c: view.c - (x - drag.x) * view.w / a.w, j: view.j + (y - drag.y) * view.h / a.h});
  }
};
plot.onpointerup = e => {
  if (!drag || !plot.hasPointerCapture(e.pointerId)) return;
  if (!drag.point && !drag.moved) {
    const p = drag.axis.coords(drag.x, drag.y);
    setProbe(p.C, p.J);
  }
  drag = null;
  plot.style.cursor = "crosshair";
};
plot.onlostpointercapture = () => { drag = null; };
plot.onwheel = e => {
  const [x, y] = localPoint(e, plot);
  if (!axis.inside(x, y)) return;
  e.preventDefault();
  zoom(Math.exp(clamp(e.deltaY * .002, -.35, .35)), axis.coords(x, y));
};
plot.onkeydown = e => {
  const movement = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]}[e.key];
  if (!movement) return;
  e.preventDefault();
  const d = e.shiftKey ? 10 : 1;
  setProbe(state.C + d * movement[0], state.J + d * movement[1]);
  reveal();
};
function profileHue(e) {
  state.hue = Math.round(clamp((localPoint(e, profile)[0] - 8) / (profile.clientWidth - 16), 0, 1) * 3600) / 10;
  refresh();
}
profile.onpointerdown = e => { profile.setPointerCapture(e.pointerId); profileHue(e); };
profile.onpointermove = e => { if (profile.hasPointerCapture(e.pointerId)) profileHue(e); };

function measurements() {
  const focal = Model.focalPoint(state.gamut, state.hue, state.focus);
  const direct = Model.directPoint(state.hue, state.direct);
  const points = {slope: null, focus: focal, direct};
  const results = {points};
  for (const key of keys) results[key] = Model.evaluate(state.C, state.J, state[key], points[key]);
  return results;
}
const tableRows = {};
const headers = [...document.querySelectorAll("#values th")];
for (const key of keys) {
  const row = byId("metrics").insertRow();
  row.className = key;
  tableRows[key] = headers.map((header, i) => {
    const cell = row.insertCell();
    if (i > 0) cell.dataset.label = header.textContent;
    return cell;
  });
}

function render() {
  frame = null;
  const {C, J, hue} = state;
  const result = measurements();
  axis = renderPlot(plot, state, result);
  renderProfile(profile, state, result.points);
  for (const [id, v] of [["chroma", C], ["lightness", J]]) {
    if (document.activeElement !== byId(id)) byId(id).value = v;
  }
  byId("input-readout").textContent = "C " + num(C) + "   ·   Jₐ " + num(J) + "   ·   " + num(hue, 1) + "°";
  for (const [key, name] of Object.entries(variants)) {
    const r = result[key];
    const cells = [name, num(r.c), num(r.j), num(r.removed), signed(r.change, 2), signed(r.local, 3),
      r.effective === null ? "—" : signed(r.effective, 3),
      num(r.knee.c) + ", " + num(r.knee.j)];
    cells.forEach((v, i) => { tableRows[key][i].textContent = v; });
  }
  const f = result.points.focus;
  byId("direct-j").textContent = num(result.points.direct.F);
  byId("direct-slope").textContent = signed(result.direct.axisSlope, 3);
  byId("cusp").textContent = num(f.cusp);
  byId("adjusted").textContent = num(f.F);
  byId("axis-slope").textContent = signed(result.focus.axisSlope, 3);
  const off = keys.every(k => !state[k].chromaCompressionStrength);
  const active = keys.some(k => result[k].removed > 0);
  const status = byId("state");
  status.textContent = off ? "Compression off" : active ? "Compressing" : "Below knee";
  status.classList.toggle("active", active);
  let hint = "Drag the input point to compare all three paths.";
  if (Math.abs(J) >= spec.white || J === 0) hint = "All paths are horizontal at black and at or above cube white.";
  if (off) hint = "Dashed lines preview the paths. Raise Strength or select Matched Compression.";
  if (state.field !== "off" && !state[state.field].chromaCompressionStrength) {
    hint = "Raise Strength to see the " + variants[state.field] + " vector field.";
  }
  if (!axis.inside(axis.x0, axis.y0)) hint = "Input outside view. Click the plot or use the fit button.";
  byId("hint").textContent = hint;
}
function redraw() {
  if (!frame) frame = requestAnimationFrame(render);
}
select("field", "off");
select("preset", "reset");
chooseView("standard");
refresh();
new ResizeObserver(redraw).observe(plot);
new ResizeObserver(redraw).observe(profile);
