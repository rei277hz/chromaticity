import "./style.css";
import { StageDiagrams } from "./stage_diagrams";
import { GAMUTS, LOGC3_MAX, LOGC3_MIN, TRANSFERS, type Action, type Backend, type Codec, type Control, type CubeInfo, type FitProgress, type Gamut, type Request, type Response, type Side, type Transfer } from "./wasm_bridge";

function byId<T extends HTMLElement>(id: string) { return document.getElementById(id) as T; }
const cubeInput = byId<HTMLInputElement>("cube-input");
const loadButton = byId<HTMLButtonElement>("load-button");
const fileName = byId("file-name");
const fileDetails = byId("file-details");
const fitButton = byId<HTMLButtonElement>("fit-button");
const cancelButton = byId<HTMLButtonElement>("cancel-button");
const exportButton = byId<HTMLButtonElement>("export-button");
const resetButton = byId<HTMLButtonElement>("reset-button");
const message = byId("message");
const engineBadge = byId("engine-badge");
const renderStatus = byId("render-status");
const gradePage = byId("grade-page");
const gradePagination = byId("grade-pagination");
const controlsRoot = byId("control-groups");
const fitStatus = byId("fit-status");
const fitPercent = byId("fit-percent");
const progressBar = byId("fit-progress");
const progressTrack = progressBar.parentElement!;
const pageButtons = [...document.querySelectorAll<HTMLButtonElement>("[data-page-tab]")];
const pagePanels = [...document.querySelectorAll<HTMLElement>("[data-page-panel]")];
const setupButtons = [...document.querySelectorAll<HTMLButtonElement>("[data-setup-tab]")];
const setupPanels = [...document.querySelectorAll<HTMLElement>("[data-setup-panel]")];
const diagramCards = [...document.querySelectorAll<HTMLElement>("[data-diagram]")];
const diagramsPanel = byId("diagrams-panel");
const diagramToggle = byId<HTMLButtonElement>("diagram-toggle");
const gradeStage = byId<HTMLSelectElement>("grade-stage");
const gradePrev = byId<HTMLButtonElement>("grade-prev");
const gradeNext = byId<HTMLButtonElement>("grade-next");
const gradePageNumber = byId<HTMLOutputElement>("grade-page-number");
const shell = document.querySelector<HTMLElement>(".app-shell")!;
const rangeNotice = byId("range-notice");
const workingSize = byId<HTMLSelectElement>("working-size");
const outputSize = byId<HTMLSelectElement>("output-size");
const resolutionDetails = byId("resolution-details");
const viewportPanel = document.querySelector<HTMLElement>(".viewport-panel")!;
const viewport = byId<HTMLCanvasElement>("ucs-viewport");
const vectorField = byId<HTMLInputElement>("vector-field");
const viewportReset = byId<HTMLButtonElement>("viewport-reset");
const worker = new Worker(new URL("./fit_worker.ts", import.meta.url), { type: "module" });

let initialized = false;
let loadedName: string | null = null;
let revision = 0;
let sequence = 0;
let uploadSequence = 0;
let latestControls: Control[] = [];
let activeFit: { id: number; state: "running" | "cancelling" | "publishing" } | null = null;
let renderRequest: number | null = null;
let pendingEditFrame = 0;
let loadRequest: number | null = null;
let gradePending = false;
let viewportPoints: Float32Array = new Float32Array(0);
let viewportFailed = false;
let viewportYaw = -0.65;
let viewportPitch = 0.45;
let viewportZoom = 1;
let viewportDrag: { id: number; x: number; y: number } | null = null;
const viewportPointers = new Map<number, { x: number; y: number }>();
let viewportPinchDistance: number | null = null;
let gradeAnchor = 0;
let gradeView: "controls" | "diagram" = "controls";
const pendingEdits = new Map<number, number>();
const controlRows = new Map<number, { row: HTMLElement; range: HTMLInputElement; number: HTMLInputElement; meta: Control }>();

function send(action: Action) {
  const id = ++sequence;
  worker.postMessage({ ...action, id, revision } satisfies Request);
  return id;
}

function status(text: string, error = false) {
  if (message.textContent !== text) message.textContent = text;
  message.classList.toggle("error-message", error);
}

function drawViewport() {
  const bounds = viewport.getBoundingClientRect();
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(bounds.width * dpr));
  const height = Math.max(1, Math.round(bounds.height * dpr));
  if (viewport.width !== width || viewport.height !== height) { viewport.width = width; viewport.height = height; }
  const context = viewport.getContext("2d");
  if (!context) return;
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, bounds.width, bounds.height);
  context.fillStyle = viewportFailed ? "#ff00ff" : "#101319";
  context.fillRect(0, 0, bounds.width, bounds.height);
  if (viewportPoints.length < 6) {
    delete viewport.dataset.pointCount;
    context.fillStyle = viewportFailed ? "#101319" : "#a0a8b5";
    context.font = "12px system-ui, sans-serif";
    context.textAlign = "center";
    context.fillText(viewportFailed ? "Viewport render failed" : "Waiting for LUT preview", bounds.width / 2, bounds.height / 2);
    return;
  }
  viewport.dataset.pointCount = String(viewportPoints.length / 6);
  viewport.dataset.yaw = String(viewportYaw);
  viewport.dataset.zoom = String(viewportZoom);
  const points: Array<{ source: [number, number, number]; destination: [number, number, number] }> = [];
  for (let i = 0; i + 5 < viewportPoints.length; i += 6) {
    const source = [viewportPoints[i], viewportPoints[i + 1], viewportPoints[i + 2]] as [number, number, number];
    const destination = [viewportPoints[i + 3], viewportPoints[i + 4], viewportPoints[i + 5]] as [number, number, number];
    points.push({ source, destination });
  }
  // Frame both sets, even when the entire LUT maps to a single color.
  const low = [0, 1, 2].map(axis => Math.min(...points.map(p => Math.min(p.source[axis], p.destination[axis]))));
  const high = [0, 1, 2].map(axis => Math.max(...points.map(p => Math.max(p.source[axis], p.destination[axis]))));
  const center = low.map((value, axis) => (value + high[axis]) * 0.5) as [number, number, number];
  const radius = (point: number[]) => Math.hypot(...point.map((value, axis) => value - center[axis]));
  const span = Math.max(...points.map(p => Math.max(radius(p.source), radius(p.destination))), 1e-6);
  const project = (point: [number, number, number]) => project3d(point.map((value, axis) => (value - center[axis]) / span) as [number, number, number], bounds.width, bounds.height);
  context.font = "11px system-ui, sans-serif";
  context.textAlign = "left";
  const origin = project(center);
  for (let axis = 0; axis < 3; axis += 1) {
    const end = [...center]; end[axis] += span * 0.9;
    const [x1, y1] = project(end as [number, number, number]);
    context.strokeStyle = ["#e5a5a5", "#a7c9a8", "#a6b9e2"][axis];
    context.lineWidth = 1.25;
    context.beginPath(); context.moveTo(origin[0], origin[1]); context.lineTo(x1, y1); context.stroke();
    context.fillStyle = context.strokeStyle;
    context.fillText(["J′", "a′", "b′"][axis], x1 + 4, y1 - 3);
  }
  const sorted = points.map(point => ({ ...point, sourceScreen: project(point.source), destinationScreen: project(point.destination) })).sort((a, b) => a.destinationScreen[2] - b.destinationScreen[2]);
  for (const point of sorted) {
    const [sx, sy] = point.sourceScreen; const [dx, dy] = point.destinationScreen;
    if (vectorField.checked && Math.hypot(dx - sx, dy - sy) > 2) {
      context.strokeStyle = "rgba(224,230,240,.34)"; context.lineWidth = 0.8;
      context.beginPath(); context.moveTo(sx, sy); context.lineTo(dx, dy); context.stroke();
      const angle = Math.atan2(dy - sy, dx - sx);
      context.beginPath(); context.moveTo(dx, dy); context.lineTo(dx - 5 * Math.cos(angle - 0.45), dy - 5 * Math.sin(angle - 0.45)); context.lineTo(dx - 5 * Math.cos(angle + 0.45), dy - 5 * Math.sin(angle + 0.45)); context.closePath(); context.fillStyle = "rgba(224,230,240,.62)"; context.fill();
    }
    context.beginPath(); context.arc(sx, sy, 2.1, 0, Math.PI * 2); context.strokeStyle = "#c1c9d5"; context.lineWidth = 1; context.stroke();
    context.beginPath(); context.arc(dx, dy, 2.5, 0, Math.PI * 2); context.fillStyle = pointColor(point.destination); context.fill();
  }
  function project3d(point: [number, number, number], w: number, h: number): [number, number, number] {
    const cy = Math.cos(viewportYaw); const sy = Math.sin(viewportYaw);
    const cp = Math.cos(viewportPitch); const sp = Math.sin(viewportPitch);
    const x = point[1] * cy - point[2] * sy;
    const z = point[1] * sy + point[2] * cy;
    const y = point[0] * cp - z * sp;
    const depth = point[0] * sp + z * cp;
    const s = Math.min(w, h) * 0.42 * viewportZoom;
    return [w / 2 + x * s, h / 2 - y * s, depth];
  }
  function pointColor(point: [number, number, number]) {
    const chroma = Math.hypot(point[1], point[2]);
    if (chroma < 1e-5) return "#9ea4ad";
    const hue = (Math.atan2(point[2], point[1]) * 180 / Math.PI + 360) % 360;
    const lightness = Math.max(32, Math.min(75, 48 + point[0] * 0.11));
    const saturation = Math.max(16, Math.min(76, chroma * 1.4));
    return `hsl(${hue} ${saturation}% ${lightness}%)`;
  }
}

function setBusyControls() {
  const locked = !initialized || activeFit !== null || loadRequest !== null;
  const pending = gradePending || pendingEdits.size > 0;
  fitButton.disabled = loadedName === null || locked || pending;
  cancelButton.disabled = activeFit?.state !== "running";
  exportButton.disabled = locked || pending;
  loadButton.disabled = !initialized || activeFit?.state === "publishing";
  workingSize.disabled = loadedName === null || locked;
  outputSize.disabled = locked;
  resetButton.disabled = locked;
  for (const entry of Object.values(codecFields)) {
    entry.gamut.disabled = locked; entry.transfer.disabled = locked; entry.ei.disabled = locked;
  }
  for (const row of controlRows.values()) { row.range.disabled = locked; row.number.disabled = locked; }
}

function formatRange(values: [number, number, number]) {
  return values.map((value, channel) => `${["R", "G", "B"][channel]} ${Number(value.toPrecision(5))}`).join(" · ");
}

function invalidateRender() {
  renderRequest = null;
  renderStatus.dataset.targetRevision = String(revision);
  viewportPanel.setAttribute("aria-busy", "true");
  renderStatus.textContent = "Updating preview…";
  setBusyControls();
}

// The worker sends authoritative controls before we request their preview.
// An edit can supersede the reply even before the next animation frame.
function requestRender() {
  if (pendingEdits.size === 0) renderRequest = send({ type: "render" });
}

function changeGrade(action: Action) {
  revision += 1;
  gradePending = true;
  invalidateRender();
  if (message.classList.contains("error-message")) status("Grade settings updated.");
  send(action);
}

function renderError(text: string) {
  renderRequest = null;
  viewportPoints = new Float32Array(0);
  viewportFailed = true;
  delete renderStatus.dataset.renderRevision;
  viewportPanel.setAttribute("aria-busy", "false");
  drawViewport();
  updateDiagrams();
  renderStatus.textContent = "Grade render failed";
  status(text, true);
  setBusyControls();
}

function updateFit(progress: number, label: string, indeterminate = false) {
  const percent = Math.round(Math.max(0, Math.min(progress, 1)) * 100);
  fitStatus.textContent = label;
  fitPercent.textContent = indeterminate ? "…" : `${percent}%`;
  progressTrack.classList.toggle("indeterminate", indeterminate);
  progressBar.style.width = indeterminate ? "32%" : `${percent}%`;
  if (indeterminate) progressTrack.removeAttribute("aria-valuenow");
  else progressTrack.setAttribute("aria-valuenow", String(percent));
}

function updateFitStage(fit: FitProgress, backend: Backend) {
  const step = Math.min(fit.step + 1, fit.max_steps);
  const names: Record<FitProgress["phase"], string> = {
    preparing: `Preparing ${workingSize.value}³ grid`,
    gpu_setup: "Starting WebGPU",
    initial: "Scoring reset",
    gradient: "Gradient",
    search: "Line search",
    gpu_verify: "Checking GPU result",
    done: "Finishing fit",
  };
  const indeterminate = fit.phase_progress === null;
  const phasePercent = fit.phase_progress ?? 0;
  const backendName = backend === "webgpu" ? "WebGPU" : "WASM CPU";
  const label = fit.phase === "preparing" || fit.phase === "gpu_setup"
    ? names[fit.phase] : `${backendName} · ${names[fit.phase]}`;
  updateFit(phasePercent, label, indeterminate);
  status(fit.phase === "gradient" || fit.phase === "search"
    ? `Fitting from reset · step ${step}/${fit.max_steps}` : "Fitting once from the reset Grade.");
}

function lossLabel(loss: number | null) {
  return typeof loss === "number" && Number.isFinite(loss) ? `Fit complete · mean ΔE² ${loss.toPrecision(4)}` : "Fit complete";
}

function sourceDescription(info: CubeInfo) {
  const parts: string[] = [];
  if (info.source_1d_size !== null) parts.push(`1D ${info.source_1d_size}`);
  if (info.source_size !== null) parts.push(`${info.source_size}³`);
  return parts.length ? `${parts.join(" + ")} source` : "1D flattened";
}

function updateDiagrams() {
  if (gradePage.hidden || diagramsPanel.hidden) return;
  diagrams.update(latestControls.map(control => ({ ...control, value: pendingEdits.get(control.index) ?? control.value })), viewportPoints);
}

const codecFields = Object.fromEntries((['input', 'output'] as const).map(side => [side, {
  gamut: byId<HTMLSelectElement>(`${side}-gamut`), transfer: byId<HTMLSelectElement>(`${side}-transfer`),
  ei: byId<HTMLInputElement>(`${side}-ei`), readout: byId<HTMLOutputElement>(`${side}-ei-value`),
  wrapper: byId(`${side}-ei-wrap`), warning: byId(`${side}-warning`),
}])) as Record<Side, { gamut: HTMLSelectElement; transfer: HTMLSelectElement; ei: HTMLInputElement; readout: HTMLOutputElement; wrapper: HTMLElement; warning: HTMLElement }>;

function readCodec(side: Side): Codec {
  const { gamut, transfer, ei } = codecFields[side];
  return { gamut: gamut.value as Gamut, transfer: transfer.value as Transfer, eiStops: ["S-Log3", "ARRI LogC3"].includes(transfer.value) ? Number(ei.value) : 0 };
}

function updateCodec(side: Side, sendChange: boolean) {
  const fields = codecFields[side];
  const camera = ["S-Log3", "ARRI LogC3"].includes(fields.transfer.value);
  const logc = fields.transfer.value === "ARRI LogC3";
  const min = logc ? LOGC3_MIN : -3;
  const max = logc ? LOGC3_MAX : 3;
  const old = Number(fields.ei.value);
  fields.ei.min = String(min); fields.ei.max = String(max); fields.ei.step = "any";
  fields.ei.value = String(Math.min(max, Math.max(min, old)));
  fields.wrapper.hidden = !camera;
  const codec = readCodec(side);
  const value = codec.eiStops;
  fields.readout.value = `EI ${Math.round(800 * 2 ** value)} (${value >= 0 ? "+" : ""}${value.toFixed(2)} stops)`;
  const standard: Partial<Record<Transfer, readonly Gamut[]>> = {
    "S-Log3": ["Sony S-Gamut3", "Sony S-Gamut3.Cine"], "ARRI LogC3": ["ARRI Wide Gamut 3"],
    "DaVinci Intermediate": ["DaVinci Wide Gamut"], ACEScct: ["ACES AP1"],
  };
  const pair = standard[codec.transfer];
  fields.warning.hidden = !pair || pair.includes(codec.gamut);
  if (sendChange) {
    flushEdits();
    updateFit(0, "Codec changed · ready to refit");
    changeGrade({ type: "codec", side, codec });
  }
}

for (const side of ["input", "output"] as const) {
  const fields = codecFields[side];
  for (const gamut of GAMUTS) fields.gamut.add(new Option(gamut, gamut));
  for (const transfer of TRANSFERS) fields.transfer.add(new Option(transfer, transfer));
  fields.gamut.value = "Rec.709";
  fields.transfer.value = side === "input" ? "Cineon" : "Gamma 2.4";
  fields.gamut.addEventListener("change", () => updateCodec(side, true));
  fields.transfer.addEventListener("change", () => updateCodec(side, true));
  fields.ei.addEventListener("input", () => updateCodec(side, false));
  fields.ei.addEventListener("change", () => updateCodec(side, true));
  updateCodec(side, false);
}

function title(name: string) {
  return name.replace(/^warp_|^toning_/, "").replace(/_ev$/, " EV").replace(/_/g, " ").replace(/\b\w/g, char => char.toUpperCase()).replace(/^Cr /, "CR ").replace(/^Yb /, "YB ");
}

function unit(name: string) {
  if (name === "exposure" || name.includes("_stops") || name.includes("midpoint_density")) return "EV";
  if (name.includes("midpoint_hue")) return "%";
  if (name.includes("hue") || name.includes("heading")) return "°";
  if (name.includes("radial_density") || name.endsWith("_spread")) return "%";
  return "";
}

function numeric(value: number) { return Number(value.toPrecision(7)).toString(); }

function updateSliderFill(range: HTMLInputElement, control: Control, value: number) {
  const span = control.max - control.min;
  const fraction = span > 0 ? (value - control.min) / span : 0;
  range.style.setProperty("--fill", `${Math.max(0, Math.min(100, 100 * fraction))}%`);
}

function flushEdits() {
  if (pendingEditFrame) cancelAnimationFrame(pendingEditFrame);
  pendingEditFrame = 0;
  if (!pendingEdits.size) return;
  const edits = [...pendingEdits].map(([index, value]) => ({ index, value }));
  pendingEdits.clear();
  updateFit(0, "Settings edited");
  changeGrade({ type: "edit", edits });
}

function queueEdits(edits: Array<{ index: number; value: number }>) {
  if (!initialized || activeFit !== null || loadRequest !== null) return;
  for (const entry of edits) {
    const row = controlRows.get(entry.index);
    if (!row || !Number.isFinite(entry.value)) continue;
    const value = Math.max(row.meta.min, Math.min(row.meta.max, entry.value));
    pendingEdits.set(entry.index, value);
    row.range.value = String(value);
    updateSliderFill(row.range, row.meta, value);
    row.number.value = numeric(value);
  }
  if (!pendingEdits.size) return;
  invalidateRender();
  updateDiagrams();
  if (!pendingEditFrame) pendingEditFrame = requestAnimationFrame(flushEdits);
}

function showPage(page: string) {
  if (pagePanels.some(panel => !panel.hidden && panel.dataset.pagePanel !== page)) diagrams.cancelDrag();
  for (const button of pageButtons) {
    if (button.dataset.pageTab === page) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  }
  for (const panel of pagePanels) panel.hidden = panel.dataset.pagePanel !== page;
  if (page === "grade") showGradePage();
}

function diagramName(stage: string) {
  if (stage === "Warp") return "warp";
  if (["Tone", "Toning", "Black Level"].includes(stage)) return "tone";
  if (stage === "Linear") return "linear";
  return null;
}

function gradeBatch() {
  const controls = latestControls.filter(control => control.stage === gradeStage.value);
  const rowHeight = Number.parseFloat(getComputedStyle(controlsRoot).getPropertyValue("--control-row"));
  const size = Math.max(1, Math.floor(controlsRoot.clientHeight / rowHeight));
  const pages = Math.max(1, Math.ceil(controls.length / size));
  const page = Math.min(pages - 1, Math.floor(gradeAnchor / size));
  return { controls, size, page, pages };
}

function showGradePage() {
  const name = diagramName(gradeStage.value);
  if (!name) gradeView = "controls";
  const showingDiagram = gradeView === "diagram";
  diagramToggle.hidden = !name;
  diagramToggle.setAttribute("aria-pressed", String(showingDiagram));
  diagramToggle.textContent = showingDiagram ? "Show sliders" : "Show diagram";
  controlsRoot.hidden = gradePagination.hidden = showingDiagram;
  diagramsPanel.hidden = !showingDiagram;
  for (const card of diagramCards) card.hidden = card.dataset.diagram !== name;
  if (showingDiagram) {
    updateDiagrams();
    return;
  }
  const { controls, size, page, pages } = gradeBatch();
  const shown = new Set(controls.slice(page * size, (page + 1) * size).map(control => control.index));
  for (const [index, entry] of controlRows) entry.row.hidden = !shown.has(index);
  gradePrev.disabled = page === 0;
  gradeNext.disabled = page + 1 >= pages;
  const pageText = `${page + 1} / ${pages}`;
  if (gradePageNumber.value !== pageText) gradePageNumber.value = pageText;
}

function focusControl(index: number, touch: boolean) {
  const entry = controlRows.get(index);
  if (!entry) return;
  gradeStage.value = entry.meta.stage;
  gradeAnchor = latestControls.filter(control => control.stage === entry.meta.stage).findIndex(control => control.index === index);
  gradeView = "controls";
  showGradePage();
  gradePage.scrollTop = 0;
  (touch ? entry.range : entry.number).focus({ preventScroll: true });
}

const diagrams = new StageDiagrams({ edit: queueEdits, focus: focusControl });

function showControls(controls: Control[]) {
  latestControls = controls;
  const same = controls.length === controlRows.size && controls.every(control => controlRows.get(control.index)?.meta.name === control.name);
  if (!same) {
    const stages = [...new Set(controls.map(control => control.stage))];
    const stage = gradeStage.value;
    gradeStage.replaceChildren(...stages.map(name => new Option(name, name)));
    gradeStage.value = stages.includes(stage) ? stage : stages[0];
    gradeStage.disabled = !stages.length;
    if (gradeStage.value !== stage) gradeAnchor = 0;
    controlsRoot.replaceChildren(); controlRows.clear();
    for (const control of controls) {
      const label = title(control.name);
      const row = document.createElement("div"); row.className = "control"; row.hidden = true;
      const text = document.createElement("label"); text.textContent = label; text.title = label; text.htmlFor = `number-${control.index}`;
      const range = document.createElement("input"); range.type = "range"; range.className = "value-slider";
      // EV bounds come from nits and seldom fall on an exact multiple of the step.
      range.step = control.name.endsWith("_ev") ? "any" : String(control.step);
      const number = document.createElement("input"); number.type = "number"; number.step = "any"; number.inputMode = "decimal"; number.id = text.htmlFor;
      const suffix = unit(control.name);
      range.setAttribute("aria-label", `${label}${suffix ? ` (${suffix})` : ""}`);
      range.min = number.min = String(control.min); range.max = number.max = String(control.max);
      number.title = suffix ? `${label} (${suffix})` : label;
      number.addEventListener("change", () => { if (number.value.trim() && Number.isFinite(Number(number.value))) queueEdits([{ index: control.index, value: Number(number.value) }]); else number.value = numeric(controlRows.get(control.index)!.meta.value); });
      range.addEventListener("input", () => queueEdits([{ index: control.index, value: Number(range.value) }]));
      row.append(text, range, number); controlsRoot.append(row);
      controlRows.set(control.index, { row, range, number, meta: control });
    }
    showGradePage();
  }
  for (const control of controls) {
    const row = controlRows.get(control.index)!;
    row.meta = control;
    row.range.min = row.number.min = String(control.min);
    row.range.max = row.number.max = String(control.max);
    const value = pendingEdits.get(control.index) ?? control.value;
    row.range.value = String(value);
    updateSliderFill(row.range, control, value);
    if (document.activeElement !== row.number || Number(row.number.value) !== value) row.number.value = numeric(value);
  }
  updateDiagrams();
  setBusyControls();
}

function download(contents: string) {
  const blob = new Blob([contents], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${loadedName?.replace(/\.cube$/i, "") || "LUT"}-repaired.cube`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

function response(event: MessageEvent<Response>) {
  const data = event.data;
  if (data.type === "ready") {
    initialized = true;
    renderStatus.dataset.targetRevision = String(revision);
    engineBadge.textContent = "WASM ready";
    engineBadge.dataset.state = "ready";
    showControls(data.controls);
    requestRender();
    return;
  }
  if (data.type === "error" && data.operation === "init") {
    engineBadge.textContent = "Engine unavailable"; engineBadge.dataset.state = "error";
    renderError(data.message);
    return;
  }
  if (data.revision !== revision) return;
  if (data.type === "rendered" || (data.type === "error" && data.operation === "render")) {
    if (data.id !== renderRequest || pendingEdits.size) return;
    renderRequest = null;
  }
  switch (data.type) {
    case "loaded":
      if (data.id !== loadRequest) return;
      loadRequest = null;
      gradePending = false;
      loadedName = data.name;
      fileName.textContent = data.name;
      workingSize.value = String(data.info.size);
      outputSize.value = String(data.info.output_size);
      fileDetails.textContent = `${sourceDescription(data.info)} · working ${data.info.size}³ · input ${formatRange(data.info.range_min)}–${formatRange(data.info.range_max)}`;
      resolutionDetails.textContent = `Working ${data.info.size}³ · output ${data.info.output_size}³ · ${data.info.rows.toLocaleString()} working vertices`;
      rangeNotice.hidden = !data.info.assumed_range && !data.info.video_in && !data.info.video_out;
      rangeNotice.textContent = [
        data.info.assumed_range ? "No input range was declared. The editor uses 0 to 1." : "",
        data.info.video_in || data.info.video_out ? "Video-range flags are preserved as metadata. The editor does not apply their conversion." : "",
      ].filter(Boolean).join(" ");
      showControls(data.controls);
      updateFit(0, "Ready to fit"); status("LUT loaded. Fit the controls or start editing.");
      requestRender();
      break;
    case "resolution":
      workingSize.value = String(data.info.working_size);
      outputSize.value = String(data.info.output_size);
      resolutionDetails.textContent = `Working ${data.info.working_size}³ · output ${data.info.output_size}³ · ${data.info.working_rows.toLocaleString()} working vertices`;
      if (data.kind === "working") {
        updateFit(0, "Working grid changed · ready to refit");
        status("Working grid changed. Fit the controls or continue editing.");
        gradePending = false;
        setBusyControls();
        requestRender();
      } else status(`Output grid set to ${data.info.output_size}³.`);
      break;
    case "controls":
      gradePending = false;
      showControls(data.controls);
      if (data.loss !== null) updateFit(1, lossLabel(data.loss));
      setBusyControls();
      requestRender();
      break;
    case "edit-rejected":
      gradePending = false;
      showControls(data.controls);
      updateFit(data.loss === null ? 0 : 1, data.loss === null ? "Edit rejected" : lossLabel(data.loss));
      status(data.message, true);
      setBusyControls();
      requestRender();
      break;
    case "progress":
      if (data.id === activeFit?.id && activeFit.state === "running") {
        updateFitStage(data.fit, data.backend);
      }
      break;
    case "fit-ready":
      if (data.id === activeFit?.id && activeFit.state === "running") {
        activeFit.state = "publishing";
        updateFit(0, "Applying fit", true);
        setBusyControls();
        send({ type: "publish-fit", fitId: activeFit.id });
      }
      break;
    case "fitted":
      if (data.id !== activeFit?.id || activeFit.state !== "publishing") return;
      activeFit = null; showControls(data.controls);
      updateFit(1, `${lossLabel(data.loss)} · ${data.backend === "webgpu" ? "WebGPU" : "WASM CPU"}`);
      status("Fit applied. Adjust the controls or export the repaired cube."); setBusyControls(); requestRender();
      break;
    case "cancelled":
      if (activeFit?.state !== "cancelling") return;
      activeFit = null; updateFit(0, "Fit cancelled"); status("Fit cancelled."); setBusyControls(); requestRender();
      break;
    case "rendered":
      viewportPoints = data.viewport;
      viewportFailed = false;
      drawViewport();
      updateDiagrams();
      renderStatus.dataset.renderRevision = String(data.revision);
      renderStatus.textContent = "Preview current";
      viewportPanel.setAttribute("aria-busy", "false");
      break;
    case "exported": download(data.contents); status("Repaired cube exported."); break;
    case "error":
      if (data.operation === "render") renderError(data.message);
      else if (data.operation === "fit") { if (data.id !== activeFit?.id) return; activeFit = null; updateFit(0, "Fit failed"); status(data.message, true); requestRender(); }
      else if (data.operation === "load") { loadRequest = null; gradePending = false; status(data.message, true); setBusyControls(); requestRender(); }
      else if (data.operation === "resolution") {
        gradePending = false;
        status(data.message, true);
        requestRender();
      }
      else if (data.operation === "export") status(data.message, true);
      else {
        if (["codec", "edit", "reset"].includes(data.operation)) gradePending = false;
        renderError(data.message);
      }
      setBusyControls();
      break;
  }
}

worker.addEventListener("message", response);
worker.addEventListener("error", error => {
  initialized = false; activeFit = null; loadRequest = null;
  engineBadge.textContent = "Engine unavailable"; engineBadge.dataset.state = "error";
  renderError(error.message || "Could not start the Rust/WASM worker.");
});

viewport.addEventListener("pointerdown", event => {
  event.preventDefault();
  viewport.setPointerCapture(event.pointerId);
  viewportPointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  viewportDrag = { id: event.pointerId, x: event.clientX, y: event.clientY };
  const pair = [...viewportPointers.values()];
  viewportPinchDistance = pair.length === 2 ? Math.hypot(pair[0].x - pair[1].x, pair[0].y - pair[1].y) : null;
});
viewport.addEventListener("pointermove", event => {
  if (!viewportPointers.has(event.pointerId)) return;
  event.preventDefault();
  const previous = viewportPointers.get(event.pointerId)!;
  viewportPointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  const pair = [...viewportPointers.values()];
  if (pair.length >= 2) {
    const distance = Math.hypot(pair[0].x - pair[1].x, pair[0].y - pair[1].y);
    if (viewportPinchDistance && distance > 0) viewportZoom = Math.max(0.25, Math.min(6, viewportZoom * distance / viewportPinchDistance));
    viewportPinchDistance = distance;
    viewportDrag = null;
    drawViewport();
    return;
  }
  if (!viewportDrag || viewportDrag.id !== event.pointerId) return;
  const dx = event.clientX - previous.x; const dy = event.clientY - previous.y;
  viewportDrag.x = event.clientX; viewportDrag.y = event.clientY;
  viewportYaw += dx * 0.008;
  viewportPitch = Math.max(-1.45, Math.min(1.45, viewportPitch + dy * 0.008));
  viewport.dataset.yaw = String(viewportYaw);
  viewport.dataset.pitch = String(viewportPitch);
  viewport.dataset.zoom = String(viewportZoom);
  drawViewport();
});
const finishViewportDrag = (event: PointerEvent) => {
  viewportPointers.delete(event.pointerId);
  if (viewportDrag?.id === event.pointerId) viewportDrag = null;
  viewportPinchDistance = null;
  const remaining = [...viewportPointers.entries()][0];
  if (remaining) viewportDrag = { id: remaining[0], ...remaining[1] };
};
viewport.addEventListener("pointerup", finishViewportDrag);
viewport.addEventListener("pointercancel", finishViewportDrag);
viewport.addEventListener("lostpointercapture", finishViewportDrag);
viewport.addEventListener("wheel", event => {
  event.preventDefault();
  viewportZoom = Math.max(0.25, Math.min(6, viewportZoom * Math.exp(-event.deltaY * 0.001)));
  drawViewport();
}, { passive: false });
viewport.addEventListener("keydown", event => {
  const step = event.shiftKey ? 0.18 : 0.08;
  if (event.key === "ArrowLeft") viewportYaw -= step;
  else if (event.key === "ArrowRight") viewportYaw += step;
  else if (event.key === "ArrowUp") viewportPitch = Math.max(-1.45, viewportPitch - step);
  else if (event.key === "ArrowDown") viewportPitch = Math.min(1.45, viewportPitch + step);
  else if (event.key === "+" || event.key === "=") viewportZoom = Math.min(6, viewportZoom * 1.2);
  else if (event.key === "-") viewportZoom = Math.max(0.25, viewportZoom / 1.2);
  else return;
  event.preventDefault();
  drawViewport();
});
viewportReset.addEventListener("click", () => { viewportYaw = -0.65; viewportPitch = 0.45; viewportZoom = 1; drawViewport(); });
vectorField.addEventListener("change", drawViewport);
new ResizeObserver(drawViewport).observe(viewport);

for (const button of pageButtons) button.addEventListener("click", () => showPage(button.dataset.pageTab!));
workingSize.addEventListener("change", () => {
  flushEdits();
  revision += 1;
  gradePending = true;
  invalidateRender();
  updateFit(0, "Working grid changed · ready to refit");
  status("Updating working grid…");
  send({ type: "resolution", kind: "working", size: Number(workingSize.value) });
});
outputSize.addEventListener("change", () => {
  send({ type: "resolution", kind: "output", size: Number(outputSize.value) });
});
for (const button of setupButtons) button.addEventListener("click", () => {
  diagrams.cancelDrag();
  for (const tab of setupButtons) {
    if (tab === button) tab.setAttribute("aria-current", "true");
    else tab.removeAttribute("aria-current");
  }
  for (const panel of setupPanels) panel.hidden = panel.dataset.setupPanel !== button.dataset.setupTab;
});
gradeStage.addEventListener("change", () => {
  diagrams.cancelDrag();
  gradeAnchor = 0;
  gradePage.scrollTop = 0;
  showGradePage();
});
diagramToggle.addEventListener("click", () => {
  diagrams.cancelDrag();
  gradePage.scrollTop = 0;
  gradeView = gradeView === "controls" ? "diagram" : "controls";
  showGradePage();
});
function turnGradePage(offset: number) {
  const { page, pages, size } = gradeBatch();
  gradeAnchor = Math.max(0, Math.min(pages - 1, page + offset)) * size;
  showGradePage();
}
gradePrev.addEventListener("click", () => turnGradePage(-1));
gradeNext.addEventListener("click", () => turnGradePage(1));
new ResizeObserver(() => {
  const index = latestControls.filter(control => control.stage === gradeStage.value).findIndex(control => {
    const entry = controlRows.get(control.index);
    return entry?.number === document.activeElement || entry?.range === document.activeElement;
  });
  if (index !== -1) gradeAnchor = index;
  showGradePage();
}).observe(controlsRoot);
window.addEventListener("resize", () => diagrams.cancelDrag());

// Safari can shrink the visual viewport for the keyboard without resizing CSS viewport units.
const visualViewport = window.visualViewport;
function fitKeyboardViewport() {
  const editing = document.activeElement instanceof HTMLInputElement && document.activeElement.type === "number";
  const reduced = visualViewport && editing && visualViewport.scale === 1 && visualViewport.height + 1 < window.innerHeight;
  shell.toggleAttribute("data-keyboard", Boolean(reduced));
  if (reduced) {
    shell.style.setProperty("--visible-height", `${visualViewport.height}px`);
    shell.style.setProperty("--visible-top", `${visualViewport.offsetTop}px`);
  } else {
    shell.style.removeProperty("--visible-height");
    shell.style.removeProperty("--visible-top");
  }
}
visualViewport?.addEventListener("resize", () => { diagrams.cancelDrag(); fitKeyboardViewport(); });
visualViewport?.addEventListener("scroll", fitKeyboardViewport);
shell.addEventListener("focusin", fitKeyboardViewport);
shell.addEventListener("focusout", () => requestAnimationFrame(fitKeyboardViewport));
const preventBrowserGesture = (event: Event) => event.preventDefault();
for (const type of ["gesturestart", "gesturechange", "gestureend"] as const) {
  document.addEventListener(type, preventBrowserGesture, { capture: true, passive: false });
}
const preventMultiTouchZoom = (event: TouchEvent) => {
  if (event.touches.length > 1) {
    lastTouchTap = null;
    event.preventDefault();
  }
};
let lastTouchTap: { target: EventTarget; time: number } | null = null;
document.addEventListener("touchstart", preventMultiTouchZoom, { capture: true, passive: false });
document.addEventListener("touchmove", preventMultiTouchZoom, { capture: true, passive: false });
document.addEventListener("touchcancel", () => { lastTouchTap = null; }, { capture: true, passive: true });
document.addEventListener("touchend", event => {
  const now = performance.now();
  const previous = lastTouchTap;
  if (previous && previous.target === event.target && now - previous.time < 350) {
    event.preventDefault();
    lastTouchTap = null;
    return;
  }
  lastTouchTap = { target: event.target!, time: now };
}, { capture: true, passive: false });

loadButton.addEventListener("click", () => cubeInput.click());
cubeInput.addEventListener("change", () => {
  const file = cubeInput.files?.[0];
  cubeInput.value = "";
  if (!file || !initialized) return;
  const selection = ++uploadSequence;
  void (async () => {
    try {
      const contents = await file.text();
      if (selection !== uploadSequence) return;
      diagrams.cancelDrag();
      flushEdits(); activeFit = null; revision += 1;
      loadRequest = send({ type: "load", name: file.name, text: contents });
      invalidateRender(); status("Loading LUT…");
    } catch (error) { if (selection === uploadSequence) status(error instanceof Error ? error.message : String(error), true); }
  })();
});

fitButton.addEventListener("click", () => {
  if (fitButton.disabled) return;
  diagrams.cancelDrag();
  revision += 1;
  activeFit = { id: send({ type: "fit" }), state: "running" };
  invalidateRender(); updateFit(0, `Preparing ${workingSize.value}³ grid`); status("Fitting once from the reset Grade.");
});
cancelButton.addEventListener("click", () => {
  if (activeFit?.state !== "running") return;
  activeFit.state = "cancelling";
  revision += 1; send({ type: "cancel" });
  invalidateRender();
  updateFit(0, "Cancelling…"); status("Cancelling fit…"); setBusyControls();
});
resetButton.addEventListener("click", () => { diagrams.cancelDrag(); flushEdits(); updateFit(0, "Controls reset"); changeGrade({ type: "reset" }); });
exportButton.addEventListener("click", () => { if (!exportButton.disabled) send({ type: "export" }); });

updateDiagrams(); setBusyControls();
