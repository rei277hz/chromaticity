import "./style.css";
import { StageDiagrams } from "./stage_diagrams";
import { magentaRec2020PqPng } from "./slice_png";
import { GAMUTS, LOGC3_MAX, LOGC3_MIN, TRANSFERS, type Action, type Backend, type Codec, type Control, type CubeInfo, type FitMode, type FitProgress, type Gamut, type Request, type Response, type Side, type SliceLayout, type Transfer } from "./wasm_bridge";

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
const controlsHeading = byId("controls-heading");
const controlsRoot = byId("control-groups");
const fitStatus = byId("fit-status");
const fitPercent = byId("fit-percent");
const progressBar = byId("fit-progress");
const progressTrack = progressBar.parentElement!;
const modeButtons = [...document.querySelectorAll<HTMLButtonElement>("button[data-mode]")];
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
const workbench = document.querySelector<HTMLElement>(".workbench")!;
workbench.addEventListener("scroll", () => {
  if (workbench.scrollLeft !== 0) workbench.scrollLeft = 0;
}, { passive: true });
const rangeNotice = byId("range-notice");
const workingSize = byId<HTMLSelectElement>("working-size");
const outputSize = byId<HTMLSelectElement>("output-size");
const resolutionDetails = byId("resolution-details");
const slice = byId<HTMLInputElement>("slice-j");
const sliceValue = byId<HTMLOutputElement>("slice-j-value");
const beforeImage = byId<HTMLImageElement>("slice-before");
const afterImage = byId<HTMLImageElement>("slice-after");
const editedFigure = afterImage.closest("figure")!;
const previewPanel = document.querySelector<HTMLElement>(".preview-panel")!;
const viewport = byId<HTMLCanvasElement>("ucs-viewport");
const vectorField = byId<HTMLInputElement>("vector-field");
const viewportReset = byId<HTMLButtonElement>("viewport-reset");
const worker = new Worker(new URL("./fit_worker.ts", import.meta.url), { type: "module" });
const pixelSide = 256;

let initialized = false;
let loaded: { name: string; range: { min: CubeInfo["range_min"]; max: CubeInfo["range_max"] }; info: CubeInfo } | null = null;
let currentSliceLayout: SliceLayout = { jMin: 0, jMax: 100, abExtent: 80 };
let mode: FitMode = "open";
let revision = 0;
let sequence = 0;
let uploadSequence = 0;
let latestControls: Control[] = [];
let activeFit: { id: number; state: "running" | "cancelling" | "publishing" } | null = null;
let lastRender: { id: number; revision: number; slice: number; serial: number } | null = null;
let latestRenderSerial = 0;
let publishedRenderSerial = 0;
let readyRender: { revision: number; slice: number } | null = null;
let renderWanted = false;
let renderFrame = 0;
let pendingEditFrame = 0;
let loadRequest: number | null = null;
let gradePending = false;
let latestTrace: Float32Array | null = null;
let imageGeneration = 0;
let imageUrls: { before: string | null; after: string } | null = null;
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
  context.fillStyle = "#101319";
  context.fillRect(0, 0, bounds.width, bounds.height);
  if (viewportPoints.length < 6) {
    delete viewport.dataset.pointCount;
    context.fillStyle = viewportFailed ? "#ef8795" : "#a0a8b5";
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
  const low = [0, 1, 2].map(axis => Math.min(...points.map(point => point.source[axis])));
  const high = [0, 1, 2].map(axis => Math.max(...points.map(point => point.source[axis])));
  const center = low.map((value, axis) => (value + high[axis]) * 0.5) as [number, number, number];
  const span = Math.max(...high.map((value, axis) => value - low[axis]), 1e-6);
  const project = (point: [number, number, number]) => project3d(point.map((value, axis) => (value - center[axis]) / span) as [number, number, number], bounds.width, bounds.height);
  context.font = "11px system-ui, sans-serif";
  context.textAlign = "left";
  const origin = project(center);
  for (let axis = 0; axis < 3; axis += 1) {
    const end = [...center]; end[axis] += span * 0.48;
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
    if (vectorField.checked) {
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

function imageBlob(bytes: Uint8Array) {
  const copy = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(copy).set(bytes);
  return new Blob([copy], { type: "image/png" });
}

async function decodeImage(url: string) {
  const image = new Image();
  image.src = url;
  await image.decode();
}

async function swapSliceImages(before: Uint8Array, after: Uint8Array, serial: number, renderRevision: number): Promise<boolean> {
  const next = { before: URL.createObjectURL(imageBlob(before)), after: URL.createObjectURL(imageBlob(after)) };
  try {
    await Promise.all([decodeImage(next.before), decodeImage(next.after)]);
    if (renderRevision !== revision || serial < publishedRenderSerial) {
      URL.revokeObjectURL(next.before); URL.revokeObjectURL(next.after);
      return false;
    }
    beforeImage.src = next.before;
    afterImage.src = next.after;
    const generation = String(++imageGeneration);
    beforeImage.dataset.imageGeneration = generation;
    afterImage.dataset.imageGeneration = generation;
    publishedRenderSerial = serial;
    const old = imageUrls;
    imageUrls = next;
    if (old) {
      queueMicrotask(() => { if (old.before) URL.revokeObjectURL(old.before); URL.revokeObjectURL(old.after); });
    }
    return true;
  } catch (error) {
    URL.revokeObjectURL(next.before); URL.revokeObjectURL(next.after);
    throw error;
  }
}

async function replaceAfterWithMagenta(serial: number): Promise<void> {
  const url = URL.createObjectURL(imageBlob(magentaRec2020PqPng(pixelSide, pixelSide)));
  try {
    await decodeImage(url);
    if (serial !== latestRenderSerial) { URL.revokeObjectURL(url); return; }
    afterImage.src = url;
    const generation = String(++imageGeneration);
    beforeImage.dataset.imageGeneration = generation;
    afterImage.dataset.imageGeneration = generation;
    const old = imageUrls;
    imageUrls = { before: old?.before ?? null, after: url };
    if (old) queueMicrotask(() => URL.revokeObjectURL(old.after));
  } catch {
    URL.revokeObjectURL(url);
  }
}

function setBusyControls() {
  const locked = !initialized || activeFit !== null || loadRequest !== null;
  const pending = gradePending || pendingEdits.size > 0;
  fitButton.disabled = !loaded || locked || pending;
  cancelButton.disabled = activeFit?.state !== "running";
  exportButton.disabled = locked || pending;
  loadButton.disabled = !initialized || activeFit?.state === "publishing";
  workingSize.disabled = !loaded || locked;
  outputSize.disabled = locked;
  resetButton.disabled = locked;
  for (const button of modeButtons) button.disabled = locked;
  for (const entry of Object.values(codecFields)) {
    entry.gamut.disabled = locked; entry.transfer.disabled = locked; entry.ei.disabled = locked;
  }
  for (const row of controlRows.values()) { row.range.disabled = locked; row.number.disabled = locked; }
}

function updateSliceLabel() {
  const value = currentSliceLayout.jMin * (1 - Number(slice.value)) + currentSliceLayout.jMax * Number(slice.value);
  sliceValue.value = `${Number(value.toPrecision(4))}`;
  slice.setAttribute("aria-valuetext", `J prime ${Number(value.toPrecision(4))}`);
}

function applySliceLayout(layout: SliceLayout) {
  currentSliceLayout = layout;
  previewPanel.dataset.jMin = String(layout.jMin);
  previewPanel.dataset.jMax = String(layout.jMax);
  previewPanel.dataset.abExtent = String(layout.abExtent);
  updateSliceLabel();
}

function formatRange(values: [number, number, number]) {
  return values.map((value, channel) => `${["R", "G", "B"][channel]} ${Number(value.toPrecision(5))}`).join(" · ");
}

function renderStatusText(gradeBackend: Backend, sliceBackend: Backend, state: "current" | "updating") {
  return `${gradeBackend === "webgpu" ? "GPU" : "CPU"} grade · ${sliceBackend === "webgpu" ? "GPU" : "CPU"} slice · ${state}`;
}

function invalidateRender() {
  latestRenderSerial += 1;
  renderStatus.dataset.targetRevision = String(revision);
  previewPanel.setAttribute("aria-busy", "true");
  readyRender = null;
  delete renderStatus.dataset.gradeBackend;
  delete renderStatus.dataset.sliceBackend;
  editedFigure.classList.add("updating");
  latestTrace = null;
  updateDiagrams();
  if (loaded) renderStatus.textContent = "Updating…";
  setBusyControls();
}

function queueRender() {
  if (!initialized) return;
  const coordinate = Number(slice.value);
  if (lastRender) {
    renderWanted = lastRender.revision !== revision || lastRender.slice !== coordinate;
    return;
  }
  if (readyRender?.revision === revision && readyRender.slice === coordinate && pendingEdits.size === 0 && !gradePending) {
    renderWanted = false;
    previewPanel.setAttribute("aria-busy", "false");
    editedFigure.classList.remove("updating");
    renderStatus.textContent = renderStatusText(renderStatus.dataset.gradeBackend === "webgpu" ? "webgpu" : "wasm", renderStatus.dataset.sliceBackend === "webgpu" ? "webgpu" : "wasm", "current");
    return;
  }
  renderWanted = true;
  if (renderFrame || activeFit !== null || loadRequest !== null || gradePending) return;
  renderFrame = requestAnimationFrame(() => {
    renderFrame = 0;
    if (!renderWanted || lastRender || activeFit !== null || loadRequest !== null || gradePending) return;
    const requestedSlice = Number(slice.value);
    renderWanted = false;
    latestRenderSerial += 1;
    lastRender = { id: send({ type: "render", side: pixelSide, slice: requestedSlice }), revision, slice: requestedSlice, serial: latestRenderSerial };
  });
}

function changeGrade(action: Action) {
  revision += 1;
  gradePending = true;
  invalidateRender();
  if (loaded && message.classList.contains("error-message")) status("Updating Grade settings.");
  send(action);
  setBusyControls();
}

function renderError(text: string, serial = latestRenderSerial) {
  readyRender = null;
  latestTrace = null;
  viewportPoints = new Float32Array(0);
  viewportFailed = true;
  drawViewport();
  updateDiagrams();
  editedFigure.classList.remove("updating");
  previewPanel.setAttribute("aria-busy", "true");
  void replaceAfterWithMagenta(serial).finally(() => {
    if (serial === latestRenderSerial) previewPanel.setAttribute("aria-busy", "false");
  });
  renderStatus.textContent = "Render failed";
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
  diagrams.update(latestControls.map(control => ({ ...control, value: pendingEdits.get(control.index) ?? control.value })), latestTrace);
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
  return name.replace(/^warp_|^toning_|^output_/, "").replace(/_/g, " ").replace(/\b\w/g, char => char.toUpperCase()).replace(/^Cr /, "CR ").replace(/^Yb /, "YB ");
}

function unit(name: string) {
  if (name.endsWith("_nits")) return "nits";
  if (name === "exposure" || name.includes("exposure_stops")) return "EV";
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
  if (!pendingEditFrame) pendingEditFrame = requestAnimationFrame(flushEdits);
}

function showPage(page: string) {
  if (pagePanels.some(panel => !panel.hidden && panel.dataset.pagePanel !== page)) diagrams.cancelDrag();
  for (const button of pageButtons) {
    if (button.dataset.pageTab === page) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  }
  for (const panel of pagePanels) {
    panel.hidden = panel.dataset.pagePanel !== page;
    if (panel.dataset.pagePanel === page) panel.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  // Page activation is vertical. Keep the workbench at its horizontal origin.
  workbench.scrollLeft = 0;
  if (page === "grade") { gradeView = "controls"; showGradePage(); }
  else { diagramsPanel.hidden = false; for (const card of diagramCards) card.hidden = false; showDiagram(); }
}

function showDiagram() {
  const stage = gradeStage.value;
  const name = stage === "Warp" ? "warp"
    : ["Tone", "Toning", "Black Level"].includes(stage) ? "tone"
      : stage === "Output" && mode === "display" ? "output"
        : ["Saturation", "Compression"].includes(stage) ? null : "linear";
  if (diagramCards.some(card => !card.hidden && card.dataset.diagram !== name)) diagrams.cancelDrag();
  for (const card of diagramCards) card.hidden = name === null || card.dataset.diagram !== name;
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
  const showingDiagram = gradeView === "diagram";
  const gradeActive = !pagePanels.find(panel => panel.dataset.pagePanel === "grade")?.hidden;
  diagramToggle.setAttribute("aria-pressed", String(showingDiagram));
  diagramToggle.textContent = showingDiagram ? "Show sliders" : "Show diagram";
  controlsRoot.hidden = gradeActive && showingDiagram;
  diagramsPanel.hidden = gradeActive && !showingDiagram;
  gradePrev.hidden = gradeActive && showingDiagram;
  gradeNext.hidden = gradeActive && showingDiagram;
  gradePageNumber.hidden = gradeActive && showingDiagram;
  for (const panel of diagramCards) panel.hidden = gradeActive ? !showingDiagram || panel.dataset.diagram !== stageDiagramName() : false;
  const { controls, size, page, pages } = gradeBatch();
  const shown = new Set(controls.slice(page * size, (page + 1) * size).map(control => control.index));
  for (const [index, entry] of controlRows) entry.row.hidden = !shown.has(index);
  gradePrev.disabled = page === 0;
  gradeNext.disabled = page + 1 >= pages;
  const label = `${page + 1} / ${pages}`;
  if (gradePageNumber.value !== label) gradePageNumber.value = label;
  workbench.scrollLeft = 0;
  requestAnimationFrame(() => { workbench.scrollLeft = 0; });
}

function stageDiagramName() {
  const stage = gradeStage.value;
  return stage === "Warp" ? "warp"
    : ["Tone", "Toning", "Black Level"].includes(stage) ? "tone"
      : stage === "Output" && mode === "display" ? "output"
        : ["Saturation", "Compression"].includes(stage) ? null : "linear";
}

function focusControl(index: number, touch: boolean) {
  const entry = controlRows.get(index);
  if (!entry) return;
  gradeStage.value = entry.meta.stage;
  gradeAnchor = latestControls.filter(control => control.stage === entry.meta.stage).findIndex(control => control.index === index);
  showDiagram();
  showPage("grade");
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
      const range = document.createElement("input"); range.type = "range"; range.className = "value-slider"; range.step = String(control.step);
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
    showDiagram();
    requestAnimationFrame(showDiagram);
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
  link.download = `${loaded?.name.replace(/\.cube$/i, "") || "LUT"}-repaired.cube`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

async function presentRendered(data: Extract<Response, { type: "rendered" }>, render: NonNullable<typeof lastRender>) {
  try {
    const swapped = await swapSliceImages(data.before, data.after, render.serial, render.revision);
    if (!swapped || render.revision !== revision || pendingEdits.size) {
      if (renderWanted) queueRender();
      return;
    }
    applySliceLayout(data.sliceLayout);
    viewportPoints = data.viewport;
    viewportFailed = false;
    drawViewport();
    latestTrace = data.trace;
    readyRender = { revision: render.revision, slice: render.slice };
    const currentSlice = render.slice === Number(slice.value) && !renderWanted;
    renderStatus.dataset.displayedSlice = String(render.slice);
    renderStatus.dataset.renderRevision = String(render.revision);
    previewPanel.setAttribute("aria-busy", String(!currentSlice));
    if (currentSlice) editedFigure.classList.remove("updating");
    updateDiagrams();
    renderStatus.dataset.gradeBackend = data.gradeBackend;
    renderStatus.dataset.sliceBackend = data.sliceBackend;
    renderStatus.textContent = renderStatusText(data.gradeBackend, data.sliceBackend, currentSlice ? "current" : "updating");
    setBusyControls();
  } catch (error) {
    if (render.revision !== revision || render.slice !== Number(slice.value) || renderWanted) {
      renderWanted = true;
      queueRender();
    } else if (render.serial === latestRenderSerial) {
      renderError(error instanceof Error ? `Could not decode the new slice images: ${error.message}` : "Could not decode the new slice images.", render.serial);
    }
  }
}

function response(event: MessageEvent<Response>) {
  const data = event.data;
  if (data.type === "ready") {
    initialized = true;
    applySliceLayout(data.sliceLayout);
    renderStatus.dataset.targetRevision = String(revision);
    engineBadge.textContent = "WASM ready";
    engineBadge.dataset.state = "ready";
    showControls(data.controls);
    queueRender();
    return;
  }
  const matchesRender = (data.type === "rendered" || (data.type === "error" && data.operation === "render")) && data.id === lastRender?.id;
  const render = matchesRender ? lastRender : null;
  if (matchesRender) lastRender = null;
  if (data.type === "error" && data.operation === "init") {
    engineBadge.textContent = "Engine unavailable"; engineBadge.dataset.state = "error";
    renderError(data.message);
    return;
  }
  if (data.revision !== revision) {
    if (matchesRender && renderWanted) queueRender();
    return;
  }
  switch (data.type) {
    case "loaded":
      if (data.id !== loadRequest) return;
      loadRequest = null;
      gradePending = false;
      applySliceLayout(data.sliceLayout);
      loaded = { name: data.name, range: { min: data.info.range_min, max: data.info.range_max }, info: data.info };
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
      queueRender();
      break;
    case "resolution":
      if (loaded) loaded.info = { ...loaded.info, ...data.info };
      workingSize.value = String(data.info.working_size);
      outputSize.value = String(data.info.output_size);
      resolutionDetails.textContent = `Working ${data.info.working_size}³ · output ${data.info.output_size}³ · ${data.info.working_rows.toLocaleString()} working vertices`;
      if (data.kind === "working") {
        updateFit(0, "Working grid changed · ready to refit");
        status("Working grid changed. Fit the controls or continue editing.");
        invalidateRender();
        queueRender();
      } else status(`Output grid set to ${data.info.output_size}³.`);
      break;
    case "controls":
      gradePending = false;
      applySliceLayout(data.sliceLayout);
      showControls(data.controls);
      if (data.loss !== null) updateFit(1, lossLabel(data.loss));
      setBusyControls();
      queueRender();
      break;
    case "edit-rejected":
      gradePending = false;
      applySliceLayout(data.sliceLayout);
      showControls(data.controls);
      updateFit(data.loss === null ? 0 : 1, data.loss === null ? "Edit rejected" : lossLabel(data.loss));
      status(data.message, true);
      setBusyControls();
      queueRender();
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
      applySliceLayout(data.sliceLayout);
      activeFit = null; showControls(data.controls);
      updateFit(1, `${lossLabel(data.loss)} · ${data.backend === "webgpu" ? "WebGPU" : "WASM CPU"}`);
      status("Fit applied. Adjust the controls or export the repaired cube."); setBusyControls(); queueRender();
      break;
    case "cancelled":
      if (activeFit?.state !== "cancelling") return;
      activeFit = null; updateFit(0, "Fit cancelled"); status("Fit cancelled."); setBusyControls(); queueRender();
      break;
    case "rendered":
      if (!render || pendingEdits.size) { if (pendingEdits.size) renderWanted = true; if (renderWanted) queueRender(); return; }
      void presentRendered(data, render);
      break;
    case "exported": download(data.contents); status("Repaired cube exported."); break;
    case "error":
      if (data.operation === "render") {
        if (render && (render.slice !== Number(slice.value) || renderWanted || pendingEdits.size)) {
          renderWanted = true;
          queueRender();
        } else if (render) renderError(data.message, render.serial);
      }
      else if (data.operation === "fit") { if (data.id !== activeFit?.id) return; activeFit = null; updateFit(0, "Fit failed"); status(data.message, true); queueRender(); }
      else if (data.operation === "load") { loadRequest = null; gradePending = false; status(data.message, true); setBusyControls(); queueRender(); }
      else if (data.operation === "resolution") status(data.message, true);
      else if (data.operation === "export") status(data.message, true);
      else {
        if (["mode", "codec", "edit", "reset"].includes(data.operation)) gradePending = false;
        renderError(data.message);
      }
      setBusyControls();
      break;
  }
  if (matchesRender && renderWanted) queueRender();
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
gradeStage.addEventListener("change", () => { gradeAnchor = 0; showGradePage(); });
diagramToggle.addEventListener("click", () => {
  diagrams.cancelDrag();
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
  if (reduced) shell.style.setProperty("--visible-height", `${visualViewport.height}px`);
  else shell.style.removeProperty("--visible-height");
}
visualViewport?.addEventListener("resize", () => { diagrams.cancelDrag(); fitKeyboardViewport(); });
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
      invalidateRender(); status("Opening LUT…");
    } catch (error) { if (selection === uploadSequence) status(error instanceof Error ? error.message : String(error), true); }
  })();
});

for (const button of modeButtons) button.addEventListener("click", () => {
  const next = button.dataset.mode as FitMode;
  if (next === mode) return;
  diagrams.cancelDrag();
  flushEdits(); mode = next;
  modeButtons.forEach(item => {
    item.setAttribute("aria-pressed", String(item === button));
  });
  if (mode === "open" && gradeStage.value === "Output") { gradeStage.value = "Linear"; gradeAnchor = 0; }
  showDiagram();
  controlsHeading.textContent = `${mode === "open" ? "Open" : "Display"} controls`;
  byId("mode-description").textContent = mode === "open" ? "Scene-linear fit" : "AP1 limiting · ACES 2.0 Rec.709 BT.1886";
  updateFit(0, "Ready to fit");
  changeGrade({ type: "mode", mode });
});

slice.addEventListener("input", () => {
  updateSliceLabel();
  queueRender();
  const current = readyRender?.revision === revision && readyRender.slice === Number(slice.value) && !renderWanted;
  previewPanel.setAttribute("aria-busy", String(!current));
  if (readyRender?.revision === revision && !current)
    renderStatus.textContent = "Updating slice · showing latest finished result";
  else if (current) editedFigure.classList.remove("updating");
});
slice.addEventListener("change", () => {
  updateSliceLabel();
  if (readyRender?.revision !== revision || readyRender.slice !== Number(slice.value)) queueRender();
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
  renderStatus.dataset.targetRevision = String(revision);
  updateFit(0, "Cancelling…"); status("Cancelling fit…"); setBusyControls();
});
resetButton.addEventListener("click", () => { diagrams.cancelDrag(); flushEdits(); updateFit(0, "Controls reset"); changeGrade({ type: "reset" }); });
exportButton.addEventListener("click", () => { if (!exportButton.disabled) send({ type: "export" }); });

updateSliceLabel(); showDiagram();
updateDiagrams(); setBusyControls();
