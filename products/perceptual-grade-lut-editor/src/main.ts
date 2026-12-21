import "./style.css";
import { StageDiagrams } from "./stage_diagrams";
import { GAMUTS, LOGC3_MAX, LOGC3_MIN, TRANSFERS, type Action, type Codec, type Control, type FitMode, type Gamut, type Request, type Response, type Side, type Transfer } from "./wasm_bridge";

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
const modeButtons = [...document.querySelectorAll<HTMLButtonElement>(".mode-button")];
const outputDiagram = byId("output-diagram-card");
const rangeNotice = byId("range-notice");
const slice = byId<HTMLInputElement>("slice-j");
const sliceValue = byId<HTMLOutputElement>("slice-j-value");
const beforeCanvas = byId<HTMLCanvasElement>("slice-before");
const afterCanvas = byId<HTMLCanvasElement>("slice-after");
const editedFigure = afterCanvas.closest("figure")!;
const worker = new Worker(new URL("./fit_worker.ts", import.meta.url), { type: "module" });
const pixelSide = 256;
beforeCanvas.width = beforeCanvas.height = afterCanvas.width = afterCanvas.height = pixelSide;

let initialized = false;
let loaded: { name: string; range: [number, number] } | null = null;
let mode: FitMode = "open";
let revision = 0;
let sequence = 0;
let uploadSequence = 0;
let latestControls: Control[] = [];
let activeFit: number | null = null;
let lastRender: { id: number; revision: number; slice: number } | null = null;
let readyRender: { revision: number; slice: number } | null = null;
let renderWanted = false;
let renderFrame = 0;
let pendingEditFrame = 0;
let loadRequest: number | null = null;
let latestTrace: Float32Array | null = null;
const pendingEdits = new Map<number, number>();
const controlRows = new Map<number, { range: HTMLInputElement; number: HTMLInputElement; meta: Control }>();

function send(action: Action) {
  const id = ++sequence;
  worker.postMessage({ ...action, id, revision } satisfies Request);
  return id;
}

function status(text: string, error = false) {
  message.textContent = text;
  message.classList.toggle("error-message", error);
}

function drawPixels(canvas: HTMLCanvasElement, pixels: Float32Array | null, failure = false) {
  const context = canvas.getContext("2d");
  if (!context) return;
  const image = context.createImageData(canvas.width, canvas.height);
  for (let i = 0; i < image.data.length; i += 4) {
    image.data[i] = failure ? 255 : pixels ? 255 * pixels[i] : 17;
    image.data[i + 1] = failure ? 0 : pixels ? 255 * pixels[i + 1] : 19;
    image.data[i + 2] = failure ? 255 : pixels ? 255 * pixels[i + 2] : 23;
    image.data[i + 3] = pixels && Number.isFinite(pixels[i + 3]) ? 255 * pixels[i + 3] : 255;
  }
  context.putImageData(image, 0, 0);
}

function setBusyControls() {
  fitButton.disabled = !loaded || activeFit !== null || loadRequest !== null;
  cancelButton.disabled = activeFit === null;
  exportButton.disabled = !loaded || loadRequest !== null || activeFit !== null || pendingEdits.size > 0 || readyRender?.revision !== revision || readyRender?.slice !== Number(slice.value);
  loadButton.disabled = !initialized;
  const locked = !initialized || activeFit !== null || loadRequest !== null;
  resetButton.disabled = locked;
  for (const button of modeButtons) button.disabled = locked;
  for (const entry of Object.values(codecFields)) {
    entry.gamut.disabled = locked; entry.transfer.disabled = locked; entry.ei.disabled = locked;
  }
  for (const row of controlRows.values()) { row.range.disabled = locked; row.number.disabled = locked; }
}

function updateSliceLabel() {
  const [low, high] = loaded?.range ?? [0, 1];
  const value = low * (1 - Number(slice.value)) + high * Number(slice.value);
  sliceValue.value = `${Number(value.toPrecision(4))}`;
}

function invalidateRender() {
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
  if (!loaded) return;
  renderWanted = true;
  if (renderFrame || lastRender || activeFit !== null || loadRequest !== null) return;
  renderFrame = requestAnimationFrame(() => {
    renderFrame = 0;
    if (!renderWanted || !loaded || lastRender || activeFit !== null || loadRequest !== null) return;
    renderWanted = false;
    const coordinate = Number(slice.value);
    lastRender = { id: send({ type: "render", side: pixelSide, slice: coordinate }), revision, slice: coordinate };
  });
}

function changeGrade(action: Action) {
  revision += 1;
  invalidateRender();
  if (loaded && message.classList.contains("error-message")) status("Updating Grade settings.");
  send(action);
}

function renderError(text: string) {
  readyRender = null;
  editedFigure.classList.remove("updating");
  drawPixels(afterCanvas, null, true);
  renderStatus.textContent = "Render failed";
  status(text, true);
  setBusyControls();
}

function updateFit(progress: number, label: string) {
  const percent = Math.round(Math.max(0, Math.min(progress, 1)) * 100);
  fitStatus.textContent = label;
  fitPercent.textContent = `${percent}%`;
  progressBar.style.width = `${percent}%`;
  progressBar.parentElement?.setAttribute("aria-valuenow", String(percent));
}

function lossLabel(loss: number | null) {
  return typeof loss === "number" && Number.isFinite(loss) ? `Fit complete · mean ΔE² ${loss.toPrecision(4)}` : "Fit complete";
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
    row.number.value = numeric(value);
  }
  if (!pendingEdits.size) return;
  invalidateRender();
  if (!pendingEditFrame) pendingEditFrame = requestAnimationFrame(flushEdits);
}

function focusControl(index: number) {
  const entry = controlRows.get(index);
  if (!entry) return;
  const group = entry.range.closest("details");
  if (group) group.open = true;
  entry.number.focus({ preventScroll: true });
  entry.range.closest(".control")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

const diagrams = new StageDiagrams({ edit: queueEdits, focus: focusControl });

function showControls(controls: Control[]) {
  latestControls = controls;
  const same = controls.length === controlRows.size && controls.every(control => controlRows.get(control.index)?.meta.name === control.name);
  if (!same) {
    const opened = new Map([...controlsRoot.querySelectorAll("details")].map(item => [item.dataset.stage, item.open]));
    const groups = new Map<string, HTMLDetailsElement>();
    controlsRoot.replaceChildren(); controlRows.clear();
    for (const control of controls) {
      let section = groups.get(control.stage);
      if (!section) {
        section = document.createElement("details"); section.className = "control-group"; section.dataset.stage = control.stage;
        const summary = document.createElement("summary"); summary.textContent = control.stage;
        section.open = opened.get(control.stage) ?? control.stage === "Linear";
        section.append(summary); groups.set(control.stage, section); controlsRoot.append(section);
      }
      const label = title(control.name);
      const row = document.createElement("div"); row.className = "control";
      const text = document.createElement("label"); text.textContent = label; text.title = label; text.htmlFor = `number-${control.index}`;
      const range = document.createElement("input"); range.type = "range"; range.step = String(control.step);
      const number = document.createElement("input"); number.type = "number"; number.step = "any"; number.inputMode = "decimal"; number.id = text.htmlFor;
      const suffix = unit(control.name);
      range.setAttribute("aria-label", `${label}${suffix ? ` (${suffix})` : ""}`);
      range.min = number.min = String(control.min); range.max = number.max = String(control.max);
      number.title = suffix ? `${label} (${suffix})` : label;
      number.addEventListener("change", () => { if (number.value.trim() && Number.isFinite(Number(number.value))) queueEdits([{ index: control.index, value: Number(number.value) }]); else number.value = numeric(controlRows.get(control.index)!.meta.value); });
      range.addEventListener("input", () => queueEdits([{ index: control.index, value: Number(range.value) }]));
      row.append(text, range, number); section.append(row);
      controlRows.set(control.index, { range, number, meta: control });
    }
  }
  for (const control of controls) {
    const row = controlRows.get(control.index)!;
    row.meta = control;
    row.range.min = row.number.min = String(control.min);
    row.range.max = row.number.max = String(control.max);
    const value = pendingEdits.get(control.index) ?? control.value;
    row.range.value = String(value);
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

function response(event: MessageEvent<Response>) {
  const data = event.data;
  if (data.type === "ready") {
    initialized = true;
    engineBadge.textContent = "WASM ready";
    engineBadge.dataset.state = "ready";
    showControls(data.controls);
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
      loaded = { name: data.name, range: [data.info.range_min, data.info.range_max] };
      fileName.textContent = data.name;
      fileDetails.textContent = `${data.info.size}³ red-fastest lattice · ${data.info.rows.toLocaleString()} vertices · input ${data.info.range_min}–${data.info.range_max}`;
      rangeNotice.hidden = !data.info.assumed_range;
      rangeNotice.textContent = "No input range was declared. The editor uses 0 to 1.";
      updateSliceLabel(); drawPixels(beforeCanvas, null); drawPixels(afterCanvas, null);
      showControls(data.controls);
      updateFit(0, "Ready to fit"); status("LUT loaded. Fit the controls or start editing.");
      queueRender();
      break;
    case "controls":
      showControls(data.controls);
      if (data.loss !== null) updateFit(1, lossLabel(data.loss));
      queueRender();
      break;
    case "edit-rejected":
      showControls(data.controls);
      updateFit(data.loss === null ? 0 : 1, data.loss === null ? "Edit rejected" : lossLabel(data.loss));
      status(data.message, true);
      queueRender();
      break;
    case "progress":
      if (data.id === activeFit) {
        const step = Math.min(data.fit.step, data.fit.max_steps);
        const backend = data.backend === "webgpu" ? "WebGPU" : "WASM CPU";
        updateFit(data.fit.progress, `${backend} · start ${data.fit.start + 1} of ${data.fit.starts} · step ${step}/${data.fit.max_steps}`);
      }
      break;
    case "fitted":
      if (data.id !== activeFit) return;
      activeFit = null; showControls(data.controls);
      updateFit(1, `${lossLabel(data.loss)} · ${data.backend === "webgpu" ? "WebGPU" : "WASM CPU"}`);
      status("Fit applied. Adjust the controls or export the repaired cube."); queueRender();
      break;
    case "cancelled":
      activeFit = null; updateFit(0, "Fit cancelled"); setBusyControls(); queueRender();
      break;
    case "rendered":
      if (!render || pendingEdits.size || render.slice !== Number(slice.value)) { if (renderWanted) queueRender(); return; }
      drawPixels(beforeCanvas, data.before); drawPixels(afterCanvas, data.after);
      latestTrace = data.after; readyRender = render; editedFigure.classList.remove("updating"); updateDiagrams();
      renderStatus.dataset.gradeBackend = data.gradeBackend;
      renderStatus.dataset.sliceBackend = data.sliceBackend;
      renderStatus.textContent = `${data.gradeBackend === "webgpu" ? "WebGPU" : "WASM CPU"} Grade · ${data.sliceBackend === "webgpu" ? "WebGPU" : "CPU"} slice · current`;
      setBusyControls();
      break;
    case "exported": download(data.contents); status("Repaired cube exported."); break;
    case "error":
      if (data.operation === "render") { if (render?.slice === Number(slice.value)) renderError(data.message); }
      else if (data.operation === "fit") { if (data.id !== activeFit) return; activeFit = null; updateFit(0, "Fit failed"); status(data.message, true); queueRender(); }
      else if (data.operation === "load") { loadRequest = null; status(data.message, true); queueRender(); }
      else if (data.operation === "export") status(data.message, true);
      else renderError(data.message);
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
      flushEdits(); activeFit = null; revision += 1;
      loadRequest = send({ type: "load", name: file.name, text: contents });
      invalidateRender(); status("Opening LUT…");
    } catch (error) { if (selection === uploadSequence) status(error instanceof Error ? error.message : String(error), true); }
  })();
});

for (const button of modeButtons) button.addEventListener("click", () => {
  const next = button.dataset.mode as FitMode;
  if (next === mode) return;
  flushEdits(); mode = next;
  modeButtons.forEach(item => {
    const selected = item === button;
    item.classList.toggle("selected", selected); item.setAttribute("aria-pressed", String(selected));
  });
  outputDiagram.hidden = mode === "open";
  controlsHeading.textContent = `${mode === "open" ? "Open" : "Display"} controls`;
  byId("mode-description").textContent = mode === "open" ? "Scene-linear fit" : "AP1 limiting · ACES 2.0 Rec.709 BT.1886";
  updateFit(0, "Ready to fit");
  changeGrade({ type: "mode", mode });
});

slice.addEventListener("input", () => { updateSliceLabel(); invalidateRender(); queueRender(); });
fitButton.addEventListener("click", () => {
  if (!loaded || activeFit !== null) return;
  flushEdits(); revision += 1;
  activeFit = send({ type: "fit" });
  invalidateRender(); updateFit(0, "Starting fit…"); status("Fitting the selected mode.");
});
cancelButton.addEventListener("click", () => {
  if (activeFit === null) return;
  revision += 1; send({ type: "cancel" });
  updateFit(0, "Cancelling…"); cancelButton.disabled = true;
});
resetButton.addEventListener("click", () => { flushEdits(); updateFit(0, "Controls reset"); changeGrade({ type: "reset" }); });
exportButton.addEventListener("click", () => { if (readyRender?.revision === revision) send({ type: "export" }); });

updateSliceLabel(); outputDiagram.hidden = true;
drawPixels(beforeCanvas, null); drawPixels(afterCanvas, null);
updateDiagrams(); setBusyControls();
