import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";

function argument(name) {
  const index = process.argv.indexOf(name);
  return index < 0 ? undefined : process.argv[index + 1];
}

const root = resolve(argument("--site"));
const chromiumPath = argument("--chromium");
const modules = argument("--node-modules");
const webgpuMode = process.argv.includes("--webgpu");
const sitePrefix = "/lut-editor/";
assert.ok(chromiumPath, "--chromium is required");
const { chromium } = await import(modules
  ? pathToFileURL(resolve(modules, "playwright-core/index.mjs")).href
  : "playwright-core");
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".txt": "text/plain" };

const pageButton = (page, name) => page.locator(`[data-page-tab="${name}"]`);
const setupButton = (page, name) => page.locator(`[data-setup-tab="${name}"]`);
const goPage = (page, name) => pageButton(page, name).click();
async function goSetup(page, name) {
  await goPage(page, "setup");
  await setupButton(page, name).click();
}
async function useLinearCodecs(page) {
  await goSetup(page, "input");
  await page.locator("#input-transfer").selectOption("Linear");
  await goSetup(page, "output");
  await page.locator("#output-transfer").selectOption("Linear");
  await goSetup(page, "file");
}

async function setRange(locator, value) {
  return locator.evaluate((element, next) => {
    element.value = String(next);
    element.dispatchEvent(new Event("input", { bubbles: true }));
    element.dispatchEvent(new Event("change", { bubbles: true }));
    return document.querySelector("#export-button").disabled;
  }, value);
}

async function setControls(page, values) {
  await page.evaluate(edits => {
    for (const [label, value] of Object.entries(edits)) {
      const input = [...document.querySelectorAll('input[type="number"]')].find(item => item.labels[0]?.textContent === label);
      if (!input) throw new Error(`Missing numeric control ${label}`);
      input.value = String(value);
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }
  }, values);
}

const currentRender = page => page.waitForFunction(() => {
  const status = document.querySelector("#render-status");
  return document.querySelector(".viewport-panel")?.getAttribute("aria-busy") === "false" &&
    status?.dataset.renderRevision === status?.dataset.targetRevision &&
    Number(document.querySelector("#ucs-viewport")?.dataset.pointCount) > 0;
});

function identityCube(size = 33) {
  const cube = ["TITLE identity", `LUT_3D_SIZE ${size}`, "LUT_3D_INPUT_RANGE -0.125 1.125"];
  for (let b = 0; b < size; b += 1) {
    for (let g = 0; g < size; g += 1) {
      for (let r = 0; r < size; r += 1) cube.push(`${-0.125 + 1.25 * r / (size - 1)} ${-0.125 + 1.25 * g / (size - 1)} ${-0.125 + 1.25 * b / (size - 1)}`);
    }
  }
  return Buffer.from(cube.join("\n"));
}
function blackCube() {
  return Buffer.from("TITLE black\nLUT_3D_SIZE 65\nLUT_3D_INPUT_RANGE 0 1e-24\n" + "0 0 0\n".repeat(65 ** 3));
}

// Replay the scorer's WGSL apply() directly to catch an incorrect stage even
// when the optimizer picks reset or aggregate losses happen to agree.
async function checkGradeShader(page) {
  const cases = JSON.parse(await readFile(argument("--cases"), "utf8"));
  const shader = await readFile(argument("--shader"), "utf8");
  const candidates = [], samples = [], references = [];
  for (const [name, packed, inputs, expected] of cases) {
    for (const [index, xyz] of inputs.entries()) {
      samples.push(...xyz, candidates.length);
      references.push({ name, xyz, target: expected[index] });
    }
    candidates.push(...packed);
  }
  assert.ok(references.length > 0);
  const outputs = await page.evaluate(async ({ shader, candidates, samples }) => {
    const device = await (await navigator.gpu.requestAdapter()).requestDevice();
    try {
      const module = device.createShaderModule({ code: `
        @group(0) @binding(0) var<storage, read> candidates: array<f32>;
        @group(0) @binding(1) var<storage, read> samples: array<vec4<f32>>;
        @group(0) @binding(2) var<storage, read_write> results: array<vec4<f32>>;
        ${shader}
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
          if (id.x >= arrayLength(&samples)) { return; }
          let sample = samples[id.x];
          results[id.x] = vec4<f32>(apply(sample.xyz, u32(sample.w)), 1.);
        }` });
      const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
      const { STORAGE, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
      const size = samples.length * 4;
      const input = values => {
        const buffer = device.createBuffer({ size: values.length * 4, usage: STORAGE | COPY_DST });
        device.queue.writeBuffer(buffer, 0, new Float32Array(values));
        return buffer;
      };
      const result = device.createBuffer({ size, usage: STORAGE | COPY_SRC });
      const readback = device.createBuffer({ size, usage: MAP_READ | COPY_DST });
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [input(candidates), input(samples), result].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(samples.length / (4 * 64)));
      pass.end();
      encoder.copyBufferToBuffer(result, 0, readback, 0, size);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      return Array.from(new Float32Array(readback.getMappedRange()));
    } finally {
      device.destroy();
    }
  }, { shader, candidates, samples });
  for (const [i, { name, xyz, target }] of references.entries()) {
    const actual = outputs.slice(4 * i, 4 * i + 3);
    assert.equal(outputs[4 * i + 3], 1);
    const error = Math.max(...actual.map((x, k) => Math.abs(x - target[k])));
    const limit = Math.max(1e-7, 1e-3 * Math.max(...target.map(Math.abs)));
    assert.ok(error <= limit, `${name} at ${xyz} gave ${actual}, expected ${target}, error ${error}, limit ${limit}`);
  }
}

async function checkFullGridFit(page, backend) {
  assert.equal(await page.locator("#working-size").inputValue(), "65");
  await goPage(page, "grade");
  await setRange(page.locator("#control-groups input[type=range]").first(), 0.5);
  await currentRender(page);
  assert.equal(await page.locator("#number-0").inputValue(), "0.5");
  await goPage(page, "export");

  // Capture even short phases without relying on the test runner's polling rate.
  await page.evaluate(() => {
    const status = document.querySelector("#fit-status");
    const percent = document.querySelector("#fit-percent");
    window.__fitUpdates = [];
    const observer = new MutationObserver(() => {
      const label = status.textContent;
      window.__fitUpdates.push([label, Number.parseFloat(percent.textContent)]);
      if (label.startsWith("Fit complete")) observer.disconnect();
    });
    observer.observe(status.parentElement, { childList: true, subtree: true, characterData: true });
  });
  await page.locator("#fit-button").click();
  await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.startsWith("Fit complete"));
  const updates = await page.evaluate(() => window.__fitUpdates);
  const fitUpdates = updates.filter(([label]) => label.startsWith(`${backend} ·`));
  assert.ok(fitUpdates.length > 0, `${backend} should report fit progress`);
  const resetLabel = `${backend} · Scoring reset`;
  const resets = updates.filter(([label], i) => label === resetLabel && updates[i - 1]?.[0] !== label);
  assert.equal(resets.length, 1, `${backend} should score a single reset start`);
  const phases = ["Preparing 65³ grid", resetLabel];
  if (backend === "WebGPU") phases.push("WebGPU · Checking GPU result");
  for (const phase of phases) {
    const percentages = updates.filter(([label, value]) => label.includes(phase) && value > 0 && value < 100)
      .map(([, value]) => value);
    assert.ok(new Set(percentages).size >= 2, `${backend} must show progress during ${phase}: ${percentages}`);
  }
  assert.ok(!updates.some(([label]) => label.toLowerCase().includes("gradient")), "An exact reset fit requires no gradient");
  const result = await page.locator("#fit-status").textContent();
  assert.ok(result.endsWith(backend), result);
  assert.ok(Number(result.match(/ΔE² (\S+)/)?.[1]) < 1e-12, result);
  assert.equal(await page.locator("#fit-percent").textContent(), "100%");
  assert.equal(await page.locator("#number-0").inputValue(), "0");
  await currentRender(page);
}

async function cancelDuringGradient(page, backend) {
  await page.locator("#fit-button").click();
  await page.waitForFunction(expected => {
    const label = document.querySelector("#fit-status").textContent;
    const percent = Number.parseFloat(document.querySelector("#fit-percent").textContent);
    return label === `${expected} · Gradient` && percent > 0 && percent < 100;
  }, backend);
  assert.equal(await page.locator("#message").textContent(), "Fitting from reset · step 1/250");
  await page.locator("#cancel-button").click();
  await page.waitForFunction(() => document.querySelector("#fit-status").textContent === "Fit cancelled");
  assert.equal(await page.locator("#fit-button").isEnabled(), true);
  assert.equal(await page.locator("#export-button").isEnabled(), true);
}

function oneDCube() {
  return Buffer.from("TITLE one-dimensional identity\nLUT_1D_SIZE 2\nLUT_1D_INPUT_RANGE -0.125 1.125\n-0.125 -0.125 -0.125\n1.125 1.125 1.125\n");
}
function combinedCube() {
  const rows = ["LUT_1D_SIZE 2", "0 0 0", "1 1 1", "LUT_3D_SIZE 17"];
  for (let b = 0; b < 17; b += 1) {
    for (let g = 0; g < 17; g += 1) {
      for (let r = 0; r < 17; r += 1) rows.push(`${r / 16} ${g / 16} ${b / 16}`);
    }
  }
  return Buffer.from(rows.join("\n"));
}
function vectorDomainCube() {
  const rows = [
    'TITLE "Independent channel domains"',
    "DOMAIN_MIN 0 -1 0",
    "DOMAIN_MAX 1 2 1",
    "LUT_3D_SIZE 2",
    "VENDOR_METADATA tolerated before data",
    "LUT_IN_VIDEO_RANGE",
    "LUT_OUT_VIDEO_RANGE",
  ];
  for (let b = 0; b < 2; b += 1) {
    for (let g = 0; g < 2; g += 1) {
      for (let r = 0; r < 2; r += 1) rows.push(`${r} ${g} ${b}`);
    }
  }
  return Buffer.from(rows.join("\n"));
}

async function viewportOutputs(page) {
  await currentRender(page);
  const { revision, points } = await page.evaluate(() => window.__latestViewport);
  assert.equal(String(revision), await page.locator("#render-status").getAttribute("data-render-revision"));
  assert.ok(points.length && points.length % 6 === 0 && points.every(Number.isFinite));
  return {
    lut: points.filter((_, i) => i % 6 < 3),
    grade: points.filter((_, i) => i % 6 >= 3),
  };
}

async function assertFixedViewport(page) {
  await currentRender(page);
  const layout = await page.evaluate(() => {
    const root = document.documentElement;
    const shell = document.querySelector(".app-shell");
    const workbench = document.querySelector(".workbench");
    const viewportPanel = document.querySelector(".viewport-panel").getBoundingClientRect();
    const canvas = document.querySelector("#ucs-viewport").getBoundingClientRect();
    const nav = document.querySelector("#page-nav").getBoundingClientRect();
    const panel = document.querySelector("[data-page-panel]:not([hidden])");
    const lower = panel.getBoundingClientRect();
    const center = document.elementFromPoint(canvas.left + canvas.width / 2, canvas.top + canvas.height / 2);
    return {
      width: innerWidth, height: innerHeight, scale: visualViewport.scale,
      docWidth: root.scrollWidth, docHeight: root.scrollHeight,
      shell: shell.getBoundingClientRect(),
      workScroll: [workbench.scrollLeft, workbench.scrollTop],
      viewportPanel: { top: viewportPanel.top, bottom: viewportPanel.bottom, height: viewportPanel.height },
      canvas: { left: canvas.left, right: canvas.right, top: canvas.top, bottom: canvas.bottom, width: canvas.width, height: canvas.height },
      lower: { top: lower.top, bottom: lower.bottom, height: lower.height },
      nav: { left: nav.left, right: nav.right, top: nav.top, bottom: nav.bottom },
      hit: center?.id, panelWidth: panel.clientWidth, contentWidth: panel.scrollWidth,
      scrollRange: panel.scrollHeight - panel.clientHeight,
    };
  });
  const description = `Layout at ${layout.width}×${layout.height}`;
  assert.equal(layout.scale, 1, description);
  assert.ok(layout.docWidth <= layout.width + 1 && layout.docHeight <= layout.height + 1, description);
  assert.ok(Math.abs(layout.shell.height - layout.height) <= 1, description);
  assert.ok(layout.canvas.width >= 200 && layout.canvas.height >= 90, `${description} usable canvas size`);
  assert.ok(layout.contentWidth <= layout.panelWidth + 1, `${description} editor should fit horizontally`);
  assert.ok(Math.abs(layout.viewportPanel.height - layout.lower.height) <= 1, `${description} workbench sections should remain balanced`);
  assert.ok(layout.canvas.left >= -1 && layout.canvas.right <= layout.width + 1, `${description} viewport horizontal fit`);
  assert.ok(layout.viewportPanel.bottom <= layout.lower.top + 1, `${description} panels should stay in separate halves`);
  assert.ok(layout.canvas.top >= layout.viewportPanel.top && layout.canvas.bottom <= layout.viewportPanel.bottom, description);
  assert.equal(layout.hit, "ucs-viewport", `${description} the canvas should receive pointer input`);
  assert.ok(layout.nav.left >= -1 && layout.nav.right <= layout.width + 1 && layout.nav.top >= -1 && layout.nav.bottom <= layout.height + 1, description);
  assert.deepEqual(layout.workScroll, [0, 0], `${description} workbench must not scroll`);
  assert.equal(await page.locator(".viewport-panel").getAttribute("aria-busy"), "false", description);

  const viewportBefore = layout.canvas;
  const pagePanel = page.locator("[data-page-panel]:not([hidden])");
  const scrollTop = await pagePanel.evaluate(element => {
    element.scrollTop = element.scrollHeight;
    return element.scrollTop;
  });
  assert.ok(Math.abs(scrollTop - layout.scrollRange) <= 1, `${description} editor should scroll to the end`);
  const afterScroll = await page.locator("#ucs-viewport").evaluate(element => {
    const rect = element.getBoundingClientRect();
    return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
  });
  assert.deepEqual(afterScroll, { left: viewportBefore.left, top: viewportBefore.top, width: viewportBefore.width, height: viewportBefore.height },
    `${description} lower-panel scrolling must not move or cover the viewport`);
  await pagePanel.evaluate(element => { element.scrollTop = 0; });
}

async function checkDoubleTapDoesNotZoom(page) {
  const gradeTab = pageButton(page, "grade");
  const gradeBounds = await gradeTab.boundingBox();
  assert.ok(gradeBounds, "The Grade tab should be available for touch input");
  const x = gradeBounds.x + gradeBounds.width / 2;
  const y = gradeBounds.y + gradeBounds.height / 2;
  await gradeTab.evaluate(button => { button.dataset.acceptanceClicks = "0"; });
  await gradeTab.evaluate(button => button.addEventListener("click", () => {
    button.dataset.acceptanceClicks = String(Number(button.dataset.acceptanceClicks) + 1);
  }));

  for (let attempt = 0; attempt < 3; attempt += 1) {
    await page.touchscreen.tap(x, y);
    assert.equal(await page.locator('[data-page-panel="grade"]').isVisible(), true, "A single tap should activate the Grade tab");
    await page.touchscreen.tap(x, y);
    await page.waitForTimeout(100);
    assert.equal(await page.evaluate(() => visualViewport.scale), 1, `Double tap ${attempt + 1} should not zoom the mobile viewport`);
    assert.equal(await page.locator('[data-page-panel="grade"]').isVisible(), true, `Double tap ${attempt + 1} should preserve tab activation`);
    assert.equal(await gradeTab.getAttribute("data-acceptance-clicks"), String(attempt + 1), `Only the first tap of pair ${attempt + 1} should activate the target`);
    await page.waitForTimeout(350);
  }

  const client = await page.context().newCDPSession(page);
  try {
    await client.send("Input.synthesizePinchGesture", {
      x: page.viewportSize().width / 2,
      y: page.viewportSize().height / 2,
      scaleFactor: 2,
      relativeSpeed: 400,
      gestureSourceType: "touch",
    });
    await page.waitForTimeout(100);
    assert.equal(await page.evaluate(() => visualViewport.scale), 1, "Pinch gestures should not zoom the mobile viewport");
  } finally {
    await client.detach();
  }

  const setupBounds = await pageButton(page, "setup").boundingBox();
  assert.ok(setupBounds, "The Setup tab should remain available after a double tap");
  await page.touchscreen.tap(setupBounds.x + setupBounds.width / 2, setupBounds.y + setupBounds.height / 2);
  assert.equal(await page.locator('[data-page-panel="setup"]').isVisible(), true, "Ordinary tab activation should still work after a double tap");
  assert.equal(await page.evaluate(() => visualViewport.scale), 1);
}

async function assertSlidersReachable(page) {
  const stage = page.locator("#grade-stage");
  const stages = await stage.locator("option").evaluateAll(options => options.map(option => option.value));
  assert.deepEqual(stages, ["Linear", "Tone", "Warp", "Black Level", "Toning", "Appearance"]);
  const observed = new Set();
  for (const label of stages) {
    await stage.selectOption(label);
    assert.equal(await page.locator("#grade-prev").isDisabled(), true);
    await assertFixedViewport(page);
    if (["Linear", "Tone", "Warp", "Black Level", "Toning"].includes(label)) {
      await page.locator("#diagram-toggle").click();
      assert.equal(await page.locator("#diagrams-panel").isVisible(), true);
      assert.equal(await page.locator("#control-groups").isVisible(), false);
      await assertFixedViewport(page);
      await page.locator("#diagram-toggle").click();
    } else {
      assert.equal(await page.locator("#diagram-toggle").isVisible(), false);
    }
    for (let batch = 0; batch < 62; batch += 1) {
      const ids = await page.locator(".control:not([hidden])").evaluateAll(rows => rows.map(row => {
        for (const input of row.querySelectorAll("input")) {
          const rect = input.getBoundingClientRect();
          if (document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2) !== input) {
            throw new Error(`Unreachable control: ${row.querySelector("label").textContent} (${input.type})`);
          }
        }
        return row.querySelector("input[type=number]").id;
      }));
      assert.ok(ids.length > 0, `${label} batch ${batch + 1} is empty`);
      for (const id of ids) {
        assert.ok(!observed.has(id), `Duplicate ${id} in ${label}`);
        observed.add(id);
      }
      if (await page.locator("#grade-next").isDisabled()) {
        const last = page.locator(`#${ids.at(-1)}`);
        await last.focus();
        assert.equal(await last.evaluate(element => document.activeElement === element), true);
        break;
      }
      await page.locator("#grade-next").click();
      await assertFixedViewport(page);
    }
  }
  assert.equal(observed.size, 62);
  assert.deepEqual([...observed].sort(), Array.from({ length: 62 }, (_, id) => `number-${id}`).sort());
}

async function checkMobile(browserInstance, siteUrl) {
  for (const viewport of [
    { width: 360, height: 645 }, { width: 320, height: 568 }, { width: 390, height: 844 },
    { width: 844, height: 390 }, { width: 568, height: 320 }, { width: 390, height: 320 },
  ]) {
    const mobile = await browserInstance.newPage({ viewport, isMobile: true, hasTouch: true });
    const errors = [];
    mobile.on("pageerror", error => errors.push(error.message));
    try {
      await mobile.goto(siteUrl);
      await mobile.waitForFunction(() => document.querySelector("#engine-badge")?.dataset.state === "ready");
      const viewportRules = await mobile.locator('meta[name="viewport"]').getAttribute("content");
      assert.match(viewportRules, /\bwidth=device-width\b/);
      assert.match(viewportRules, /\binitial-scale=1(?:\.0)?\b/);
      assert.match(viewportRules, /\bminimum-scale=1(?:\.0)?\b/);
      assert.match(viewportRules, /\bmaximum-scale=1(?:\.0)?\b/);
      assert.match(viewportRules, /\buser-scalable=no\b/);
      assert.equal(await mobile.evaluate(() => getComputedStyle(document.documentElement).touchAction), "pan-y");
      assert.equal(await mobile.locator('[data-page-panel="setup"]').isVisible(), true);
      assert.equal(await mobile.locator('[data-setup-panel="file"]').isVisible(), true);
      assert.equal(await mobile.locator("#cube-input").getAttribute("accept"), null);
      await assertFixedViewport(mobile);
      if (viewport.width === 360) await checkDoubleTapDoesNotZoom(mobile);
      for (const side of ["input", "output"]) {
        await goSetup(mobile, side);
        await mobile.locator(`#${side}-transfer`).selectOption("ARRI LogC3");
        assert.equal(await mobile.locator(`#${side}-ei`).isVisible(), true);
        await currentRender(mobile);
        await assertFixedViewport(mobile);
        await mobile.locator(`#${side}-transfer`).selectOption("Linear");
        await currentRender(mobile);
      }
      await goPage(mobile, "export");
      await assertFixedViewport(mobile);
      await goPage(mobile, "grade");
      await assertFixedViewport(mobile);
      await assertKeyboardViewport(mobile);
      await assertSlidersReachable(mobile);
      assert.deepEqual(errors, []);
    } finally {
      await mobile.close();
    }
  }
}

async function assertKeyboardViewport(page) {
  // Headless Chromium has no virtual keyboard. Simulate the visual viewport
  // shrinking and then panning while the layout viewport stays the same size.
  const layout = await page.locator("#control-groups input[type=number]:visible").last().evaluate(async field => {
    field.focus();
    Object.defineProperty(visualViewport, "height", { configurable: true, value: innerHeight / 2 });
    visualViewport.dispatchEvent(new Event("resize"));
    Object.defineProperty(visualViewport, "offsetTop", { configurable: true, value: 42 });
    visualViewport.dispatchEvent(new Event("scroll"));
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const canvas = document.querySelector("#ucs-viewport").getBoundingClientRect();
    const editor = document.querySelector("#grade-page").getBoundingClientRect();
    const input = field.getBoundingClientRect();
    const shell = document.querySelector(".app-shell").getBoundingClientRect();
    const result = {
      top: shell.top, bottom: shell.bottom, visibleBottom: visualViewport.offsetTop + visualViewport.height,
      canvas: canvas.toJSON(), editor: editor.toJSON(), input: input.toJSON(), focused: document.activeElement === field,
    };
    delete visualViewport.height;
    delete visualViewport.offsetTop;
    visualViewport.dispatchEvent(new Event("resize"));
    field.blur();
    return result;
  });
  assert.equal(layout.top, 42);
  assert.equal(layout.bottom, layout.visibleBottom);
  assert.ok(layout.canvas.top >= layout.top && layout.canvas.height >= layout.editor.height / 2 && layout.canvas.bottom <= layout.editor.top,
    `The viewport must stay visible above the editor while typing at ${JSON.stringify(page.viewportSize())}: ${JSON.stringify(layout)}`);
  assert.ok(layout.focused && layout.input.top >= layout.editor.top && layout.input.bottom <= layout.editor.bottom &&
    layout.editor.bottom <= layout.visibleBottom, `The edited field must stay above the keyboard at ${JSON.stringify(page.viewportSize())}: ${JSON.stringify(layout)}`);
  await assertFixedViewport(page);
}

const server = createServer(async (request, response) => {
  try {
    const pathname = decodeURIComponent(new URL(request.url, "http://127.0.0.1").pathname);
    if (!pathname.startsWith(sitePrefix)) throw new Error("missing");
    const relativePath = pathname.slice(sitePrefix.length);
    const file = resolve(root, pathname.endsWith("/") ? relativePath + "index.html" : relativePath);
    if (!file.startsWith(root + sep) || !(await stat(file)).isFile()) throw new Error("missing");
    response.writeHead(200, { "Content-Type": types[extname(file)] ?? "application/octet-stream" });
    response.end(await readFile(file));
  } catch {
    response.writeHead(404);
    response.end("Not found");
  }
});
await new Promise(resolveServer => server.listen(0, "127.0.0.1", resolveServer));
const address = server.address();
assert.ok(address && typeof address !== "string");
const browser = await chromium.launch({
  executablePath: chromiumPath,
  headless: true,
  args: ["--no-sandbox", "--disable-dev-shm-usage", ...(webgpuMode ? ["--enable-unsafe-webgpu", "--use-angle=swiftshader"] : ["--disable-webgpu"])],
});
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = [];
  const requests = [];
  const siteUrl = `http://127.0.0.1:${address.port}${sitePrefix}`;
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", request => requests.push(request.url()));
  await page.addInitScript(() => {
    window.Worker = class extends Worker {
      constructor(...args) {
        super(...args);
        this.addEventListener("message", ({ data }) => {
          if (data.type === "rendered") {
            const latest = window.__latestViewport ??= {};
            latest.revision = data.revision;
            latest.points = Array.from(data.viewport);
          }
          if (window.__cancelFinishedFit && data.type === "fit-ready") {
            window.__cancelFinishedFit = false;
            document.querySelector("#cancel-button").click();
          }
        });
      }
    };
  });
  await page.goto(siteUrl, { waitUntil: "networkidle" });
  if (webgpuMode) await checkGradeShader(page);
  assert.equal(await page.locator("h1").textContent(), "LUT editor");
  assert.equal(await page.locator("#controls-heading").textContent(), "Grade");
  await currentRender(page);
  assert.equal(await page.locator("#grade-stage option").count(), 6);
  assert.equal(await page.locator("#control-groups .control").count(), 62);
  for (const id of [9, 10, 11]) {
    const label = await page.locator(`label[for="number-${id}"]`).textContent();
    assert.match(label, / EV$/);
    assert.equal(await page.locator(`#number-${id}`).inputValue(), "0");
    assert.equal(await page.locator(`label[for="number-${id}"] + input`).inputValue(), "0");
  }
  for (const [id, limit] of [[12, 4], [15, 1], [61, 1]]) {
    const input = page.locator(`#number-${id}`);
    assert.equal(Number(await input.getAttribute("min")), -limit);
    assert.equal(Number(await input.getAttribute("max")), limit);
  }
  assert.equal(await page.locator('[data-diagram="output"]').count(), 0);
  assert.equal(await page.locator('#input-gamut option[value="Sony S-Gamut3"]').count(), 1);
  assert.equal(await page.locator('#input-gamut option[value="Sony S-Gamut3.Cine"]').count(), 1);
  assert.equal(await page.locator('#input-gamut option[value="ACES AP1"]').count(), 1);
  assert.equal(await page.locator('#input-transfer option[value="ACEScct"]').count(), 1);
  assert.equal(await page.locator("#input-transfer").inputValue(), "Cineon");
  assert.equal(await page.locator("#output-transfer").inputValue(), "Gamma 2.4");
  await page.waitForFunction(() => document.querySelector("#engine-badge")?.dataset.state === "ready");
  await currentRender(page);
  await assertFixedViewport(page);
  const viewportCanvas = page.locator("#ucs-viewport");
  const viewportCount = Number(await viewportCanvas.getAttribute("data-point-count"));
  assert.ok(viewportCount > 100 && viewportCount <= 9 * (1 + 8 + 16 + 16 + 32 + 32 + 32 + 64 + 64 + 64));
  const initial = await viewportOutputs(page);
  const initialViewportPixels = await viewportCanvas.evaluate(canvas => canvas.toDataURL());
  await page.locator("#vector-field").uncheck();
  assert.notEqual(await viewportCanvas.evaluate(canvas => canvas.toDataURL()), initialViewportPixels);
  await page.locator("#vector-field").check();
  const initialYaw = Number(await viewportCanvas.getAttribute("data-yaw"));
  await viewportCanvas.focus();
  await page.keyboard.press("ArrowLeft");
  await page.waitForFunction(previous => Number(document.querySelector("#ucs-viewport")?.getAttribute("data-yaw")) < previous, initialYaw);
  const initialZoom = Number(await viewportCanvas.getAttribute("data-zoom"));
  const canvasBounds = await viewportCanvas.boundingBox();
  await page.mouse.move(canvasBounds.x + canvasBounds.width / 2, canvasBounds.y + canvasBounds.height / 2);
  await page.mouse.wheel(0, -120);
  await page.waitForFunction(previous => Number(document.querySelector("#ucs-viewport")?.getAttribute("data-zoom")) > previous, initialZoom);
  await page.locator("#viewport-reset").click();
  assert.equal(Number(await viewportCanvas.getAttribute("data-zoom")), initialZoom);
  assert.equal(Number(await viewportCanvas.getAttribute("data-yaw")), initialYaw);
  assert.equal(await page.locator("#fit-button").isEnabled(), false);
  await goPage(page, "export");
  assert.equal(await page.locator("#export-button").isEnabled(), true);
  const [identityResetDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.locator("#export-button").click(),
  ]);
  const identityResetExport = await readFile(await identityResetDownload.path(), "utf8");
  await goPage(page, "grade");
  await setRange(page.locator("#control-groups input[type=range]").first(), 0.25);
  await currentRender(page);
  const edited = await viewportOutputs(page);
  assert.deepEqual(edited.lut, initial.lut);
  assert.notDeepEqual(edited.grade, initial.grade);
  await assertFixedViewport(page);
  await goPage(page, "export");
  await page.locator("#output-size").selectOption("17");
  await page.waitForFunction(() => document.querySelector("#message")?.textContent === "Output grid set to 17³.");
  const [identityDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.locator("#export-button").click(),
  ]);
  const identityExport = await readFile(await identityDownload.path(), "utf8");
  assert.match(identityExport, /LUT_3D_SIZE 17/);
  const identityRows = identityExport.trim().split(/\r?\n/).filter(line => /^[-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+$/.test(line));
  const resetIdentityRows = identityResetExport.trim().split(/\r?\n/).filter(line => /^[-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+$/.test(line));
  assert.equal(identityRows.length, 17 ** 3);
  assert.equal(resetIdentityRows.length, 33 ** 3);
  assert.notEqual(identityRows[8 + 17 * (8 + 17 * 8)], resetIdentityRows[16 + 33 * (16 + 33 * 16)],
    "Exported identity LUT values should reflect the pre-upload Grade edit");

  // Use the linear codec pair for deterministic code-value fixtures.
  await useLinearCodecs(page);
  await currentRender(page);
  await goPage(page, "grade");
  await page.locator("#reset-button").click();
  const identity = await viewportOutputs(page);
  const identityError = Math.max(...identity.lut.map((value, i) => Math.abs(value - identity.grade[i])));
  assert.ok(identityError < 1e-4, `With matching linear codecs, an identity LUT and reset Grade should agree at every input (max Δ=${identityError})`);
  await goSetup(page, "file");

  const cube = ["LUT_3D_SIZE 33"];
  for (let b = 0; b < 33; b += 1) {
    for (let g = 0; g < 33; g += 1) {
      for (let r = 0; r < 33; r += 1) cube.push(`${r / 32 - 0.125} ${g / 32} ${b / 32 + 0.125}`);
    }
  }
  await page.locator("#cube-input").setInputFiles({
    name: "signed.cube",
    mimeType: "text/plain",
    buffer: Buffer.from(cube.join("\n")),
  });
  await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "signed.cube");
  assert.match(await page.locator("#range-notice").textContent(), /declared|uses|assum/i);
  assert.equal(await page.locator("#fit-button").isEnabled(), true);
  assert.equal(await page.locator("#fit-status").textContent(), "Ready to fit");
  await currentRender(page);
  const uploaded = await viewportOutputs(page);
  assert.notDeepEqual(uploaded.lut, identity.lut);
  assert.deepEqual(uploaded.grade, identity.grade, "Uploading a LUT must not transform the inputs to the Grade");
  await goPage(page, "grade");
  await page.locator("#diagram-toggle").click();
  const diagram = page.locator("#linear-diagram");
  const linearTrace = await diagram.evaluate(canvas => canvas.toDataURL());
  await setControls(page, {
    "Exposure": 0.35, "Input Midtones EV": -0.35, "Color Follows Contrast": 0.2,
    "Radial Density Red": 20, "Merged Black Level": 2, "Shadows A": 6,
    "Saturation Contrast": 1.15, "Sqrt Chroma Compression Strength": 0.4, "Saturation Stops": 0.25,
  });
  const multiEdit = await viewportOutputs(page);
  assert.deepEqual(multiEdit.lut, uploaded.lut);
  assert.notDeepEqual(multiEdit.grade, uploaded.grade);
  assert.notEqual(await diagram.evaluate(canvas => canvas.toDataURL()), linearTrace);
  await assertFixedViewport(page);
  await page.locator("#diagram-toggle").click();
  await page.locator("#reset-button").click();
  await currentRender(page);
  const firstControl = page.locator("#control-groups input[type=range]").first();
  assert.equal(await setRange(firstControl, 0.25), true);
  const afterSlider = await viewportOutputs(page);
  assert.deepEqual(afterSlider.lut, uploaded.lut);
  assert.notDeepEqual(afterSlider.grade, uploaded.grade);
  assert.equal(await page.locator("#number-0").inputValue(), "0.25");

  if (webgpuMode) {
    await goPage(page, "export");
    await cancelDuringGradient(page, "WebGPU");
    assert.equal(await page.locator("#number-0").inputValue(), "0.25");
    await currentRender(page);

    // This near-zero input domain yields a reset loss below the stopping
    // threshold on both backends, so SwiftShader only needs one GPU batch.
    await goSetup(page, "file");
    await page.locator("#cube-input").setInputFiles({
      name: "black.cube", mimeType: "text/plain", buffer: blackCube(),
    });
    await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "black.cube");
    await currentRender(page);
    await checkFullGridFit(page, "WebGPU");
  } else {
    // Reload an exact identity cube so the Grade reset is an exact fit winner.
    await goSetup(page, "file");
    await page.locator("#cube-input").setInputFiles({
      name: "identity.cube",
      mimeType: "text/plain",
      buffer: identityCube(),
    });
    await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "identity.cube");
    assert.equal(await page.locator("#range-notice").isHidden(), true);

    // A fit from the identity reset converges on the first exact probe. This
    // covers the CPU fitter response, current render publication, and export.
    await goPage(page, "export");
    await page.locator("#fit-button").click();
    await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.startsWith("Fit complete"));
    assert.match(await page.locator("#fit-status").textContent(), /WASM CPU/);
    assert.equal(await page.locator("#fit-percent").textContent(), "100%");
    await currentRender(page);

    await goPage(page, "grade");
    await page.locator("#number-0").fill("1");
    await page.locator("#number-0").press("Tab");
    await currentRender(page);
    await goPage(page, "export");
    // The export below must still have one stop of exposure, even though the
    // worker already finished scoring the exact reset candidate before Cancel.
    await page.evaluate(() => { window.__cancelFinishedFit = true; });
    await page.locator("#fit-button").click();
    await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent === "Fit cancelled");
    assert.equal(await page.locator("#number-0").inputValue(), "1");
    await currentRender(page);
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.locator("#export-button").click(),
    ]);
    const exportedPath = await download.path();
    assert.ok(exportedPath, "The repaired cube should be downloadable");
    const exported = await readFile(exportedPath, "utf8");
    assert.match(exported, /LUT_3D_SIZE 33/);
    const range = exported.match(/^LUT_3D_INPUT_RANGE\s+(\S+)\s+(\S+)$/m).slice(1).map(Number);
    assert.deepEqual(range, [-0.125, 1.125]);
    const rows = exported.trim().split(/\r?\n/).filter(line => /^[-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+$/.test(line));
    assert.equal(rows.length, 33 ** 3);
    for (const i of [0, 1, 32, 33, 1089, rows.length - 1]) {
      const input = [i % 33, Math.floor(i / 33) % 33, Math.floor(i / 1089)].map(index => -0.125 + 1.25 * index / 32);
      rows[i].split(/\s+/).map(Number).forEach((actual, channel) => {
        assert.ok(Math.abs(actual - 2 * input[channel]) < 1e-8, `Row ${i} channel ${channel} should honor exposure and red-fastest ordering`);
      });
    }

    // Reloading the exported artifact resets the authoritative generation and
    // proves the repaired file remains a valid 33³ input.
    await goSetup(page, "file");
    await page.locator("#cube-input").setInputFiles({
      name: "repaired.cube",
      mimeType: "text/plain",
      buffer: Buffer.from(exported),
    });
    await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "repaired.cube");
    assert.equal(await page.locator("#number-0").inputValue(), "0");

    // Cancel after the first gradient starts and keep the current edit.
    await goPage(page, "grade");
    await setRange(page.locator("#control-groups input[type=range]").first(), 0.5);
    await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.includes("edited"));
    await goPage(page, "export");
    await cancelDuringGradient(page, "WASM CPU");
    assert.equal(await page.locator("#number-0").inputValue(), "0.5");
    await currentRender(page);
    await assertFixedViewport(page);
  }

  // Standalone and combined 1D inputs flatten to the working 3D grid.
  await goSetup(page, "file");
  await page.locator("#cube-input").setInputFiles({
    name: "one-dimensional.cube", mimeType: "text/plain", buffer: oneDCube(),
  });
  await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "one-dimensional.cube");
  assert.equal(await page.locator("#working-size").inputValue(), "33");
  assert.equal(await page.locator("#output-size").inputValue(), "33");
  assert.match(await page.locator("#file-details").textContent(), /1D 2 source/);
  await currentRender(page);
  await goPage(page, "export");
  await page.locator("#output-size").selectOption("17");
  const [oneDDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.locator("#export-button").click(),
  ]);
  const oneDExport = await readFile(await oneDDownload.path(), "utf8");
  assert.match(oneDExport, /LUT_3D_SIZE 17/);
  assert.doesNotMatch(oneDExport, /LUT_1D_SIZE/);
  assert.equal(oneDExport.trim().split(/\r?\n/).filter(line => /^[-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+$/.test(line)).length, 17 ** 3);

  await goSetup(page, "file");
  await page.locator("#cube-input").setInputFiles({
    name: "combined.cube", mimeType: "text/plain", buffer: combinedCube(),
  });
  await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "combined.cube");
  assert.equal(await page.locator("#working-size").inputValue(), "17");
  assert.equal(await page.locator("#output-size").inputValue(), "17");
  await currentRender(page);

  await page.locator("#cube-input").setInputFiles({
    name: "vector-domain.cube", mimeType: "text/plain", buffer: vectorDomainCube(),
  });
  await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "vector-domain.cube");
  assert.equal(await page.locator("#working-size").inputValue(), "33");
  assert.equal(await page.locator("#output-size").inputValue(), "33");
  assert.match(await page.locator("#file-details").textContent(), /R 0.*G -1.*B 0/);
  assert.match(await page.locator("#range-notice").textContent(), /preserved as metadata/);
  await currentRender(page);
  await goPage(page, "export");
  const [domainDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.locator("#export-button").click(),
  ]);
  const domainExport = await readFile(await domainDownload.path(), "utf8");
  assert.match(domainExport, /DOMAIN_MIN 0 -1 0/);
  assert.match(domainExport, /DOMAIN_MAX 1 2 1/);
  assert.match(domainExport, /LUT_IN_VIDEO_RANGE/);
  assert.match(domainExport, /LUT_OUT_VIDEO_RANGE/);

  // A 65³ source can use a smaller fit/preview grid and a separate export grid.
  await goSetup(page, "file");
  await page.locator("#cube-input").setInputFiles({
    name: "identity-8.cube", mimeType: "text/plain", buffer: identityCube(8),
  });
  await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "identity-8.cube");
  assert.equal(await page.locator("#working-size").inputValue(), "33");
  assert.equal(await page.locator("#output-size").inputValue(), "33");
  assert.match(await page.locator("#file-details").textContent(), /8³ source/);
  await currentRender(page);

  await page.locator("#cube-input").setInputFiles({
    name: "identity-65.cube", mimeType: "text/plain", buffer: identityCube(65),
  });
  await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "identity-65.cube");
  assert.equal(await page.locator("#working-size").inputValue(), "65");
  assert.equal(await page.locator("#output-size").inputValue(), "65");
  await currentRender(page);
  if (!webgpuMode) await checkFullGridFit(page, "WASM CPU");

  await goSetup(page, "file");
  await page.locator("#working-size").selectOption("17");
  await currentRender(page);
  assert.match(await page.locator("#resolution-details").textContent(), /Working 17³.*output 65³/);
  await goPage(page, "export");
  const [resizedDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.locator("#export-button").click(),
  ]);
  const resizedExport = await readFile(await resizedDownload.path(), "utf8");
  assert.match(resizedExport, /LUT_3D_SIZE 65/);
  assert.equal(resizedExport.trim().split(/\r?\n/).filter(line => /^[-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+$/.test(line)).length, 65 ** 3);
  assert.ok(requests.some(url => url.endsWith(".wasm")), "The built site must request the WASM module");
  assert.ok(requests.every(url => url.startsWith(siteUrl) || !/^https?:/.test(url)), "The editor should stay under its published path");
  assert.deepEqual(errors, []);
  if (!webgpuMode) await checkMobile(browser, siteUrl);
} finally {
  await browser.close();
  await new Promise(resolveServer => server.close(resolveServer));
}
