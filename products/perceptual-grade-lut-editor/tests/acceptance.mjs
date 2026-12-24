import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { inflateSync } from "node:zlib";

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
  return document.querySelector(".preview-panel")?.getAttribute("aria-busy") === "false" &&
    status?.dataset.renderRevision === status?.dataset.targetRevision &&
    status?.dataset.displayedSlice === document.querySelector("#slice-j")?.value;
});

async function displayedPng(page, id) {
  const bytes = await page.locator(`#${id}`).evaluate(async image => {
    const response = await fetch(image.currentSrc || image.src);
    return Array.from(new Uint8Array(await response.arrayBuffer()));
  });
  const png = Buffer.from(bytes);
  assert.deepEqual([...png.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10], `${id} PNG signature`);
  const chunks = new Map();
  let offset = 8;
  while (offset < png.length) {
    const length = png.readUInt32BE(offset);
    const name = png.toString("ascii", offset + 4, offset + 8);
    chunks.set(name, Buffer.concat([chunks.get(name) ?? Buffer.alloc(0), png.subarray(offset + 8, offset + 8 + length)]));
    offset += length + 12;
  }
  const ihdr = chunks.get("IHDR");
  assert.ok(ihdr, `${id} PNG IHDR`);
  const width = ihdr.readUInt32BE(0), height = ihdr.readUInt32BE(4), depth = ihdr[8], colorType = ihdr[9];
  assert.deepEqual([width, height, depth, colorType], [256, 256, 16, 2], `${id} Rec.2020/PQ format`);
  assert.deepEqual([...chunks.get("cICP")], [9, 16, 0, 1], `${id} Rec.2020 cICP`);
  assert.equal(chunks.has("iCCP"), false, `${id} HDR PNG must not carry an ICC profile`);
  const raw = inflateSync(chunks.get("IDAT"));
  const stride = 1 + width * 3 * 2;
  assert.equal(raw.length, stride * height, `${id} PNG payload length`);
  for (let y = 0; y < height; y += 1) assert.equal(raw[y * stride], 0, `${id} PNG filter`);
  return {
    generation: await page.locator(`#${id}`).getAttribute("data-image-generation"),
    src: await page.locator(`#${id}`).getAttribute("src"),
    samples: Array.from({ length: width * height * 3 }, (_, index) => raw.readUInt16BE(
      Math.floor(index / (width * 3)) * stride + 1 + (index % (width * 3)) * 2,
    )),
    pixel(x, y) {
      const start = y * stride + 1 + x * 6;
      return [raw.readUInt16BE(start), raw.readUInt16BE(start + 2), raw.readUInt16BE(start + 4)];
    },
  };
}
function pqSample(value) {
  const linear = Math.max(0, Math.min(10, value * 2.03)) * 100 / 10000;
  const powered = linear ** (2610 / 16384);
  const encoded = ((3424 / 4096 + (2413 / 128) * powered) / (1 + (2392 / 128) * powered)) ** (2523 / 32);
  return Math.round(encoded * 65535);
}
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

async function assertFixedViewport(page, mobile) {
  const layout = await page.evaluate(() => {
    const documentBox = document.documentElement;
    const shell = document.querySelector(".app-shell");
    const nav = document.querySelector("#page-nav").getBoundingClientRect();
    const visuals = document.querySelector("#editor-visuals").getBoundingClientRect();
    const canvases = [...document.querySelectorAll("#editor-visuals canvas")]
      .filter(canvas => canvas.getClientRects().length);
    const slices = [...document.querySelectorAll("#editor-visuals img")]
      .filter(image => image.getClientRects().length);
    const activePanels = [...document.querySelectorAll("[data-page-panel]")]
      .filter(panel => panel.getClientRects().length);
    const content = [document.querySelector("#page-nav"), ...canvases, ...slices, ...activePanels,
      ...document.querySelectorAll("[data-setup-panel], #control-groups .control, #grade-pagination")]
      .filter(element => element.getClientRects().length);
    const outside = content.filter(element => {
      const rect = element.getBoundingClientRect();
      return rect.left < -1 || rect.right > innerWidth + 1 || rect.top < -1 || rect.bottom > innerHeight + 1;
    }).map(element => element.id || element.className);
    const scrollable = [documentBox, document.body, shell, ...shell.querySelectorAll("*")]
      .filter(element => element.getClientRects().length)
      .filter(element => {
        const style = getComputedStyle(element);
        const scrollX = /^(auto|scroll)$/.test(style.overflowX) && element.scrollWidth > element.clientWidth + 1;
        const scrollY = /^(auto|scroll)$/.test(style.overflowY) && element.scrollHeight > element.clientHeight + 1;
        return scrollX || scrollY;
      }).map(element => element.id || element.className);
    return {
      width: innerWidth, height: innerHeight, scale: visualViewport.scale,
      docWidth: documentBox.scrollWidth, docHeight: documentBox.scrollHeight,
      shell: shell.getBoundingClientRect().height,
      canvases: canvases.map(canvas => canvas.id), slices: slices.map(image => image.id), activePanels: activePanels.length,
      navAbove: nav.bottom <= visuals.top + 1, navBelow: nav.top >= visuals.bottom - 1,
      outside, scrollable,
    };
  });
  const description = `Layout at ${layout.width}×${layout.height}`;
  assert.equal(layout.activePanels, 1, description);
  assert.ok(Math.abs(layout.shell - layout.height) <= 1, description);
  assert.ok(layout.docWidth <= layout.width + 1 && layout.docHeight <= layout.height + 1, description);
  assert.equal(layout.scale, 1, description);
  assert.deepEqual(layout.outside, [], description);
  assert.deepEqual(layout.scrollable, [], description);
  assert.equal(mobile ? layout.navBelow : layout.navAbove, true, description);
  assert.deepEqual(layout.slices.sort(), ["slice-after", "slice-before"], description);
  assert.equal(layout.canvases.filter(id => id.endsWith("-diagram")).length, 1, description);
}

async function assertDisplayedPair(page, expectedGeneration) {
  const before = await displayedPng(page, "slice-before");
  const after = await displayedPng(page, "slice-after");
  assert.ok(before.src && after.src, "Both current slices should be visible PNG images");
  assert.equal(before.generation, after.generation, "Before and After must publish atomically");
  const statusLayout = await page.locator("#render-status").evaluate(element => {
    const style = getComputedStyle(element);
    return { whiteSpace: style.whiteSpace };
  });
  assert.equal(statusLayout.whiteSpace, "nowrap", "The render status should stay on one line");
  if (expectedGeneration !== undefined)
    assert.equal(before.generation, String(expectedGeneration), "The displayed pair should match the requested render generation");
  return { before, after };
}

async function assertUcsPreview(page, pair, previousLayout) {
  assert.match(await page.locator(".slice-footer span").textContent(), /J′ slice/);
  const readout = Number(await page.locator("#slice-j-value").textContent());
  assert.ok(Number.isFinite(readout), "The slice readout should show a finite J′ value");
  const layout = await page.locator(".preview-panel").evaluate(element => ({
    jMin: Number(element.dataset.jMin),
    jMax: Number(element.dataset.jMax),
    abExtent: Number(element.dataset.abExtent),
  }));
  assert.ok(layout.jMin <= 0 && layout.jMax >= 100, "The linear unit cube should cover black through white");
  assert.ok(Number.isFinite(layout.abExtent) && layout.abExtent > 0, "The preview should expose its fixed a′/b′ extent");
  const slider = Number(await page.locator("#slice-j").inputValue());
  const expectedJ = layout.jMin + slider * (layout.jMax - layout.jMin);
  assert.ok(Math.abs(readout - expectedJ) <= Math.max(0.01, Math.abs(expectedJ) * 5e-4),
    `The readout should map the slider to J′, got ${readout} for ${expectedJ}`);
  if (previousLayout) assert.deepEqual(layout, previousLayout, "Moving J′ must keep UCS plane bounds fixed");

  // The 256² preview places the achromatic axis between four pixels.
  const center = [[127, 127], [128, 127], [127, 128], [128, 128]].map(([x, y]) => pair.before.pixel(x, y));
  const neutral = [0, 1, 2].map(channel => center.reduce((sum, sample) => sum + sample[channel], 0) / center.length);
  const j = expectedJ / (1.7 - 0.007 * expectedJ);
  const response = 10.424311198861508 * (j / 100) ** (1 / 0.9430195771588399);
  const gray = (27.13 * response / (400 - response)) ** (1 / 0.42) / 0.46646834500532247;
  assert.ok(neutral.every(channel => Math.abs(channel - pqSample(gray)) <= 48),
    `The UCS origin at J′ ${expectedJ} should render neutral ${pqSample(gray)}, got ${neutral}`);
  const positiveA = pair.before.pixel(160, 128);
  assert.ok(positiveA[0] > positiveA[1], `Positive a′ should move toward red, got ${positiveA}`);
  const positiveB = pair.before.pixel(128, 96);
  assert.ok(positiveB[0] > positiveB[2] && positiveB[1] > positiveB[2],
    `Positive b′ should move toward yellow, got ${positiveB}`);
  const hatch = new Set();
  for (let x = 0; x < 16; x += 1) {
    const outside = pair.before.pixel(x, 0);
    assert.deepEqual(outside, pair.after.pixel(x, 0), "Both views should mark the same invalid inputs");
    assert.ok(outside.every(channel => channel === outside[0]) && outside[0] < neutral[0],
      `Out-of-domain samples should use a dark neutral mask, got ${outside}`);
    hatch.add(outside[0]);
  }
  assert.ok(hatch.size > 1, "The outside-domain mask should have a visible hatch");
  return layout;
}

async function checkSliceReplacement(page) {
  const oldPair = await assertDisplayedPair(page);
  const sliderWidth = await page.locator("#slice-j").evaluate(element => element.getBoundingClientRect().width);
  const originalReadout = await page.locator("#slice-j-value").textContent();
  await page.locator("#slice-j-value").evaluate(element => { element.textContent = "-123.456"; });
  assert.equal(await page.locator("#slice-j").evaluate(element => element.getBoundingClientRect().width), sliderWidth,
    "Changing the readout length must not resize the J′ slice track");
  await page.locator("#slice-j-value").evaluate((element, value) => { element.textContent = value; }, originalReadout);
  const traceBefore = await page.locator("#linear-diagram").evaluate(canvas => canvas.toDataURL());
  await page.evaluate(generation => { window.__sliceOldGeneration = generation; }, oldPair.before.generation);
  await page.evaluate(() => {
    const nativeDecode = HTMLImageElement.prototype.decode;
    const pending = [];
    window.__sliceDecodeGate = {
      started: 0,
      pending,
      nativeDecode,
      release(index) {
        const item = pending[index];
        if (!item || item.released) throw new Error(`No pending image decode ${index}`);
        item.released = true;
        void nativeDecode.call(item.image).then(item.resolve, item.reject);
      },
    };
    HTMLImageElement.prototype.decode = function () {
      const gate = window.__sliceDecodeGate;
      if (!gate || !gate.hold) return nativeDecode.call(this);
      gate.started += 1;
      return new Promise((resolve, reject) => pending.push({ image: this, resolve, reject, released: false }));
    };
    window.__sliceDecodeGate.hold = true;
  });

  await setRange(page.locator("#slice-j"), 0.41);
  assert.equal(await page.locator("#linear-diagram").evaluate(canvas => canvas.toDataURL()), traceBefore,
    "The vectorscope keeps showing the latest finished trace while slice work is pending");
  await page.waitForFunction(() => window.__sliceDecodeGate?.started >= 2, null, { timeout: 10000 });
  assert.equal(await page.locator(".preview-panel").getAttribute("aria-busy"), "true");
  const pendingPair = await assertDisplayedPair(page, oldPair.before.generation);
  assert.deepEqual([pendingPair.before.src, pendingPair.after.src], [oldPair.before.src, oldPair.after.src],
    "The last fully decoded pair must remain visible while replacement images decode");

  await page.evaluate(() => window.__sliceDecodeGate.release(0));
  await page.waitForFunction(() => window.__sliceDecodeGate.pending[0]?.released, null, { timeout: 10000 });
  assert.deepEqual(await page.locator("#slice-before").getAttribute("src"), oldPair.before.src,
    "One decoded replacement must not publish half of the new pair");
  assert.deepEqual(await page.locator("#slice-after").getAttribute("src"), oldPair.after.src,
    "One decoded replacement must not publish half of the new pair");

  await page.evaluate(() => window.__sliceDecodeGate.release(1));
  await page.waitForFunction(() => {
    const before = document.querySelector("#slice-before");
    const after = document.querySelector("#slice-after");
    return before.dataset.imageGeneration && before.dataset.imageGeneration === after.dataset.imageGeneration &&
      before.dataset.imageGeneration !== window.__sliceOldGeneration;
  }, null, { timeout: 10000 });
  await page.waitForFunction(() => document.querySelector(".preview-panel")?.getAttribute("aria-busy") === "false");
  const newPair = await assertDisplayedPair(page);
  assert.notEqual(newPair.before.src, oldPair.before.src);
  assert.notEqual(newPair.after.src, oldPair.after.src);
  const traceAfter = await page.locator("#linear-diagram").evaluate(canvas => canvas.toDataURL());
  assert.notEqual(traceAfter, traceBefore, "The vectorscope should replace its trace with the finished J′ slice");

  // Hold the second pair to observe the first finished slice while the
  // latest slider request is still pending.
  await page.evaluate(() => {
    const gate = window.__sliceDecodeGate;
    gate.pending.splice(0);
    gate.started = 0;
    gate.hold = true;
  });
  await setRange(page.locator("#slice-j"), 0.2);
  await page.waitForFunction(() => window.__sliceDecodeGate?.started >= 2, null, { timeout: 10000 });
  await setRange(page.locator("#slice-j"), 0.8);
  await page.evaluate(() => { window.__sliceDecodeGate.release(0); window.__sliceDecodeGate.release(1); });
  await page.waitForFunction(() => window.__sliceDecodeGate?.started >= 4, null, { timeout: 10000 });
  // The first completed pair may be published while the latest request is
  // still rendering. It must remain an atomic, visible pair during that lag.
  const laggingPair = await assertDisplayedPair(page);
  const laggingTrace = await page.locator("#linear-diagram").evaluate(canvas => canvas.toDataURL());
  assert.equal(await page.locator("#render-status").getAttribute("data-displayed-slice"), "0.2");
  assert.notEqual(laggingTrace, traceAfter, "The trace should advance with the first completed pair");
  assert.equal(await page.locator(".preview-panel").getAttribute("aria-busy"), "true");
  await page.evaluate(() => { window.__sliceDecodeGate.release(2); window.__sliceDecodeGate.release(3); });
  await page.waitForFunction(() => document.querySelector(".preview-panel")?.getAttribute("aria-busy") === "false", null, { timeout: 10000 });
  const latestPair = await assertDisplayedPair(page);
  assert.equal(await page.locator("#render-status").getAttribute("data-displayed-slice"), "0.8");
  assert.notEqual(latestPair.before.generation, laggingPair.before.generation,
    "The released slider position should eventually replace the lagging pair");
  assert.notEqual(await page.locator("#linear-diagram").evaluate(canvas => canvas.toDataURL()), laggingTrace,
    "The vectorscope should update with the latest finished slice after the older pair");

  const failedPair = latestPair;
  await page.evaluate(() => {
    const gate = window.__sliceDecodeGate;
    gate.hold = false;
    const nativeDecode = gate.nativeDecode;
    let rejected = false;
    let decodeCount = 0;
    HTMLImageElement.prototype.decode = function () {
      decodeCount += 1;
      if (decodeCount === 2 && !rejected) {
        rejected = true;
        return Promise.reject(new Error("acceptance decode failure"));
      }
      return nativeDecode.call(this);
    };
  });
  await setRange(page.locator("#slice-j"), 0.63);
  await page.waitForFunction(() => document.querySelector("#message")?.classList.contains("error-message"), null, { timeout: 10000 });
  await page.waitForFunction(generation => document.querySelector("#slice-after")?.dataset.imageGeneration !== generation,
    failedPair.after.generation, { timeout: 10000 });
  const decodeErrorBefore = await displayedPng(page, "slice-before");
  const decodeErrorAfter = await displayedPng(page, "slice-after");
  assert.equal(decodeErrorBefore.src, failedPair.before.src, "A decode error keeps the last Before image");
  assert.notEqual(decodeErrorAfter.src, failedPair.after.src, "A decode error publishes the magenta After diagnostic");
  const diagnostic = decodeErrorAfter.pixel(0, 0);
  assert.equal(diagnostic[1], 0, "The decode error diagnostic is magenta");
  assert.ok(diagnostic[0] > 0 && diagnostic[2] > 0, "The decode error diagnostic preserves red and blue");
  assert.deepEqual(diagnostic, [pqSample(10), pqSample(0), pqSample(10)], "The diagnostic uses the HDR color picker PQ sample mapping");

  await page.evaluate(() => {
    window.__sliceDecodeGate.hold = false;
    HTMLImageElement.prototype.decode = window.__sliceDecodeGate.nativeDecode;
  });
  await setRange(page.locator("#slice-j"), 0.64);
  await currentRender(page);
  return await assertDisplayedPair(page);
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

async function assertOpenSlidersReachable(page) {
  const stage = page.locator("#grade-stage");
  const stages = await stage.locator("option").evaluateAll(options => options.map(option => option.value));
  assert.deepEqual([...stages].sort(), ["Appearance", "Black Level", "Linear", "Tone", "Toning", "Warp"]);
  const next = page.locator("#grade-next");
  const prev = page.locator("#grade-prev");
  const observed = new Set();
  let warpPages = 0;
  for (const label of stages) {
    await stage.selectOption(label);
    assert.equal(await prev.isDisabled(), true);
    for (let batch = 0; batch < 31; batch += 1) {
      await assertFixedViewport(page, true);
      const ids = await page.locator("#control-groups input[type=number]:visible").evaluateAll(inputs => inputs.map(input => input.id));
      assert.ok(ids.length > 0, `${label} batch ${batch + 1} is empty`);
      if (batch === 0) {
        const fill = await page.locator("#control-groups input[type=range]:visible").first().evaluate(input => input.style.getPropertyValue("--fill"));
        assert.match(fill, /^\d+(?:\.\d+)?%$/, "The mobile slider track should show its left-to-right fill");
      }
      for (const id of ids) {
        assert.ok(!observed.has(id), `Duplicate ${id} in ${label} batch ${batch + 1}`);
        observed.add(id);
      }
      if (label === "Warp") warpPages += 1;
      if (await next.isDisabled()) break;
      await next.click();
    }
    if (label === "Warp") {
      assert.ok(warpPages > 1, "Warp controls need multiple pages on a small phone");
      await prev.click();
      assert.equal(await next.isEnabled(), true);
    }
  }
  assert.deepEqual([...observed].sort(), Array.from({ length: 62 }, (_, id) => `number-${id}`).sort());
}

async function checkDiagramTouch(page) {
  await goSetup(page, "file");
  const [chooser] = await Promise.all([page.waitForEvent("filechooser"), page.locator("#load-button").tap()]);
  await chooser.setFiles({
    name: "unrecognized-type.cube", mimeType: "application/octet-stream", buffer: identityCube(),
  });
  await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "unrecognized-type.cube");
  await currentRender(page);
  await page.locator("#cube-input").setInputFiles({
    name: "invalid.cube", mimeType: "application/octet-stream", buffer: Buffer.from("LUT_3D_SIZE 17\n"),
  });
  await page.waitForFunction(() => document.querySelector("#message")?.textContent?.includes("Expected 4913 RGB rows"));
  assert.equal(await page.locator("#file-name").textContent(), "unrecognized-type.cube");
  await currentRender(page);

  await goPage(page, "grade");
  await page.locator("#grade-stage").selectOption("Toning");
  const stage = page.locator("#tone-diagram");
  const shadowsA = page.locator(".control").filter({ has: page.getByText("Shadows A", { exact: true }) }).locator("input[type=number]");
  assert.equal(await shadowsA.inputValue(), "0");
  assert.equal(await stage.evaluate(canvas => getComputedStyle(canvas).touchAction), "none");
  assert.equal(await stage.evaluate(canvas => canvas.dispatchEvent(new MouseEvent("contextmenu", { bubbles: true, cancelable: true }))), false);
  const client = await page.context().newCDPSession(page);
  const touch = (type, touchPoints) => client.send("Input.dispatchTouchEvent", { type, touchPoints });
  // The reset Shadows A handle is at 53,163 in the 360×220 tone canvas.
  const handle = async y => stage.evaluate((canvas, positionY) => {
    const rect = canvas.getBoundingClientRect();
    return { x: rect.x + 53 / canvas.width * rect.width, y: rect.y + positionY / canvas.height * rect.height };
  }, y);
  try {
    await touch("touchStart", [await handle(163)]);
    await touch("touchMove", [await handle(111)]);
    await touch("touchEnd", []);
    const movedValue = Number(await shadowsA.inputValue());
    assert.ok(movedValue > 25, `A vertical diagram drag should edit the toning control. Observed ${movedValue}`);
    await currentRender(page);
    const edited = Number(await shadowsA.inputValue());
    const y = 163 - 0.26 * edited;
    await touch("touchStart", [await handle(y)]);
    await touch("touchMove", [await handle(148)]);
    await touch("touchCancel", []);
    await currentRender(page);
    assert.equal(Number(await shadowsA.inputValue()), edited, "A cancelled drag should restore the handle's starting value");
    assert.deepEqual(await page.evaluate(() => [scrollX, scrollY, window.getSelection()?.toString()]), [0, 0, ""]);
    assert.equal(await page.locator('[data-page-panel="grade"]').isVisible(), true);
    await goPage(page, "export");
    const point = await handle(y);
    await page.touchscreen.tap(point.x, point.y);
    assert.equal(await page.locator('[data-page-panel="grade"]').isVisible(), true);
    assert.equal(await shadowsA.isVisible(), true);
    assert.notEqual(await page.evaluate(() => document.activeElement?.getAttribute("type")), "number");
  } finally {
    await client.detach();
  }
}

async function checkMobile(browserInstance, siteUrl) {
  for (const viewport of [{ width: 360, height: 645 }, { width: 320, height: 568 }, { width: 844, height: 390 }, { width: 568, height: 320 }]) {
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
      assert.equal(await mobile.evaluate(() => getComputedStyle(document.documentElement).touchAction), "none");
      assert.equal(await mobile.locator('[data-page-panel="setup"]').isVisible(), true);
      assert.equal(await mobile.locator('[data-setup-panel="file"]').isVisible(), true);
      assert.equal(await mobile.locator("#cube-input").getAttribute("accept"), null);
      await assertFixedViewport(mobile, true);
      if (viewport.width === 360) await checkDoubleTapDoesNotZoom(mobile);
      for (const side of ["input", "output"]) {
        await goSetup(mobile, side);
        await mobile.locator(`#${side}-transfer`).selectOption("ARRI LogC3");
        assert.equal(await mobile.locator(`#${side}-ei`).isVisible(), true);
        await assertFixedViewport(mobile, true);
        await mobile.locator(`#${side}-transfer`).selectOption("Linear");
      }
      await goPage(mobile, "export");
      await assertFixedViewport(mobile, true);
      await goPage(mobile, "grade");
      await assertFixedViewport(mobile, true);
      if (viewport.width === 320) await assertOpenSlidersReachable(mobile);
      if (viewport.width === 360) await checkDiagramTouch(mobile);
      assert.deepEqual(errors, []);
    } finally {
      await mobile.close();
    }
  }
}

async function captureIdentity(browserInstance, siteUrl, targetMode, expectedBackend) {
  const samplePage = await browserInstance.newPage({ viewport: { width: 1280, height: 900 } });
  try {
    await samplePage.goto(siteUrl, { waitUntil: "networkidle" });
    await samplePage.waitForFunction(() => document.querySelector("#engine-badge")?.dataset.state === "ready");
    await useLinearCodecs(samplePage);
    await samplePage.locator("#cube-input").setInputFiles({
      name: "identity.cube", mimeType: "text/plain", buffer: identityCube(),
    });
    await samplePage.waitForFunction(() => document.querySelector("#file-name")?.textContent === "identity.cube");
    if (targetMode === "display") await samplePage.locator('[data-mode="display"]').click();
    await currentRender(samplePage);
    await setControls(samplePage, {
      "Exposure": 0.35,
      "Input Midtones Nits": 40,
      "Color Follows Contrast": 0.2,
      "Radial Density Red": 20,
      "Merged Black Level": 2,
      "Shadows A": 6,
      "Saturation Contrast": 1.15,
      "Sqrt Chroma Compression Strength": 0.4,
      "Saturation Stops": 0.25,
      ...(targetMode === "display" ? {
        "Cyan Threshold": 0.85,
        "Shared Limit": 1.2,
      } : {}),
    });
    await currentRender(samplePage);
    await setRange(samplePage.locator("#slice-j"), 0.68);
    await currentRender(samplePage);
    assert.equal(await samplePage.locator("#render-status").getAttribute("data-grade-backend"), expectedBackend);
    assert.equal(await samplePage.locator("#render-status").getAttribute("data-slice-backend"), expectedBackend);
    const pair = await assertDisplayedPair(samplePage);
    assert.equal(pair.before.samples.length, 256 * 256 * 3);
    assert.equal(pair.after.samples.length, 256 * 256 * 3);
    assert.notDeepEqual(pair.before.samples, pair.after.samples, `${targetMode} edits should change the After slice`);
    assert.deepEqual(pair.before.pixel(0, 0), pair.after.pixel(0, 0),
      "The out-of-domain mask should stay identical through Grade edits");
    return { before: pair.before.samples, after: pair.after.samples };
  } finally {
    await samplePage.close();
  }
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
  // Deliver a real Cancel click before the editor handles a completed score.
  await page.addInitScript(() => {
    window.Worker = class extends Worker {
      constructor(...args) {
        super(...args);
        this.addEventListener("message", ({ data }) => {
          if (data.type === "rendered") {
            const copies = window.__viewportResponses ??= [];
            if (copies.length < 2) copies.push(Array.from(data.viewport));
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
  assert.equal(await page.locator("h1").textContent(), "LUT editor");
  assert.equal(await page.locator("#controls-heading").textContent(), "Open controls");
  assert.equal(await page.locator('#input-gamut option[value="Sony S-Gamut3"]').count(), 1);
  assert.equal(await page.locator('#input-gamut option[value="Sony S-Gamut3.Cine"]').count(), 1);
  assert.equal(await page.locator("#input-transfer").inputValue(), "Cineon");
  assert.equal(await page.locator("#output-transfer").inputValue(), "Gamma 2.4");
  await page.waitForFunction(() => document.querySelector("#engine-badge")?.dataset.state === "ready");
  await assertFixedViewport(page, false);

  // The editor starts with a 33³ identity source. Grade edits, slices, and
  // export are available before a source cube is uploaded, while fitting stays
  // reserved for an uploaded LUT.
  await currentRender(page);
  const viewportCanvas = page.locator("#ucs-viewport");
  const viewportCount = Number(await viewportCanvas.getAttribute("data-point-count"));
  assert.ok(viewportCount > 100 && viewportCount <= 9 * (1 + 8 + 16 + 16 + 32 + 32 + 32 + 64 + 64 + 64), "Viewport should show the clipped cylindrical UCS grid and gamut boundary points");
  const initialViewportPixels = await viewportCanvas.evaluate(canvas => canvas.toDataURL());
  await page.locator("#vector-field").uncheck();
  assert.notEqual(await viewportCanvas.evaluate(canvas => canvas.toDataURL()), initialViewportPixels, "Disabling the vector field should change the viewport drawing");
  await page.locator("#vector-field").check();
  const initialYaw = Number(await viewportCanvas.getAttribute("data-yaw"));
  const viewportBox = await viewportCanvas.boundingBox();
  await page.mouse.move(viewportBox.x + viewportBox.width / 2, viewportBox.y + viewportBox.height / 2);
  await page.mouse.down();
  await page.mouse.move(viewportBox.x + viewportBox.width / 2 + 40, viewportBox.y + viewportBox.height / 2 + 15);
  await page.mouse.up();
  assert.notEqual(Number(await viewportCanvas.getAttribute("data-yaw")), initialYaw, "Dragging the viewport should orbit the turntable");
  const initialZoom = Number(await viewportCanvas.getAttribute("data-zoom"));
  await page.mouse.wheel(0, -120);
  await page.waitForFunction(previous => Number(document.querySelector("#ucs-viewport")?.getAttribute("data-zoom")) > previous, initialZoom);
  assert.ok(Number(await viewportCanvas.getAttribute("data-zoom")) > initialZoom, "Scrolling should zoom the viewport");
  await page.locator('[data-mode="display"]').click();
  await currentRender(page);
  assert.equal(Number(await viewportCanvas.getAttribute("data-point-count")), viewportCount, "Both modes should use the same clipped source positions");
  const viewportPayloads = await page.evaluate(() => window.__viewportResponses);
  assert.ok(viewportPayloads.length >= 2);
  for (let i = 0; i < viewportPayloads[0].length; i += 6) {
    for (let axis = 0; axis < 3; axis += 1) {
      assert.ok(Math.abs(viewportPayloads[0][i + 3 + axis] - viewportPayloads[1][i + axis]) < 1e-4,
        "Display comparison origins should be the LUT-transformed Open destinations");
    }
  }
  await page.locator('[data-mode="open"]').click();
  await currentRender(page);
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
  const editedPair = await assertDisplayedPair(page);
  const initialLayout = await assertUcsPreview(page, editedPair);
  assert.notDeepEqual(editedPair.before.pixel(128, 128), editedPair.after.pixel(128, 128),
    "Exposure should change the edited in-domain color");
  await goPage(page, "grade");
  await page.locator("#reset-button").click();
  await setRange(page.locator("#slice-j"), 0.65);
  await currentRender(page);
  const resetPair = await assertDisplayedPair(page);
  await assertUcsPreview(page, resetPair, initialLayout);
  assert.notDeepEqual(editedPair.before.pixel(128, 128), resetPair.before.pixel(128, 128),
    "Moving J′ should change the identity slice's neutral lightness");
  for (const [x, y] of [[128, 128], [160, 128], [128, 96]]) {
    assert.ok(resetPair.before.pixel(x, y).every((v, i) => Math.abs(v - resetPair.after.pixel(x, y)[i]) <= 8),
      `Linear identity colors should match the reset Grade at ${x}, ${y}`);
  }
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
  await checkSliceReplacement(page);

  if (webgpuMode) {
    const cpuBrowser = await chromium.launch({
      executablePath: chromiumPath,
      headless: true,
      args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-webgpu"],
    });
    try {
      for (const targetMode of ["open", "display"]) {
        const cpu = await captureIdentity(cpuBrowser, siteUrl, targetMode, "wasm");
        const gpu = await captureIdentity(browser, siteUrl, targetMode, "webgpu");
        for (const image of ["before", "after"]) {
          assert.equal(gpu[image].length, cpu[image].length);
          let maximumDifference = 0;
          let totalDifference = 0;
          for (let i = 0; i < cpu[image].length; i += 1) {
            const difference = Math.abs(gpu[image][i] - cpu[image][i]);
            maximumDifference = Math.max(maximumDifference, difference);
            totalDifference += difference;
          }
          const meanDifference = totalDifference / cpu[image].length;
          // PQ expands small float32 differences near black into a few 16 bit
          // code values. Keep the parity bound tight while allowing that transfer.
          assert.ok(maximumDifference <= 8, `${targetMode} ${image} WebGPU pixel mismatch: max ${maximumDifference}, mean ${meanDifference}`);
          assert.ok(meanDifference < 0.5, `${targetMode} ${image} WebGPU pixel mean error ${meanDifference}`);
        }
      }
    } finally {
      await cpuBrowser.close();
    }

    // The signed color fixture requires optimization after the initial GPU
    // loss check. Cancel that job after it has reported its backend.
    await currentRender(page);
    await goPage(page, "grade");
    await setRange(page.locator("#control-groups input[type=range]").first(), 0.25);
    await currentRender(page);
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
  // Slider edits are reflected in the shared numeric control and invalidate
  // the current render generation before the next fit.
  await goPage(page, "grade");
  const firstControl = page.locator("#control-groups input[type=range]").first();
  await currentRender(page);
  assert.equal(await setRange(firstControl, 0.25), true);
  await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.includes("edited"));
  assert.equal(await page.locator("#number-0").inputValue(), "0.25");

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

  // Reopening the exported artifact resets the authoritative generation and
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
  await goSetup(page, "file");
  await page.locator('[data-mode="display"]').click();
  assert.equal(await page.locator("#controls-heading").textContent(), "Display controls");
  await goPage(page, "grade");
  await page.locator("#grade-stage").selectOption("Output");
  assert.equal(await page.locator("#output-diagram-card").isVisible(), true);
  await currentRender(page);
  assert.equal(await page.locator("#number-0").inputValue(), "0");
  await goSetup(page, "file");
  await page.locator('[data-mode="open"]').click();
  await page.locator("#output-diagram-card").waitFor({ state: "hidden" });
  await currentRender(page);
  assert.equal(await page.locator("#number-0").inputValue(), "0.5");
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
