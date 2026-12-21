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
assert.ok(chromiumPath, "--chromium is required");
const { chromium } = await import(modules
  ? pathToFileURL(resolve(modules, "playwright-core/index.mjs")).href
  : "playwright-core");
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".txt": "text/plain" };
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
const currentRender = page => page.waitForFunction(() => document.querySelector("#export-button")?.disabled === false);
function identityCube() {
  const cube = ["TITLE identity", "LUT_3D_SIZE 33", "LUT_3D_INPUT_RANGE -0.125 1.125"];
  for (let b = 0; b < 33; b += 1) {
    for (let g = 0; g < 33; g += 1) {
      for (let r = 0; r < 33; r += 1) cube.push(`${-0.125 + 1.25 * r / 32} ${-0.125 + 1.25 * g / 32} ${-0.125 + 1.25 * b / 32}`);
    }
  }
  return Buffer.from(cube.join("\n"));
}
function blackCube() {
  return Buffer.from("TITLE black\nLUT_3D_SIZE 33\nLUT_3D_INPUT_RANGE 0 1e-24\n" + "0 0 0\n".repeat(33 ** 3));
}
async function captureIdentity(browserInstance, origin, targetMode, expectedBackend) {
  const samplePage = await browserInstance.newPage({ viewport: { width: 1280, height: 900 } });
  try {
    await samplePage.goto(origin + "/", { waitUntil: "networkidle" });
    await samplePage.waitForFunction(() => document.querySelector("#engine-badge")?.dataset.state === "ready");
    await samplePage.locator("#input-transfer").selectOption("Linear");
    await samplePage.locator("#output-transfer").selectOption("Linear");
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
      "Chroma Compression Strength": 0.4,
      ...(targetMode === "display" ? {
        "Cyan Threshold": 0.85,
        "Cyan Limit": 1.2,
        "Roll Off": 1.4,
      } : {}),
    });
    await currentRender(samplePage);
    await setRange(samplePage.locator("#slice-j"), 0.37);
    await currentRender(samplePage);
    assert.equal(await samplePage.locator("#render-status").getAttribute("data-grade-backend"), expectedBackend);
    assert.equal(await samplePage.locator("#render-status").getAttribute("data-slice-backend"), expectedBackend);
    return await samplePage.locator("#slice-after").evaluate(canvas => Array.from(canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data));
  } finally {
    await samplePage.close();
  }
}
const server = createServer(async (request, response) => {
  try {
    let pathname = decodeURIComponent(new URL(request.url, "http://127.0.0.1").pathname);
    if (pathname.endsWith("/")) pathname += "index.html";
    const file = resolve(root, "." + pathname);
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
  const origin = `http://127.0.0.1:${address.port}`;
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", request => requests.push(request.url()));
  await page.goto(origin + "/", { waitUntil: "networkidle" });
  assert.equal(await page.locator("h1").textContent(), "LUT editor");
  assert.equal(await page.locator("#controls-heading").textContent(), "Open controls");
  assert.equal(await page.locator('#input-gamut option[value="Sony S-Gamut3"]').count(), 1);
  assert.equal(await page.locator('#input-gamut option[value="Sony S-Gamut3.Cine"]').count(), 1);
  assert.equal(await page.locator("#input-transfer").inputValue(), "Cineon");
  assert.equal(await page.locator("#output-transfer").inputValue(), "Gamma 2.4");
  await page.waitForFunction(() => document.querySelector("#engine-badge")?.dataset.state === "ready");

  // Use the linear codec pair for deterministic code-value fixtures.
  await page.locator("#input-transfer").selectOption("Linear");
  await page.locator("#output-transfer").selectOption("Linear");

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

  if (webgpuMode) {
    const cpuBrowser = await chromium.launch({
      executablePath: chromiumPath,
      headless: true,
      args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-webgpu"],
    });
    try {
      for (const targetMode of ["open", "display"]) {
        const cpu = await captureIdentity(cpuBrowser, origin, targetMode, "wasm");
        const gpu = await captureIdentity(browser, origin, targetMode, "webgpu");
        assert.equal(gpu.length, cpu.length);
        let maximumDifference = 0;
        let totalDifference = 0;
        for (let i = 0; i < cpu.length; i += 1) {
          const difference = Math.abs(gpu[i] - cpu[i]);
          maximumDifference = Math.max(maximumDifference, difference);
          totalDifference += difference;
        }
        const meanDifference = totalDifference / cpu.length;
        assert.ok(maximumDifference <= 2, `${targetMode} WebGPU pixel mismatch: max ${maximumDifference}, mean ${meanDifference}`);
        assert.ok(meanDifference < 0.05, `${targetMode} WebGPU pixel mean error ${meanDifference}`);
      }
    } finally {
      await cpuBrowser.close();
    }

    // The signed color fixture requires optimization after the initial GPU
    // loss check. Cancel that job after it has reported its backend.
    await currentRender(page);
    await setRange(page.locator("#control-groups input[type=range]").first(), 0.25);
    await currentRender(page);
    await page.locator("#fit-button").click();
    await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.startsWith("WebGPU · start 1"));
    await page.locator("#cancel-button").click();
    await page.waitForFunction(() => /cancelled/i.test(document.querySelector("#fit-status")?.textContent ?? ""));
    assert.equal(await page.locator("#fit-button").isEnabled(), true);
    assert.equal(await page.locator("#number-0").inputValue(), "0.25");
    await currentRender(page);

    // This near-zero input domain yields a reset loss below the stopping
    // threshold on both backends, so SwiftShader only needs one GPU batch.
    await page.locator("#cube-input").setInputFiles({
      name: "black.cube", mimeType: "text/plain", buffer: blackCube(),
    });
    await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "black.cube");
    await currentRender(page);
    await page.locator("#fit-button").click();
    await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.startsWith("Fit complete"));
    const fitResult = await page.locator("#fit-status").textContent();
    assert.match(fitResult, /WebGPU$/);
    assert.ok(Number(fitResult.match(/ΔE² (\S+)/)?.[1]) < 1e-12, fitResult);
    assert.equal(await page.locator("#fit-percent").textContent(), "100%");
    await currentRender(page);
  } else {
  // Slider edits are reflected in the shared numeric control and invalidate
  // the current render generation before the next fit.
  const firstControl = page.locator("#control-groups input[type=range]").first();
  await currentRender(page);
  assert.equal(await setRange(firstControl, 0.25), true);
  await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.includes("edited"));
  assert.equal(await page.locator("#number-0").inputValue(), "0.25");

  // Reload an exact identity cube so the Grade reset is an exact fit winner.
  await page.locator("#cube-input").setInputFiles({
    name: "identity.cube",
    mimeType: "text/plain",
    buffer: identityCube(),
  });
  await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "identity.cube");
  assert.equal(await page.locator("#range-notice").isHidden(), true);

  // A fit from the identity reset converges on the first exact probe. This
  // covers the CPU fitter response, current render publication, and export.
  await page.locator("#fit-button").click();
  await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.startsWith("Fit complete"));
  assert.match(await page.locator("#fit-status").textContent(), /WASM CPU/);
  assert.equal(await page.locator("#fit-percent").textContent(), "100%");
  await currentRender(page);

  await page.locator("#number-0").fill("1");
  await page.locator("#number-0").press("Tab");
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
  await page.locator("#cube-input").setInputFiles({
    name: "repaired.cube",
    mimeType: "text/plain",
    buffer: Buffer.from(exported),
  });
  await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "repaired.cube");
  assert.equal(await page.locator("#number-0").inputValue(), "0");

  // Make a non-identity edit, start the CPU fit, and cancel immediately. The
  // cancellation response must release the worker and leave controls usable.
  await setRange(page.locator("#control-groups input[type=range]").first(), 0.5);
  await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.includes("edited"));
  await page.locator("#fit-button").click();
  await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.startsWith("WASM CPU · start 1"));
  await page.locator("#cancel-button").click();
  await page.waitForFunction(() => /cancelled/i.test(document.querySelector("#fit-status")?.textContent ?? ""), null, { timeout: 30000 });
  assert.equal(await page.locator("#fit-button").isEnabled(), true);
  assert.equal(await page.locator("#number-0").inputValue(), "0.5");
  await page.locator('[data-mode="display"]').click();
  assert.equal(await page.locator("#controls-heading").textContent(), "Display controls");
  assert.equal(await page.locator("#output-diagram-card").isVisible(), true);
  await currentRender(page);
  assert.equal(await page.locator("#number-0").inputValue(), "0");
  await page.locator('[data-mode="open"]').click();
  assert.equal(await page.locator("#output-diagram-card").isVisible(), false);
  await currentRender(page);
  assert.equal(await page.locator("#number-0").inputValue(), "0.5");
  }
  assert.ok(requests.some(url => url.endsWith(".wasm")), "The built site must request the WASM module");
  assert.ok(requests.every(url => url.startsWith(origin + "/") || !/^https?:/.test(url)), "The editor should stay local");
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
  await new Promise(resolveServer => server.close(resolveServer));
}
