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
const currentRender = page => page.waitForFunction(() => document.querySelector("#export-button")?.disabled === false);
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
  return Buffer.from("TITLE black\nLUT_3D_SIZE 33\nLUT_3D_INPUT_RANGE 0 1e-24\n" + "0 0 0\n".repeat(33 ** 3));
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

async function assertFixedViewport(page, mobile) {
  const layout = await page.evaluate(() => {
    const documentBox = document.documentElement;
    const shell = document.querySelector(".app-shell");
    const nav = document.querySelector("#page-nav").getBoundingClientRect();
    const visuals = document.querySelector("#editor-visuals").getBoundingClientRect();
    const canvases = [...document.querySelectorAll("#editor-visuals canvas")]
      .filter(canvas => canvas.getClientRects().length);
    const activePanels = [...document.querySelectorAll("[data-page-panel]")]
      .filter(panel => panel.getClientRects().length);
    const content = [document.querySelector("#page-nav"), ...canvases, ...activePanels,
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
      canvases: canvases.map(canvas => canvas.id), activePanels: activePanels.length,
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
  assert.ok(layout.canvases.includes("slice-before") && layout.canvases.includes("slice-after"), description);
  assert.equal(layout.canvases.filter(id => id.endsWith("-diagram")).length, 1, description);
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
      assert.match(viewportRules, /\bmaximum-scale=1(?:\.0)?\b/);
      assert.match(viewportRules, /\buser-scalable=no\b/);
      assert.equal(await mobile.locator('[data-page-panel="setup"]').isVisible(), true);
      assert.equal(await mobile.locator('[data-setup-panel="file"]').isVisible(), true);
      assert.equal(await mobile.locator("#cube-input").getAttribute("accept"), null);
      await assertFixedViewport(mobile, true);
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
  await page.goto(siteUrl, { waitUntil: "networkidle" });
  assert.equal(await page.locator("h1").textContent(), "LUT editor");
  assert.equal(await page.locator("#controls-heading").textContent(), "Open controls");
  assert.equal(await page.locator('#input-gamut option[value="Sony S-Gamut3"]').count(), 1);
  assert.equal(await page.locator('#input-gamut option[value="Sony S-Gamut3.Cine"]').count(), 1);
  assert.equal(await page.locator("#input-transfer").inputValue(), "Cineon");
  assert.equal(await page.locator("#output-transfer").inputValue(), "Gamma 2.4");
  await page.waitForFunction(() => document.querySelector("#engine-badge")?.dataset.state === "ready");
  await assertFixedViewport(page, false);

  // Use the linear codec pair for deterministic code-value fixtures.
  await useLinearCodecs(page);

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
        const cpu = await captureIdentity(cpuBrowser, siteUrl, targetMode, "wasm");
        const gpu = await captureIdentity(browser, siteUrl, targetMode, "webgpu");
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
    await goPage(page, "grade");
    await setRange(page.locator("#control-groups input[type=range]").first(), 0.25);
    await currentRender(page);
    await goPage(page, "export");
    await page.locator("#fit-button").click();
    await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.startsWith("WebGPU · start 1"));
    await page.locator("#cancel-button").click();
    await page.waitForFunction(() => /cancelled/i.test(document.querySelector("#fit-status")?.textContent ?? ""));
    assert.equal(await page.locator("#fit-button").isEnabled(), true);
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
    await goPage(page, "export");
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

  // Make a non-identity edit, start the CPU fit, and cancel immediately. The
  // cancellation response must release the worker and leave controls usable.
  await goPage(page, "grade");
  await setRange(page.locator("#control-groups input[type=range]").first(), 0.5);
  await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.includes("edited"));
  await goPage(page, "export");
  await page.locator("#fit-button").click();
  await page.waitForFunction(() => document.querySelector("#fit-status")?.textContent?.startsWith("WASM CPU · start 1"));
  await page.locator("#cancel-button").click();
  await page.waitForFunction(() => /cancelled/i.test(document.querySelector("#fit-status")?.textContent ?? ""), null, { timeout: 30000 });
  assert.equal(await page.locator("#fit-button").isEnabled(), true);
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

  // A 65³ source can use a smaller fit/preview grid and a separate export grid.
  await page.locator("#cube-input").setInputFiles({
    name: "identity-65.cube", mimeType: "text/plain", buffer: identityCube(65),
  });
  await page.waitForFunction(() => document.querySelector("#file-name")?.textContent === "identity-65.cube");
  assert.equal(await page.locator("#working-size").inputValue(), "65");
  assert.equal(await page.locator("#output-size").inputValue(), "65");
  await currentRender(page);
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
