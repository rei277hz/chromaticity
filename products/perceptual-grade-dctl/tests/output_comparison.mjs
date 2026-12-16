import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";

const [executablePath, modules, html] = process.argv.slice(2);
const {chromium} = await import(pathToFileURL(resolve(modules, "playwright-core/index.mjs")).href);
const samples = JSON.parse(readFileSync(0, "utf8"));
const browser = await chromium.launch({
  executablePath, headless: true, args: ["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"],
});

try {
  const errors = [];
  const page = await browser.newPage({offline: true, hasTouch: true, viewport: {width: 1440, height: 920}});
  page.on("pageerror", error => errors.push(String(error)));
  page.on("request", request => {
    if (!request.url().startsWith("file:")) errors.push(request.url());
  });
  page.setDefaultTimeout(5000);
  const paint = () => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
  await page.goto(pathToFileURL(html).href);
  await paint();
  assert.deepEqual(errors, []);
  assert.equal(await page.textContent("#state"), "Compression off");
  assert.equal(await page.locator("#metrics td").nth(6).textContent(), "—");
  assert.ok(await page.evaluate(() => {
    const {slope, focus, direct} = state;
    return [slope, focus, direct].every(s => Object.entries(spec.sliders).every(([key, ui]) => s[key] === ui.default))
      && !Object.keys(spec.sliders).some(name => /limit|softness/i.test(name));
  }));
  assert.equal(await page.locator("#metrics tr").count(), 3);
  const actual = await page.evaluate(rows => rows.map(p => {
    const settings = Model.preset("reset")[p.kind];
    Object.assign(settings, {saturationKnee: p.k, chromaCompressionStrength: p.q,
      compressionSlope: p.slope, maximumSlope: p.maximum, focusDistance: p.distance,
      shadowSlopeTransition: p.shadow, highlightSlopeTransition: p.highlight});
    spec.anchors.forEach((h, i) => { settings["focusJ" + h] = p.offsets[i]; });
    spec.anchors.forEach((h, i) => { settings["directJ" + h] = p.handles[i]; });
    const f = p.kind === "direct" ? Model.directPoint(p.hue, settings) : Model.focalPoint(p.gamut, p.hue, settings);
    const r = Model.evaluate(p.C, p.J, settings, p.kind === "slope" ? null : f);
    const step = 1e-5;
    const tangent = (Math.abs(r.at(p.C + step)) - Math.abs(r.at(p.C - step))) / (2 * step);
    return {c: r.c, j: r.j, F: f.F, knee: r.knee, kneeJ: r.at(r.knee.c), local: r.local, tangent};
  }), samples);
  for (const [i, r] of actual.entries()) {
    const p = samples[i];
    for (const key of ["c", "j", "F"]) {
      assert.ok(Number.isFinite(r[key]) && Math.abs(r[key] - p[key]) < 1e-7,
        JSON.stringify({key, p, r}));
    }
    assert.ok(Math.abs(r.local - r.tangent) < 1e-6, JSON.stringify({p, r}));
    assert.ok(Math.abs(r.kneeJ - r.knee.j) < 1e-7);
    assert.ok(Math.abs(r.knee.c - p.k * Math.abs(r.knee.j)) < 1e-7);
    if (!p.q || p.C <= p.k * Math.abs(p.J)) assert.ok(r.c === p.C && r.j === p.J);
  }
  const endpoints = await page.evaluate(() => {
    const s = Model.preset("matched");
    const focus = Model.focalPoint(0, 270, s.focus);
    return [0, spec.white, -spec.white, spec.white + 20].map(J => {
      const r = Model.evaluate(1200, J, s.focus, focus);
      return [r.j, r.local, r.effective];
    });
  });
  for (const [, local, effective] of endpoints) assert.ok(local === 0 && effective === 0);
  const aboveWhite = await page.evaluate(() => {
    const {focus} = Model.preset("matched");
    const f = Model.focalPoint(0, 270, focus);
    return [99.999, 100, 100.001, 120, 300].map(J => Model.evaluate(250, J, focus, f).change);
  });
  assert.ok(aboveWhite.every(delta => delta < 0));
  assert.ok(Math.abs(aboveWhite[2] - aboveWhite[0]) < .002);

  const fill = async (id, value) => {
    await page.fill("#" + id, String(value));
    await page.press("#" + id, "Enter");
    await paint();
  };
  await page.click("[data-preset=matched]");
  await paint();
  assert.equal(await page.textContent("#state"), "Compressing");
  assert.equal(await page.locator("#metrics tr:first-child td:nth-child(7)").textContent(), "+0.400");
  await fill("slope-chromaCompressionStrength-value", 1.6);
  assert.equal(await page.inputValue("#focus-chromaCompressionStrength-value"), "1.60");
  await page.click("#link");
  await fill("focus-chromaCompressionStrength-value", 3.2);
  assert.equal(await page.inputValue("#slope-chromaCompressionStrength-value"), "1.60");
  await page.click("#link");
  assert.equal(await page.inputValue("#focus-chromaCompressionStrength-value"), "1.60");
  assert.equal(await page.inputValue("#direct-chromaCompressionStrength-value"), "1.60");
  await fill("slope-saturationKnee-value", 2);
  assert.equal(await page.getAttribute("#slope-compressionSlope", "min"), "-0.45");
  assert.equal(await page.getAttribute("#focus-maximumSlope", "max"), "0.45");
  assert.equal(await page.getAttribute("#direct-maximumSlope", "max"), "0.45");
  await fill("slope-compressionSlope-value", -1);
  assert.equal(await page.inputValue("#slope-compressionSlope-value"), "-0.45");
  await page.click("#link");
  await fill("direct-saturationKnee-value", .5);
  await fill("direct-maximumSlope-value", 1);
  assert.equal(await page.getAttribute("#direct-saturationKnee", "max"), "0.9");
  await page.click("#link");
  assert.ok(await page.evaluate(() => keys.every(k => state[k].saturationKnee === .9)));
  assert.equal(await page.getAttribute("#slope-saturationKnee", "max"), "0.9");
  await fill("slope-compressionSlope-value", 1);
  await fill("focus-maximumSlope-value", 1);
  await fill("hue-value", 270);
  await fill("focus-focusJ270-value", -100);
  await fill("direct-directJ270-value", 0);
  await page.click("[data-field=direct]");
  await paint();
  assert.equal(await page.textContent("#direct-j"), "0.00");
  assert.ok(await page.evaluate(() => {
    const r = measurements();
    return keys.every(k => r[k].j === r.slope.j && r[k].c === r.slope.c);
  }));
  await fill("direct-directJ270-value", 89);
  const directJ = await page.textContent("#metrics tr.direct td:nth-child(3)");
  await page.selectOption("#gamut", "1");
  await paint();
  assert.equal(await page.textContent("#metrics tr.direct td:nth-child(3)"), directJ);
  await page.click("[data-preset=kodak]");
  assert.deepEqual(await page.evaluate(() => keys.map(key => {
    const s = state[key];
    const paths = [s.saturationKnee, s.chromaCompressionStrength, key === "slope" ? s.compressionSlope : s.maximumSlope,
      s.shadowSlopeTransition, s.highlightSlopeTransition];
    if (key !== "slope") {
      const prefix = key === "focus" ? "focusJ" : "directJ";
      paths.push(s.focusDistance, ...spec.anchors.map(h => s[prefix + h]));
    }
    return paths;
  })), [
    [0.04, 1.32, 0.47, 46, 935],
    [0.04, 1.33, 0.73, 48, 935, 1.82, -100, -57, -77, -100, -35, -81],
    [0.03, 1.31, 0.69, 47, 935, 1.19, 0, 28, 12, 0, 20, 13],
  ]);
  assert.equal(await page.getAttribute("#link", "aria-pressed"), "false");
  await page.click("[data-preset=matched]");
  await page.selectOption("#gamut", "2");
  await fill("hue-value", 150);
  await fill("focus-focusJ150-value", -100);
  assert.equal(await page.textContent("#adjusted"), "0.00");
  await fill("focus-focusJ150-value", 100);
  assert.equal(await page.textContent("#adjusted"), await page.evaluate(() => spec.white.toFixed(2)));
  await fill("focus-shadowSlopeTransition-value", 22);
  assert.equal(await page.getAttribute("#focus-highlightSlopeTransition", "min"), "23");
  assert.equal(await page.getAttribute("#slope-highlightSlopeTransition", "min"), "11");
  assert.equal(await page.textContent("#axis-slope"), "−0.400");
  await fill("focus-maximumSlope-value", .28);
  assert.equal(await page.textContent("#axis-slope"), "−0.280");
  await page.click("[data-preset=reset]");
  await paint();
  assert.equal(await page.inputValue("#gamut"), "0");
  assert.equal(await page.inputValue("#slope-chromaCompressionStrength-value"), "0.00");
  assert.equal(await page.getAttribute("#link", "aria-pressed"), "true");
  await page.click("[data-preset=matched]");
  await page.click("[data-field=focus]");
  await paint();
  const [x, y] = await page.evaluate(() => {
    const rect = plot.getBoundingClientRect();
    return [rect.left + axis.x0, rect.top + axis.y0];
  });
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x - 45, y + 36, {steps: 5});
  await page.mouse.up();
  await paint();
  assert.ok(Number(await page.inputValue("#chroma")) < 105);
  assert.ok(Number(await page.inputValue("#lightness")) < 78);
  await page.mouse.move(x - 150, y);
  await page.mouse.down();
  await page.mouse.move(x - 180, y + 25, {steps: 3});
  await page.mouse.up();
  await paint();
  assert.ok(await page.evaluate(() => state.view.c > 0 && state.view.j > 0));
  await page.click("#zoom-in");
  assert.ok(await page.evaluate(() => state.view.w < 160));
  await page.click("#zoom-out");
  await page.click("[data-view=hdr]");
  await fill("lightness", -120);
  assert.ok(await page.evaluate(() => measurements().focus.j > -120 && measurements().focus.j < 0));
  await page.click("[data-view=shadows]");
  await page.click("#fit");
  await paint();
  assert.ok(await page.evaluate(() => axis.inside(axis.x0, axis.y0)));
  await page.click("[data-view=full]");
  await page.click("#help");
  assert.ok(await page.isVisible("dialog"));
  await page.keyboard.press("Escape");
  await page.click("[data-preset=kodak]");
  for (const width of [1440, 1152, 1024, 768, 390, 320]) {
    await page.setViewportSize({width, height: 840});
    await paint();
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
      "Horizontal overflow at " + width);
  }
  await page.locator("#plot").tap({position: {x: 120, y: 110}});
  await paint();
  assert.notEqual(await page.inputValue("#lightness"), "-120");
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
