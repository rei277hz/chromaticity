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
  assert.deepEqual(await page.evaluate(() => keys), ["direct", "density"]);
  assert.equal(await page.locator("#metrics tr").count(), 2);
  assert.ok(await page.evaluate(() => keys.every(key =>
    Object.entries(spec.sliders[key]).every(([name, ui]) => state[key][name] === ui.default &&
      byId(key + "-" + name).valueAsNumber === ui.default))));
  assert.deepEqual(await page.evaluate(() => Object.keys(state.density).sort()), [
    "chromaCompressionStrength", "directJ150", "directJ210", "directJ270", "directJ30",
    "directJ330", "directJ90", "focusDensity", "saturationKnee",
  ]);
  const actual = await page.evaluate(rows => rows.map(p => {
    const settings = Model.preset("reset")[p.kind];
    Object.assign(settings, {saturationKnee: p.k, chromaCompressionStrength: p.q}, p.controls);
    spec.anchors.forEach((h, i) => { settings["directJ" + h] = p.handles[i]; });
    const f = Model.focusPoint(p.hue, settings);
    const r = Model.evaluate(p.C, p.J, settings, f);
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
  for (const key of ["direct", "density"]) {
    const endpoints = await page.evaluate(key => {
      const s = Model.preset("matched")[key];
      const f = Model.focusPoint(270, s);
      return [0, spec.white, -spec.white, spec.white + 20].map(J => {
        const r = Model.evaluate(1200, J, s, f);
        return [r.j - J, r.local, r.effective];
      });
    }, key);
    for (const row of endpoints) assert.deepEqual(row, [0, 0, 0]);
    const aboveWhite = await page.evaluate(key => {
      const s = Model.preset("matched")[key];
      const f = Model.focusPoint(270, s);
      return [99.999, 100, 100.001, 120, 300].map(J => Model.evaluate(250, J, s, f).change);
    }, key);
    assert.ok(aboveWhite.every(delta => delta < 0));
    assert.ok(Math.abs(aboveWhite[2] - aboveWhite[0]) < .002);
  }

  const fill = async (id, value) => {
    await page.fill("#" + id, String(value));
    await page.press("#" + id, "Enter");
    await paint();
  };
  await page.click("[data-preset=matched]");
  await paint();
  assert.equal(await page.textContent("#state"), "Compressing");
  assert.ok(await page.evaluate(() => {
    const {direct, density} = measurements();
    return direct.c === density.c && direct.j === density.j && direct.j < state.J;
  }));
  await fill("density-focusDensity-value", 0);
  assert.ok(await page.evaluate(() => {
    const {direct, density} = measurements();
    return density.j === state.J && density.c < state.C && direct.j < state.J;
  }));
  await fill("direct-chromaCompressionStrength-value", 1.6);
  assert.equal(await page.inputValue("#density-chromaCompressionStrength-value"), "1.60");
  await page.click("#link");
  await fill("density-chromaCompressionStrength-value", 3.2);
  assert.equal(await page.inputValue("#direct-chromaCompressionStrength-value"), "1.60");
  await fill("direct-maximumSlope-value", 1);
  assert.equal(await page.getAttribute("#direct-saturationKnee", "max"), "0.9");
  await fill("density-focusDensity-value", 1);
  assert.equal(await page.getAttribute("#density-saturationKnee", "max"), "2");
  await fill("density-saturationKnee-value", 2);
  assert.equal(await page.textContent("#density-maximum"), "0.450");
  assert.equal(await page.getAttribute("#density-focusDensity", "max"), "1");
  await fill("density-saturationKnee-value", 1.13);
  assert.ok(await page.evaluate(() => measurements().points.density.maximumSlope === .9 / 1.13));
  await page.click("#link");
  await paint();
  assert.equal(await page.inputValue("#density-chromaCompressionStrength-value"), "1.60");
  assert.equal(await page.inputValue("#density-saturationKnee-value"), "0.40");
  assert.equal(await page.textContent("#density-maximum"), "1.000");
  await fill("direct-maximumSlope-value", .4);
  await fill("direct-saturationKnee-value", 2);
  assert.equal(await page.getAttribute("#direct-maximumSlope", "max"), "0.45");
  assert.equal(await page.textContent("#density-maximum"), "0.450");
  await page.click("[data-preset=matched]");
  await fill("hue-value", 150);
  await fill("density-directJ150-value", 0);
  await page.click("[data-field=direct]");
  await paint();
  assert.equal(await page.textContent("#density-j"), "0.00");
  assert.equal(await page.textContent("#density-slope"), "+0.400");
  await fill("density-directJ150-value", 100);
  assert.equal(await page.textContent("#density-j"), "100.00");
  assert.ok(await page.evaluate(() => measurements().density.j > state.J && measurements().direct.j < state.J));
  await fill("direct-shadowSlopeTransition-value", 22);
  assert.equal(await page.getAttribute("#direct-highlightSlopeTransition", "min"), "23");
  assert.ok(await page.evaluate(() => measurements().points.density.shadowSlopeTransition === 10));
  await page.click("[data-preset=direct-fit]");
  assert.deepEqual(await page.evaluate(() => keys.map(key => {
    const s = state[key];
    const paths = [s.saturationKnee, s.chromaCompressionStrength];
    if (key === "direct") paths.push(s.maximumSlope, s.shadowSlopeTransition, s.highlightSlopeTransition, s.focusDistance);
    else paths.push(s.focusDensity);
    return paths.concat(spec.anchors.map(h => s["directJ" + h]));
  })), [
    [0.03, 1.31, 0.69, 47, 935, 1.19, 0, 28, 12, 0, 20, 13],
    [0.03, 1.31, 0.69, 0, 28, 12, 0, 20, 13],
  ]);
  assert.equal(await page.getAttribute("#link", "aria-pressed"), "false");
  await page.click("[data-preset=reset]");
  await paint();
  assert.equal(await page.inputValue("#direct-chromaCompressionStrength-value"), "0.00");
  assert.equal(await page.inputValue("#density-focusDensity-value"), "0.40");
  assert.equal(await page.getAttribute("#link", "aria-pressed"), "true");
  await page.click("[data-preset=matched]");
  await page.click("[data-field=density]");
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
  assert.ok(await page.evaluate(() => measurements().density.j > -120 && measurements().density.j < 0));
  await page.click("[data-view=shadows]");
  await page.click("#fit");
  await paint();
  assert.ok(await page.evaluate(() => axis.inside(axis.x0, axis.y0)));
  await page.click("[data-view=full]");
  await page.click("#help");
  assert.ok(await page.isVisible("dialog"));
  await page.keyboard.press("Escape");
  await page.click("[data-preset=direct-fit]");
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
