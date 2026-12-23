import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import test from "node:test";
import { initSync, picker_evaluate, picker_colorchecker_mode, picker_from_rec709_encoded, picker_j_hk_max, picker_render_linear_rows } from "../src/wasm/pkg/modcam16_color_core.js";
import { encodeLinearRgbaPng, encodePreview, encodePq, displayIcc, VIEW_IDS, VIEW_NAMES } from "../src/preview_png.ts";
import { J_REFERENCE_WHITE } from "../src/picker_math.ts";
import { readPng } from "./png_reader.mjs";

initSync({ module: new WebAssembly.Module(readFileSync(new URL("../src/wasm/pkg/modcam16_color_core_bg.wasm", import.meta.url))) });
const oracle = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["tests/ocio_oracle.py"], { encoding: "utf8" })).picker;
const close = (actual, expected, tolerance, message) => assert.ok(Math.abs(actual - expected) < tolerance, `${message}: ${actual} vs ${expected}`);
function expectedSample(value, hdr) {
  if (hdr) {
    const linear = Math.max(0, Math.min(10, value * 2.03)) / 100;
    const p = linear ** (2610 / 16384);
    return Math.round(65535 * ((3424 / 4096 + 2413 / 128 * p) / (1 + 2392 / 128 * p)) ** (2523 / 32));
  }
  const linear = Math.max(0, Math.min(1, value));
  return Math.round(255 * (linear <= .0031308 ? linear * 12.92 : 1.055 * linear ** (1 / 2.4) - .055));
}

function readIccTag(bytes, signature) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const count = view.getUint32(128);
  for (let index = 0; index < count; index += 1) {
    const entry = 132 + index * 12;
    if (String.fromCharCode(...bytes.slice(entry, entry + 4)) === signature) {
      const offset = view.getUint32(entry + 4);
      const size = view.getUint32(entry + 8);
      return bytes.slice(offset, offset + size);
    }
  }
  throw new Error(`ICC tag ${signature} is missing`);
}

test("generated ICC chad tags contain the D50-to-D65 Bradford adaptation", () => {
  const bradford = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
  const bradfordInverse = [[0.9869929055, -0.1470542564, 0.1599626517], [0.4323052697, 0.5183602717, 0.0492912282], [-0.0085286646, 0.0400428217, 0.9684866958]];
  const d50 = [0.9642, 1, 0.8249];
  const d65 = [0.3127 / 0.329, 1, (1 - 0.3127 - 0.329) / 0.329];
  const cones = white => bradford.map(row => row.reduce((sum, value, index) => sum + value * white[index], 0));
  const source = cones(d65);
  const target = cones(d50);
  const expected = bradfordInverse.map((row, rowIndex) => row.map((_, column) =>
    bradford.reduce((sum, coneRow, coneIndex) => sum + row[coneIndex] * (target[coneIndex] / source[coneIndex]) * coneRow[column], 0)));
  const tag = readIccTag(displayIcc("srgb"), "chad");
  assert.equal(String.fromCharCode(...tag.slice(0, 4)), "sf32");
  const view = new DataView(tag.buffer, tag.byteOffset, tag.byteLength);
  for (let row = 0; row < 3; row += 1) for (let column = 0; column < 3; column += 1)
    close(view.getInt32(8 + (row * 3 + column) * 4) / 65536, expected[row][column], 2e-5, `chad ${row}/${column}`);
});

test("physical white anchors are independently derived with the 203-nit appearance context", () => {
  close(J_REFERENCE_WHITE, oracle.reference_j, 1e-12, "203-nit reference locator");
  assert.equal(J_REFERENCE_WHITE, 100);
  close(encodePq(100), 0.5080784215, 1e-10, "ST2084 100 nits");
  close(encodePq(1000), 0.7518270962, 1e-10, "ST2084 1000 nits");
});

test("Bradford AP1 coordinates and four ACES views agree with Python OpenColorIO", () => {
  for (const [index, code] of oracle.codes.entries()) {
    const canonical = picker_evaluate(2, ...code, 32.6);
    for (const view of [1, 4, 2, 0]) {
      const values = picker_evaluate(view, ...code, 32.6);
      assert.equal(values[0], 1, `valid code ${code}`);
      assert.deepEqual(values.slice(0, 26), canonical.slice(0, 26));
      for (let c = 0; c < 3; c++) {
        close(values[23 + c], oracle.scene[index][c], 3e-5 * Math.max(1, Math.abs(oracle.scene[index][c])), `AP1 readout ${index}/${c}`);
        close(values[1 + c], oracle.scene[index][c], 3e-5 * Math.max(1, Math.abs(oracle.scene[index][c])), `Bradford AP1 ${index}/${c}`);
        close(values[26 + c], oracle.views[view].rgb[index][c], 8e-5, `view ${view}/${index}/${c}`);
      }
    }
  }
});

test("203-nit reference white is linear neutral in every selected cube", () => {
  for (const view of VIEW_IDS) {
    const evaluated = picker_evaluate(view, J_REFERENCE_WHITE, 0, 0, 0);
    assert.equal(evaluated[0], 1, `reference white is available in view ${view}`);
    for (const channel of evaluated.slice(23, 26)) close(channel, 1, 3e-5, `reference white in view ${view}`);
  }
});

test("gamut membership follows the selected primaries and channel range", () => {
  const outsideP3 = [.12 * oracle.peak_jhk, -.3824558, -.79678294];
  assert.equal(picker_evaluate(8, ...outsideP3, 0)[0], 1, "Rec.2020 HDR accepts a color beyond P3");
  assert.equal(picker_evaluate(7, ...outsideP3, 0)[0], 0, "P3 HDR rejects a color beyond P3");
  assert.equal(picker_evaluate(6, ...outsideP3, 0)[0], 0, "P3 SDR rejects a color beyond P3");
  for (const view of VIEW_IDS) {
    const neutralAboveSdr = picker_evaluate(view, 150, 0, 0, 0);
    assert.equal(neutralAboveSdr[0], view === 5 || view === 6 ? 0 : 1, `above SDR range in view ${view}`);
    const acesWhite = picker_evaluate(view, oracle.aces_cube_white_jhk, 0, 0, 0);
    assert.equal(acesWhite[0], view < 5 ? 1 : 0, `AP1 cube white in view ${view}`);
    if (view < 5) {
      assert.ok(picker_j_hk_max(view) >= oracle.aces_cube_white_jhk);
      for (const channel of acesWhite.slice(23, 26)) close(channel, 1024, 1e-3, `AP1 cube ceiling in view ${view}`);
      assert.equal(picker_evaluate(view, oracle.aces_cube_white_jhk * 1.001, 0, 0, 0)[0], 0);
    }
  }
});

test("all four ACES displays share a slice mask and direct modes use their own cubes", () => {
  const alphaAt = (view, j) => picker_render_linear_rows(view, j, 33, 33, 0, 33).filter((_, index) => index % 4 === 3);
  const baseline = alphaAt(0, 150);
  assert.ok(baseline.some(alpha => alpha === 0));
  assert.ok(baseline.some(alpha => alpha === 1));
  for (const view of [1, 2, 4]) assert.deepEqual(alphaAt(view, 150), baseline);
  assert.ok(alphaAt(5, 150).every(alpha => alpha === 0));
  assert.ok(alphaAt(6, 150).every(alpha => alpha === 0));
  assert.notDeepEqual(alphaAt(7, 150), alphaAt(8, 150));
});

test("PNG formats, metadata, and pixel samples match independent OCIO presentation values", () => {
  for (const view of [1, 4, 2, 0]) {
    const hdr = view === 0 || view === 2;
    for (const [index, code] of oracle.codes.entries()) {
      const values = picker_evaluate(view, ...code, oracle.backgrounds[3]);
      const png = readPng(encodePreview(view, values.slice(26, 29), values.slice(29, 32)));
      assert.deepEqual([png.width, png.height, png.depth], [256, 256, hdr ? 16 : 8]);
      assert.deepEqual([...png.chunks.get("cICP")], [view === 0 ? 9 : view === 1 ? 1 : 12, hdr ? 16 : 13, 0, 1]);
      assert.equal(!!png.icc, !hdr);
      if (png.icc) assert.deepEqual(png.icc, Buffer.from(displayIcc(view === 1 ? "srgb" : "p3")));
      const fg = png.pixel(128, 128), bg = png.pixel(0, 0);
      for (let c = 0; c < 3; c++) {
        close(fg[c], expectedSample(oracle.views[view].rgb[index][c], hdr), 2, `PNG foreground ${view}/${index}/${c}`);
        close(bg[c], expectedSample(oracle.views[view].background_rgb[3][c], hdr), 2, `PNG surround ${view}/${index}/${c}`);
      }
      assert.deepEqual(png.pixel(34, 128), bg);
      assert.deepEqual(png.pixel(35, 128), fg);
      assert.deepEqual(png.pixel(220, 128), fg);
      assert.deepEqual(png.pixel(221, 128), bg);
    }
  }
});

test("RGBA slice encoding preserves selected-view metadata and linear alpha", () => {
  for (const view of [1, 4, 2, 0]) {
    const hdr = view === 0 || view === 2;
    const png = readPng(encodeLinearRgbaPng(view, 2, 1, new Float32Array([
      .18, .25, .5, 1,
      .8, .4, .2, 0,
    ])));
    assert.deepEqual([png.width, png.height, png.depth, png.colorType], [2, 1, hdr ? 16 : 8, 6]);
    assert.equal(png.alpha(0, 0), hdr ? 65535 : 255);
    assert.equal(png.alpha(1, 0), 0);
    assert.deepEqual([...png.chunks.get("cICP")], [view === 0 ? 9 : view === 1 ? 1 : 12, hdr ? 16 : 13, 0, 1]);
    assert.equal(!!png.icc, !hdr);
  }
});

test("picker exposes four RGB outputs with explicit range and PNG metadata", () => {
  assert.deepEqual(VIEW_IDS, [1, 4, 2, 0, 5, 6, 7, 8]);
  assert.match(VIEW_NAMES[5], /Rec\.709/);
  assert.match(VIEW_NAMES[6], /P3 D65/);
  assert.match(VIEW_NAMES[7], /P3 D65/);
  assert.match(VIEW_NAMES[8], /Rec\.2020/);

  const profiles = [
    { view: 5, hdr: false, primaries: 1, space: "srgb" },
    { view: 6, hdr: false, primaries: 12, space: "p3" },
    { view: 7, hdr: true, primaries: 12 },
    { view: 8, hdr: true, primaries: 9 },
  ];
  for (const { view, hdr, primaries, space } of profiles) {
    const ceiling = hdr ? 10 / 2.03 : 1;
    const linear = [0.25, ceiling, ceiling * 1.5, 0.5];
    const png = readPng(encodeLinearRgbaPng(view, 1, 1, new Float32Array([
      linear[0], linear[1], linear[2], linear[3],
    ])));
    assert.deepEqual([png.width, png.height, png.depth, png.colorType], [1, 1, hdr ? 16 : 8, 6]);
    assert.deepEqual([...png.chunks.get("cICP")], [primaries, hdr ? 16 : 13, 0, 1]);
    assert.equal(!!png.icc, !hdr);
    if (space) assert.deepEqual(png.icc, Buffer.from(displayIcc(space)));
    assert.deepEqual(png.pixel(0, 0), [
      expectedSample(linear[0], hdr),
      expectedSample(linear[1], hdr),
      expectedSample(linear[2], hdr),
    ]);
    assert.equal(png.alpha(0, 0), Math.round(linear[3] * (hdr ? 65535 : 255)));
  }
});

test("background uses absolute surround lightness through the selected ACES view", () => {
  for (const view of [1, 4, 2, 0]) {
    oracle.backgrounds.forEach((background, index) => {
      const values = picker_evaluate(view, 65, 0, 0, background);
      for (let c = 0; c < 3; c++) close(values[29 + c], oracle.views[view].background_rgb[index][c], 8e-5, `background ${view}/${index}/${c}`);
      assert.equal(values[32], 0);
    });
    const j = 90;
    const values = picker_evaluate(view, j, 0, 0, j);
    const png = readPng(encodePreview(view, values.slice(26, 29), values.slice(29, 32)));
    assert.deepEqual(png.pixel(128, 128), png.pixel(0, 0));
  }
});

test("ColorChecker keeps the same color coordinates and updates cube eligibility by mode", () => {
  const aces = picker_colorchecker_mode(0);
  const rec709 = picker_colorchecker_mode(5);
  assert.equal(aces.length, 18 * 7);
  assert.equal(rec709.length, 18 * 7);
  for (let i = 0; i < aces.length; i += 7) {
    assert.deepEqual(rec709.slice(i, i + 3), aces.slice(i, i + 3));
    assert.equal(aces[i + 6], 1);
    const evaluated = picker_evaluate(5, ...rec709.slice(i, i + 3), 0);
    assert.equal(rec709[i + 6], evaluated[0]);
  }
});

test("explicit Rec.709 imports reproduce the encoded swatch in both available views", () => {
  for (const view of [1, 5]) {
    const encoded = new Array(3).fill(128 / 255);
    const imported = picker_from_rec709_encoded(view, ...encoded);
    assert.equal(imported[0], 1, `view ${view}`);
    const evaluated = picker_evaluate(view, ...imported.slice(1, 4), 0);
    assert.equal(evaluated[0], 1);
    assert.deepEqual(Array.from(evaluated.slice(26, 29), value => expectedSample(value, false)), [128, 128, 128]);
  }
  assert.equal(picker_from_rec709_encoded(8, .5, .5, .5)[0], 0);
  assert.equal(picker_from_rec709_encoded(1, NaN, .5, .5)[0], 0);
});

test("invalid pick PNG carries a diagnostic cross, without making a clipped scene color", () => {
  const values = picker_evaluate(2, 100, 1, 0, 32.6);
  assert.equal(values[0], 0);
  assert.ok(values.slice(1, 4).every(Number.isNaN));
  const png = readPng(encodePreview(2, values.slice(26, 29), values.slice(29, 32), false));
  assert.ok(png.pixel(128, 128)[0] > png.pixel(128, 128)[1]);
});

test("embedded SDR ICC profiles are readable and colorimetrically valid in LittleCMS", () => {
  const result = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["tests/icc_oracle.py"], {
    input: JSON.stringify({ srgb: Buffer.from(displayIcc("srgb")).toString("base64"), p3: Buffer.from(displayIcc("p3")).toString("base64") }), encoding: "utf8",
  }));
  assert.match(result.srgb.name, /sRGB/);
  assert.match(result.p3.name, /Display P3/);
  for (const space of ["srgb", "p3"]) for (let c = 0; c < 3; c++) close(result[space].actual[c], result[space].expected[c], 2, `${space} LittleCMS ${c}`);
});
